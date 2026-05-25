/*
 * OdinLink Thunderbolt 5 — RCCL/NCCL Net v7 plugin (Gate-10b drainer rewrite).
 *
 * Architecture (multi-open crash hunt + ENOSPC retry, 2026-05-20):
 *   * ONE odl_tb5 chardev open per device, refcounted across all listen/
 *     connect/accept. Opening /dev/odl_tb5_0 multiple times collides on
 *     the shared DMA ring; the stream API multiplexes streams 20..255
 *     on a single chardev open.
 *   * EVERY stream_open passes filter_id=0 (auto-assign from the
 *     driver's per-device IDA pool). Never pass a specific filter_id —
 *     ida_alloc_range(filter,filter) is per-device exclusive, and two
 *     ranks colliding on a requested filter_id is exactly the ENOSPC
 *     trap gate-9b hit before this rewrite.
 *   * Cross-node pairing routes by (src_stream_id, dst_stream_id) on
 *     the wire. listen() opens a local stream and encodes its
 *     auto-assigned local id in the handle buffer — that id becomes
 *     the peer's `dst_id` when it isend()s to us. connect() opens its
 *     own local stream, records the peer's listen-side id from the
 *     handle as its dst_id. accept() transfers ownership of the
 *     listen-side stream into the recvComm (no new stream_open).
 *   * isend → stream_send(local_id, peer_dst_id, …).
 *     irecv → stream_recv(local_id, …); src_id is returned by the
 *             driver and used for stats only.
 *
 * Threading model (gate-10b drainer rewrite, 2026-05-20):
 *   The prior model spawned a fresh pthread per isend / per irecv that
 *   did the blocking kernel stream_send/recv. With NCCL's pipelined
 *   irecvs that left multiple worker threads waiting on the same
 *   rx_waitq concurrently — and odl_tb5_ring_dma's
 *   wait_event_interruptible(rx_complete > 0) wakes ALL of them on data
 *   arrival, one wins, the losers see an empty queue. The 2026-05-20
 *   intermediate fix retried on -EAGAIN; that converted the noisy
 *   `-EAGAIN → ncclSystemError → bail` into a silent forever-hang
 *   (the retried wait_event has no second wakeup coming). Verified on
 *   hardware against vLLM-TP=2 27B init: 15 ops complete, then both
 *   ranks block in their respective stream_recv waitq for 22 min until
 *   the runbook timeout pkills the workers (rerun #8, /var/tmp/g9b.log
 *   200800–203043 UTC).
 *
 *   Fix: ONE drainer pthread per sendComm and per recvComm. isend / irecv
 *   allocate a request, link it onto the comm's FIFO under qlock, and
 *   signal qcond — they NEVER block in stream_send/recv themselves. The
 *   drainer pops requests serially and does the blocking call; only ONE
 *   stream_send (or stream_recv) per comm is in flight at any time, so
 *   the multi-waiter race on rx_waitq is impossible by construction.
 *   test() is a non-blocking atomic load of req->done — no pthread_join
 *   (the drainer thread is long-lived, joined only on closeSend/Recv).
 *
 * Memory model:
 *   * Advertise ptrSupport = NCCL_PTR_HOST | NCCL_PTR_DMABUF.
 *   * regMr (HOST or CUDA): record (data, size) in an mhandle; isend uses
 *     odl_tb5_stream_send (synchronous; kernel handles chunking).
 *   * regMrDmaBuf: record (fd, offset, size) in an mhandle; isend uses
 *     odl_tb5_stream_send_dmabuf for zero-copy GPU transfers.
 *   * regMr never returns failure (record the type and decide at isend
 *     time) so RCCL never deref's a NULL mhandle on a fallback path.
 *
 * Device-offload model: HOST only. connect/accept never write a non-NULL
 * *sendDevComm/*recvDevComm. getDeviceMr returns NULL.
 *
 * Stats: /run/odl_tb5/rccl_stats (same shared-mem stats file the old
 * 15-field plugin shipped — daemon consumers still work).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <errno.h>
#include <dirent.h>
#include <unistd.h>
#include <fcntl.h>
#include <time.h>
#include <pthread.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>

#include "net_v7.h"
#include <odl_tb5/odl_tb5.h>
#include <odl_tb5/odl_tb5_rccl_stats.h>

#define ODL_TB5_MAX_RCCL_DEVICES 16
#define ODL_TB5_LISTEN_MAGIC     0x4F444C5F  /* "ODL_" */

/* Localized stderr probes — set ODL_TRACE=0 to silence. Each plugin entry
 * point logs to stderr so post-mortem analysis of /tmp/gate9b-vllm.log can
 * pinpoint the function in flight when something dies. */
#define ODL_TRACE(fmt, ...) do { \
	static int _odl_trace_enabled = -1; \
	if (_odl_trace_enabled == -1) { \
		const char *v = getenv("ODL_TRACE"); \
		_odl_trace_enabled = (v && v[0] == '0') ? 0 : 1; \
	} \
	if (_odl_trace_enabled) { \
		fprintf(stderr, "[ODL] %s " fmt "\n", __func__, ##__VA_ARGS__); \
		fflush(stderr); \
	} \
} while (0)

static ncclDebugLogger_t odl_logger;
static char hw_ids[ODL_TB5_MAX_RCCL_DEVICES][64];
static int num_devices;

static struct odl_rccl_stats *stats_map;
static int stats_fd = -1;

/* ── Singleton device state ─────────────────────────────────────────────
 * One chardev open per device index, refcounted. Opening
 * /dev/odl_tb5_<dev> multiple times collides on the shared DMA ring; the
 * stream API multiplexes instead. */
struct odl_tb5_dev_state {
	odl_tb5_t       handle;     /* NULL until first open */
	int             refcount;   /* +1 per listen/connect/accept,
				       -1 per closeListen/closeSend/closeRecv */
	pthread_mutex_t lock;
};
static struct odl_tb5_dev_state g_dev[ODL_TB5_MAX_RCCL_DEVICES];
static pthread_once_t g_dev_init_once = PTHREAD_ONCE_INIT;

static void g_dev_init(void)
{
	int i;
	for (i = 0; i < ODL_TB5_MAX_RCCL_DEVICES; i++) {
		g_dev[i].handle   = NULL;
		g_dev[i].refcount = 0;
		pthread_mutex_init(&g_dev[i].lock, NULL);
	}
}

/* Acquire (and lazily open) the chardev for `dev`. Refcount goes up. */
static int dev_acquire(int dev)
{
	struct odl_tb5_dev_state *st;
	int ret;

	pthread_once(&g_dev_init_once, g_dev_init);
	if (dev < 0 || dev >= ODL_TB5_MAX_RCCL_DEVICES)
		return -EINVAL;
	st = &g_dev[dev];
	pthread_mutex_lock(&st->lock);
	if (!st->handle) {
		ret = odl_tb5_open(&st->handle, dev);
		if (ret < 0) {
			pthread_mutex_unlock(&st->lock);
			return ret;
		}
		ret = odl_tb5_wait_peer(st->handle, 10000);
		if (ret < 0) {
			odl_tb5_close(st->handle);
			st->handle = NULL;
			pthread_mutex_unlock(&st->lock);
			return ret;
		}
	}
	st->refcount++;
	pthread_mutex_unlock(&st->lock);
	return 0;
}

/* Drop refcount; close chardev when it reaches zero. */
static void dev_release(int dev)
{
	struct odl_tb5_dev_state *st;

	if (dev < 0 || dev >= ODL_TB5_MAX_RCCL_DEVICES)
		return;
	st = &g_dev[dev];
	pthread_mutex_lock(&st->lock);
	if (--st->refcount <= 0 && st->handle) {
		odl_tb5_close(st->handle);
		st->handle = NULL;
		st->refcount = 0;
	}
	pthread_mutex_unlock(&st->lock);
}

static odl_tb5_t dev_handle(int dev)
{
	if (dev < 0 || dev >= ODL_TB5_MAX_RCCL_DEVICES)
		return NULL;
	return g_dev[dev].handle;
}

/* ── Per-comm and per-handle state ──────────────────────────────────── */

struct odl_tb5_request;   /* forward decl — comm holds a queue of requests */

struct odl_tb5_listen_handle {
	uint32_t magic;            /* ODL_TB5_LISTEN_MAGIC */
	int      dev_index;
	uint8_t  listen_stream_id; /* peer uses this as dst_id when sending to us */
};

struct odl_tb5_listen_comm {
	int     dev_index;
	uint8_t stream_id;     /* allocated in listen via stream_open(filter=0) */
	bool    transferred;   /* true once accept() has claimed the stream */
};

struct odl_tb5_comm {
	int     dev_index;
	uint8_t stream_id;     /* local stream id (auto-assigned by driver) */
	uint8_t dst_id;        /* remote peer's stream id; 0 for recv-only */
	bool    is_send;

	/* Drainer: one thread per comm, processes the request FIFO serially.
	 * isend/irecv enqueue + signal; the drainer pops + does the blocking
	 * stream_send/recv; sets req->done atomically when each finishes.
	 * One waiter per rx_waitq by construction, so the multi-waiter
	 * race is impossible. */
	pthread_t       drainer;
	bool            drainer_started;
	pthread_mutex_t qlock;
	pthread_cond_t  qcond;
	struct odl_tb5_request *queue_head;
	struct odl_tb5_request *queue_tail;
	atomic_int      shutdown;
};

struct odl_tb5_mr {
	int      type;        /* NCCL_PTR_HOST or NCCL_PTR_DMABUF (or CUDA) */
	void    *host_ptr;    /* HOST: registered ptr; DMABUF: orig data */
	int      dmabuf_fd;   /* DMABUF: fd; HOST: -1 */
	uint64_t dmabuf_off;
	size_t   size;
};

/* Forward decls for the drainer helpers — connect/accept call them
 * before the bodies appear below, and the bodies need the request
 * struct (defined just below). */
static int  comm_start_drainer(struct odl_tb5_comm *comm);
static void comm_enqueue(struct odl_tb5_comm *comm, struct odl_tb5_request *req);
static void comm_shutdown(struct odl_tb5_comm *comm);

/* Async request — populated by isend/irecv, linked into a comm's FIFO,
 * processed by the comm's drainer thread. `done` flips atomically when
 * the drainer finishes the blocking I/O. test() loads `done` and does
 * NOT join any thread (the drainer is long-lived and joined only on
 * closeSend/Recv via comm_shutdown). */
struct odl_tb5_request {
	struct odl_tb5_request *next;   /* FIFO link (comm->queue_head/tail) */
	atomic_int done;          /* 0 -> in flight; 1 -> drainer finished */
	int        retval;        /* 0 on success, errno-style on error */
	int        op;            /* 0 = send, 1 = recv */

	odl_tb5_t  handle;
	uint8_t    stream_id;
	uint8_t    dst_id;

	void      *buf;           /* host data (send: input ptr; recv: dest) */
	int        size;          /* requested size */
	int        actual;        /* actual bytes (recv-side, from stream_recv) */
	uint8_t    src_id;        /* recv-side source identifier */

	bool       is_dmabuf;
	int        dmabuf_fd;
	uint64_t   dmabuf_off;

	/* A2-β step-5 latency split. Six timestamps (CLOCK_MONOTONIC ns)
	 * capture the lifecycle. Filled in at well-defined points; intervals
	 * are recorded into g_lat_{tx,rx} when test() observes done=1 and
	 * frees the request. t_enq=0 means "not instrumented yet" (the
	 * histogram code skips). */
	uint64_t   t_enq;         /* isend/irecv entry */
	uint64_t   t_pop;         /* drainer dequeue */
	uint64_t   t_send_in;     /* about to call stream_send/recv */
	uint64_t   t_send_out;    /* stream_send/recv returned */
	uint64_t   t_done;        /* just before atomic_store(done,1) */
};

/* ── stats glue (unchanged from prior plugin) ───────────────────────── */

static uint64_t clock_mono_ns(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void stats_init(void)
{
	mkdir(ODL_RCCL_STATS_DIR, 0755);

	stats_fd = open(ODL_RCCL_STATS_PATH, O_RDWR | O_CREAT | O_TRUNC, 0644);
	if (stats_fd < 0)
		return;

	if (ftruncate(stats_fd, sizeof(struct odl_rccl_stats)) < 0) {
		close(stats_fd);
		stats_fd = -1;
		return;
	}

	stats_map = mmap(NULL, sizeof(struct odl_rccl_stats),
			 PROT_READ | PROT_WRITE, MAP_SHARED, stats_fd, 0);
	if (stats_map == MAP_FAILED) {
		stats_map = NULL;
		close(stats_fd);
		stats_fd = -1;
		return;
	}

	memset(stats_map, 0, sizeof(*stats_map));
	stats_map->magic = ODL_RCCL_STATS_MAGIC;
	stats_map->version = ODL_RCCL_STATS_VERSION;
	stats_map->start_time_ns = clock_mono_ns();
	__atomic_store_n(&stats_map->active, 1, __ATOMIC_RELEASE);
}

static void stats_cleanup(void)
{
	if (stats_map) {
		__atomic_store_n(&stats_map->active, 0, __ATOMIC_RELEASE);
		munmap(stats_map, sizeof(struct odl_rccl_stats));
		stats_map = NULL;
	}
	if (stats_fd >= 0) {
		close(stats_fd);
		stats_fd = -1;
	}
}

static inline void stats_record_tx(int size)
{
	if (!stats_map)
		return;
	__atomic_add_fetch(&stats_map->tx_bytes, (uint64_t)size, __ATOMIC_RELAXED);
	__atomic_add_fetch(&stats_map->tx_ops, 1, __ATOMIC_RELAXED);
	__atomic_store_n(&stats_map->last_update_ns, clock_mono_ns(), __ATOMIC_RELAXED);
}

static inline void stats_record_rx(int size)
{
	if (!stats_map)
		return;
	__atomic_add_fetch(&stats_map->rx_bytes, (uint64_t)size, __ATOMIC_RELAXED);
	__atomic_add_fetch(&stats_map->rx_ops, 1, __ATOMIC_RELAXED);
	__atomic_store_n(&stats_map->last_update_ns, clock_mono_ns(), __ATOMIC_RELAXED);
}

/* ── A2-β step-5 latency split (process-wide TX/RX histograms) ──────────
 * Five intervals per request lifecycle (six timestamps t0..t4 → 5 deltas):
 *   enq→pop      = queue wait + cond_wait wake latency
 *   pop→send_in  = drainer per-request setup overhead
 *   send_wall    = stream_send / stream_recv ioctl wall
 *   send_out→done= done-publish + memory-order tax (expected tiny)
 *   done→test    = NCCL's polling latency until it observes done=1
 *   enq→done     = end-to-end inside the plugin (the headline)
 * Per gate10c-a2beta-step4/findings.md, this split decides A vs B vs C
 * of A2-design.md's revised hypothesis space. */
#define ODL_HIST_BUCKETS 32

struct odl_hist {
	atomic_uint_least64_t bucket[ODL_HIST_BUCKETS]; /* log2-ns buckets */
	atomic_uint_least64_t sum_ns;
	atomic_uint_least64_t count;
	atomic_uint_least64_t max_ns;
};

struct odl_lat_set {
	struct odl_hist enq_to_pop;
	struct odl_hist pop_to_send;
	struct odl_hist send_wall;
	struct odl_hist send_to_done;
	struct odl_hist done_to_test;
	struct odl_hist isend_to_done;
};

static struct odl_lat_set g_lat_tx;
static struct odl_lat_set g_lat_rx;

/* Phase 0b — per-size-bucket end-to-end latency.
 * Apportions isend_to_done across log2-byte size buckets so we can answer
 * the load-bearing decode question: "what message sizes does NCCL actually
 * push, and what's the latency per size class?" (Was the 786µs RX p50 floor
 * a property of the *workload*, or only of warm-up 1MB chunks?) */
struct odl_size_lat {
	atomic_uint_least64_t count;
	atomic_uint_least64_t sum_lat_ns;
	atomic_uint_least64_t max_lat_ns;
	atomic_uint_least64_t sum_bytes;
};

static struct odl_size_lat g_size_tx[ODL_HIST_BUCKETS];
static struct odl_size_lat g_size_rx[ODL_HIST_BUCKETS];

static inline void hist_record(struct odl_hist *h, uint64_t ns)
{
	int b = 0;
	uint64_t curmax;

	if (ns > 0) {
		b = 64 - __builtin_clzll(ns);
		if (b >= ODL_HIST_BUCKETS)
			b = ODL_HIST_BUCKETS - 1;
	}
	__atomic_add_fetch(&h->bucket[b], 1, __ATOMIC_RELAXED);
	__atomic_add_fetch(&h->sum_ns, ns, __ATOMIC_RELAXED);
	__atomic_add_fetch(&h->count, 1, __ATOMIC_RELAXED);
	curmax = __atomic_load_n(&h->max_ns, __ATOMIC_RELAXED);
	while (ns > curmax) {
		if (__atomic_compare_exchange_n(&h->max_ns, &curmax, ns,
		    /*weak=*/false, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
			break;
	}
}

static void hist_dump_one(FILE *fp, const char *label, struct odl_hist *h)
{
	uint64_t count = __atomic_load_n(&h->count, __ATOMIC_RELAXED);
	uint64_t sum   = __atomic_load_n(&h->sum_ns, __ATOMIC_RELAXED);
	uint64_t mx    = __atomic_load_n(&h->max_ns, __ATOMIC_RELAXED);
	int i;

	fprintf(fp, "  %-15s count=%llu sum_ns=%llu mean_ns=%llu max_ns=%llu\n",
		label,
		(unsigned long long)count,
		(unsigned long long)sum,
		(unsigned long long)(count ? sum / count : 0),
		(unsigned long long)mx);
	if (!count)
		return;
	for (i = 0; i < ODL_HIST_BUCKETS; i++) {
		uint64_t b = __atomic_load_n(&h->bucket[i], __ATOMIC_RELAXED);
		if (!b)
			continue;
		unsigned long long lo = (i == 0) ? 0ULL : (1ULL << (i - 1));
		unsigned long long hi = (1ULL << i) - 1ULL;
		fprintf(fp, "    [2^%2d..2^%2d) %12llu..%-12llu ns: %llu\n",
			i ? i - 1 : 0, i, lo, hi, (unsigned long long)b);
	}
}

static void hist_dump_set(FILE *fp, const char *dir, struct odl_lat_set *s)
{
	fprintf(fp, "=== %s ===\n", dir);
	hist_dump_one(fp, "enq_to_pop",   &s->enq_to_pop);
	hist_dump_one(fp, "pop_to_send",  &s->pop_to_send);
	hist_dump_one(fp, "send_wall",    &s->send_wall);
	hist_dump_one(fp, "send_to_done", &s->send_to_done);
	hist_dump_one(fp, "done_to_test", &s->done_to_test);
	hist_dump_one(fp, "isend_to_done",&s->isend_to_done);
}

static inline void size_lat_record(struct odl_size_lat *t, int size, uint64_t lat_ns)
{
	int b = 0;
	uint64_t curmax;
	uint64_t sz = (size < 0) ? 0 : (uint64_t)size;
	struct odl_size_lat *e;

	if (sz > 0) {
		b = 64 - __builtin_clzll(sz);
		if (b >= ODL_HIST_BUCKETS)
			b = ODL_HIST_BUCKETS - 1;
	}
	e = &t[b];
	__atomic_add_fetch(&e->count,      1,      __ATOMIC_RELAXED);
	__atomic_add_fetch(&e->sum_lat_ns, lat_ns, __ATOMIC_RELAXED);
	__atomic_add_fetch(&e->sum_bytes,  sz,     __ATOMIC_RELAXED);
	curmax = __atomic_load_n(&e->max_lat_ns, __ATOMIC_RELAXED);
	while (lat_ns > curmax) {
		if (__atomic_compare_exchange_n(&e->max_lat_ns, &curmax, lat_ns,
		    /*weak=*/false, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
			break;
	}
}

static void size_lat_dump_set(FILE *fp, const char *dir, struct odl_size_lat *t)
{
	uint64_t total_count = 0;
	uint64_t total_bytes = 0;
	int i;

	for (i = 0; i < ODL_HIST_BUCKETS; i++) {
		total_count += __atomic_load_n(&t[i].count,     __ATOMIC_RELAXED);
		total_bytes += __atomic_load_n(&t[i].sum_bytes, __ATOMIC_RELAXED);
	}

	fprintf(fp, "=== %s size distribution + end-to-end latency ===\n", dir);
	fprintf(fp, "  total_msgs=%llu  total_bytes=%llu\n",
		(unsigned long long)total_count,
		(unsigned long long)total_bytes);
	fprintf(fp, "  bucket_bytes                         count        pct    bytes_total      lat_mean_us   lat_max_us\n");
	if (!total_count) {
		fprintf(fp, "  (no messages)\n");
		return;
	}
	for (i = 0; i < ODL_HIST_BUCKETS; i++) {
		uint64_t c   = __atomic_load_n(&t[i].count,      __ATOMIC_RELAXED);
		uint64_t bs  = __atomic_load_n(&t[i].sum_bytes,  __ATOMIC_RELAXED);
		uint64_t sl  = __atomic_load_n(&t[i].sum_lat_ns, __ATOMIC_RELAXED);
		uint64_t mlt = __atomic_load_n(&t[i].max_lat_ns, __ATOMIC_RELAXED);
		unsigned long long lo, hi;
		double mean_us, max_us, pct;

		if (!c)
			continue;
		lo = (i == 0) ? 0ULL : (1ULL << (i - 1));
		hi = (1ULL << i) - 1ULL;
		mean_us = (double)(c ? sl / c : 0) / 1000.0;
		max_us  = (double)mlt / 1000.0;
		pct     = 100.0 * (double)c / (double)total_count;
		fprintf(fp, "  [2^%2d..2^%2d) %12llu..%-12llu %10llu  %6.2f%%  %13llu  %12.3f  %11.3f\n",
			i ? i - 1 : 0, i, lo, hi,
			(unsigned long long)c, pct,
			(unsigned long long)bs, mean_us, max_us);
	}
}

static void odl_lat_dump(void)
{
	const char *path;
	FILE *fp;

	/* Idempotent: each call overwrites. atexit + SIGUSR1 may both fire;
	 * the last one wins. The file always shows the current accumulated
	 * state, which is what we want for live observation. */
	path = getenv("ODL_LAT_DUMP");
	if (!path || !*path)
		path = "/run/odl_tb5/latency.txt";

	fp = fopen(path, "w");
	if (!fp) {
		fprintf(stderr, "[ODL] latency dump: open(%s) failed: %s\n",
			path, strerror(errno));
		return;
	}
	fprintf(fp, "odl_tb5 plugin per-isend latency split (A2-β step 5)\n");
	fprintf(fp, "ns-buckets: bucket[i] = [2^(i-1), 2^i) ns; bucket[0] = [0,1) ns\n");
	hist_dump_set(fp, "TX (op=isend)", &g_lat_tx);
	hist_dump_set(fp, "RX (op=irecv)", &g_lat_rx);
	fprintf(fp, "\nPhase 0b: per-size-bucket end-to-end (isend_to_done) latency\n");
	fprintf(fp, "byte-buckets: bucket[i] = [2^(i-1), 2^i) bytes; bucket[0] = [0,1) bytes\n");
	size_lat_dump_set(fp, "TX (op=isend)", g_size_tx);
	size_lat_dump_set(fp, "RX (op=irecv)", g_size_rx);
	fclose(fp);
}

static void odl_lat_sigusr1(int sig)
{
	(void)sig;
	odl_lat_dump();
}

static void odl_lat_reset(void)
{
	memset(&g_lat_tx,  0, sizeof(g_lat_tx));
	memset(&g_lat_rx,  0, sizeof(g_lat_rx));
	memset(g_size_tx,  0, sizeof(g_size_tx));
	memset(g_size_rx,  0, sizeof(g_size_rx));
}

static void odl_lat_sigusr2(int sig)
{
	(void)sig;
	odl_lat_reset();
}

static void odl_lat_record_intervals(struct odl_tb5_request *req, uint64_t t_test)
{
	struct odl_lat_set *s;

	if (req->t_enq == 0)
		return;
	s = (req->op == 0) ? &g_lat_tx : &g_lat_rx;

	/* Use saturating-subtract to avoid bogus huge values when a
	 * timestamp wasn't captured (process_one short-circuits size==0
	 * with t_send_in/out/done left at 0). For those skipped requests
	 * we only record enq→done = enq→t_done (set anyway). */
	if (req->t_pop      >= req->t_enq)      hist_record(&s->enq_to_pop,   req->t_pop      - req->t_enq);
	if (req->t_send_in  >= req->t_pop && req->t_pop && req->t_send_in)
		hist_record(&s->pop_to_send,  req->t_send_in  - req->t_pop);
	if (req->t_send_out >= req->t_send_in && req->t_send_in && req->t_send_out)
		hist_record(&s->send_wall,    req->t_send_out - req->t_send_in);
	if (req->t_done     >= req->t_send_out && req->t_send_out && req->t_done)
		hist_record(&s->send_to_done, req->t_done     - req->t_send_out);
	if (t_test          >= req->t_done && req->t_done)
		hist_record(&s->done_to_test, t_test          - req->t_done);
	if (req->t_done     >= req->t_enq && req->t_done) {
		uint64_t e2e = req->t_done - req->t_enq;
		hist_record(&s->isend_to_done, e2e);
		size_lat_record(req->op == 0 ? g_size_tx : g_size_rx,
				req->size, e2e);
	}
}

/* ── net_v7 entry points ──────────────────────────────────────────────── */

static ncclResult_t odl_tb5_init(ncclDebugLogger_t logFunction)
{
	ODL_TRACE("enter");
	odl_logger = logFunction;
	pthread_once(&g_dev_init_once, g_dev_init);
	stats_init();
	atexit(stats_cleanup);
	atexit(odl_lat_dump);   /* A2-β step 5: dump on exit */
	/* SIGUSR1 → flush latency.txt. SIGUSR2 → reset histograms (so a
	 * runbook can separate post-load inference traffic from warm-up).
	 * Use sigaction (not signal()) so SA_RESTART is set and we don't
	 * EINTR pthread_cond_wait in the drainer. Tolerate failure:
	 * instrumentation is best-effort. */
	{
		struct sigaction sa = { 0 };
		sa.sa_flags = SA_RESTART;
		sigemptyset(&sa.sa_mask);
		sa.sa_handler = odl_lat_sigusr1;
		sigaction(SIGUSR1, &sa, NULL);
		sa.sa_handler = odl_lat_sigusr2;
		sigaction(SIGUSR2, &sa, NULL);
	}
	return ncclSuccess;
}

static ncclResult_t odl_tb5_devices(int *ndev)
{
	/* Enumerate /dev/odl_tb5_<N> chardevs directly — one per OdinLink
	 * device (the peer-to-peer pair), not per /sys thunderbolt domain
	 * (which can be > 1 on GTR 9 Pro). */
	DIR *dir;
	struct dirent *entry;

	num_devices = 0;
	dir = opendir("/dev");
	if (!dir) {
		*ndev = 0;
		return ncclSuccess;
	}

	while ((entry = readdir(dir)) != NULL && num_devices < ODL_TB5_MAX_RCCL_DEVICES) {
		const char *suffix;
		char *endp;
		long idx;

		if (strncmp(entry->d_name, "odl_tb5_", 8) != 0)
			continue;
		suffix = entry->d_name + 8;
		idx = strtol(suffix, &endp, 10);
		if (*endp != '\0' || idx < 0)
			continue;
		snprintf(hw_ids[num_devices], sizeof(hw_ids[0]), "%s",
			 entry->d_name);
		num_devices++;
	}

	closedir(dir);
	*ndev = num_devices;
	ODL_TRACE("ndev=%d", num_devices);
	return ncclSuccess;
}

static char props_name[ODL_TB5_MAX_RCCL_DEVICES][128];
static char props_path[ODL_TB5_MAX_RCCL_DEVICES][128];

static ncclResult_t odl_tb5_getProperties(int dev, ncclNetProperties_v7_t *props)
{
	ODL_TRACE("dev=%d num_devices=%d", dev, num_devices);
	if (dev < 0 || dev >= num_devices)
		return ncclInvalidArgument;

	memset(props, 0, sizeof(*props));
	snprintf(props_name[dev], sizeof(props_name[dev]),
		 "OdinLink TB5 DMA Ring");

	/* Codex 2026-05-22 review: three changes here:
	 * (1) pciPath: NCCL topology code follows pciPath via realpath()
	 *     and walks the PCI tree to compute device affinity. The
	 *     prior "/sys/bus/thunderbolt" is a sysfs *bus* dir, not a
	 *     device. NCCL's traversal of a non-device path may stall
	 *     or yield bad distances. Setting NULL tells NCCL "no PCI
	 *     affinity info"; it falls back to per-CPU attachment.
	 * (2) guid: must be unique per net device across the cluster
	 *     (NCCL builds a topology map keyed by guid). The prior
	 *     "(uint64_t)dev" returned 0 on both nodes — a collision
	 *     that may confuse NCCL's "is this the same device?" check.
	 *     Mix in a hostname-derived value so nodes are distinct.
	 * (3) ptrSupport: drop NCCL_PTR_DMABUF. We advertise but never
	 *     fully exercise it (gate10c-step45 confirmed RCCL doesn't
	 *     call regMrDmaBuf on this stack). Reporting dmabuf might
	 *     drive RCCL into a code path our plugin doesn't actually
	 *     handle, hanging compile.
	 */
	{
		char hostbuf[64] = {0};
		uint64_t hosth = 0;
		gethostname(hostbuf, sizeof(hostbuf) - 1);
		for (size_t i = 0; hostbuf[i]; i++) {
			hosth = hosth * 1099511628211ULL + (uint8_t)hostbuf[i];
		}
		props->guid = hosth ^ ((uint64_t)dev * 0x9E3779B97F4A7C15ULL);
	}
	props->name             = props_name[dev];
	props->pciPath          = NULL;
	props->ptrSupport       = NCCL_PTR_HOST;
	/* Codex follow-up 2026-05-23: mimic rxe-class device. Prior values
	 * (port=dev=0, speed=80000, latency=24) may have driven NCCL's
	 * tuner into Tree/CollNet paths that don't terminate cleanly on
	 * TP=2 with a custom plugin. Conservative rxe-like values force
	 * Ring algorithm + simpler tuner choices. */
	props->speed            = 20000;     /* 20 Gb/s — matches USB4 link, like rxe-on-tb */
	props->port             = 1;         /* InfiniBand 1-based; port=0 may be "invalid" */
	props->latency          = 5.0f;      /* typical RoCE microseconds */
	props->maxComms         = 64;
	props->maxRecvs         = 1;
	props->netDeviceType    = NCCL_NET_DEVICE_HOST;
	props->netDeviceVersion = 0;
	return ncclSuccess;
}

static ncclResult_t odl_tb5_listen(int dev, void *handle, void **listenComm)
{
	struct odl_tb5_listen_comm *lc;
	struct odl_tb5_listen_handle *lh = handle;
	uint8_t stream_id = 0;
	int ret;

	ODL_TRACE("dev=%d", dev);
	if (dev < 0 || dev >= num_devices)
		return ncclInvalidArgument;

	ret = dev_acquire(dev);
	if (ret < 0) {
		ODL_TRACE("dev_acquire failed: %d", ret);
		return ncclSystemError;
	}

	/* Auto-assign a local stream id (driver picks 20..255). Encode it
	 * in the handle so the peer can use it as `dst_id` when it isend()s
	 * to our irecv side. */
	ret = odl_tb5_stream_open(dev_handle(dev), /*filter_id*/ 0, &stream_id);
	if (ret < 0) {
		ODL_TRACE("stream_open(filter=0) failed: %d", ret);
		dev_release(dev);
		return ncclSystemError;
	}

	lc = calloc(1, sizeof(*lc));
	if (!lc) {
		odl_tb5_stream_close(dev_handle(dev), stream_id);
		dev_release(dev);
		return ncclSystemError;
	}
	lc->dev_index   = dev;
	lc->stream_id   = stream_id;
	lc->transferred = false;

	if (lh) {
		memset(lh, 0, NCCL_NET_HANDLE_MAXSIZE);
		lh->magic            = ODL_TB5_LISTEN_MAGIC;
		lh->dev_index        = dev;
		lh->listen_stream_id = stream_id;
	}

	*listenComm = lc;
	ODL_TRACE("stream_id=%u listenComm=%p", stream_id, (void *)lc);
	return ncclSuccess;
}

static ncclResult_t odl_tb5_connect(int dev, void *handle, void **sendComm,
				    ncclNetDeviceHandle_v7_t **sendDevComm)
{
	struct odl_tb5_listen_handle *lh = handle;
	struct odl_tb5_comm *comm;
	uint8_t stream_id = 0;
	int ret;

	ODL_TRACE("dev=%d sendDevComm=%p", dev, (void *)sendDevComm);
	if (sendDevComm)
		*sendDevComm = NULL;

	if (!lh || lh->magic != ODL_TB5_LISTEN_MAGIC) {
		ODL_TRACE("bad handle magic=0x%x", lh ? lh->magic : 0);
		return ncclInvalidArgument;
	}

	ret = dev_acquire(dev);
	if (ret < 0)
		return ncclSystemError;

	/* Auto-assign our own local stream (will be the src_id the peer
	 * sees in its stream_recv). The peer's listen-side stream id —
	 * carried in the handle — is what we use as dst_id when sending. */
	ret = odl_tb5_stream_open(dev_handle(dev), /*filter_id*/ 0, &stream_id);
	if (ret < 0) {
		ODL_TRACE("stream_open(filter=0) failed: %d", ret);
		dev_release(dev);
		return ncclSystemError;
	}

	comm = calloc(1, sizeof(*comm));
	if (!comm) {
		odl_tb5_stream_close(dev_handle(dev), stream_id);
		dev_release(dev);
		return ncclSystemError;
	}
	comm->dev_index = dev;
	comm->stream_id = stream_id;
	comm->dst_id    = lh->listen_stream_id;   /* peer's local id from handle */
	comm->is_send   = true;
	ret = comm_start_drainer(comm);
	if (ret < 0) {
		ODL_TRACE("comm_start_drainer failed: %d", ret);
		free(comm);
		odl_tb5_stream_close(dev_handle(dev), stream_id);
		dev_release(dev);
		return ncclSystemError;
	}
	*sendComm = comm;
	ODL_TRACE("local=%u dst=%u sendComm=%p",
		  stream_id, lh->listen_stream_id, (void *)comm);
	return ncclSuccess;
}

static ncclResult_t odl_tb5_accept(void *listenComm, void **recvComm,
				   ncclNetDeviceHandle_v7_t **recvDevComm)
{
	struct odl_tb5_listen_comm *lc = listenComm;
	struct odl_tb5_comm *comm;
	int ret;

	ODL_TRACE("listenComm=%p recvDevComm=%p", listenComm, (void *)recvDevComm);
	if (recvDevComm)
		*recvDevComm = NULL;
	if (!lc)
		return ncclInvalidArgument;

	/* Take a separate device refcount for the recvComm so closeRecv +
	 * closeListen can each drop one independently. The actual stream
	 * (listen-side) was already opened in listen(); we transfer
	 * ownership rather than calling stream_open a second time (which
	 * would ENOSPC). */
	ret = dev_acquire(lc->dev_index);
	if (ret < 0)
		return ncclSystemError;

	comm = calloc(1, sizeof(*comm));
	if (!comm) {
		dev_release(lc->dev_index);
		return ncclSystemError;
	}
	comm->dev_index = lc->dev_index;
	comm->stream_id = lc->stream_id;   /* transferred from listen */
	comm->dst_id    = 0;                /* recv-side; src is on the wire */
	comm->is_send   = false;
	ret = comm_start_drainer(comm);
	if (ret < 0) {
		ODL_TRACE("comm_start_drainer failed: %d", ret);
		free(comm);
		dev_release(lc->dev_index);
		/* leave lc->transferred = false so closeListen still closes
		 * the stream; recvComm was never published to NCCL */
		return ncclSystemError;
	}
	lc->transferred = true;
	*recvComm = comm;
	ODL_TRACE("stream_id=%u recvComm=%p", lc->stream_id, (void *)comm);
	return ncclSuccess;
}

static ncclResult_t odl_tb5_regMr(void *comm, void *data, int size, int type,
				  void **mhandle)
{
	struct odl_tb5_mr *mr;

	ODL_TRACE("data=%p size=%d type=0x%x", data, size, type);
	(void)comm;

	mr = calloc(1, sizeof(*mr));
	if (!mr)
		return ncclSystemError;

	mr->type       = type;
	mr->host_ptr   = data;
	mr->dmabuf_fd  = -1;
	mr->dmabuf_off = 0;
	mr->size       = (size_t)size;
	*mhandle = mr;
	return ncclSuccess;
}

static ncclResult_t odl_tb5_regMrDmaBuf(void *comm, void *data, size_t size,
					int type, uint64_t offset, int fd,
					void **mhandle)
{
	struct odl_tb5_mr *mr;

	ODL_TRACE("data=%p size=%zu type=0x%x offset=%lu fd=%d",
		  data, size, type, (unsigned long)offset, fd);
	(void)comm;
	(void)type;
	if (fd < 0)
		return ncclInvalidArgument;

	mr = calloc(1, sizeof(*mr));
	if (!mr)
		return ncclSystemError;

	mr->type       = NCCL_PTR_DMABUF;
	mr->host_ptr   = data;
	mr->dmabuf_fd  = fd;
	mr->dmabuf_off = offset;
	mr->size       = size;
	*mhandle = mr;
	return ncclSuccess;
}

static ncclResult_t odl_tb5_deregMr(void *comm, void *mhandle)
{
	ODL_TRACE("mhandle=%p", mhandle);
	(void)comm;
	free(mhandle);
	return ncclSuccess;
}

/* Retry transient kernel errors. -EINTR can come from signal delivery
 * (Python/Ray send these regularly); -EAGAIN historically came from the
 * multi-waiter rx_waitq race that the drainer architecture now prevents
 * by construction — kept as a defensive belt-and-suspenders for any
 * other transient kernel return path. */
static inline bool odl_tb5_should_retry(int err)
{
	return err == -EAGAIN || err == -EINTR;
}

/* Process one queued request on the drainer thread: perform the
 * blocking stream_send or stream_recv, fill in retval / actual /
 * src_id, then atomically publish done=1. memory_order_release on
 * the done store pairs with test()'s memory_order_acquire load so
 * the prior writes are visible. */
static void odl_tb5_process_one(struct odl_tb5_request *r)
{
	int ret;

	/* Zero-byte send/recv: NCCL emits these as pipeline sync points
	 * (observed twice on rank0+rank1 during qwen3-27B model warm-up,
	 * gate9b run #3 2026-05-20). The kernel's stream_send / stream_recv
	 * reject len==0 with -EINVAL; short-circuit to immediate success
	 * since no bytes need to cross the wire. */
	if (r->size == 0) {
		r->retval = 0;
		r->actual = 0;
		r->t_done = clock_mono_ns();   /* A2-β step 5 (skip send_wall etc.) */
		atomic_store_explicit(&r->done, 1, memory_order_release);
		return;
	}

	r->t_send_in = clock_mono_ns();   /* A2-β step 5 */
	if (r->op == 0) {
		for (;;) {
			if (r->is_dmabuf) {
				ret = odl_tb5_stream_send_dmabuf(r->handle,
								 r->stream_id,
								 r->dst_id,
								 r->dmabuf_fd,
								 r->dmabuf_off,
								 (uint64_t)r->size);
			} else {
				ret = odl_tb5_stream_send(r->handle, r->stream_id,
							  r->dst_id, r->buf,
							  (uint32_t)r->size);
			}
			if (!odl_tb5_should_retry(ret))
				break;
		}
		r->retval = ret;
		if (ret >= 0)
			stats_record_tx(r->size);
	} else {
		for (;;) {
			if (r->is_dmabuf) {
				ret = odl_tb5_stream_recv_dmabuf(r->handle,
								 r->stream_id,
								 r->dmabuf_fd,
								 r->dmabuf_off,
								 (uint64_t)r->size);
				if (ret >= 0)
					r->actual = r->size;
			} else {
				uint32_t actual_len = 0;
				ret = odl_tb5_stream_recv(r->handle, r->stream_id,
							  r->buf,
							  (uint32_t)r->size,
							  &r->src_id, &actual_len);
				if (ret >= 0)
					r->actual = (int)actual_len;
			}
			if (!odl_tb5_should_retry(ret))
				break;
		}
		r->retval = ret;
		if (ret >= 0)
			stats_record_rx(r->actual);
	}
	r->t_send_out = clock_mono_ns();   /* A2-β step 5 */
	r->t_done     = r->t_send_out;     /* set BEFORE publish so test() can't race */
	atomic_store_explicit(&r->done, 1, memory_order_release);
}

/* Drainer thread: one per sendComm and one per recvComm. Pops requests
 * from the comm's FIFO in arrival order, processes them sequentially
 * (only one stream_send or stream_recv in flight at a time per comm),
 * exits when shutdown is set AND the queue is empty. The "queue empty
 * before exit" rule lets closeSend/Recv finish any in-flight work
 * cleanly instead of aborting it mid-DMA. */
static void *odl_tb5_drainer_thread(void *arg)
{
	struct odl_tb5_comm *comm = arg;
	struct odl_tb5_request *r;

	for (;;) {
		pthread_mutex_lock(&comm->qlock);
		while (!comm->queue_head &&
		       !atomic_load_explicit(&comm->shutdown,
					     memory_order_acquire)) {
			pthread_cond_wait(&comm->qcond, &comm->qlock);
		}
		if (!comm->queue_head &&
		    atomic_load_explicit(&comm->shutdown,
					 memory_order_acquire)) {
			pthread_mutex_unlock(&comm->qlock);
			return NULL;
		}
		r = comm->queue_head;
		comm->queue_head = r->next;
		if (!comm->queue_head)
			comm->queue_tail = NULL;
		r->next = NULL;
		pthread_mutex_unlock(&comm->qlock);

		r->t_pop = clock_mono_ns();   /* A2-β step 5 */
		odl_tb5_process_one(r);
	}
}

/* Start the drainer thread on a freshly created comm. Initializes
 * qlock/qcond/queue and spawns the drainer. Caller (connect/accept)
 * must roll back stream_close + dev_release on failure. */
static int comm_start_drainer(struct odl_tb5_comm *comm)
{
	int rc;

	pthread_mutex_init(&comm->qlock, NULL);
	pthread_cond_init(&comm->qcond, NULL);
	atomic_init(&comm->shutdown, 0);
	comm->queue_head = NULL;
	comm->queue_tail = NULL;
	rc = pthread_create(&comm->drainer, NULL,
			    odl_tb5_drainer_thread, comm);
	if (rc != 0) {
		pthread_cond_destroy(&comm->qcond);
		pthread_mutex_destroy(&comm->qlock);
		return -rc;
	}
	comm->drainer_started = true;
	return 0;
}

/* Enqueue a request onto a comm's FIFO. isend/irecv call this after
 * filling in the request. The drainer wakes from cond_wait and
 * processes the request. */
static void comm_enqueue(struct odl_tb5_comm *comm, struct odl_tb5_request *req)
{
	req->next = NULL;
	pthread_mutex_lock(&comm->qlock);
	if (comm->queue_tail)
		comm->queue_tail->next = req;
	else
		comm->queue_head = req;
	comm->queue_tail = req;
	pthread_cond_signal(&comm->qcond);
	pthread_mutex_unlock(&comm->qlock);
}

/* Stop the drainer thread and tear down its sync primitives. Called
 * from closeSend/closeRecv. The drainer finishes any in-flight request
 * before exiting (so kernel I/O isn't aborted mid-DMA), so
 * pthread_join here blocks for at most one stream_send/recv duration.
 * Any requests STILL queued at shutdown (NCCL shouldn't enqueue after
 * starting close, but be defensive) are freed — NCCL won't call test()
 * on a comm it's closing. */
static void comm_shutdown(struct odl_tb5_comm *comm)
{
	struct odl_tb5_request *r;

	if (!comm->drainer_started)
		return;
	atomic_store_explicit(&comm->shutdown, 1, memory_order_release);
	pthread_mutex_lock(&comm->qlock);
	pthread_cond_signal(&comm->qcond);
	pthread_mutex_unlock(&comm->qlock);
	pthread_join(comm->drainer, NULL);
	comm->drainer_started = false;

	while ((r = comm->queue_head) != NULL) {
		comm->queue_head = r->next;
		free(r);
	}
	comm->queue_tail = NULL;
	pthread_cond_destroy(&comm->qcond);
	pthread_mutex_destroy(&comm->qlock);
}

static ncclResult_t odl_tb5_isend(void *sendComm, void *data, int size,
				  int tag, void *mhandle, void **request)
{
	struct odl_tb5_comm *comm = sendComm;
	struct odl_tb5_mr *mr = mhandle;
	struct odl_tb5_request *req;
	odl_tb5_t h;

	ODL_TRACE("sendComm=%p data=%p size=%d tag=%d mhandle=%p",
		  sendComm, data, size, tag, mhandle);
	(void)tag;
	if (!comm || !mr) {
		ODL_TRACE("REJECT comm=%p mr=%p", comm, mr);
		return ncclInvalidArgument;
	}
	h = dev_handle(comm->dev_index);
	if (!h)
		return ncclInvalidArgument;

	req = calloc(1, sizeof(*req));
	if (!req)
		return ncclSystemError;
	atomic_init(&req->done, 0);
	req->op         = 0;
	req->handle     = h;
	req->stream_id  = comm->stream_id;
	req->dst_id     = comm->dst_id;
	req->buf        = data;
	req->size       = size;
	req->is_dmabuf  = (mr->type == NCCL_PTR_DMABUF && mr->dmabuf_fd >= 0);
	req->dmabuf_fd  = mr->dmabuf_fd;
	req->dmabuf_off = mr->dmabuf_off;
	req->t_enq      = clock_mono_ns();   /* A2-β step 5 */

	comm_enqueue(comm, req);
	*request = req;
	return ncclSuccess;
}

static ncclResult_t odl_tb5_irecv(void *recvComm, int n, void **data,
				  int *sizes, int *tags, void **mhandles,
				  void **request)
{
	struct odl_tb5_comm *comm = recvComm;
	struct odl_tb5_mr *mr;
	struct odl_tb5_request *req;
	odl_tb5_t h;

	ODL_TRACE("recvComm=%p n=%d", recvComm, n);
	(void)tags;
	if (!comm || n != 1) {
		/* Only n==1 is currently supported; advertise maxRecvs=1 in
		 * getProperties so NCCL never asks for more. If we ever see
		 * n>1, fail loudly rather than silently get it wrong. */
		ODL_TRACE("REJECT comm=%p n=%d (only n=1 supported)", comm, n);
		return ncclInvalidArgument;
	}
	h = dev_handle(comm->dev_index);
	if (!h)
		return ncclInvalidArgument;
	mr = mhandles[0];
	if (!mr) {
		ODL_TRACE("REJECT mhandles[0]=NULL");
		return ncclInvalidArgument;
	}

	req = calloc(1, sizeof(*req));
	if (!req)
		return ncclSystemError;
	atomic_init(&req->done, 0);
	req->op         = 1;
	req->handle     = h;
	req->stream_id  = comm->stream_id;
	req->dst_id     = comm->dst_id;
	req->buf        = data[0];
	req->size       = sizes[0];
	req->is_dmabuf  = (mr->type == NCCL_PTR_DMABUF && mr->dmabuf_fd >= 0);
	req->dmabuf_fd  = mr->dmabuf_fd;
	req->dmabuf_off = mr->dmabuf_off;
	req->t_enq      = clock_mono_ns();   /* A2-β step 5 */

	comm_enqueue(comm, req);
	*request = req;
	return ncclSuccess;
}

static ncclResult_t odl_tb5_iflush(void *recvComm, int n, void **data,
				   int *sizes, void **mhandles, void **request)
{
	ODL_TRACE("recvComm=%p n=%d", recvComm, n);
	(void)recvComm;
	(void)n;
	(void)data;
	(void)sizes;
	(void)mhandles;
	if (request)
		*request = NULL;   /* synchronous: nothing left to wait for */
	return ncclSuccess;
}

static ncclResult_t odl_tb5_test(void *request, int *done, int *sizes)
{
	struct odl_tb5_request *req = request;
	int d;

	if (!req) {
		if (done)
			*done = 1;
		return ncclSuccess;
	}

	d = atomic_load_explicit(&req->done, memory_order_acquire);
	if (!d) {
		if (done)
			*done = 0;
		return ncclSuccess;
	}

	/* No per-request pthread_join: the drainer thread is long-lived and
	 * joined in comm_shutdown(); request memory becomes safe to free as
	 * soon as we observe done=1 with memory_order_acquire (pairs with
	 * the drainer's release-store of done). */
	if (done)
		*done = 1;
	if (sizes)
		sizes[0] = (req->op == 1) ? req->actual : req->size;

	odl_lat_record_intervals(req, clock_mono_ns());   /* A2-β step 5 */

	if (req->retval < 0) {
		ODL_TRACE("op=%d drainer retval=%d", req->op, req->retval);
		free(req);
		return ncclSystemError;
	}
	free(req);
	return ncclSuccess;
}

static ncclResult_t odl_tb5_closeSend(void *sendComm)
{
	struct odl_tb5_comm *comm = sendComm;
	odl_tb5_t h;

	ODL_TRACE("sendComm=%p", sendComm);
	if (!comm)
		return ncclSuccess;

	/* Stop the drainer FIRST so no thread is mid-stream_send when we
	 * close the stream. comm_shutdown waits for the current in-flight
	 * request (if any) to finish, drains the rest of the queue, then
	 * joins the drainer thread. */
	comm_shutdown(comm);

	h = dev_handle(comm->dev_index);
	if (h)
		odl_tb5_stream_close(h, comm->stream_id);
	dev_release(comm->dev_index);
	free(comm);
	return ncclSuccess;
}

static ncclResult_t odl_tb5_closeRecv(void *recvComm)
{
	return odl_tb5_closeSend(recvComm);
}

static ncclResult_t odl_tb5_closeListen(void *listenComm)
{
	struct odl_tb5_listen_comm *lc = listenComm;
	odl_tb5_t h;

	ODL_TRACE("listenComm=%p transferred=%d",
		  listenComm, lc ? (int)lc->transferred : -1);
	if (!lc)
		return ncclSuccess;
	/* If accept() never claimed the listen-side stream, close it now.
	 * Otherwise it's owned by the recvComm and closeRecv will close it. */
	if (!lc->transferred) {
		h = dev_handle(lc->dev_index);
		if (h)
			odl_tb5_stream_close(h, lc->stream_id);
	}
	dev_release(lc->dev_index);
	free(lc);
	return ncclSuccess;
}

static ncclResult_t odl_tb5_getDeviceMr(void *comm, void *mhandle,
					void **dptr_mhandle)
{
	ODL_TRACE("comm=%p mhandle=%p", comm, mhandle);
	(void)comm;
	(void)mhandle;
	if (dptr_mhandle)
		*dptr_mhandle = NULL;
	return ncclSuccess;
}

static ncclResult_t odl_tb5_irecvConsumed(void *recvComm, int n, void *request)
{
	ODL_TRACE("recvComm=%p n=%d request=%p", recvComm, n, request);
	(void)recvComm;
	(void)n;
	(void)request;
	return ncclSuccess;
}

/* ── Plugin entry symbol ──────────────────────────────────────────────── */

ncclNet_v7_t ncclNetPlugin_v7 = {
	.name          = "ODL_TB5",
	.init          = odl_tb5_init,
	.devices       = odl_tb5_devices,
	.getProperties = odl_tb5_getProperties,
	.listen        = odl_tb5_listen,
	.connect       = odl_tb5_connect,
	.accept        = odl_tb5_accept,
	.regMr         = odl_tb5_regMr,
	.regMrDmaBuf   = odl_tb5_regMrDmaBuf,
	.deregMr       = odl_tb5_deregMr,
	.isend         = odl_tb5_isend,
	.irecv         = odl_tb5_irecv,
	.iflush        = odl_tb5_iflush,
	.test          = odl_tb5_test,
	.closeSend     = odl_tb5_closeSend,
	.closeRecv     = odl_tb5_closeRecv,
	.closeListen   = odl_tb5_closeListen,
	.getDeviceMr   = odl_tb5_getDeviceMr,
	.irecvConsumed = odl_tb5_irecvConsumed,
};

/* Backward-compat alias for any caller that still dlsym's the old
 * rccl-prefixed symbol name. */
extern ncclNet_v7_t rcclNetPlugin_v7
	__attribute__((alias("ncclNetPlugin_v7"), visibility("default")));
