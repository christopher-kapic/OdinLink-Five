/* SPDX-License-Identifier: MIT */
/*
 * OdinLink Thunderbolt 5 - Internal Kernel Header
 *
 * Shared across the source files that compose odl_tb5.ko:
 *   odl_tb5_service.c   - Thunderbolt service probe / remove
 *   odl_tb5_ring_dma.c  - NHI ring allocation, DMA frame pool, TX/RX workers
 *   odl_tb5_chardev.c   - Character device (stream ioctl interface)
 *   odl_tb5_proto.c     - OdinLink login/logout handshake protocol
 */
#ifndef ODL_TB5_CORE_H
#define ODL_TB5_CORE_H

#include <linux/module.h>
#include <linux/thunderbolt.h>
#include <linux/cdev.h>
#include <linux/dma-buf.h>
#include <linux/wait.h>
#include <linux/atomic.h>
#include <linux/mutex.h>
#include <linux/hrtimer.h>
#include <linux/spinlock.h>
#include <linux/workqueue.h>
#include <linux/list.h>
#include <linux/device.h>
#include <linux/idr.h>
#include <linux/hashtable.h>
#include <linux/kref.h>
#include <linux/ktime.h>
#include <linux/log2.h>
#include <linux/version.h>

struct dentry;

#if LINUX_VERSION_CODE < KERNEL_VERSION(6, 4, 0)
#define class_create_compat(name) class_create(THIS_MODULE, (name))
#else
#define class_create_compat(name) class_create((name))
#endif

#if LINUX_VERSION_CODE < KERNEL_VERSION(6, 8, 0)
static inline void hrtimer_setup(struct hrtimer *timer,
				 enum hrtimer_restart (*fn)(struct hrtimer *),
				 clockid_t clock, enum hrtimer_mode mode)
{
	hrtimer_init(timer, clock, mode);
	timer->function = fn;
}
#endif

#include "uapi/odl_tb5_uapi.h"

/* ── DMA control protocol (kernel-internal, stream 0) ───────────────── */

#define ODL_TB5_DMA_MAGIC	0x4F444C35
#define ODL_TB5_DMA_PING	1
#define ODL_TB5_DMA_PONG	2

struct odl_tb5_dma_hdr {
	__le32	magic;
	__le32	type;
	__le32	reserved[2];
};

/* ── Stream header (on-wire, 5 bytes at start of every DMA frame) ──── */

struct odl_tb5_stream_hdr {
	__u8   src_id;
	__u8   dst_id;
	__u8   flags;
	__le16 payload_len;
} __packed;

/* ── DMA frame pool (replaces old double-buffer scheme) ─────────────── */
/*
 * A2-α (2026-05-21): pool sizes bumped 8x to validate the gate-10b
 * bottleneck diagnosis (sustained ~60 isends/sec under vLLM-TP=2-27B
 * traced to batch_pool exhaustion at 8 buffers × 256 KB = 2 MB total
 * against 4 concurrent sendComm drainers each needing 4 buffers per
 * 1 MB allreduce). Original values noted in comments. See
 * runbooks/A2-design.md.
 */
#define ODL_TB5_FRAME_POOL_SIZE		8192	/* A2-α: was 1024 (4 MB → 32 MB) */
#define ODL_TB5_TX_POOL_RESERVE		512	/* A2-α: was 64; scale with pool */
#define ODL_TB5_POLL_INTERVAL_NS	(10 * 1000)  /* 10 us */

/* ── SG batch buffer pool (throughput mode) ──────────────────────────── */

#define ODL_TB5_BATCH_BUF_SIZE		(256 * 1024)
#define ODL_TB5_BATCH_FRAMES		(ODL_TB5_BATCH_BUF_SIZE / ODL_TB5_FRAME_SIZE)
#define ODL_TB5_BATCH_BUF_COUNT		64	/* A2-α: was 8 (2 MB → 16 MB) */
#define ODL_TB5_THROUGHPUT_THRESH	65536	/* bytes: msg > 64KB → throughput */
#define ODL_TB5_MODE_HYSTERESIS		4	/* consecutive low polls to downshift */

struct odl_tb5_frame_slot {
	void			*virt;
	dma_addr_t		phys;
	struct ring_frame	frame;
	struct odl_tb5_tx_msg	*tx_msg;
	int			slot_idx;
	bool			in_use;
	/* A2-β instrumentation: ktime_get_ns() at TX submission.
	 * Read in odl_tb5_tx_callback to compute submit→complete latency. */
	u64			submit_ns;
	/* A2-γ.2 instrumentation: ktime_get_ns() at RX repost
	 * (slot handed to tb_ring_rx). Read in odl_tb5_rx_callback to
	 * compute post→delivery latency = NHI workqueue scheduling +
	 * wire delivery cadence per frame. */
	u64			rx_post_ns;
};

struct odl_tb5_frame_pool {
	struct odl_tb5_frame_slot *slots;
	unsigned long		*bitmap;
	spinlock_t		lock;
	int			size;
	int			free_count;
	wait_queue_head_t	avail_waitq;
};

/* ── SG batch buffer (contiguous DMA region for throughput mode) ──────── */

struct odl_tb5_batch_buf {
	void			*virt;
	dma_addr_t		phys;
	struct ring_frame	frames[ODL_TB5_BATCH_FRAMES];
	struct odl_tb5_tx_msg	*tx_msg;
	atomic_t		frames_pending;
	int			total_frames;
	struct list_head	list;
	bool			in_use;
	/* A2-β instrumentation: per-frame submit timestamp parallel to frames[].
	 * Stamped just before tb_ring_tx() in throughput mode; read in
	 * odl_tb5_tx_batch_callback to compute latency histogram. */
	u64			submit_ns[ODL_TB5_BATCH_FRAMES];
};

struct odl_tb5_batch_pool {
	struct odl_tb5_batch_buf bufs[ODL_TB5_BATCH_BUF_COUNT];
	struct list_head	free_list;
	spinlock_t		lock;
	int			free_count;
	wait_queue_head_t	avail_waitq;
};

enum odl_tb5_tx_mode {
	ODL_TB5_TX_LATENCY    = 0,
	ODL_TB5_TX_THROUGHPUT = 1,
};

/* ── Per-stream TX/RX queue entries ──────────────────────────────────── */

struct odl_tb5_tx_msg {
	struct list_head	list;
	u8			dst_id;
	void			*data;
	size_t			len;
	size_t			sent;
	atomic_t		frames_pending;
	bool			done;
	struct odl_tb5_stream	*stream;
};

struct odl_tb5_rx_msg {
	struct list_head	list;
	u8			src_id;
	u8			flags;
	void			*data;
	size_t			len;
};

/* ── Per-stream state ────────────────────────────────────────────────── */

struct odl_tb5_stream {
	u8			id;
	struct odl_tb5_device	*dev;
	struct odl_tb5_file_ctx	*owner;
	struct list_head	owner_list;

	struct list_head	tx_queue;
	spinlock_t		tx_lock;
	int			tx_queue_len;
	int			tx_queue_max;
	atomic_t		tx_completed;
	atomic_t		tx_in_flight;
	wait_queue_head_t	tx_waitq;

	struct list_head	rx_queue;
	spinlock_t		rx_lock;
	int			rx_queue_len;
	int			rx_queue_max;
	atomic_t		rx_complete;
	wait_queue_head_t	rx_waitq;

	/* RX message assembly — accumulates frames in callback context,
	 * enqueues only complete messages to rx_queue. */
	void			*rx_asm_buf;
	size_t			rx_asm_len;
	size_t			rx_asm_cap;
	u8			rx_asm_src_id;

	struct kref		refcount;
	struct hlist_node	node;
};

/* ── Per-fd context (crash-safe auto-cleanup) ────────────────────────── */

struct odl_tb5_file_ctx {
	struct odl_tb5_device	*dev;
	struct list_head	streams;
	spinlock_t		lock;
};

/* ── DMA buffer (legacy double-buffer) ────────────────────────────────── */

struct odl_tb5_dma_buf {
	void		*virt;
	dma_addr_t	phys;
	size_t		size;
};

/* ── NHI ring context (shared TX or RX ring) ─────────────────────────── */

struct odl_tb5_ring_ctx {
	struct tb_ring		*ring;
	struct ring_frame	*frames;
	int			ring_size;
	bool			started;

	spinlock_t		lock;
	atomic_t		completed;
	atomic_t		submitted;
	wait_queue_head_t	waitq;

	/* Legacy double-buffer fields (kept for proto layer compat) */
	struct odl_tb5_dma_buf	bufs[ODL_TB5_NUM_BUFFERS];
	int			front;
	int			back;
	int			posted_buf;
	bool			frames_posted;
	bool			swapped_since_post;
};

/* ── A2-β data-path instrumentation ──────────────────────────────────── */
/*
 * Per-device counters exposed via debugfs at
 *   /sys/kernel/debug/odl_tb5/dev<N>/stats
 * (read-only single-shot; userspace differentiates for rates).
 *
 * Goal (per runbooks/A2-design.md after A2-α negative): tell us whether the
 * ~60-isends/sec gate-10b ceiling is per-frame completion-callback overhead
 * (high tx_callbacks / s with low tx_in_flight_max), NCCL pipeline depth
 * (low tx_callbacks / s with low tx_in_flight_max even though pools are
 * full), or NHI hardware ring saturation (tx_in_flight_max plateaus at
 * ring_size while latency histogram tail balloons).
 */
#define ODL_TB5_LAT_BUCKETS	16	/* bucket i = [2^i µs, 2^(i+1) µs);
					 * 0 = <2 µs, 15 = ≥32 ms */

struct odl_tb5_stats {
	/* Cumulative since module load (or write to "reset") */
	atomic64_t	tx_callbacks;
	atomic64_t	tx_callbacks_cancelled;
	atomic64_t	rx_callbacks;
	atomic64_t	rx_callbacks_cancelled;
	atomic64_t	tx_submits;	/* count of tb_ring_tx() success */
	atomic64_t	rx_submits;	/* count of tb_ring_rx() success */
	atomic64_t	tx_msg_complete; /* full TX messages drained */
	atomic64_t	rx_msg_complete; /* full RX messages assembled+queued */
	/* A2-γ.1: incoming RX message size exceeded the pre-allocated arena;
	 * the rest of the in-flight message was dropped. Should normally be 0. */
	atomic64_t	rx_asm_overflow;

	/* TX submit→complete histogram (per-frame, ns) */
	atomic64_t	tx_lat_buckets[ODL_TB5_LAT_BUCKETS];
	atomic64_t	tx_lat_sum_ns;
	atomic64_t	tx_lat_count;
	atomic64_t	tx_lat_max_ns;

	/* A2-γ.2: RX post→delivery histogram (per-frame, ns).
	 * Measured: ktime_get_ns() at rx_callback entry MINUS
	 * slot->rx_post_ns at rx_repost. This decomposes the 786 µs
	 * RX p50 floor across: NHI workqueue scheduling latency,
	 * wire delivery cadence, and per-frame ring service time.
	 * Bucket shape is the diagnostic for choosing A2-γ.3 (direct DMA),
	 * A2-γ.4 (bigger NHI frames), or A2-γ.5 (HW IRQ coalesce). */
	atomic64_t	rx_cb_delivery_buckets[ODL_TB5_LAT_BUCKETS];
	atomic64_t	rx_cb_delivery_sum_ns;
	atomic64_t	rx_cb_delivery_count;
	atomic64_t	rx_cb_delivery_max_ns;

	/* Window watermarks (reset by writing to "reset" debugfs) */
	atomic_t	tx_in_flight_max;
	atomic_t	rx_in_flight_max;
	atomic_t	frame_pool_free_min;
	atomic_t	batch_pool_free_min;

	struct dentry	*debugfs_dir;
};

/* ── Main device structure ───────────────────────────────────────────── */

struct odl_tb5_device {
	struct tb_service	*svc;
	struct tb_xdomain	*xd;
	int			local_tx_hopid;
	int			remote_tx_hopid;

	struct odl_tb5_ring_ctx	tx;
	struct odl_tb5_ring_ctx	rx;

	/* Login/logout handshake */
	struct delayed_work	login_work;
	struct work_struct	connect_work;
	struct work_struct	restart_work;
	int			login_retries;
	bool			login_sent;
	bool			login_received;
	int			stale_remote_tx_hopid;

	/* DMA verification (ping/pong) */
	struct work_struct	verify_work;
	struct work_struct	ctrl_reply_work;
	struct hrtimer		rx_poll_timer;
	wait_queue_head_t	verify_waitq;
	bool			pong_received;
	int			verify_rx_type;

	/* Connection state */
	enum odl_tb5_conn_state	state;
	struct mutex		state_lock;

	/* Character device */
	struct cdev		cdev;
	dev_t			devt;
	struct device		*dev;
	int			index;
	atomic_t		open_count;

	/* Stream management */
	DECLARE_HASHTABLE(streams, 8);
	struct ida		stream_ida;
	struct mutex		stream_lock;

	/* DMA frame pool */
	struct odl_tb5_frame_pool frame_pool;

	/* SG batch buffer pool (throughput mode) */
	struct odl_tb5_batch_pool batch_pool;
	struct {
		enum odl_tb5_tx_mode	mode;
		unsigned int		consecutive_low;
		unsigned int		high_watermark;
		unsigned int		low_watermark;
	} tx_adaptive;

	/* TX drain worker */
	struct work_struct	tx_drain_work;

	/* RX repost tracking */
	atomic_t		rx_posted;
	int			rx_target;

	struct list_head	list;

    /* Cleanup synchronization — set to true when remove begins.
     * Used by callbacks for early exit during module unload,
     * preventing use-after-free after the device memory is released. */
	atomic_t			removing;

	/* A2-β instrumentation (debugfs-exposed counters) */
	struct odl_tb5_stats		stats;
};

extern struct list_head odl_tb5_devices_list;
extern struct mutex     odl_tb5_devices_lock;
extern unsigned int     odl_ring_size;
/* A2-β step 2: rx-poll-timer cadence in microseconds.
 *   0 = disable the timer entirely (rely only on NHI IRQs).
 *   >0 = period in µs; default ODL_TB5_POLL_INTERVAL_NS / 1000 (10 µs).
 * Set via module param `odl_poll_us`. */
extern unsigned int     odl_poll_us;
/* A2-γ.1: per-stream RX assembly arena size in bytes. Set via module
 * param `odl_rx_asm_arena`. Default 4 MiB; headroom for NCCL's 1 MiB
 * chunks plus safety margin.
 *
 * NOTE 2026-05-21: A2-γ.1 measured NEGATIVE for RX p50 latency
 * (bench/gate10c-a2beta-step6/findings.md). The realloc cost was not
 * the per-frame wall; per-frame NHI workqueue + IRQ cadence is.
 * The pre-allocated arena is kept (correctness equivalent to old
 * grow-on-demand, slightly simpler hot path; rules out realloc as a
 * future suspect) but it does NOT reduce RX p50. Total cost on the
 * GTR 9 Pro pair: N_streams (~16) × 4 MiB = 64 MiB resident kernel
 * memory; negligible on 96 GB machines. */
#define ODL_TB5_RX_ASM_ARENA_DEFAULT  (4U * 1024U * 1024U)
extern unsigned int     odl_rx_asm_arena;

/* ── Service lifecycle ───────────────────────────────────────────────── */

int  odl_tb5_service_init(void);
void odl_tb5_service_exit(void);

/* ── Ring allocation (NHI level) ─────────────────────────────────────── */

int  odl_tb5_rings_alloc(struct odl_tb5_device *dev);
void odl_tb5_rings_free(struct odl_tb5_device *dev);
int  odl_tb5_rings_start(struct odl_tb5_device *dev);
void odl_tb5_rings_stop(struct odl_tb5_device *dev);
void odl_tb5_rings_reset(struct odl_tb5_device *dev);

/* ── DMA frame pool ──────────────────────────────────────────────────── */

int  odl_tb5_frame_pool_alloc(struct odl_tb5_device *dev);
void odl_tb5_frame_pool_free(struct odl_tb5_device *dev);
struct odl_tb5_frame_slot *odl_tb5_frame_pool_get(struct odl_tb5_frame_pool *pool);
void odl_tb5_frame_pool_put(struct odl_tb5_frame_pool *pool,
			    struct odl_tb5_frame_slot *slot);
int  odl_tb5_frame_pool_get_batch(struct odl_tb5_frame_pool *pool,
				  struct odl_tb5_frame_slot **slots,
				  int requested);

/* ── SG batch buffer pool ────────────────────────────────────────────── */

int  odl_tb5_batch_pool_alloc(struct odl_tb5_device *dev);
void odl_tb5_batch_pool_free(struct odl_tb5_device *dev);
struct odl_tb5_batch_buf *odl_tb5_batch_pool_get(
				struct odl_tb5_batch_pool *pool);
void odl_tb5_batch_pool_put(struct odl_tb5_batch_pool *pool,
			    struct odl_tb5_batch_buf *buf);

/* ── Legacy DMA buffer management (kept for proto layer) ─────────────── */

int  odl_tb5_dma_bufs_alloc(struct odl_tb5_device *dev);
void odl_tb5_dma_bufs_free(struct odl_tb5_device *dev);

/* ── Legacy submit (kept for proto layer direct ring access) ─────────── */

int  odl_tb5_submit_tx(struct odl_tb5_device *dev,
		       size_t offset, size_t len, bool ctrl);
int  odl_tb5_submit_rx(struct odl_tb5_device *dev,
		       size_t offset, size_t len);

int  odl_tb5_submit_tx_dmabuf(struct odl_tb5_device *dev,
			      int dmabuf_fd, loff_t offset, size_t len);
int  odl_tb5_submit_rx_dmabuf(struct odl_tb5_device *dev,
			      int dmabuf_fd, loff_t offset, size_t len);

/* ── Stream management ───────────────────────────────────────────────── */

struct odl_tb5_stream *odl_tb5_stream_create(struct odl_tb5_device *dev,
					     struct odl_tb5_file_ctx *owner,
					     u8 filter_id);
void odl_tb5_stream_destroy(struct odl_tb5_stream *stream);
void odl_tb5_streams_destroy_all(struct odl_tb5_device *dev);
void odl_tb5_stream_put(struct odl_tb5_stream *stream);
struct odl_tb5_stream *odl_tb5_stream_lookup(struct odl_tb5_device *dev,
					     u8 stream_id);

/* ── Stream TX/RX operations ─────────────────────────────────────────── */

int  odl_tb5_stream_send(struct odl_tb5_stream *stream,
			 u8 dst_id, const void __user *data, size_t len);
int  odl_tb5_stream_recv(struct odl_tb5_stream *stream,
			 void __user *buf, size_t buf_len,
			 u8 *src_id, u32 *actual_len);
int  odl_tb5_stream_wait_tx(struct odl_tb5_stream *stream, u32 timeout_ms);
int  odl_tb5_stream_wait_rx(struct odl_tb5_stream *stream, u32 timeout_ms);

/* ── TX drain worker ─────────────────────────────────────────────────── */

void odl_tb5_tx_drain_work_fn(struct work_struct *work);

/* ── RX poll worker (start_poll callback mechanism) ──────────────────── */

enum hrtimer_restart odl_tb5_rx_poll_timer_fn(struct hrtimer *timer);

/* ── Ring callbacks ──────────────────────────────────────────────────── */

void odl_tb5_tx_callback(struct tb_ring *ring,
			 struct ring_frame *frame, bool canceled);
void odl_tb5_tx_batch_callback(struct tb_ring *ring,
			       struct ring_frame *frame, bool canceled);
void odl_tb5_rx_callback(struct tb_ring *ring,
			 struct ring_frame *frame, bool canceled);

struct odl_tb5_device *odl_tb5_rx_ring_to_dev(struct tb_ring *ring);

/* ── RX repost ───────────────────────────────────────────────────────── */

void odl_tb5_rx_repost(struct odl_tb5_device *dev);

/* ── Character device ────────────────────────────────────────────────── */

int  odl_tb5_chardev_init(void);
void odl_tb5_chardev_exit(void);
int  odl_tb5_chardev_create(struct odl_tb5_device *dev);
void odl_tb5_chardev_destroy(struct odl_tb5_device *dev);

/* ── A2-β instrumentation (odl_tb5_stats.c) ──────────────────────────── */

int  odl_tb5_stats_module_init(void);
void odl_tb5_stats_module_exit(void);
int  odl_tb5_stats_init(struct odl_tb5_device *dev);
void odl_tb5_stats_free(struct odl_tb5_device *dev);

/* Hot-path inline helpers. Kept here so callers can inline atomic_inc. */

static inline unsigned int odl_tb5_lat_bucket(u64 delta_ns)
{
	/* Convert to µs (truncate) then ilog2 with clamp to [0, BUCKETS-1]. */
	u64 us = delta_ns / 1000;
	unsigned int b;

	if (us < 2)
		return 0;
	b = ilog2(us);
	if (b >= ODL_TB5_LAT_BUCKETS)
		b = ODL_TB5_LAT_BUCKETS - 1;
	return b;
}

static inline void odl_tb5_stats_observe_tx_lat(struct odl_tb5_stats *s,
						u64 delta_ns)
{
	u64 prev;

	atomic64_inc(&s->tx_lat_buckets[odl_tb5_lat_bucket(delta_ns)]);
	atomic64_add(delta_ns, &s->tx_lat_sum_ns);
	atomic64_inc(&s->tx_lat_count);

	prev = atomic64_read(&s->tx_lat_max_ns);
	while (delta_ns > prev) {
		if (atomic64_try_cmpxchg(&s->tx_lat_max_ns, &prev, delta_ns))
			break;
	}
}

/* A2-γ.2: mirror of odl_tb5_stats_observe_tx_lat for RX per-frame
 * post→delivery latency. Called from odl_tb5_rx_callback. */
static inline void odl_tb5_stats_observe_rx_cb_lat(struct odl_tb5_stats *s,
						   u64 delta_ns)
{
	u64 prev;

	atomic64_inc(&s->rx_cb_delivery_buckets[odl_tb5_lat_bucket(delta_ns)]);
	atomic64_add(delta_ns, &s->rx_cb_delivery_sum_ns);
	atomic64_inc(&s->rx_cb_delivery_count);

	prev = atomic64_read(&s->rx_cb_delivery_max_ns);
	while (delta_ns > prev) {
		if (atomic64_try_cmpxchg(&s->rx_cb_delivery_max_ns, &prev, delta_ns))
			break;
	}
}

static inline void odl_tb5_stats_observe_inflight_max(atomic_t *max_atomic,
						      int observed)
{
	int prev = atomic_read(max_atomic);

	while (observed > prev) {
		if (atomic_try_cmpxchg(max_atomic, &prev, observed))
			break;
	}
}

static inline void odl_tb5_stats_observe_free_min(atomic_t *min_atomic,
						  int observed)
{
	int prev = atomic_read(min_atomic);

	while (observed < prev) {
		if (atomic_try_cmpxchg(min_atomic, &prev, observed))
			break;
	}
}

/* ── Protocol handshake ──────────────────────────────────────────────── */

extern const uuid_t odl_tb5_proto_uuid;

int  odl_tb5_proto_register(void);
void odl_tb5_proto_unregister(void);

int  odl_tb5_proto_init(struct odl_tb5_device *dev);
void odl_tb5_proto_exit(struct odl_tb5_device *dev);
int  odl_tb5_proto_send_login(struct odl_tb5_device *dev);
int  odl_tb5_proto_send_logout(struct odl_tb5_device *dev);

#endif /* ODL_TB5_CORE_H */
