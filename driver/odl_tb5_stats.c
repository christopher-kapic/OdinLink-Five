// SPDX-License-Identifier: MIT
/*
 * OdinLink Thunderbolt 5 - A2-β Data-Path Instrumentation
 *
 * Per-device counters exported via debugfs at
 *   /sys/kernel/debug/odl_tb5/dev<N>/stats   (single-shot read, cumulative)
 *   /sys/kernel/debug/odl_tb5/dev<N>/reset   (write 1 to zero windowed
 *                                             watermarks; cumulative counters
 *                                             stay intact)
 *
 * The hot-path increment helpers are inlines in odl_tb5_core.h so that
 * tx_callback / tx_batch_callback / rx_callback can bump counters with a
 * single atomic op per frame. This file owns lifecycle + debugfs only.
 *
 * Part of the odl_tb5.ko multi-file module alongside:
 *   odl_tb5_service.c   - Thunderbolt service probe / remove
 *   odl_tb5_chardev.c   - Character device (ioctl / mmap interface)
 *   odl_tb5_ring_dma.c  - NHI ring allocation, DMA buffer management
 *   odl_tb5_proto.c     - OdinLink login/logout handshake protocol
 */

#include "odl_tb5_core.h"

#include <linux/debugfs.h>
#include <linux/seq_file.h>

static struct dentry *odl_tb5_stats_root;

int odl_tb5_stats_module_init(void)
{
	odl_tb5_stats_root = debugfs_create_dir("odl_tb5", NULL);
	/* debugfs_create_dir returns ERR_PTR(-ENODEV) when DEBUG_FS=n. We
	 * intentionally ignore that — running without observability is not
	 * a fatal condition for the data path. */
	if (IS_ERR(odl_tb5_stats_root))
		odl_tb5_stats_root = NULL;
	return 0;
}

void odl_tb5_stats_module_exit(void)
{
	debugfs_remove_recursive(odl_tb5_stats_root);
	odl_tb5_stats_root = NULL;
}

static void odl_tb5_stats_reset_windows(struct odl_tb5_device *dev)
{
	struct odl_tb5_stats *s = &dev->stats;

	atomic_set(&s->tx_in_flight_max, 0);
	atomic_set(&s->rx_in_flight_max, 0);
	atomic_set(&s->frame_pool_free_min, dev->frame_pool.size);
	atomic_set(&s->batch_pool_free_min, ODL_TB5_BATCH_BUF_COUNT);
}

static int odl_tb5_stats_show(struct seq_file *m, void *v)
{
	struct odl_tb5_device *dev = m->private;
	struct odl_tb5_stats *s = &dev->stats;
	u64 tx_cb = atomic64_read(&s->tx_callbacks);
	u64 rx_cb = atomic64_read(&s->rx_callbacks);
	u64 tx_sub = atomic64_read(&s->tx_submits);
	u64 rx_sub = atomic64_read(&s->rx_submits);
	u64 lat_n = atomic64_read(&s->tx_lat_count);
	u64 lat_sum = atomic64_read(&s->tx_lat_sum_ns);
	u64 lat_max = atomic64_read(&s->tx_lat_max_ns);
	u64 rxd_n = atomic64_read(&s->rx_cb_delivery_count);
	u64 rxd_sum = atomic64_read(&s->rx_cb_delivery_sum_ns);
	u64 rxd_max = atomic64_read(&s->rx_cb_delivery_max_ns);
	int i;

	seq_printf(m, "# odl_tb5 dev%d stats (cumulative since load or last reset)\n",
		   dev->index);
	seq_printf(m, "ts_ns                 %llu\n",
		   (unsigned long long)ktime_get_ns());

	seq_puts(m, "\n[callbacks]\n");
	seq_printf(m, "tx_callbacks          %llu\n", (unsigned long long)tx_cb);
	seq_printf(m, "tx_callbacks_canc     %llu\n",
		   (unsigned long long)atomic64_read(&s->tx_callbacks_cancelled));
	seq_printf(m, "rx_callbacks          %llu\n", (unsigned long long)rx_cb);
	seq_printf(m, "rx_callbacks_canc     %llu\n",
		   (unsigned long long)atomic64_read(&s->rx_callbacks_cancelled));

	seq_puts(m, "\n[submits]\n");
	seq_printf(m, "tx_submits            %llu\n", (unsigned long long)tx_sub);
	seq_printf(m, "rx_submits            %llu\n", (unsigned long long)rx_sub);

	seq_puts(m, "\n[messages]\n");
	seq_printf(m, "tx_msg_complete       %llu\n",
		   (unsigned long long)atomic64_read(&s->tx_msg_complete));
	seq_printf(m, "rx_msg_complete       %llu\n",
		   (unsigned long long)atomic64_read(&s->rx_msg_complete));
	seq_printf(m, "rx_asm_overflow       %llu\n",
		   (unsigned long long)atomic64_read(&s->rx_asm_overflow));

	seq_puts(m, "\n[in-flight (max since reset)]\n");
	seq_printf(m, "tx_in_flight_max      %d\n",
		   atomic_read(&s->tx_in_flight_max));
	seq_printf(m, "rx_in_flight_max      %d\n",
		   atomic_read(&s->rx_in_flight_max));
	/* Instantaneous in-flight is just tx_submits - tx_callbacks; same RX. */
	seq_printf(m, "tx_in_flight_now      %lld\n",
		   (long long)(tx_sub - tx_cb));
	seq_printf(m, "rx_in_flight_now      %lld\n",
		   (long long)(rx_sub - rx_cb));

	seq_puts(m, "\n[pools]\n");
	seq_printf(m, "frame_pool_size       %d\n", dev->frame_pool.size);
	seq_printf(m, "frame_pool_free       %d\n", dev->frame_pool.free_count);
	seq_printf(m, "frame_pool_free_min   %d\n",
		   atomic_read(&s->frame_pool_free_min));
	seq_printf(m, "batch_pool_size       %d\n", ODL_TB5_BATCH_BUF_COUNT);
	seq_printf(m, "batch_pool_free       %d\n", dev->batch_pool.free_count);
	seq_printf(m, "batch_pool_free_min   %d\n",
		   atomic_read(&s->batch_pool_free_min));

	seq_puts(m, "\n[tx submit→complete latency]\n");
	seq_printf(m, "tx_lat_count          %llu\n",
		   (unsigned long long)lat_n);
	seq_printf(m, "tx_lat_sum_ns         %llu\n",
		   (unsigned long long)lat_sum);
	seq_printf(m, "tx_lat_mean_ns        %llu\n",
		   (unsigned long long)(lat_n ? lat_sum / lat_n : 0));
	seq_printf(m, "tx_lat_max_ns         %llu\n",
		   (unsigned long long)lat_max);
	seq_puts(m, "# tx_lat_bucket[i] counts frames with submit→complete in\n");
	seq_puts(m, "# [2^i µs, 2^(i+1) µs); bucket 0 is <2 µs, bucket 15 is ≥32 ms.\n");
	for (i = 0; i < ODL_TB5_LAT_BUCKETS; i++) {
		u64 lo_us = (i == 0) ? 0 : (1ULL << i);
		u64 hi_us = (i == ODL_TB5_LAT_BUCKETS - 1) ? 0
			: (1ULL << (i + 1));
		u64 cnt = atomic64_read(&s->tx_lat_buckets[i]);

		if (i == ODL_TB5_LAT_BUCKETS - 1)
			seq_printf(m, "tx_lat_bucket[%2d] ≥%llu µs        %llu\n",
				   i, (unsigned long long)lo_us,
				   (unsigned long long)cnt);
		else
			seq_printf(m, "tx_lat_bucket[%2d] [%llu, %llu) µs    %llu\n",
				   i, (unsigned long long)lo_us,
				   (unsigned long long)hi_us,
				   (unsigned long long)cnt);
	}

	/* A2-γ.2: RX per-frame post→delivery latency */
	seq_puts(m, "\n[rx per-frame post→delivery latency (A2-γ.2)]\n");
	seq_printf(m, "rx_cb_delivery_count   %llu\n",
		   (unsigned long long)rxd_n);
	seq_printf(m, "rx_cb_delivery_sum_ns  %llu\n",
		   (unsigned long long)rxd_sum);
	seq_printf(m, "rx_cb_delivery_mean_ns %llu\n",
		   (unsigned long long)(rxd_n ? rxd_sum / rxd_n : 0));
	seq_printf(m, "rx_cb_delivery_max_ns  %llu\n",
		   (unsigned long long)rxd_max);
	seq_puts(m, "# rx_cb_delivery_bucket[i]: per-frame time from rx_repost (slot handed to tb_ring_rx)\n");
	seq_puts(m, "# until rx_callback entry. Same bucket spacing as tx_lat above.\n");
	for (i = 0; i < ODL_TB5_LAT_BUCKETS; i++) {
		u64 lo_us = (i == 0) ? 0 : (1ULL << i);
		u64 hi_us = (i == ODL_TB5_LAT_BUCKETS - 1) ? 0
			: (1ULL << (i + 1));
		u64 cnt = atomic64_read(&s->rx_cb_delivery_buckets[i]);

		if (i == ODL_TB5_LAT_BUCKETS - 1)
			seq_printf(m, "rx_cb_delivery_bucket[%2d] ≥%llu µs        %llu\n",
				   i, (unsigned long long)lo_us,
				   (unsigned long long)cnt);
		else
			seq_printf(m, "rx_cb_delivery_bucket[%2d] [%llu, %llu) µs    %llu\n",
				   i, (unsigned long long)lo_us,
				   (unsigned long long)hi_us,
				   (unsigned long long)cnt);
	}

	return 0;
}

static int odl_tb5_stats_open(struct inode *inode, struct file *file)
{
	return single_open(file, odl_tb5_stats_show, inode->i_private);
}

static const struct file_operations odl_tb5_stats_fops = {
	.owner		= THIS_MODULE,
	.open		= odl_tb5_stats_open,
	.read		= seq_read,
	.llseek		= seq_lseek,
	.release	= single_release,
};

static ssize_t odl_tb5_stats_reset_write(struct file *file,
					 const char __user *buf,
					 size_t len, loff_t *off)
{
	struct odl_tb5_device *dev = file->private_data;

	(void)buf;
	(void)off;
	odl_tb5_stats_reset_windows(dev);
	return len;
}

static int odl_tb5_stats_reset_open(struct inode *inode, struct file *file)
{
	file->private_data = inode->i_private;
	return 0;
}

static const struct file_operations odl_tb5_stats_reset_fops = {
	.owner		= THIS_MODULE,
	.open		= odl_tb5_stats_reset_open,
	.write		= odl_tb5_stats_reset_write,
	.llseek		= noop_llseek,
};

int odl_tb5_stats_init(struct odl_tb5_device *dev)
{
	struct odl_tb5_stats *s = &dev->stats;
	char name[16];
	int i;

	/* Zero everything (atomic_t init via atomic_set) */
	atomic64_set(&s->tx_callbacks, 0);
	atomic64_set(&s->tx_callbacks_cancelled, 0);
	atomic64_set(&s->rx_callbacks, 0);
	atomic64_set(&s->rx_callbacks_cancelled, 0);
	atomic64_set(&s->tx_submits, 0);
	atomic64_set(&s->rx_submits, 0);
	atomic64_set(&s->tx_msg_complete, 0);
	atomic64_set(&s->rx_msg_complete, 0);
	for (i = 0; i < ODL_TB5_LAT_BUCKETS; i++)
		atomic64_set(&s->tx_lat_buckets[i], 0);
	atomic64_set(&s->tx_lat_sum_ns, 0);
	atomic64_set(&s->tx_lat_count, 0);
	atomic64_set(&s->tx_lat_max_ns, 0);
	/* A2-γ.2: RX per-frame post→delivery histogram */
	for (i = 0; i < ODL_TB5_LAT_BUCKETS; i++)
		atomic64_set(&s->rx_cb_delivery_buckets[i], 0);
	atomic64_set(&s->rx_cb_delivery_sum_ns, 0);
	atomic64_set(&s->rx_cb_delivery_count, 0);
	atomic64_set(&s->rx_cb_delivery_max_ns, 0);
	atomic_set(&s->tx_in_flight_max, 0);
	atomic_set(&s->rx_in_flight_max, 0);
	/* Watermarks: initialise once we know the actual pool sizes — at
	 * probe time frame_pool may not be allocated yet, so set a sentinel
	 * here and reset_windows() will sync after first stream open if
	 * needed. INT_MAX is good enough; the first observation will tighten. */
	atomic_set(&s->frame_pool_free_min, INT_MAX);
	atomic_set(&s->batch_pool_free_min, INT_MAX);

	if (!odl_tb5_stats_root)
		return 0;

	scnprintf(name, sizeof(name), "dev%d", dev->index);
	s->debugfs_dir = debugfs_create_dir(name, odl_tb5_stats_root);
	if (IS_ERR(s->debugfs_dir)) {
		s->debugfs_dir = NULL;
		return 0;
	}

	debugfs_create_file("stats", 0444, s->debugfs_dir, dev,
			    &odl_tb5_stats_fops);
	debugfs_create_file("reset", 0200, s->debugfs_dir, dev,
			    &odl_tb5_stats_reset_fops);
	return 0;
}

void odl_tb5_stats_free(struct odl_tb5_device *dev)
{
	debugfs_remove_recursive(dev->stats.debugfs_dir);
	dev->stats.debugfs_dir = NULL;
}
