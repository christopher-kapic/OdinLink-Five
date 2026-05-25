/*
 * OdinLink — RCCL/NCCL net_v7 ABI header (Gate-10 rewrite).
 *
 * This header MUST match the binary layout of the real
 *   src/include/plugin/net/net_v7.h
 * in ROCm/rccl (and upstream NVIDIA/nccl, from which it forks) byte-for-byte:
 *   * 11-field ncclNetProperties_v7_t
 *   * 19-field ncclNet_v7_t
 *   * field order = upstream order
 *   * function signatures = upstream signatures (sendDevComm out-params,
 *     multi-recv array irecv/iflush, regMr/regMrDmaBuf/deregMr/getDeviceMr/
 *     irecvConsumed all present)
 * RCCL `dlsym`s `ncclNetPlugin_v7` and casts the result to its OWN
 * `ncclNet_v7_t*`. Any layout mismatch → SIGSEGV in ncclCommInitRank.
 * Prior OdinLink shipped a stripped-down 15-field rccl* variant; the
 * crash gate-9b hit was that mismatch (see runbooks/HANDOFF-gate10.md).
 *
 * The OdinLink prefix-rename (rccl* → ncclNet_*) is intentional: same
 * name as upstream eliminates the renaming step in the plugin and the
 * temptation to keep a "compatible" struct out of sync. The handful of
 * support types (ncclResult_t, ncclDebugLogger_t, ncclNetDeviceType,
 * ncclNetDeviceHandle_v7_t) are defined locally — OdinLink does not link
 * against RCCL, so we just need the same ABI shape, not the same headers.
 */
#ifndef NCCL_NET_V7_H_
#define NCCL_NET_V7_H_

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NCCL_NET_HANDLE_MAXSIZE 128

/* Pointer-support flags. RCCL ORs these for `ptrSupport`. */
#define NCCL_PTR_HOST   0x1
#define NCCL_PTR_CUDA   0x2
#define NCCL_PTR_DMABUF 0x4

/* Result codes. Upstream NCCL has 8; we only ever return Success or one of
 * the first 5 errors — all binary-compatible with the upstream enum. */
typedef enum {
  ncclSuccess            = 0,
  ncclUnhandledCudaError = 1,
  ncclSystemError        = 2,
  ncclInternalError      = 3,
  ncclInvalidArgument    = 4,
  ncclInvalidUsage       = 5,
  ncclRemoteError        = 6,
  ncclInProgress         = 7,
  ncclNumResults         = 8
} ncclResult_t;

typedef void (*ncclDebugLogger_t)(int level, const char *fmt, ...);

/* Network-device offload type (for the device-offload code path). OdinLink
 * does not implement device offload; we advertise NCCL_NET_DEVICE_HOST and
 * return NULL device handles from connect/accept. The enum values must
 * match upstream's. */
typedef enum {
  NCCL_NET_DEVICE_HOST   = 0,
  NCCL_NET_DEVICE_UNPACK = 1,
} ncclNetDeviceType;

/* Opaque device handle. OdinLink never returns a non-NULL one of these,
 * but the struct still has to exist so the plugin signature matches. */
typedef struct {
  ncclNetDeviceType netDeviceType;
  int   netDeviceVersion;
  void *handle;
  size_t size;
  int   needsProxyProgress;
} ncclNetDeviceHandle_v7_t;

/* 11-field properties struct, upstream layout. */
typedef struct {
  char    *name;                /* Used mostly for logging. */
  char    *pciPath;             /* Path to the PCI device in /sys. */
  uint64_t guid;                /* Unique NIC chip identifier. */
  int      ptrSupport;          /* [NCCL_PTR_HOST|CUDA|DMABUF] */
  int      speed;               /* Port speed, Mbps. */
  int      port;                /* Port number. */
  float    latency;             /* Network latency. */
  int      maxComms;            /* Maximum number of comms we can create. */
  int      maxRecvs;            /* Maximum number of grouped receives. */
  ncclNetDeviceType netDeviceType;
  int      netDeviceVersion;
} ncclNetProperties_v7_t;

/* 19-field net_v7 plugin interface, upstream layout. */
typedef struct {
  const char *name;
  ncclResult_t (*init)(ncclDebugLogger_t logFunction);
  ncclResult_t (*devices)(int *ndev);
  ncclResult_t (*getProperties)(int dev, ncclNetProperties_v7_t *props);
  ncclResult_t (*listen)(int dev, void *handle, void **listenComm);
  ncclResult_t (*connect)(int dev, void *handle, void **sendComm,
                          ncclNetDeviceHandle_v7_t **sendDevComm);
  ncclResult_t (*accept)(void *listenComm, void **recvComm,
                         ncclNetDeviceHandle_v7_t **recvDevComm);
  ncclResult_t (*regMr)(void *comm, void *data, int size, int type, void **mhandle);
  ncclResult_t (*regMrDmaBuf)(void *comm, void *data, size_t size, int type,
                              uint64_t offset, int fd, void **mhandle);
  ncclResult_t (*deregMr)(void *comm, void *mhandle);
  ncclResult_t (*isend)(void *sendComm, void *data, int size, int tag,
                        void *mhandle, void **request);
  ncclResult_t (*irecv)(void *recvComm, int n, void **data, int *sizes,
                        int *tags, void **mhandles, void **request);
  ncclResult_t (*iflush)(void *recvComm, int n, void **data, int *sizes,
                         void **mhandles, void **request);
  ncclResult_t (*test)(void *request, int *done, int *sizes);
  ncclResult_t (*closeSend)(void *sendComm);
  ncclResult_t (*closeRecv)(void *recvComm);
  ncclResult_t (*closeListen)(void *listenComm);
  ncclResult_t (*getDeviceMr)(void *comm, void *mhandle, void **dptr_mhandle);
  ncclResult_t (*irecvConsumed)(void *recvComm, int n, void *request);
} ncclNet_v7_t;

#ifdef __cplusplus
}
#endif

#endif /* NCCL_NET_V7_H_ */
