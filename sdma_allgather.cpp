// Flat all-gather on GPU-initiated SDMA (gfx1250), plain C++ / HIP: no FlyDSL, MoRI, torch or Python.
//
// Build:  ./build.sh
// Run:    ./sdma_allgather                                   shards 256K..32M per rank, all visible GPUs
//         ./sdma_allgather --sizes 1M,16M --chunk 4M --gpus 0-7 --iters 20 --reps 7 --check 10 [--no-rccl]
//         ./sdma_allgather --queues 4 --kick-us 20 --trace     queues per rank; doorbell re-ring until drained;
//                                                               after each size, the slowest call's per-rank timeline
//
// One process drives every GPU (peer access enabled between all of them). The topology is flat: no DPX sibling or
// package routing, every rank sends its shard straight to every rank, itself included, all on SDMA.
//
// Per rank r (W ranks, shard S bytes, out = W x S bytes, rank-major):
// - Q SDMA queues (--queues, default W), queue q asking for engine (E - 1 - q) mod E, made with
//   hsaKmtCreateQueueExt(HSA_QUEUE_SDMA_BY_ENG_ID) through this process's own static libhsakmt; destination d goes on
//   queue d mod Q. The firmware may ignore the engine (see --engines, which places the queues for real);
// - one kernel per call: lane q, for each of its destinations d, posts ceil(S / chunk) COPY_LINEAR packets in[r] ->
//   out[d] + r * S and an ATOMIC ADD64 +1 on slot[d][r] (u64 in rank d's memory), then rings queue q's doorbell once
//   (--packets fused: the last copy carries the +1 itself, COPY_LINEAR_WAIT_SIGNAL without its WAIT part;
//   --packets grouped: the copies to all of the queue's destinations come first, then all the ATOMICs);
//   then lane s waits until slot[r][s] >= epoch
//   (the call number): every shard of this call has landed in out[r]. A queue executes its packets in order, so slot
//   [r][s] reaching the epoch means source s's copy of this call is done, also when s already runs its next call.
// - each queue has one poster (lane d of rank r's calls, stream-ordered), so the write pointer needs no reservation.
//
// Contract (simple, as in an eager collective): in[r] may be rewritten and out[r] read once the call's kernel finished on
// rank r; a peer's next call may overwrite out[r] as soon as that peer finished this call, so a consumer of out[r] must be
// ordered before every rank's next call (the benchmark chains calls on identical data, the check synchronizes all GPUs).
//
// Check: fresh pattern per call and rank, every out[] word compared on its GPU. Timing: --iters chained calls per sample
// between events on every GPU, the slowest GPU's time per call, median of --reps; algbw = W x S / t, busbw = algbw x (W-1) / W
// (nccl-tests' all-gather convention). Baseline: RCCL ncclAllGather (ncclCommInitAll, one group call per collective).

#include <hip/hip_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "hsakmt/hsakmt.h"
#include "hsakmt/hsakmttypes.h"
#include "rccl/rccl.h"

#define HIP_CHECK(cmd)                                                                                        \
  do {                                                                                                        \
    hipError_t e_ = (cmd);                                                                                    \
    if (e_ != hipSuccess) {                                                                                   \
      fprintf(stderr, "HIP error %s (%d) at %s:%d: %s\n", hipGetErrorString(e_), e_, __FILE__, __LINE__, #cmd); \
      exit(1);                                                                                                \
    }                                                                                                         \
  } while (0)

#define KMT_CHECK(cmd)                                                                          \
  do {                                                                                          \
    HSAKMT_STATUS s_ = (cmd);                                                                   \
    if (s_ != HSAKMT_STATUS_SUCCESS) {                                                          \
      fprintf(stderr, "hsakmt error %d at %s:%d: %s\n", (int)s_, __FILE__, __LINE__, #cmd);     \
      exit(1);                                                                                  \
    }                                                                                           \
  } while (0)

#define NCCL_CHECK(cmd)                                                                                   \
  do {                                                                                                    \
    ncclResult_t r_ = (cmd);                                                                              \
    if (r_ != ncclSuccess) {                                                                              \
      fprintf(stderr, "RCCL error %s at %s:%d: %s\n", ncclGetErrorString(r_), __FILE__, __LINE__, #cmd);  \
      exit(1);                                                                                            \
    }                                                                                                     \
  } while (0)

// ---------------------------------------------------------------------------------------------------------------------
// Device side

constexpr int kMaxRanks = 16;
constexpr uint64_t kRingBytes = 256 * 1024;   // per queue
constexpr uint64_t kUnit = 32;                // every packet is one 32-byte unit
constexpr uint64_t kMaxChunk = 128ull << 20;  // per COPY_LINEAR packet

// gfx12.5 SDMA packets (npd: the engine reads the scope fields; system scope on both sides of the copy)
constexpr uint32_t kOpCopy = 1, kOpAtomic = 10, kSubOpCopyLinear = 0, kAtomicAdd64 = 47, kScopeSys = 3;
constexpr uint32_t kCopyDw0 = kOpCopy | (kSubOpCopyLinear << 8) | (1u << 28);
constexpr uint32_t kCopyDw2 = (kScopeSys << 18) | (kScopeSys << 26);
constexpr uint32_t kAtomicDw0 = kOpAtomic | (kScopeSys << 20) | (kAtomicAdd64 << 25);
// COPY_LINEAR_WAIT_SIGNAL (ROCr: SDMA_PKT_COPY_LINEAR_WAITSIGNAL_GFX1250): COPY_LINEAR with header bit 30 = a WAIT block
// (7 dwords) before the copy fields and bit 31 = a SIGNAL block (5 dwords) after them; an absent block takes no space. Only
// SIGNAL is used here: 12 dwords. As in ROCr, npd stays 0 and the operation is 0x70, a 64-bit subtract (so +1 is -(-1)).
constexpr uint32_t kFusedDw0 = kOpCopy | (kSubOpCopyLinear << 8) | (1u << 31);
constexpr uint32_t kSignalSub64 = 0x70 | (kScopeSys << 18);
constexpr uint64_t kFusedBytes = 48;

// --packets: how a queue's packets for destinations d0, d1, ... are laid out
enum PacketMode : uint32_t {
  kSplit,    // copy d0, atomic d0, copy d1, atomic d1, ...
  kFused,    // copy+signal d0, copy+signal d1, ...
  kGrouped,  // copy d0, copy d1, ..., atomic d0, atomic d1, ...
};

// One queue as the posting lane sees it; lives in the source GPU's memory, persists across calls.
struct QueueHandle {
  uint8_t* ring;         // ring buffer
  uint64_t* rptr;        // engine read pointer (bytes)
  uint64_t* wptr;        // write pointer the engine reads (bytes)
  uint64_t* doorbell;    // doorbell
  uint64_t next;         // next free ring byte (monotonic; the only poster owns it)
  uint64_t cached_rptr;  // last read pointer seen
};

struct AgArgs {
  QueueHandle* queues;           // [nqueues]; destination d goes on queue d % nqueues
  uint64_t out[kMaxRanks];       // out buffer of every rank (this rank's GPU VA, peer-mapped)
  uint64_t slots[kMaxRanks];     // slot array of every rank: u64[world], indexed by source
  uint64_t in;                   // this rank's shard
  uint64_t shard, chunk;         // bytes
  uint64_t* my_slots;            // this rank's slots (= slots[rank])
  uint32_t* status;              // 0 ok, 1 ring full timed out, 2 arrival timed out
  uint64_t epoch, timeout_ticks;
  uint64_t kick_ticks;           // > 0: each posting lane re-rings its doorbell this often until its queue drained
  uint64_t* trace;               // optional: per call (epoch % kTraceCalls) [start, drained[q]..., arrived[s]...]
  uint32_t rank, world, nqueues;
  PacketMode packets;
  uint32_t verify, call;         // verify: sample every shard against call `call`'s pattern as soon as it is signalled
  unsigned long long* bad;       // mismatch count (verify)
};

constexpr int kTraceCalls = 64;
constexpr int kTraceWords = 1 + 2 * kMaxRanks;  // start, drained per queue, arrived per source (GPU wall clock ticks)

__device__ __forceinline__ uint64_t now_ticks() { return __builtin_readsteadycounter(); }

__device__ __forceinline__ void put_copy(uint8_t* ring, uint64_t at, uint64_t src, uint64_t dst, uint64_t n) {
  uint64_t* p = reinterpret_cast<uint64_t*>(ring + (at & (kRingBytes - 1)));
  p[0] = kCopyDw0 | ((n - 1) << 32);
  p[1] = kCopyDw2 | ((src & 0xFFFFFFFFull) << 32);
  p[2] = (src >> 32) | ((dst & 0xFFFFFFFFull) << 32);
  p[3] = dst >> 32;
}

__device__ __forceinline__ void put_atomic_inc(uint8_t* ring, uint64_t at, uint64_t addr) {
  uint64_t* p = reinterpret_cast<uint64_t*>(ring + (at & (kRingBytes - 1)));
  p[0] = kAtomicDw0 | ((addr & 0xFFFFFFFFull) << 32);
  p[1] = (addr >> 32) | (1ull << 32);  // src_data = 1
  p[2] = 0;
  p[3] = 0;
}

// one copy that adds 1 to the u64 at `sig` once its data is written
__device__ __forceinline__ void put_copy_signal(uint8_t* ring, uint64_t at, uint64_t src, uint64_t dst, uint64_t n,
                                                uint64_t sig) {
  uint64_t* p = reinterpret_cast<uint64_t*>(ring + (at & (kRingBytes - 1)));
  p[0] = kFusedDw0 | ((n - 1) << 32);
  p[1] = kCopyDw2 | ((src & 0xFFFFFFFFull) << 32);
  p[2] = (src >> 32) | ((dst & 0xFFFFFFFFull) << 32);
  p[3] = (dst >> 32) | (uint64_t(kSignalSub64) << 32);
  p[4] = sig;
  p[5] = ~0ull;  // subtract -1
}

__device__ __forceinline__ uint32_t pattern(uint32_t seed, uint64_t i) {
  uint64_t x = (i + 1) * 0x9E3779B97F4A7C15ull ^ (static_cast<uint64_t>(seed) << 32 | seed);
  x ^= x >> 29;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 32;
  return static_cast<uint32_t>(x);
}

__host__ __device__ inline uint32_t seed_of(uint32_t call, uint32_t rank) { return 0x5D3A0000u + call * 131u + rank; }

__global__ void allgather_kernel(AgArgs a) {
  const uint32_t lane = threadIdx.x;
  if (lane >= a.world) return;
  uint64_t* tr = a.trace ? a.trace + (a.epoch % kTraceCalls) * kTraceWords : nullptr;
  if (tr && lane == 0) tr[0] = now_ticks();
  // post: lane q sends this rank's shard to ranks q, q + nqueues, ... on queue q, under one doorbell
  if (lane < a.nqueues) {
    QueueHandle* q = a.queues + lane;
    const uint64_t nchunks = (a.shard + a.chunk - 1) / a.chunk;
    const uint32_t ndest = (a.world - lane + a.nqueues - 1) / a.nqueues;
    const uint64_t bytes = ndest * (a.packets == kFused ? (nchunks - 1) * kUnit + kFusedBytes : (nchunks + 1) * kUnit);
    // fused packets don't divide the ring: a call that would cross its end starts at the next lap, after NOPs (zeros)
    const uint64_t room = kRingBytes - (q->next & (kRingBytes - 1));
    const uint64_t pad = bytes > room ? room : 0;
    const uint64_t base = q->next + pad, end = base + bytes;
    const uint64_t deadline = now_ticks() + a.timeout_ticks;
    uint64_t rd = q->cached_rptr;
    if (end - rd > kRingBytes) {
      rd = __hip_atomic_load(q->rptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
      while (end - rd > kRingBytes && now_ticks() < deadline) {
        __builtin_amdgcn_s_sleep(1);
        rd = __hip_atomic_load(q->rptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
      }
      if (end - rd > kRingBytes) {
        atomicMax(a.status, 1u);
        return;
      }
      q->cached_rptr = rd;
    }
    for (uint64_t z = q->next; z < base; z += sizeof(uint64_t))
      *reinterpret_cast<uint64_t*>(q->ring + (z & (kRingBytes - 1))) = 0;
    uint64_t at = base;
    for (uint32_t d = lane; d < a.world; d += a.nqueues) {
      const uint64_t dst = a.out[d] + uint64_t(a.rank) * a.shard;
      const uint64_t sig = a.slots[d] + uint64_t(a.rank) * sizeof(uint64_t);
      for (uint64_t i = 0; i < nchunks; ++i) {
        const uint64_t off = i * a.chunk;
        const uint64_t n = a.shard - off < a.chunk ? a.shard - off : a.chunk;
        if (a.packets == kFused && i + 1 == nchunks) {
          put_copy_signal(q->ring, at, a.in + off, dst + off, n, sig);
          at += kFusedBytes;
        } else {
          put_copy(q->ring, at, a.in + off, dst + off, n);
          at += kUnit;
        }
      }
      if (a.packets == kSplit) {
        put_atomic_inc(q->ring, at, sig);
        at += kUnit;
      }
    }
    if (a.packets == kGrouped) {
      for (uint32_t d = lane; d < a.world; d += a.nqueues, at += kUnit)
        put_atomic_inc(q->ring, at, a.slots[d] + uint64_t(a.rank) * sizeof(uint64_t));
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");  // packet dwords land before the engine sees the pointer
    __hip_atomic_store(q->wptr, end, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __hip_atomic_store(q->doorbell, end, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    q->next = end;
    if (a.kick_ticks) {
      // until the engine has read past this call's packets, write the doorbell again every kick_ticks
      uint64_t last = now_ticks();
      uint64_t rd2 = __hip_atomic_load(q->rptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
      while (rd2 < end && now_ticks() < deadline) {
        if (now_ticks() - last >= a.kick_ticks) {
          __hip_atomic_store(q->doorbell, end, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
          last = now_ticks();
        }
        __builtin_amdgcn_s_sleep(1);
        rd2 = __hip_atomic_load(q->rptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
      }
      q->cached_rptr = rd2;
    }
    if (tr) tr[1 + lane] = now_ticks();  // drained (with kick_ticks) or posted
  }
  // wait: lane s until source s's shard of this call has landed here
  {
    const uint32_t s = lane;
    const uint64_t deadline = now_ticks() + a.timeout_ticks;
    uint64_t v = __hip_atomic_load(a.my_slots + s, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    while (v < a.epoch && now_ticks() < deadline) {
      __builtin_amdgcn_s_sleep(1);
      v = __hip_atomic_load(a.my_slots + s, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    if (v < a.epoch) atomicMax(a.status, 2u);
    if (tr) tr[1 + kMaxRanks + s] = v < a.epoch ? 0 : now_ticks();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");  // "" = system scope
    if (a.verify) {
      // 64 words from the shard's last one backwards: a signal that overtakes its data shows up here, not after a sync
      const uint64_t words = a.shard / 4;
      const uint32_t* seg = reinterpret_cast<const uint32_t*>(a.out[a.rank] + uint64_t(s) * a.shard);
      unsigned long long n = 0;
      for (uint64_t k = 0; k < 64; ++k) {
        const uint64_t i = words - 1 - k * (words / 64);
        n += __hip_atomic_load(seg + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) != pattern(seed_of(a.call, s), i);
      }
      if (n) atomicAdd(a.bad, n);
    }
  }
}

__global__ void fill_kernel(uint32_t* p, uint64_t words, uint32_t seed) {
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < words; i += (uint64_t)gridDim.x * blockDim.x)
    p[i] = pattern(seed, i);
}

// out holds `world` segments of `words` words; segment s must be pattern(seed_of(call, s))
__global__ void check_kernel(const uint32_t* out, uint64_t words, uint32_t world, uint32_t call,
                             unsigned long long* bad) {
  unsigned long long n = 0;
  const uint64_t total = words * world;
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < total; i += (uint64_t)gridDim.x * blockDim.x) {
    const uint32_t s = static_cast<uint32_t>(i / words);
    n += out[i] != pattern(seed_of(call, s), i % words);
  }
  if (n) atomicAdd(bad, n);
}

// ---------------------------------------------------------------------------------------------------------------------
// Host side

struct Device {
  int hip = 0;
  std::string bdf;
  uint32_t domain = 0, bus = 0, dev = 0, func = 0;
  int sysfs_node = -1, kmt_node = -1, engines = 0;
  uint32_t gpu_id = 0;
};

static std::map<std::string, std::string> read_props(int node) {
  std::map<std::string, std::string> m;
  std::ifstream f("/sys/class/kfd/kfd/topology/nodes/" + std::to_string(node) + "/properties");
  std::string k, v;
  while (f >> k >> v) m[k] = v;
  return m;
}

// HIP device -> KFD topology node (PCI location) -> this process's libhsakmt node (gpu_id)
static void resolve_device(Device& d) {
  char bdf[64] = {};
  HIP_CHECK(hipDeviceGetPCIBusId(bdf, sizeof(bdf), d.hip));
  d.bdf = bdf;
  if (sscanf(bdf, "%x:%x:%x.%x", &d.domain, &d.bus, &d.dev, &d.func) != 4) {
    fprintf(stderr, "cannot parse PCI bus id %s\n", bdf);
    exit(1);
  }
  const uint32_t loc = (d.bus << 8) | (d.dev << 3) | d.func;
  for (int node = 0;; ++node) {
    auto p = read_props(node);
    if (p.empty()) break;
    if (!p.count("location_id") || !p.count("domain")) continue;
    if (std::strtoul(p["location_id"].c_str(), nullptr, 0) == loc &&
        std::strtoul(p["domain"].c_str(), nullptr, 0) == d.domain) {
      d.sysfs_node = node;
      d.engines = std::atoi(p["num_sdma_engines"].c_str()) + std::atoi(p["num_sdma_xgmi_engines"].c_str());
      std::ifstream g("/sys/class/kfd/kfd/topology/nodes/" + std::to_string(node) + "/gpu_id");
      g >> d.gpu_id;
      break;
    }
  }
  if (d.sysfs_node < 0 || d.gpu_id == 0 || d.engines == 0) {
    fprintf(stderr, "no KFD topology node with SDMA engines for device %d (%s)\n", d.hip, bdf);
    exit(1);
  }
  HsaSystemProperties sys{};
  KMT_CHECK(hsaKmtAcquireSystemProperties(&sys));
  for (uint32_t n = 0; n < sys.NumNodes; ++n) {
    HsaNodeProperties np{};
    if (hsaKmtGetNodeProperties(n, &np) == HSAKMT_STATUS_SUCCESS && np.KFDGpuID == d.gpu_id) d.kmt_node = (int)n;
  }
  if (d.kmt_node < 0) {
    fprintf(stderr, "KFD gpu_id %u (device %d) is not open in this process\n", d.gpu_id, d.hip);
    exit(1);
  }
}

// One user-mode SDMA queue on `engine`; fills `h` (host copy of the device handle).
struct SdmaQueue {
  void* ring = nullptr;
  HsaQueueResource res{};

  SdmaQueue(const Device& d, uint32_t engine, QueueHandle& h) {
    HsaMemFlags f{};
    f.ui32.NonPaged = 1;
    f.ui32.HostAccess = 1;
    f.ui32.PageSize = HSA_PAGE_SIZE_4KB;
    f.ui32.NoNUMABind = 1;
    f.ui32.ExecuteAccess = 1;
    f.ui32.Uncached = 1;
    KMT_CHECK(hsaKmtAllocMemory(d.kmt_node, kRingBytes, f, &ring));
    KMT_CHECK(hsaKmtMapMemoryToGPU(ring, kRingBytes, nullptr));
    HSAKMT_STATUS s = hsaKmtCreateQueueExt(d.kmt_node, HSA_QUEUE_SDMA_BY_ENG_ID, 100, HSA_QUEUE_PRIORITY_MAXIMUM,
                                           engine, ring, kRingBytes, nullptr, &res);
    if (s != HSAKMT_STATUS_SUCCESS) {
      fprintf(stderr, "hsaKmtCreateQueueExt(node %d, engine %u) = %d\n", d.kmt_node, engine, (int)s);
      exit(1);
    }
    const uint64_t w = *res.Queue_write_ptr_aql;
    h = QueueHandle{static_cast<uint8_t*>(ring), res.Queue_read_ptr_aql, res.Queue_write_ptr_aql,
                    res.Queue_DoorBell_aql, w, *res.Queue_read_ptr_aql};
  }
  ~SdmaQueue() {
    (void)hsaKmtDestroyQueue(res.QueueId);
    (void)hsaKmtUnmapMemoryToGPU(ring);
    (void)hsaKmtFreeMemory(ring, kRingBytes);
  }
};

struct Rank {
  Device dev;
  hipStream_t stream = nullptr;
  uint8_t* in = nullptr;
  uint8_t* out = nullptr;
  uint64_t* slots = nullptr;
  uint32_t* status = nullptr;
  unsigned long long* bad = nullptr;
  QueueHandle* queues = nullptr;
  std::vector<SdmaQueue*> q;
  std::string engine_ids;  // engine of each queue
  hipEvent_t ev0 = nullptr, ev1 = nullptr;
  uint64_t* trace = nullptr;
};

static uint64_t parse_size(const std::string& s) {
  char* end = nullptr;
  uint64_t v = std::strtoull(s.c_str(), &end, 0);
  if (*end == 'K' || *end == 'k') v <<= 10;
  else if (*end == 'M' || *end == 'm') v <<= 20;
  else if (*end == 'G' || *end == 'g') v <<= 30;
  return v;
}

static std::vector<int> parse_list(const std::string& s) {
  std::vector<int> out;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    auto dash = tok.find('-');
    if (dash == std::string::npos) out.push_back(std::atoi(tok.c_str()));
    else
      for (int i = std::atoi(tok.substr(0, dash).c_str()); i <= std::atoi(tok.substr(dash + 1).c_str()); ++i)
        out.push_back(i);
  }
  return out;
}

static std::string human(uint64_t n) {
  char b[32];
  if (n >= (1ull << 30) && n % (1ull << 30) == 0) snprintf(b, sizeof(b), "%" PRIu64 "G", n >> 30);
  else if (n >= (1ull << 20) && n % (1ull << 20) == 0) snprintf(b, sizeof(b), "%" PRIu64 "M", n >> 20);
  else if (n >= (1ull << 10) && n % (1ull << 10) == 0) snprintf(b, sizeof(b), "%" PRIu64 "K", n >> 10);
  else snprintf(b, sizeof(b), "%" PRIu64 "B", n);
  return b;
}

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char** argv) {
  std::string sizes_s = "256K,1M,2M,4M,8M,16M,32M", gpus_s;
  uint64_t chunk_arg = 0;
  int iters = 20, reps = 7, checks = 10, timeout_ms = 5000, nqueues_arg = 0, kick_us = 0;
  bool tracing = false;
  int engines_arg = 0;
  PacketMode packets = kSplit;
  bool rccl = true;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        fprintf(stderr, "%s needs a value\n", a.c_str());
        exit(2);
      }
      return argv[++i];
    };
    if (a == "--sizes") sizes_s = next();
    else if (a == "--chunk") chunk_arg = parse_size(next());
    else if (a == "--gpus") gpus_s = next();
    else if (a == "--iters") iters = std::atoi(next().c_str());
    else if (a == "--reps") reps = std::atoi(next().c_str());
    else if (a == "--check") checks = std::atoi(next().c_str());
    else if (a == "--timeout-ms") timeout_ms = std::atoi(next().c_str());
    else if (a == "--queues") nqueues_arg = std::atoi(next().c_str());
    else if (a == "--kick-us") kick_us = std::atoi(next().c_str());
    else if (a == "--trace") tracing = true;
    else if (a == "--no-rccl") rccl = false;
    else if (a == "--packets") {
      const std::string v = next();
      if (v == "split") packets = kSplit;
      else if (v == "fused") packets = kFused;
      else if (v == "grouped") packets = kGrouped;
      else {
        fprintf(stderr, "--packets must be split, fused or grouped\n");
        return 2;
      }
    }
    else if (a == "--engines") engines_arg = std::atoi(next().c_str());
    else {
      fprintf(stderr,
              "usage: %s [--sizes 256K,1M,...] (bytes per rank) [--chunk BYTES] [--gpus 0-7] [--iters 20] [--reps 7]"
              " [--check 10] [--queues N] [--kick-us N] [--trace] [--timeout-ms 5000] [--no-rccl]"
              " [--packets split|fused|grouped] [--engines N]\n",
              argv[0]);
      return 2;
    }
  }
  std::vector<uint64_t> sizes;
  {
    std::stringstream ss(sizes_s);
    std::string tok;
    while (std::getline(ss, tok, ',')) sizes.push_back(parse_size(tok));
  }
  uint64_t max_shard = 0;
  for (uint64_t s : sizes) {
    if (s == 0 || s % 256) {
      fprintf(stderr, "sizes must be positive multiples of 256 bytes\n");
      return 2;
    }
    max_shard = std::max(max_shard, s);
  }
  if (chunk_arg && (chunk_arg % 32 || chunk_arg > kMaxChunk)) {
    fprintf(stderr, "--chunk must be a multiple of 32 bytes and at most 128 MiB\n");
    return 2;
  }

  int ndev = 0;
  HIP_CHECK(hipGetDeviceCount(&ndev));
  std::vector<int> ids;
  if (gpus_s.empty())
    for (int i = 0; i < ndev; ++i) ids.push_back(i);
  else
    ids = parse_list(gpus_s);
  const int W = static_cast<int>(ids.size());
  if (W < 2 || W > kMaxRanks) {
    fprintf(stderr, "need 2 to %d GPUs\n", kMaxRanks);
    return 2;
  }
  std::vector<int> share(W, 0);  // how many earlier ranks use the same GPU
  for (int r = 0; r < W; ++r) share[r] = static_cast<int>(std::count(ids.begin(), ids.begin() + r, ids[r]));
  const int per_gpu = 1 + *std::max_element(share.begin(), share.end());
  if (per_gpu > 1 && rccl) {
    fprintf(stderr, "several ranks on one GPU need --no-rccl\n");
    return 2;
  }
  const int NQ = nqueues_arg ? nqueues_arg : W;
  if (NQ < 1 || NQ > W) {
    fprintf(stderr, "--queues must be in [1, %d]\n", W);
    return 2;
  }
  // the busiest queue holds ceil(W / NQ) destinations of (chunks + 1) packets per call; fused calls may also pad up to
  // their own size at the ring end
  for (uint64_t s : sizes) {
    const uint64_t chunk = chunk_arg ? std::min(chunk_arg, s) : std::min(s, kMaxChunk);
    const uint64_t nchunks = (s + chunk - 1) / chunk;
    const uint64_t per_dest = packets == kFused ? 2 * ((nchunks - 1) * kUnit + kFusedBytes) : (nchunks + 1) * kUnit;
    if ((W + NQ - 1) / NQ * per_dest > kRingBytes) {
      fprintf(stderr, "shard %" PRIu64 " in chunks of %" PRIu64 " does not fit one ring per call\n", s, chunk);
      return 2;
    }
  }
  KMT_CHECK(hsaKmtOpenKFD());

  std::vector<Rank> R(W);
  for (int r = 0; r < W; ++r) {
    R[r].dev.hip = ids[r];
    resolve_device(R[r].dev);
    if (engines_arg < 0 || engines_arg * per_gpu > R[r].dev.engines) {
      fprintf(stderr, "--engines %d x %d ranks per GPU: device %d has %d SDMA engines\n", engines_arg, per_gpu, ids[r],
              R[r].dev.engines);
      return 2;
    }
  }
  for (int r = 0; r < W; ++r)
    for (int p = 0; p < W; ++p)
      if (ids[r] != ids[p]) {
        HIP_CHECK(hipSetDevice(ids[r]));
        hipError_t e = hipDeviceEnablePeerAccess(ids[p], 0);
        if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled) HIP_CHECK(e);
        (void)hipGetLastError();
      }

  int clock_khz = 0;
  HIP_CHECK(hipDeviceGetAttribute(&clock_khz, hipDeviceAttributeWallClockRate, ids[0]));
  const uint64_t timeout_ticks = static_cast<uint64_t>(timeout_ms) * clock_khz;

  std::map<int, int> created;  // SDMA queues created so far per GPU (--engines)
  std::vector<SdmaQueue*> fillers;
  for (int r = 0; r < W; ++r) {
    Rank& k = R[r];
    HIP_CHECK(hipSetDevice(ids[r]));
    HIP_CHECK(hipStreamCreateWithFlags(&k.stream, hipStreamNonBlocking));
    HIP_CHECK(hipMalloc(&k.in, max_shard));
    HIP_CHECK(hipMalloc(&k.out, max_shard * W));
    HIP_CHECK(hipExtMallocWithFlags(reinterpret_cast<void**>(&k.slots), kMaxRanks * sizeof(uint64_t),
                                    hipDeviceMallocUncached));
    HIP_CHECK(hipMemset(k.slots, 0, kMaxRanks * sizeof(uint64_t)));
    HIP_CHECK(hipMalloc(&k.status, sizeof(uint32_t)));
    HIP_CHECK(hipMemset(k.status, 0, sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&k.bad, sizeof(unsigned long long)));
    HIP_CHECK(hipEventCreate(&k.ev0));
    HIP_CHECK(hipEventCreate(&k.ev1));
    if (tracing) {
      HIP_CHECK(hipMalloc(&k.trace, kTraceCalls * kTraceWords * sizeof(uint64_t)));
      HIP_CHECK(hipMemset(k.trace, 0, kTraceCalls * kTraceWords * sizeof(uint64_t)));
    }
    std::vector<QueueHandle> h(NQ);
    for (int q = 0; q < NQ; ++q) {
      const int E = k.dev.engines;
      int engine = E - 1 - q % E;
      if (engines_arg) {
        // The firmware may ignore the requested engine and give a GPU's queues engines 0, 1, 2, ... in creation order
        // (seen with ROCm 10.3, MES firmware 0x88). Temporary queues use up the engines in between.
        engine = share[r] * engines_arg + q % engines_arg;
        for (int& next = created[ids[r]]; next++ % E != engine;) {
          QueueHandle unused;
          fillers.push_back(new SdmaQueue(k.dev, (next - 1) % E, unused));
        }
      }
      k.engine_ids += (q ? "," : "") + std::to_string(engine);
      k.q.push_back(new SdmaQueue(k.dev, engine, h[q]));
    }
    HIP_CHECK(hipMalloc(&k.queues, NQ * sizeof(QueueHandle)));
    HIP_CHECK(hipMemcpy(k.queues, h.data(), NQ * sizeof(QueueHandle), hipMemcpyHostToDevice));
    HIP_CHECK(hipDeviceSynchronize());
  }

  for (auto* f : fillers) delete f;

  char host[256] = {};
  gethostname(host, sizeof(host));
  std::ifstream rv("/opt/rocm/.info/version");
  std::string rocm;
  rv >> rocm;
  printf("# flat SDMA all-gather on %s (ROCm %s), %d ranks, wall clock %.0f MHz\n", host, rocm.c_str(), W,
         clock_khz / 1000.0);
  for (int r = 0; r < W; ++r)
    printf("#   rank %d: HIP %d, %s, KFD node %d, %d SDMA engines, queues ask for %s\n", r, ids[r],
           R[r].dev.bdf.c_str(), R[r].dev.sysfs_node, R[r].dev.engines, R[r].engine_ids.c_str());
  printf("# packets: %s\n", packets == kFused     ? "fused (COPY_LINEAR_WAIT_SIGNAL, signal only)"
                             : packets == kGrouped ? "grouped (every COPY_LINEAR, then every ATOMIC)"
                                                   : "split (COPY_LINEAR + ATOMIC per destination)");
  printf("# %d SDMA queues per rank, chunk %s, doorbell re-kick %s, %d calls per sample, median of %d, %d checked calls"
         " per size\n", NQ, chunk_arg ? human(chunk_arg).c_str() : "= shard",
         kick_us ? (std::to_string(kick_us) + " us").c_str() : "off", iters, reps, checks);

  uint64_t epoch = 0;
  auto launch_all = [&](uint64_t shard, bool verify, uint32_t vcall) {
    const uint64_t chunk = chunk_arg ? std::min(chunk_arg, shard) : std::min(shard, kMaxChunk);
    ++epoch;
    for (int r = 0; r < W; ++r) {
      AgArgs a{};
      a.queues = R[r].queues;
      for (int p = 0; p < W; ++p) {
        a.out[p] = reinterpret_cast<uint64_t>(R[p].out);
        a.slots[p] = reinterpret_cast<uint64_t>(R[p].slots);
      }
      a.in = reinterpret_cast<uint64_t>(R[r].in);
      a.shard = shard;
      a.chunk = chunk;
      a.my_slots = R[r].slots;
      a.status = R[r].status;
      a.epoch = epoch;
      a.timeout_ticks = timeout_ticks;
      a.rank = r;
      a.world = W;
      a.nqueues = NQ;
      a.kick_ticks = static_cast<uint64_t>(kick_us) * clock_khz / 1000;
      a.trace = R[r].trace;
      a.packets = packets;
      a.verify = verify;
      a.call = vcall;
      a.bad = R[r].bad;
      HIP_CHECK(hipSetDevice(ids[r]));
      hipLaunchKernelGGL(allgather_kernel, dim3(1), dim3(32), 0, R[r].stream, a);
    }
  };
  auto sync_all = [&]() {
    for (int r = 0; r < W; ++r) {
      HIP_CHECK(hipSetDevice(ids[r]));
      HIP_CHECK(hipStreamSynchronize(R[r].stream));
    }
  };
  // --trace: among the last `calls` calls, the one whose slowest rank took longest (start to last arrival on that rank's
  // clock); per rank, us from its kernel start to each queue drained / posted and to each source's arrival ("-" = none)
  auto dump_worst = [&](int calls) {
    if (!tracing) return;
    std::vector<std::vector<uint64_t>> T(W, std::vector<uint64_t>(kTraceCalls * kTraceWords));
    for (int r = 0; r < W; ++r) {
      HIP_CHECK(hipSetDevice(ids[r]));
      HIP_CHECK(hipMemcpy(T[r].data(), R[r].trace, T[r].size() * sizeof(uint64_t), hipMemcpyDeviceToHost));
    }
    const double tpu = clock_khz / 1000.0;
    auto span = [&](int r, uint64_t e) -> double {  // start to last arrival; huge if an arrival is missing
      const uint64_t* t = T[r].data() + (e % kTraceCalls) * kTraceWords;
      uint64_t last = 0;
      for (int s = 0; s < W; ++s) {
        const uint64_t v = t[1 + kMaxRanks + s];
        if (!v) return 1e18;
        last = std::max(last, v);
      }
      return (last - t[0]) / tpu;
    };
    uint64_t worst_e = epoch;
    double worst = -1;
    for (uint64_t e = epoch; e + calls > epoch && e > 0 && e + kTraceCalls > epoch; --e)
      for (int r = 0; r < W; ++r)
        if (span(r, e) > worst) worst = span(r, e), worst_e = e;
    printf("  trace: worst of the last %d calls is call %" PRIu64 " (%s us on its slowest rank)\n", calls, worst_e,
           worst >= 1e17 ? "incomplete" : std::to_string(static_cast<int>(worst)).c_str());
    for (int r = 0; r < W; ++r) {
      const uint64_t* t = T[r].data() + (worst_e % kTraceCalls) * kTraceWords;
      std::string line = "    rank " + std::to_string(r) + (kick_us ? " drained" : " posted") + " q:";
      char b[32];
      for (int q = 0; q < NQ; ++q) {
        snprintf(b, sizeof(b), " %.1f", t[1 + q] ? (t[1 + q] - t[0]) / tpu : -1.0);
        line += t[1 + q] ? b : " -";
      }
      line += " | arrived s:";
      for (int s = 0; s < W; ++s) {
        const uint64_t v = t[1 + kMaxRanks + s];
        snprintf(b, sizeof(b), " %.1f", v ? (v - t[0]) / tpu : -1.0);
        line += v ? b : " -";
      }
      printf("%s\n", line.c_str());
    }
  };
  auto status_ok = [&](const char* what, uint64_t shard) {
    for (int r = 0; r < W; ++r) {
      uint32_t st = 0;
      HIP_CHECK(hipSetDevice(ids[r]));
      HIP_CHECK(hipMemcpy(&st, R[r].status, sizeof(st), hipMemcpyDeviceToHost));
      if (st) {
        fprintf(stderr, "%s %s: rank %d %s timed out\n", what, human(shard).c_str(), r,
                st == 1 ? "ring space" : "arrival");
        dump_worst(iters);
        return false;
      }
    }
    return true;
  };
  // fill every rank's input with call `call`'s pattern, run `run`, compare every out[]
  auto check_call = [&](uint64_t shard, uint32_t call, const std::function<void()>& run) -> unsigned long long {
    const uint64_t words = shard / 4;
    for (int r = 0; r < W; ++r) {
      HIP_CHECK(hipSetDevice(ids[r]));
      HIP_CHECK(hipMemsetAsync(R[r].out, 0, shard * W, R[r].stream));
      HIP_CHECK(hipMemsetAsync(R[r].bad, 0, sizeof(unsigned long long), R[r].stream));  // the run may count into it
      fill_kernel<<<1024, 256, 0, R[r].stream>>>(reinterpret_cast<uint32_t*>(R[r].in), words, seed_of(call, r));
    }
    sync_all();
    run();
    sync_all();
    unsigned long long total = 0;
    for (int r = 0; r < W; ++r) {
      HIP_CHECK(hipSetDevice(ids[r]));
      check_kernel<<<1024, 256, 0, R[r].stream>>>(reinterpret_cast<uint32_t*>(R[r].out), words, W, call, R[r].bad);
      unsigned long long nbad = 0;
      HIP_CHECK(hipMemcpyAsync(&nbad, R[r].bad, sizeof(nbad), hipMemcpyDeviceToHost, R[r].stream));
      HIP_CHECK(hipStreamSynchronize(R[r].stream));
      total += nbad;
    }
    return total;
  };
  // slowest rank's time per call over `iters` chained calls, median of `reps`
  auto time_calls = [&](const std::function<void()>& one) -> double {
    for (int i = 0; i < 3; ++i) one();
    sync_all();
    std::vector<double> samples;
    for (int rep = 0; rep < reps; ++rep) {
      for (int r = 0; r < W; ++r) {
        HIP_CHECK(hipSetDevice(ids[r]));
        HIP_CHECK(hipEventRecord(R[r].ev0, R[r].stream));
      }
      for (int i = 0; i < iters; ++i) one();
      for (int r = 0; r < W; ++r) {
        HIP_CHECK(hipSetDevice(ids[r]));
        HIP_CHECK(hipEventRecord(R[r].ev1, R[r].stream));
      }
      sync_all();
      double worst = 0;
      for (int r = 0; r < W; ++r) {
        float ms = 0;
        HIP_CHECK(hipEventElapsedTime(&ms, R[r].ev0, R[r].ev1));
        worst = std::max(worst, ms * 1000.0 / iters);
      }
      samples.push_back(worst);
    }
    return median(samples);
  };

  std::vector<ncclComm_t> comms(W);
  if (rccl) NCCL_CHECK(ncclCommInitAll(comms.data(), W, ids.data()));
  auto rccl_call = [&](uint64_t shard) {
    NCCL_CHECK(ncclGroupStart());
    for (int r = 0; r < W; ++r) {
      HIP_CHECK(hipSetDevice(ids[r]));
      NCCL_CHECK(ncclAllGather(R[r].in, R[r].out, shard, ncclUint8, comms[r], R[r].stream));
    }
    NCCL_CHECK(ncclGroupEnd());
  };

  printf("\n| shard per rank | gathered | SDMA us | SDMA algbw GB/s | SDMA busbw GB/s |%s check |\n",
         rccl ? " RCCL us | RCCL busbw GB/s | SDMA time / RCCL time |" : "");
  printf("|---|---|---|---|---|%s---|\n", rccl ? "---|---|---|" : "");
  int failures = 0;
  uint32_t call = 0;
  for (uint64_t shard : sizes) {
    unsigned long long bad = 0;
    for (int c = 0; c < checks; ++c) {
      bad += check_call(shard, ++call, [&] { launch_all(shard, true, call); });
      if (!status_ok("check", shard)) return 1;
    }
    if (rccl && checks) bad += check_call(shard, ++call, [&] { rccl_call(shard); });
    const double t = time_calls([&] { launch_all(shard, false, 0); });
    if (!status_ok("timing", shard)) return 1;
    const double alg = double(shard) * W / (t * 1e-6) / 1e9, bus = alg * (W - 1) / W;
    std::string row;
    char cell[160];
    snprintf(cell, sizeof(cell), "| %s | %s | %.1f | %.0f | %.0f |", human(shard).c_str(), human(shard * W).c_str(), t,
             alg, bus);
    row = cell;
    if (rccl) {
      const double tr = time_calls([&] { rccl_call(shard); });
      const double busr = double(shard) * W / (tr * 1e-6) / 1e9 * (W - 1) / W;
      snprintf(cell, sizeof(cell), " %.1f | %.0f | %.2fx |", tr, busr, t / tr);
      row += cell;
    }
    row += bad ? " FAIL " + std::to_string(bad) + " words |" : (checks ? " exact |" : " - |");
    if (bad) ++failures;
    printf("%s\n", row.c_str());
    dump_worst(kTraceCalls - 1);
    fflush(stdout);
  }
  printf("\nData check: %s\n", failures ? "FAILED" : "every gathered word exact (SDMA and RCCL)");

  if (rccl)
    for (auto c : comms) ncclCommDestroy(c);
  for (int r = 0; r < W; ++r) {
    HIP_CHECK(hipSetDevice(ids[r]));
    for (auto* q : R[r].q) delete q;
    HIP_CHECK(hipFree(R[r].queues));
    HIP_CHECK(hipFree(R[r].in));
    HIP_CHECK(hipFree(R[r].out));
    HIP_CHECK(hipFree(R[r].slots));
    HIP_CHECK(hipFree(R[r].bad));
    HIP_CHECK(hipFree(R[r].status));
    if (R[r].trace) HIP_CHECK(hipFree(R[r].trace));
  }
  hsaKmtCloseKFD();
  return failures ? 1 : 0;
}
