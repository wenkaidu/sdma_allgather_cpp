# Flat SDMA all-gather in C++ (gfx1250)

An all-gather for AMD gfx1250 GPUs in plain C++ / HIP. The GPUs start the copies themselves: a small kernel on each GPU
writes SDMA packets and rings the doorbell, with no host involvement per copy. The app checks the result, benchmarks it
and compares it with RCCL.

The topology is flat: every rank copies its shard straight to every rank, itself included. One process drives all GPUs.

| File | What |
|---|---|
| `sdma_allgather.cpp` | the all-gather, the correctness check, the benchmark and the RCCL baseline |
| `build.sh` | builds `./sdma_allgather` against the host ROCm |

## Quick start

```bash
bash build.sh                                          # OFFLOAD_ARCH=gfx1250, ROCM_PATH=/opt/rocm by default
./sdma_allgather --gpus 0,1 --sizes 64K,4M --check 3   # 2-GPU smoke test, about 2 s
./sdma_allgather                                       # all GPUs, 256K to 32M per rank, with RCCL
./sdma_allgather --no-rccl --packets fused             # SDMA only, with the faster packet mode
```

A full default run took about 5 s on 4 GPUs and 20-30 s on 8. If it hits the stalls described below, it can take a few
minutes.

## Requirements

- 2 to 16 gfx1250 GPUs (MI450X). Tested with ROCm 10.2.0 and 10.3.0.
- ROCm with `hipcc`, RCCL, the static `libhsakmt.a` and its headers, and `libdrm`, `libdrm_amdgpu` and `libnuma` from
  `lib/rocm_sysdeps/lib`.
- Root, or access to `/dev/kfd`: the app creates its SDMA queues through `libhsakmt`.
- Idle GPUs, or the timings mean nothing. Check `amd-smi process`, and also `docker ps` or `amd-smi metric -u`, because
  processes inside containers don't always show up in the first.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--sizes LIST` | `256K,1M,2M,4M,8M,16M,32M` | shard bytes per rank (`K`/`M`/`G` suffixes); multiples of 256 |
| `--gpus LIST` | every visible GPU | HIP device ids, e.g. `0-7` or `0,2,4,6`; repeat ids for several ranks per GPU (needs `--no-rccl`) |
| `--packets MODE` | `split` | `split`: COPY_LINEAR, then ATOMIC; `fused`: one COPY_LINEAR_WAIT_SIGNAL does both; `grouped`: all of a queue's copies, then all its ATOMICs |
| `--queues N` | number of ranks | SDMA queues per rank, 1 to the number of ranks; destination d uses queue d mod N |
| `--engines N` | 0 (off) | put each rank's queues on N SDMA engines of its own, to measure engine sharing |
| `--chunk BYTES` | the shard | bytes per copy packet; a multiple of 32, at most 128 MiB |
| `--iters N` | 20 | chained calls per timing sample |
| `--reps N` | 7 | timing samples; the median is reported |
| `--check N` | 10 | checked calls per size, each with fresh input; 0 skips the check |
| `--no-rccl` | RCCL on | skip the RCCL `ncclAllGather` baseline |
| `--timeout-ms N` | 5000 | fail, instead of hanging, when a ring stays full or a shard never arrives |
| `--trace` | off | after each size, print the per-rank timeline of the slowest of the last 63 calls |
| `--kick-us N` | 0 (off) | diagnostic: ring the doorbell again every N us until the engine has read the packets |

**Exit codes:** 0 when every check passes, 1 on a data mismatch, a timeout or a HIP, `libhsakmt` or RCCL error, 2 on a
usage error. A size is refused at start when one call's packets don't fit the 256 KiB ring (half the ring with
`--packets fused`).

## Output

```
| shard per rank | gathered | SDMA us | SDMA algbw GB/s | SDMA busbw GB/s | RCCL us | RCCL busbw GB/s | SDMA time / RCCL time | check |
| 8M | 32M | 66.8 | 502 | 377 | 1350.1 | 19 | 0.05x | exact |
```

- **SDMA us:** time per all-gather on the slowest GPU, over `--iters` chained calls, median of `--reps`.
- **algbw, busbw:** algbw = ranks x shard / time; busbw = algbw x (ranks - 1) / ranks, as in nccl-tests.
- **check:** `exact` when every word on every rank matched, otherwise `FAIL <n> words`. The SDMA check also samples each
  shard right after its signal arrives, to catch a signal that overtakes its data.
- **`--trace` lines:** us from that rank's kernel start to its packets being posted (or read by the engine, with
  `--kick-us`) and to each shard arriving. All values on a line are those of the slowest lane, so the trace tells ranks
  apart, but not single queues or sources.

**Don't read the RCCL columns as RCCL's real speed.** Here one process and one host thread drive every GPU, which costs
RCCL about 400 us per call on the 8-GPU system below and about 1300 us on the 4-GPU one, even at 256 KiB. For a fair
comparison, run RCCL with one process per GPU.

## How it works

With W ranks and a shard of S bytes, rank r has an input `in[r]` of S bytes and an output `out[r]` of W x S bytes.

1. **Setup.** Each rank creates its SDMA queues with `hsaKmtCreateQueueExt(HSA_QUEUE_SDMA_BY_ENG_ID)`, each with a
   256 KiB uncached ring. Peer access is enabled between all GPUs, so an engine can write to any GPU's memory.
2. **Post.** Each call runs one kernel per rank. For each destination d, it queues a copy from `in[r]` to
   `out[d] + r*S` and an add of 1 to the counter `slot[d][r]` in rank d's memory. Each queue's doorbell rings once per
   call.
3. **Wait.** The kernel then waits until all W of its own counters reach the call number. A queue runs its packets in
   order, so a counter at that value means the shard has landed.

**Packet modes.** `split` uses two packets per shard, 64 bytes in total. `fused` uses one 48-byte
COPY_LINEAR_WAIT_SIGNAL packet with only its signal part, since the app never needs the engine to wait. With `--chunk`,
only the last chunk of each shard is fused. Fused packets don't divide the ring evenly, so the end of the ring is padded
with NOPs. `grouped` uses the same packets as `split`, but writes a queue's copies first and its ATOMICs after them. It only
differs from `split` when a queue serves several destinations.

**Queue placement.** The app asks for a specific engine per queue, but on the 4-GPU system below (MES firmware 0x88) the
firmware ignored that and gave a GPU's queues engines 0, 1, 2, ... in creation order. `--engines` therefore creates
temporary queues to steer each real one to its engine. The hardware registers confirmed the placement there; on other
firmware, check it again (`/sys/kernel/debug/kfd/hqds`, as root).

**Buffer reuse.** Once rank r's kernel has finished, `in[r]` may be rewritten and `out[r]` read. A peer's next call may
overwrite `out[r]` as soon as that peer has finished this call, so read `out[r]` before any rank starts its next one.

The packet layouts and queue setup follow the open-source ROCr runtime and MoRI.

## Results (2026-12-30)

Every checked word was exact on both systems, with every size, queue count and packet mode tried.

### 4 GPUs (SPX / NPS1, 12 SDMA engines each, ROCm 10.3.0)

4 queues per rank, median of 12 alternating runs:

| Shard per rank | `split` us | `fused` us | Change | `fused` algbw |
|---|---|---|---|---|
| 256 KiB | 17.9 | 16.5 | -7.6% | 64 GB/s |
| 1 MiB | 25.6 | 23.7 | -7.2% | 177 GB/s |
| 2 MiB | 33.3 | 31.4 | -5.6% | 267 GB/s |
| 4 MiB | 46.5 | 45.3 | -2.7% | 370 GB/s |
| 8 MiB | 64.3 | 61.6 | -4.3% | 545 GB/s |
| 16 MiB | 98.8 | 96.7 | -2.1% | 694 GB/s |
| 32 MiB | 169.7 | 167.6 | -1.2% | 801 GB/s |

Using 1 or 2 queues per rank was slower at every size. No stalls were seen.

**Several destinations on one queue.** `grouped` was not faster here. Median us of 10 alternating runs:

| Shard per rank | 2 queues: `split` | `fused` | `grouped` | 1 queue: `split` | `fused` | `grouped` |
|---|---|---|---|---|---|---|
| 64 KiB | 24.1 | 21.6 | 24.3 | 36.3 | 33.1 | 36.7 |
| 1 MiB | 32.4 | 30.3 | 34.5 | 46.0 | 42.7 | 49.0 |
| 8 MiB | 76.2 | 74.0 | 137.3 | 142.0 | 141.3 | 157.5 |
| 32 MiB | 211.8 | 210.1 | 279.9 | 305.9 | 305.9 | 378.1 |

**Several queues on one engine.** With all of a rank's copies on a single engine, one queue beats four:

| Shard per rank | 1 queue, `split` us | 4 queues, `split` us | 1 queue, `fused` us | 4 queues, `fused` us |
|---|---|---|---|---|
| 64 KiB | 36.5 | 52.5 | 33.2 | 40.7 |
| 1 MiB | 46.0 | 62.5 | 42.7 | 50.3 |
| 8 MiB | 141.1 | 149.4 | 141.3 | 144.6 |
| 32 MiB | 305.9 | 324.5 | 306.1 | 331.2 |

**8 ranks with 6 engines each.** This imitates the engine layout of the 8-GPU system by running two ranks per GPU
(`--gpus 0-3,0-3 --engines 6`), so memory and links are shared differently from real DPX. With 8 queues, two engines
per rank carry two queues each. `fused`, median us of 10 alternating runs:

| Shard per rank | 8 queues | 6 queues | 4 queues |
|---|---|---|---|
| 64 KiB | 28.8 | 26.4 | 26.7 |
| 1 MiB | 60.3 | 53.5 | 52.9 |
| 4 MiB | 135.6 | 124.8 | 114.2 |
| 8 MiB | 232.6 | 206.8 | 182.9 |
| 32 MiB | 731.0 | 753.5 | 606.8 |

### 8 GPUs (4 MI450X in DPX / NPS2, 6 SDMA engines each, ROCm 10.2.0)

`split` packets, calls that did not stall:

| Shard per rank | 8 queues, us | 4 queues, us | algbw, 4 queues |
|---|---|---|---|
| 2 MiB | 81 | 71 | 237 GB/s |
| 8 MiB | 277 | 219 | 307 GB/s |
| 32 MiB | 1001 | 895 | 300 GB/s |

`fused`, `grouped` and 6 queues have not been tried on this system.

## Known issue: stalls on the 8-GPU system

Shards of 4 MiB or less sometimes take 5 ms to over 200 ms per call, and one call hit the 5 s timeout. Which sizes stall
changes from run to run. 8 MiB and above has not stalled. A stall shows up as a huge `SDMA us`; rerun the size a few
times to get a clean number, or look closer with:

```bash
./sdma_allgather --no-rccl --kick-us 20 --trace --sizes 256K,1M,2M,4M
```

The cause is unknown. Ruled out so far:

- **Too many queues per engine:** it still happens with `--queues 1`.
- **A lost doorbell:** ringing it again with `--kick-us 20` doesn't help.
- **Slow copies:** the engine doesn't read the stalled queue for 100-290 ms. Once it does, the shards arrive within about
  1 us. Several ranks often stall for the same time in the same call.
- **Queue evictions, migrations or page faults in the kernel driver:** none happen while the benchmark runs.

This points below the kernel driver, to the SDMA engine or its firmware queue scheduling. Next steps:

- Check whether SDMA started by the host through ROCr (`hsa_amd_memory_async_copy_on_engine`) stalls too. TransferBench
  runs with `USE_HSA_DMA=1` did not.
- Check whether a single GPU copying only to itself stalls.
- Collect the firmware (MES) logs during a stall.
