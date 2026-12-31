#!/usr/bin/env bash
# Build sdma_allgather against the host ROCm: HIP, its static libhsakmt (libdrm / libnuma from rocm_sysdeps) and RCCL.
set -euo pipefail
cd "$(dirname "$0")"
ROCM=${ROCM_PATH:-/opt/rocm}
SYSDEPS=$ROCM/lib/rocm_sysdeps/lib
"$ROCM/bin/hipcc" -std=c++17 -O2 --offload-arch=${OFFLOAD_ARCH:-gfx1250} -I"$ROCM/include" sdma_allgather.cpp \
  -o sdma_allgather -L"$ROCM/lib" -l:libhsakmt.a -lrccl -Wl,-rpath,"$ROCM/lib" \
  -L"$SYSDEPS" -Wl,-rpath,"$SYSDEPS" -ldrm -ldrm_amdgpu -lnuma -lpthread
echo "built $(pwd)/sdma_allgather"
