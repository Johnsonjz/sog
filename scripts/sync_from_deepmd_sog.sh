#!/usr/bin/env bash
# Sync the long-range CUDA/C++ operator sources from deepmd-kit-sog into op/.
#
# deepmd-kit-sog is the upstream source of truth for the CUDA kernels.
# This script copies the generic long_range operator verbatim and rewrites only
# the PyTorch TORCH_LIBRARY namespace from `deepmd` to `sogkspace` so the
# standalone library can coexist with DeePMD-kit in the same process.
set -euo pipefail

DEEPMD_SOG_ROOT="${DEEPMD_SOG_ROOT:-/root/code/sog_h20/deepmd-kit-sog}"
PIN="b51a23fd"

DEST="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${DEEPMD_SOG_ROOT}/source/op/pt"

if [[ ! -d "${SRC}/long_range" ]]; then
  echo "error: deepmd-kit-sog long_range sources not found at ${SRC}/long_range (set DEEPMD_SOG_ROOT)" >&2
  exit 1
fi

current="$(git -C "${DEEPMD_SOG_ROOT}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "syncing op/ from ${DEEPMD_SOG_ROOT} @ ${current} (pinned ${PIN})"

copy_file() {
  local from="$1" to="$2"
  mkdir -p "$(dirname "${DEST}/${to}")"
  cp "${from}" "${DEST}/${to}"
  echo "  ${to}"
}

copy_file "${SRC}/communicator.h"                          "op/communicator.h"
copy_file "${SRC}/long_range/charge_sum.h"                 "op/long_range/charge_sum.h"
copy_file "${SRC}/long_range/domain_exchange.h"            "op/long_range/domain_exchange.h"
copy_file "${SRC}/long_range/domain_exchange.cc"           "op/long_range/domain_exchange.cc"
copy_file "${SRC}/long_range/frame_sums.cuh"               "op/long_range/frame_sums.cuh"
copy_file "${SRC}/long_range/direct_sum.cu"                "op/long_range/direct_sum.cu"
copy_file "${SRC}/long_range/mesh_sum.cu"                  "op/long_range/mesh_sum.cu"
copy_file "${SRC}/long_range/midtown_sum.cu"               "op/long_range/midtown_sum.cu"
copy_file "${SRC}/long_range/latent_charge_sum.cu"         "op/long_range/latent_charge_sum.cu"
copy_file "${SRC}/long_range/ops.cc"                       "op/long_range/ops.cc"
copy_file "${SRC}/long_range/midtown/sog_gpu.cu"           "op/long_range/midtown/sog_gpu.cu"
copy_file "${SRC}/long_range/midtown/sog_gpu.cuh"          "op/long_range/midtown/sog_gpu.cuh"
copy_file "${SRC}/long_range/midtown/sog_green.h"          "op/long_range/midtown/sog_green.h"
copy_file "${SRC}/long_range/midtown/sog_spline.h"         "op/long_range/midtown/sog_spline.h"

# Rewrite the PyTorch custom-op namespace from `deepmd` -> `sogkspace` so the
# standalone op never collides with DeePMD-kit when both are loaded.
sed -i \
  -e 's/TORCH_LIBRARY_FRAGMENT(deepmd, library)/TORCH_LIBRARY_FRAGMENT(sogkspace, library)/g' \
  -e 's/TORCH_LIBRARY_IMPL(deepmd, Autograd, library)/TORCH_LIBRARY_IMPL(sogkspace, Autograd, library)/g' \
  "${DEST}/op/long_range/ops.cc" \
  "${DEST}/op/long_range/latent_charge_sum.cu"

echo "done."
