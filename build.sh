#!/bin/bash
# Copyright 2024 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

set -e
cd "$(dirname "$0")"
DIST_DIR="$PWD/dist"
OUTPUT_DIR="$PWD/output"
PYTHON=${PYTHON:-python3}

usage()
{
  cat <<'EOF'
Usage: bash build.sh [-d] [-a] [-j N] [-b npu|gpu] [-c VERSION] [-l | -r | -t]
  -d          Enable debug mode
  -a          Enable ASAN
  -j N        Set parallel build jobs (default 8)
  -b BACKEND  Select npu (default) or gpu
  -c VERSION  Select a GPU CUDA version, e.g. cu126 (torch_dvm defaults to cu132)
  -l          Build native artifacts only
  -r          Build the dvm_py wheel only
  -t          Build the torch_dvm wheel only (GPU)

Wheels go to dist/. Native artifacts go to output/. By default, GPU builds both
wheels and NPU builds the dvm_py wheel, native libraries and device kernels.
EOF
}

die() { echo "[ERROR] $*" >&2; exit 1; }

THREAD_NUM=""
ARCH=""
mode=all
cuda_options=()
while getopts ':hdaj:b:c:lrt' opt; do
  case "$opt" in
    h) usage; exit 0 ;;
    d) export dbg=1 ;;
    a) export asan=1 ;;
    j)
      [[ $OPTARG =~ ^0*([1-9][0-9]*)$ ]] || die "-j requires a positive job count"
      jobs=${BASH_REMATCH[1]}
      [[ -z $THREAD_NUM || $THREAD_NUM == "$jobs" ]] || die "conflicting -j values $THREAD_NUM and $jobs"
      THREAD_NUM=$jobs
      ;;
    b)
      [[ $OPTARG == npu || $OPTARG == gpu ]] || die "backend must be npu or gpu, got '$OPTARG'"
      [[ -z $ARCH || $ARCH == "$OPTARG" ]] || die "conflicting -b values $ARCH and $OPTARG"
      ARCH=$OPTARG
      ;;
    c)
      [[ -n $OPTARG ]] || die "-c requires a CUDA version, e.g. cu132"
      cuda_options+=("-c$OPTARG")
      ;;
    l|r|t)
      [[ $mode == all || $mode == "$opt" ]] || die "-$mode and -$opt cannot be used together"
      mode=$opt
      ;;
    :) die "-$OPTARG requires an argument" ;;
    *) die "Unknown option -$OPTARG" ;;
  esac
done
shift "$((OPTIND - 1))"
[[ $# == 0 ]] || die "Unexpected argument '$1'"

if [[ $mode == t || ${#cuda_options[@]} -gt 0 ]]; then
  [[ $ARCH != npu ]] || die "selecting -t or -c requires the GPU backend (-b gpu)"
  ARCH=gpu
fi
ARCH=${ARCH:-${DVM_ARCH:-npu}}
[[ $ARCH == npu || $ARCH == gpu ]] || die "backend must be npu or gpu, got '$ARCH'"
export DVM_ARCH="$ARCH" DVM_BUILD_JOBS="${THREAD_NUM:-${DVM_BUILD_JOBS:-8}}"

if [[ $ARCH == gpu ]]; then
  if [[ $mode == all || $mode == t || ${#cuda_options[@]} -gt 0 || -n ${DVM_WHEEL_CUDA:-} ]]; then
    profile_option=--native-profile
    [[ $mode == all || $mode == t ]] && profile_option=--wheel-profile
    profile=$("$PYTHON" scripts/check_cuda.py "$profile_option" "${cuda_options[@]}")
    read -r DVM_WHEEL_CUDA _ CUDA_ARCH <<< "$profile"
    export DVM_WHEEL_CUDA CUDA_ARCH
    if [[ -z ${CUDA_HOME:-} && -z ${NVCC:-} && -x "/usr/local/cuda-$DVM_WHEEL_CUDA/bin/nvcc" ]]; then
      export CUDA_HOME="/usr/local/cuda-$DVM_WHEEL_CUDA"
    fi
  fi
  source ./env_gpu.sh || exit 1
else
  source ./env.sh || exit 1
fi

# Runtime and native builds share Make and setuptools work files in the checkout.
if [[ $mode != t ]]; then
  exec 9<.
  flock 9
fi

# Stage beside the final files so each move is atomic.
stages=()
trap 'rm -rf -- "${stages[@]}"' EXIT
if [[ $mode != l ]]; then
  mkdir -p "$DIST_DIR"
  wheel_stage=$(mktemp -d "$DIST_DIR/.build.XXXXXXXX")
  stages+=("$wheel_stage")
fi

stage_libraries() {
  local stage
  local files=(libdvm.a libdvm.so.1 _dvm_py.so)
  [[ $ARCH == npu ]] && files+=(g_vkernel_c220_bin g_vkernel_c310_bin)
  mkdir -p "$OUTPUT_DIR"
  stage=$(mktemp -d "$OUTPUT_DIR/.build.XXXXXXXX")
  stages+=("$stage")
  cp "${files[@]}" "$stage/"
  ln -s libdvm.so.1 "$stage/libdvm.so"
  (cd "$stage" && sha256sum -b libdvm.a > libdvm.a.sha256)
  printf '[lib information]\ngit branch: %s\ncommit  id: %s\nbackend: %s\n' \
    "$(git rev-parse --abbrev-ref HEAD)" "$(git rev-parse HEAD)" "$ARCH" > "$stage/lib_info.txt"
}

build_wheel() {
  local verbosity=--quiet
  if [[ $1 == torch_dvm ]]; then
    echo "[wheel] torch_dvm CUDA $DVM_WHEEL_CUDA ($CUDA_ARCH)"
    verbosity=--verbose
    local -x NINJA_STATUS="${NINJA_STATUS-[%f/%t %p] }"
  else
    echo "[wheel] $1"
  fi
  "$PYTHON" -m pip wheel "./packages/$1" --no-build-isolation --no-deps "$verbosity" --wheel-dir "$wheel_stage"
}

case "$mode" in
  l)
    make clean
    make -j"$DVM_BUILD_JOBS"
    stage_libraries
    ;;
  r) DVM_BUILD_INPLACE=0 build_wheel dvm_py ;;
  t) build_wheel torch_dvm ;;
  all)
    if [[ $ARCH == gpu ]]; then
      build_wheel torch_dvm
      DVM_BUILD_INPLACE=0 build_wheel dvm_py
    else
      make clean
      DVM_BUILD_INPLACE=1 build_wheel dvm_py
      stage_libraries
    fi
    ;;
esac

for stage in "${stages[@]}"; do
  dest=${stage%/*}
  for artifact in "$stage"/*; do
    mv -f -- "$artifact" "$dest/"
    printf '%s\n' "$dest/${artifact##*/}"
  done
done
if [[ $mode == l && $ARCH == gpu ]]; then
  rm -f -- "$OUTPUT_DIR"/g_vkernel_{c220,c310}_bin
fi
