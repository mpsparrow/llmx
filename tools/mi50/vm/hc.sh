#!/bin/sh
# hc.sh mod <file.gpu> <out name> [extra flags]  compile a kernel file to /home/user/llmx/hc/<out>.hipfb as llmx compiles its modules
# hc.sh host [name]                              build tools/mi50/<name>.cpp (hcbench)
# hc.sh runx <name> <args...>                    run a harness under a timeout
# hc.sh run <args...>                            run hcbench on the GPU
D=/home/user/llmx/hc; mkdir -p $D
I="docker run --rm -u $(id -u):$(id -g) -e HOME=/tmp -v /home/user/llmx/src:/src -v $D:/hc -w /hc llmx-build:rocm72"
case $1 in
mod) f=$2; o=$3; shift 3
  $I /opt/rocm/llvm/bin/clang++ -x hip -std=c++17 -O3 -ffp-contract=off --rocm-path=/opt/rocm --cuda-device-only --offload-arch=gfx906 "$@" -I/src/src -c /src/$f -o /hc/$o.hipfb -save-temps=obj 2>&1 | grep -v warning | grep -E "error|rror:" -A3 | head -30
  ls -la $D/$o.hipfb | awk "{print \$5, \$9}";;
host) h=${2:-hcbench}; $I /opt/rocm/bin/hipcc -O2 -std=c++17 /src/tools/mi50/$h.cpp -o /hc/$h 2>&1 | grep -E "error" -A3 | head;;
run) shift
  docker run --rm -e HC_COLS -e HC_NOBLK -e HC_WARM -e HC_THREADS --device /dev/kfd --device /dev/dri --group-add 44 --group-add 993 -v $D:/hc -w /hc llmx-build:rocm72 timeout 90 /hc/hcbench "$@";;
runx) h=$2; shift 2
  docker run --rm --device /dev/kfd --device /dev/dri --group-add 44 --group-add 993 -e HB_BITS -e HC_COLS -e HC_NOBLK -e HC_WARM -v $D:/hc -w /hc llmx-build:rocm72 timeout 120 /hc/$h "$@";;
esac
