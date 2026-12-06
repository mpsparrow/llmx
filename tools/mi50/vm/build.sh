#!/bin/sh
# build.sh [build dir]: configure and build llmx (ROCm only, gfx906 only) from /home/user/llmx/src in the build image,
# as llmx's release build does (static libstdc++ and libgcc).
b=${1:-build}
docker run --rm -u $(id -u):$(id -g) -e HOME=/tmp -v /home/user/llmx/src:/src -w /src llmx-build:rocm72 sh -c "
  cmake -S . -B $b -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DLLMX_HAS_BACKEND_ROCM=ON -DLLMX_ROCM_ARCHS=gfx906 \
    '-DCMAKE_EXE_LINKER_FLAGS=-static-libstdc++ -static-libgcc' >$b.cmake.log 2>&1 || { tail -20 $b.cmake.log; exit 1; }
  ninja -C $b llmx >$b.log 2>&1; r=\$?; tail -2 $b.log; grep -m 20 -B2 -A8 ' error:\|FAILED' $b.log; exit \$r"
