#!/bin/sh
# tile.sh <tilebench args>: runs ~/llmx/tilebench on the GPU in the ROCm image; module paths relative to /home/user/llmx
docker run --rm --device /dev/kfd --device /dev/dri --group-add 44 --group-add 993 --entrypoint /l/tilebench -v /home/user/llmx:/l -w /l mixa3607/rocm-gfx906:10.1-complete-20261018172427 "$@"
