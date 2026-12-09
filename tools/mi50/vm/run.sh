#!/bin/sh
# run.sh <build dir> <llmx args...>: run a source-built llmx in the official ROCm 10 runtime image, models in /models
b=$1; shift
docker run --rm ${LLMX_ENV:+-e $LLMX_ENV} ${LLMX_ENV2:+-e $LLMX_ENV2} ${LLMX_ENV3:+-e $LLMX_ENV3} ${LLMX_ENV4:+-e $LLMX_ENV4} ${LLMX_ENV5:+-e $LLMX_ENV5} --device /dev/kfd --device /dev/dri --group-add 44 --group-add 993 --ulimit memlock=-1 \
  -v /home/user/models/${LLMX_MODELS:-llmx}:/models:ro -v /home/user/models:/home/user/models:ro -v /home/user/bench:/bench -v /home/user/llmx/src/$b/llmx:/usr/local/bin/llmx:ro \
  ghcr.io/mxxm-t/llmx:nightly-rocm10 "$@"
