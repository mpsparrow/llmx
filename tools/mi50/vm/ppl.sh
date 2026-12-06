#!/bin/sh
# ppl.sh <build dir | image> [windows]: decode-path perplexity (--per-token) on /home/user/bench/ppl.txt, 1024-token windows;
# "image" runs the official nightly-rocm10 binary as the reference.
b=$1; n=${2:-4}
if [ "$b" = image ]; then
  set -- docker run --rm --device /dev/kfd --device /dev/dri --group-add 44 --group-add 993 --ulimit memlock=-1 \
    -v /home/user/models/${LLMX_MODELS:-llmx}:/models:ro -v /home/user/models:/home/user/models:ro -v /home/user/bench:/bench ghcr.io/mxxm-t/llmx:nightly-rocm10
else
  set -- /home/user/llmx/run.sh $b
fi
"$@" perplexity /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --file /bench/ppl.txt --ctx-size 1024 --chunks $n \
  --per-token --verbose --device rocm:0 --dtype int8 --lookup-storage file 2>/dev/null | grep -E "^chunk|^perplexity"
