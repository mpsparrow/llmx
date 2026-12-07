#!/bin/sh
# ppl_prompt.sh <build dir | image> [ctx] [windows]: prompt-path perplexity (batched passes, no --per-token) on
# /home/user/bench/ppl.txt in ctx-token windows (default 4096: rows past 2048 take the sparse selection); the gate for prefill
# changes, compared with the reference build's value.
b=$1; c=${2:-4096}; n=${3:-2}
if [ "$b" = image ]; then R="docker run --rm --device /dev/kfd --device /dev/dri --group-add 44 --group-add 993 --ulimit memlock=-1 -v /home/user/models/llmx:/models:ro -v /home/user/bench:/bench ghcr.io/mxxm-t/llmx:nightly-rocm10"
else R="/home/user/llmx/run.sh $b"; fi
$R perplexity /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --file /bench/ppl.txt --ctx-size $c --chunks $n --device rocm:0 --dtype int8 --lookup-storage file 2>&1 | grep -iE "perplexity|chunk"
