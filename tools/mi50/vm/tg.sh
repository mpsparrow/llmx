#!/bin/sh
# tg.sh <build dir> [extra bench args]: plain decode and pp512 bench of the production model
b=$1; shift
/home/user/llmx/run.sh $b bench --model /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --device rocm:0 --dtype int8 \
  --lookup-storage file --kv-tokens 32768 --p 512 --n 128 --r 3 "$@" 2>&1 | grep -E "^bench: (pp|tg)[0-9]+ |error|profile"
