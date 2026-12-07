#!/bin/sh
# full.sh: the comparison for the home-lab README: for the official image, the old production binary (src/buildprod) and the
# current build (src/build72): plain bench (pp512 / tg128), the serving benchmark with production's drafting (draft 3,
# LLMX_DRAFT_VOCAB=65536; 5 runs: prose, code, a 12.7k prompt's reading and the output after it), and 50k / 100k prompts.
cd /home/user/llmx
cleanup() { docker rm -f llmxt >/dev/null 2>&1; }
trap cleanup EXIT INT TERM
sed "s/--draft-max 2/--draft-max 3/" serve.sh > serve3.sh; chmod +x serve3.sh
cat ~/models/llmx/*.gguf > /dev/null
for b in image buildprod build72; do
  echo "===== $b"
  if [ $b = image ]; then
    docker run --rm --device /dev/kfd --device /dev/dri --group-add 44 --group-add 993 --ulimit memlock=-1 -v /home/user/models/llmx:/models:ro \
      ghcr.io/mxxm-t/llmx:nightly-rocm10 bench --model /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --device rocm:0 --dtype int8 \
      --lookup-storage file --kv-tokens 32768 --p 512 --n 128 --r 3 2>&1 | grep -E "^bench: (pp|tg)[0-9]+ "
  else
    ./tg.sh $b
  fi
  LLMX_ENV=LLMX_DRAFT_VOCAB=65536 timeout 600 ./serve3.sh $b || { echo "serve failed"; continue; }
  timeout 1500 python3 /home/user/bench/llmxbench.py http://127.0.0.1:11436 x 5 | sed -n 2p
  timeout 1800 python3 /home/user/bench/longctx2.py http://127.0.0.1:11436 off 50000 100000
  docker rm -f llmxt >/dev/null 2>&1
done
echo done
