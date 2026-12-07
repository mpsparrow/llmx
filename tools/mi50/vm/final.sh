#!/bin/sh
# final.sh: gates of build76 (the night's final tree) against buildp7, then the served comparison: the official image and buildp7 at
# production's ubatch 512, build76 at 1536 (draft 3, LLMX_DRAFT_VOCAB=65536; 5 serving runs; 50k / 100k / 160k prompts).
cd /home/user/llmx
T() { t=$1; shift; timeout $t "$@" 2>&1; }
cleanup() { docker rm -f llmxt >/dev/null 2>&1; }
trap cleanup EXIT INT TERM
echo "== gates build76"
echo "decode ppl: $(T 900 ./ppl.sh build76 | tail -1)"
for d in 3 5; do echo "spec DM=$d: $(LLMX_ENV=LLMX_DRAFT_VOCAB=65536 DM=$d T 600 ./spec.sh build76 | tail -1 | cut -c1-80)"; done
echo "prompt ppl 4096x2: $(T 900 ./ppl_prompt.sh build76 4096 2 | tail -1)"
echo "prompt ppl 8192x1: $(T 900 ./ppl_prompt.sh build76 8192 1 | tail -1)"
echo "gen build76:"; T 900 ./gen.sh build76 | tail -3
echo "== served"
sed -e "s/--draft-max 2/--draft-max 3/" -e "s/--ubatch 512/--ubatch \${UB:-512}/" serve.sh > serve3.sh; chmod +x serve3.sh
cat ~/models/llmx/*.gguf > /dev/null
for v in image:512 buildp7:512 build76:1536; do
  b=${v%%:*}; ub=${v#*:}
  echo "===== $b (ubatch $ub)"
  if [ $b = image ]; then
    docker run --rm --device /dev/kfd --device /dev/dri --group-add 44 --group-add 993 --ulimit memlock=-1 -v /home/user/models/llmx:/models:ro \
      ghcr.io/mxxm-t/llmx:nightly-rocm10 bench --model /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --device rocm:0 --dtype int8 \
      --lookup-storage file --kv-tokens 32768 --p 512 --n 128 --r 3 2>&1 | grep -E "^bench: (pp|tg)[0-9]+ +[0-9]"
  else
    ./tg.sh $b | grep -E "^bench: (pp|tg)[0-9]+ +[0-9]"
  fi
  UB=$ub LLMX_ENV=LLMX_DRAFT_VOCAB=65536 T 600 ./serve3.sh $b || { echo "serve failed"; continue; }
  T 1500 python3 /home/user/bench/llmxbench.py http://127.0.0.1:11436 x 5 | sed -n 2p
  T 2400 python3 /home/user/bench/longctx2.py http://127.0.0.1:11436 off 50000 100000 160000
  docker logs llmxt 2>&1 | grep -m1 "^serving" | grep -o "a request holding up to [0-9]* tokens"
  docker rm -f llmxt >/dev/null 2>&1
done
echo done
