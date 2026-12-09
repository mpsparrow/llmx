#!/bin/sh
# quick.sh <new build> [old build, build76]: a short check that a build is at least as good as the old one: decode and prompt
# perplexity, drafting identity at draft 3, interleaved pp512/tg128 (with LLMX_FUSED_STEP=1 on the new build), then the served
# benchmark at production's settings (draft 3, ubatch 1536, LLMX_DRAFT_VOCAB=65536) in both orders (the second server of a
# pair has measured ~5% faster). Run with production stopped.
n=$1; o=${2:-build76}
cd /home/user/llmx
T() { t=$1; shift; timeout $t "$@" 2>&1; }
cleanup() { docker rm -f llmxt >/dev/null 2>&1; }
trap cleanup EXIT INT TERM
echo "decode ppl $n: $(T 900 ./ppl.sh $n | tail -1)"
echo "spec $n DM=3: $(LLMX_ENV=LLMX_DRAFT_VOCAB=65536 DM=3 T 600 ./spec.sh $n | tail -1 | cut -c1-80)"
echo "prompt ppl 4096x2 $o: $(T 900 ./ppl_prompt.sh $o 4096 2 | tail -1)"
echo "prompt ppl 4096x2 $n: $(T 900 ./ppl_prompt.sh $n 4096 2 | tail -1)"
T 1800 ./ab.sh 3 $o $n $n:LLMX_FUSED_STEP=1
sed -e "s/--draft-max 2/--draft-max \${DM:-3}/" -e "s/--ubatch 512/--ubatch \${UB:-1536}/" serve.sh > serve3.sh; chmod +x serve3.sh
for b in $o $n $n $o; do
  echo "===== $b"
  LLMX_ENV=LLMX_DRAFT_VOCAB=65536 T 600 ./serve3.sh $b || { echo "serve failed"; continue; }
  T 1500 python3 /home/user/bench/llmxbench.py http://127.0.0.1:11436 x 5 | sed -n 2p | cut -d'}' -f1
  docker rm -f llmxt >/dev/null 2>&1
done
echo done
