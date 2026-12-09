#!/bin/sh
# dm.sh [build] [rounds] [depths, "3 4"]: served draft-max A/B at production's settings (ubatch 1536, LLMX_DRAFT_VOCAB=65536), interleaved rounds
b=${1:-build76}; n=${2:-3}; ds=${3:-3 4}
cd /home/user/llmx
cleanup() { docker rm -f llmxt >/dev/null 2>&1; }
trap cleanup EXIT INT TERM
sed -e "s/--draft-max 2/--draft-max \${DM:-3}/" -e "s/--ubatch 512/--ubatch \${UB:-1536}/" serve.sh > serve3.sh; chmod +x serve3.sh
for i in $(seq $n); do for dm in $ds; do
  echo "===== $i draft-max $dm"
  DM=$dm LLMX_ENV=LLMX_DRAFT_VOCAB=65536 timeout 600 ./serve3.sh $b || { echo "serve failed"; continue; }
  timeout 1500 python3 /home/user/bench/llmxbench.py http://127.0.0.1:11436 x 5 2>&1 | sed -n 2p | cut -d'}' -f1
  docker rm -f llmxt >/dev/null 2>&1
done; done
echo done
