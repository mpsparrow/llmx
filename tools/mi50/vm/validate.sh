#!/bin/sh
# validate.sh <build dir> [serve-only]: plain bench, decode-path perplexity, drafting identity, and the serving benchmark with
# production's flags (draft 3, LLMX_DRAFT_VOCAB=65536). Never touches production; cleans its containers on exit.
b=$1
cd /home/user/llmx
cleanup() { docker rm -f llmxt >/dev/null 2>&1; docker ps -q --filter ancestor=llmx-build:rocm72 | xargs -r docker kill >/dev/null 2>&1; }
trap cleanup EXIT INT TERM
if [ "$2" != serve-only ]; then
  timeout 300 ./tg.sh $b
  timeout 600 ./ppl.sh $b | tail -1
  LLMX_ENV=LLMX_DRAFT_VOCAB=65536 timeout 600 ./spec.sh $b
fi
sed "s/--draft-max 2/--draft-max 3/" serve.sh > serve3.sh; chmod +x serve3.sh
LLMX_ENV=LLMX_DRAFT_VOCAB=65536 timeout 400 ./serve3.sh $b && timeout 900 python3 /home/user/bench/llmxbench.py http://127.0.0.1:11436 x 3 | sed -n 2p
