#!/bin/sh
# cap2.sh <build> <ubatch> [extra serve flags]: production flags, MI50 profile, lv4, ranked head; prints KV capacity and the fit's parts
b=$1; u=$2; shift 2; n=capq30; docker rm -f $n >/dev/null 2>&1
docker run -d --name $n ${CAPENV:+-e $CAPENV} -e LLMX_FIT_REPORT=1 -e LLMX_PROFILE=MI50 -e LLMX_LV4=1 -e LLMX_DRAFT_VOCAB=65536 -e LLMX_DRAFT_RANK=/home/user/models/llmx-draft-rank.bin --device /dev/kfd --device /dev/dri --group-add 44 --group-add 993 --ulimit memlock=-1 \
  -v /home/user/models/llmx:/models:ro -v /home/user/models:/home/user/models:ro -v /home/user/llmx/src/$b/llmx:/usr/local/bin/llmx:ro ghcr.io/mxxm-t/llmx:nightly-rocm10 \
  serve /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --device rocm:0 --dtype int8 --lookup-storage file --drafter embedded --draft-max 3 \
  --ubatch $u --max-seqs 1 --state-checkpoints 2 --host-cache-bytes 16g --host 0.0.0.0 --port 18080 --no-auth "$@" > /dev/null
for i in $(seq 1 60); do docker logs $n 2>&1 | grep -q "^serving\|rror" && break; sleep 5; done
echo "$b ub $u $*: $(docker logs $n 2>&1 | grep -m1 '^serving' | grep -o 'over [0-9]* KV tokens, a request holding up to [0-9]*')"
docker logs $n 2>&1 | grep -E "^fit: drafter|rror" | head -2; docker logs $n 2>&1 | grep "^fit: dev" | tail -1
docker rm -f $n >/dev/null
