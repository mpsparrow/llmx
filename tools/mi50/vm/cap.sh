#!/bin/sh
# cap.sh <build dir> <ubatch>: starts the server with production's flags (no disk cache) until it reports its KV capacity, prints that line, stops it
b=$1; u=$2; n=captest$$
docker run -d --name $n ${LLMX_ENV:+-e $LLMX_ENV} -e LLMX_DRAFT_VOCAB=65536 --device /dev/kfd --device /dev/dri --group-add 44 --group-add 993 --ulimit memlock=-1 \
  -v /home/user/models/llmx:/models:ro -v /home/user/llmx/src/$b/llmx:/usr/local/bin/llmx:ro ghcr.io/mxxm-t/llmx:nightly-rocm10 \
  serve /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --device rocm:0 --dtype int8 --lookup-storage file --drafter embedded --draft-max 3 \
  --ubatch $u --max-seqs 1 --host-cache-bytes 16g --host 0.0.0.0 --port 18080 --no-auth > /dev/null
for i in $(seq 1 60); do l=$(docker logs $n 2>&1 | grep -m1 "^serving"); [ -n "$l" ] && break; sleep 5; done
echo "$b ubatch $u: $(echo "$l" | grep -o 'over [0-9]* KV tokens, a request holding up to [0-9]* tokens')"
docker rm -f $n > /dev/null 2>&1
