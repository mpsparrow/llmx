#!/bin/sh
# serve4.sh (LLMX_ENV, LLMX_ENV2, LLMX_ENV3) <build dir | image> [extra flags]: the production serve command on :11436 with a source build or the official image
b=$1; shift
docker rm -f llmxt >/dev/null 2>&1
if [ "$b" = image ]; then m=""; else m="-v /home/user/llmx/src/$b/llmx:/usr/local/bin/llmx:ro"; fi
docker run -d --name llmxt ${LLMX_ENV:+-e $LLMX_ENV} ${LLMX_ENV2:+-e $LLMX_ENV2} ${LLMX_ENV3:+-e $LLMX_ENV3} ${LLMX_ENV4:+-e $LLMX_ENV4} ${LLMX_ENV5:+-e $LLMX_ENV5} --device /dev/kfd --device /dev/dri --group-add 44 --group-add 993 --ulimit memlock=-1 \
  -v /home/user/models/${LLMX_MODELS:-llmx}:/models:ro -v /home/user/models:/home/user/models:ro $m -p 11436:8080 ghcr.io/mxxm-t/llmx:nightly-rocm10 \
  serve /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --device rocm:0 --dtype int8 --lookup-storage file \
  --drafter embedded --draft-max ${DM:-3} --ubatch ${UB:-1536} --max-seqs 1 --host 0.0.0.0 --port 8080 --no-auth "$@" >/dev/null
for i in $(seq 200); do curl -sf localhost:11436/v1/health 2>/dev/null | grep -q '"status":"ok"' && exit 0; sleep 2; done
docker logs --tail 20 llmxt; exit 1
