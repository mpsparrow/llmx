#!/bin/sh
# serve.sh [g9-server args]: Ruby server on :11437 (container rubyt), Q8_0 engram table (models/ruby), RENV: extra docker args
docker rm -f rubyt >/dev/null 2>&1
docker run -d --name rubyt --device=/dev/kfd --device=/dev/dri --group-add video --group-add $(getent group render | cut -d: -f3) \
  --security-opt seccomp=unconfined --ulimit memlock=-1 -v /home/user/models/ruby:/models:ro -p 11437:8080 $RENV \
  ghcr.io/g0ldd1/ruby-gfx906:latest g9-server /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --host 0.0.0.0 --port 8080 "$@" >/dev/null
for i in $(seq 300); do curl -sf localhost:11437/health 2>/dev/null | grep -q ok && exit 0; sleep 2; done
docker logs --tail 30 rubyt; exit 1
