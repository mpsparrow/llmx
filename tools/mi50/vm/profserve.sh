#!/bin/sh
# profserve.sh <build dir> [serve flags]: rocprofv3 kernel trace of the server (no drafter unless flags give one) over one
# 400-token greedy request (samp.py's prompt); the trace lands in prof/serve-<build>.
b=$1; shift
out=/home/user/llmx/prof/serve-$b; mkdir -p $out; rm -rf $out/*
docker rm -f llmxp >/dev/null 2>&1
docker run -d --name llmxp --device /dev/kfd --device /dev/dri --group-add 44 --group-add 993 --ulimit memlock=-1 -p 11437:8080 \
  -v /home/user/models/llmx:/models:ro -v /home/user/llmx/src/$b/llmx:/usr/local/bin/llmx:ro -v $out:/out -w /out \
  mixa3607/rocm-gfx906:10.1-complete-20261018172427 \
  sh -c "rocprofv3 --kernel-trace -d /out -o run --output-format csv -- llmx serve /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --device rocm:0 --dtype int8 --lookup-storage file --ubatch 512 --max-seqs 1 --host 0.0.0.0 --port 8080 --no-auth $* >/out/serve.txt 2>&1; chmod -R a+rwX /out" >/dev/null
for i in $(seq 200); do curl -sf localhost:11437/v1/health 2>/dev/null | grep -q '"status":"ok"' && break; sleep 2; done
python3 - <<'X'
import json, urllib.request
P = "Write a detailed essay about the history of lighthouses, their keepers, and how the technology changed over time."
body = {"model": "x", "max_tokens": 400, "reasoning_effort": "off", "temperature": 0, "top_k": 1, "messages": [{"role": "user", "content": P}]}
r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11437/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}))
print(json.loads(r.read())["usage"])
X
docker exec llmxp sh -c "kill -INT \$(pidof llmx)"; docker wait llmxp >/dev/null; docker rm llmxp >/dev/null
