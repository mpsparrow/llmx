#!/bin/sh
# spec.sh <build dir | image> (DM: draft-max, 2): greedy generate of 160 tokens, drafter off and embedded; prints both texts' hashes and the first difference
b=$1
if [ "$b" = image ]; then R="docker run --rm --device /dev/kfd --device /dev/dri --group-add 44 --group-add 993 --ulimit memlock=-1 -v /home/user/models/llmx:/models:ro ghcr.io/mxxm-t/llmx:nightly-rocm10"
else R="/home/user/llmx/run.sh $b"; fi
P="Write a detailed paragraph about the history of lighthouses and how their keepers lived."
for d in off embedded; do
  extra=""; [ $d = embedded ] && extra="--draft-max ${DM:-2}"
  $R generate /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf "$P" --chat --temp 0 -n 160 --device rocm:0 --dtype int8 --lookup-storage file --kv-tokens 4096 --drafter $d $extra 2>/dev/null > /tmp/spec_$d.txt
done
for d in off embedded; do grep -vE "^(pp|tg):" /tmp/spec_$d.txt > /tmp/spec_${d}_text.txt; echo "$d: $(md5sum < /tmp/spec_${d}_text.txt | cut -c1-12) $(grep -E '^tg:' /tmp/spec_$d.txt)"; done
python3 - <<'PY'
a=open("/tmp/spec_off_text.txt").read(); b=open("/tmp/spec_embedded_text.txt").read()
i=next((k for k in range(min(len(a),len(b))) if a[k]!=b[k]), None)
print("identical" if i is None else f"first difference at char {i}:\n  off: {a[max(0,i-60):i+80]!r}\n  emb: {b[max(0,i-60):i+80]!r}")
PY
