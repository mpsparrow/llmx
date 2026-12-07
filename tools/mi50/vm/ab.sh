#!/bin/sh
# ab.sh <rounds> <variant>...: interleaved tg.sh runs, a variant "build" or "build:ENV=1"; prints each run's pp512 / tg128 and
# the GPU's temperature, then per-variant medians.
cd /home/user/llmx
r=$1; shift; out=$(mktemp)
for i in $(seq 1 $r); do for v in "$@"; do
  b=${v%%:*}; e=; [ "$b" != "$v" ] && e=${v#*:}
  res=$(LLMX_ENV=$e timeout 300 ./tg.sh $b | grep -E "^bench: (pp512|tg128) +[0-9]" | awk '{print $3}' | tr '\n' ' ')
  temp=$(cat /sys/class/drm/card1/device/hwmon/hwmon*/temp1_input 2>/dev/null | head -1)
  echo "$i $v $res temp ${temp%000}"; echo "$v $res" >> $out
done; done
echo "-- medians (pp512 tg128)"
python3 - $out <<'PY'
import sys, statistics as st, collections
d = collections.OrderedDict()
for l in open(sys.argv[1]):
    p = l.split()
    if len(p) >= 3: d.setdefault(p[0], []).append((float(p[1]), float(p[2])))
for k, v in d.items():
    fast = [x[1] for x in v if x[1] >= 115.5]
    print(f"{k:42} pp512 {st.median(x[0] for x in v):8.1f}  tg128 all {st.median(x[1] for x in v):7.2f}  fast-mode {st.median(fast) if fast else 0:7.2f} ({len(fast)}/{len(v)})")
PY
rm -f $out
