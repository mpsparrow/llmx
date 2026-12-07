#!/bin/sh
# prof.sh <build dir> [tokens]: rocprofv3 kernel stats of a plain decode (bench --p 16 --n N --r 1) with a source build;
# prints per-kernel calls, total and average microseconds, per decoded token.
b=$1; n=${2:-64}
out=/home/user/llmx/prof/$b; mkdir -p $out; rm -rf $out/*
docker run --rm ${LLMX_ENV:+-e $LLMX_ENV} ${LLMX_ENV2:+-e $LLMX_ENV2} --device /dev/kfd --device /dev/dri --group-add 44 --group-add 993 --ulimit memlock=-1 \
  -v /home/user/models/llmx:/models:ro -v /home/user/llmx/src/$b/llmx:/usr/local/bin/llmx:ro -v $out:/out -w /out \
  mixa3607/rocm-gfx906:10.1-complete-20261018172427 \
  sh -c "rocprofv3 --kernel-trace --stats -d /out -o run --output-format csv -- llmx bench --model /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --device rocm:0 --dtype int8 --lookup-storage file --kv-tokens ${KV:-8192} --p ${P:-16} --n $n --r 1 ${PX:-} >/out/bench.txt 2>&1; chmod -R a+rwX /out"
grep -E "bench: (pp|tg)" $out/bench.txt
f=$(find $out -name "*kernel_stats.csv" | head -1)
python3 - "$f" "$n" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
n = int(sys.argv[2])
tot = sum(float(r["TotalDurationNs"]) for r in rows)
print(f"kernels total {tot/1e6:.2f} ms over the run")
for r in sorted(rows, key=lambda r: -float(r["TotalDurationNs"]))[:28]:
    print(f'{r["Name"][:44]:44} calls {int(r["Calls"]):6}  avg {float(r["AverageNs"])/1e3:7.2f} us  share {100*float(r["TotalDurationNs"])/tot:5.1f}%')
PY
