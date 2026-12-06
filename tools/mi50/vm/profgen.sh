#!/bin/sh
# profgen.sh <build dir> [env]: rocprofv3 kernel stats of a drafted greedy generate (MTP, draft-max DM=3, LLMX_DRAFT_VOCAB=65536 unless env given, 256 tokens), per kernel
b=$1; e=${2:-LLMX_DRAFT_VOCAB=65536}; dm=${DM:-3}
out=/home/user/llmx/prof/gen-$b; mkdir -p $out; rm -rf $out/*
docker run --rm ${e:+-e $e} ${LLMX_ENV2:+-e $LLMX_ENV2} --device /dev/kfd --device /dev/dri --group-add 44 --group-add 993 --ulimit memlock=-1 \
  -v /home/user/models/llmx:/models:ro -v /home/user/llmx/src/$b/llmx:/usr/local/bin/llmx:ro -v $out:/out -w /out \
  mixa3607/rocm-gfx906:10.1-complete-20261018172427 \
  sh -c "rocprofv3 --kernel-trace --stats -d /out -o run --output-format csv -- llmx generate /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf 'Write a detailed paragraph about the history of lighthouses and how their keepers lived.' --chat --temp 0 -n 256 --device rocm:0 --dtype int8 --lookup-storage file --kv-tokens 4096 --drafter embedded --draft-max $dm --verbose >/out/gen.txt 2>&1; chmod -R a+rwX /out"
grep -E "^tg:|drafts kept" $out/gen.txt
f=$(find $out -name "*kernel_stats.csv" | head -1)
python3 - "$f" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
tot = sum(float(r["TotalDurationNs"]) for r in rows)
print(f"kernels total {tot/1e6:.2f} ms")
for r in sorted(rows, key=lambda r: -float(r["TotalDurationNs"]))[:22]:
    print(f'{r["Name"][:40]:40} calls {int(r["Calls"]):6}  avg {float(r["AverageNs"])/1e3:7.2f} us  total {float(r["TotalDurationNs"])/1e6:7.2f} ms')
PY
