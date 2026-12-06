#!/bin/sh
# attn.sh <build dir>: rocprofv3 of a plain decode of 400 tokens after a 512-token prompt (LLMX_ENV / LLMX_ENV2 passed), sparse
# attention's time a call by tenths of the run (it grows with generated tokens to a ceiling), its merge and the run's tg.
P=512 KV=32768 /home/user/llmx/prof.sh $1 400 >/dev/null 2>&1
python3 - $(find /home/user/llmx/prof/$1 -name "*kernel_trace.csv" | head -1) <<'X'
import csv, sys
ev = sorted((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Kernel_Name"]) for r in csv.DictReader(open(sys.argv[1])))
for k in ("sparse_attention_vec256", "sparse_attention_vec256_g4", "sparse_attention_vec_merge256"):
    a = [(e - s) / 1e3 for s, e, n in ev if n == "llmx_" + k]
    if a: print(f"  {k:30} {len(a):5} calls, by fifths:", [round(sum(a[i*len(a)//5:(i+1)*len(a)//5]) / max(1, len(a)//5), 1) for i in range(5)])
X
grep -E "bench: tg" /home/user/llmx/prof/$1/bench.txt
