# tail_kern.py <kernel_trace.csv> <marker kernel> [n]: per-kernel time after the last launch of <marker> (the decode phase), per decoded token
import csv, sys, collections
rows = list(csv.DictReader(open(sys.argv[1])))
mark = sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 40
rows.sort(key=lambda r: int(r["Start_Timestamp"]))
last = max(i for i, r in enumerate(rows) if r["Kernel_Name"].startswith(mark))
tail = rows[last + 1:]
heads = sum(1 for r in tail if r["Kernel_Name"].startswith("llmx_q6_k_head1"))
d = collections.defaultdict(lambda: [0, 0])
for r in tail:
    k = r["Kernel_Name"][:48]; d[k][0] += int(r["End_Timestamp"]) - int(r["Start_Timestamp"]); d[k][1] += 1
tot = sum(v[0] for v in d.values())
wall = int(tail[-1]["End_Timestamp"]) - int(tail[0]["Start_Timestamp"])
print(f"decode tokens (head1 calls) {heads}; kernel time {tot/1e6:.1f} ms, wall {wall/1e6:.1f} ms; per token {tot/1e3/max(heads,1):.0f} us kernels, {wall/1e3/max(heads,1):.0f} us wall")
for k, v in sorted(d.items(), key=lambda kv: -kv[1][0])[:n]:
    print(f"{k:48} calls/tok {v[1]/max(heads,1):6.1f}  us/tok {v[0]/1e3/max(heads,1):8.1f}  avg {v[0]/1e3/v[1]:7.2f}")
