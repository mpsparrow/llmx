# segs.py <kernel_trace.csv>: split a drafted generate's kernel trace into passes, each ending at a head call
# (q6_k_head4 / rows8_4: verify; a 1-column head over 200 us: plain step; shorter: draft step), and print each class's
# average pass time and its top kernels per pass.
import csv, sys, collections
rows = list(csv.DictReader(open(sys.argv[1])))
rows.sort(key=lambda r: int(r["Start_Timestamp"]))
def is_head(n): return "q6_k_head" in n or "q6_k_rows8_" in n
cls = collections.defaultdict(lambda: [0, 0.0, collections.Counter(), collections.Counter(), 0.0])
seg = []; t0 = None
for r in rows:
    n = r["Kernel_Name"]; d = (int(r["End_Timestamp"]) - int(r["Start_Timestamp"])) / 1e3
    if t0 is None: t0 = int(r["Start_Timestamp"])
    seg.append((n, d))
    if is_head(n):
        c = "verify" if ("head4" in n or "rows8_4" in n or "head2" in n) else ("plain" if d > 200 else "draft")
        e = cls[c]; e[0] += 1; e[1] += sum(x[1] for x in seg)
        e[4] += (int(r["End_Timestamp"]) - t0) / 1e3
        for k, x in seg: e[2][k] += x; e[3][k] += 1
        seg = []; t0 = None
for c, (n, tot, kt, kc, wall) in cls.items():
    print(f"== {c}: {n} passes, kernels {tot/n/1e3:.2f} ms a pass, wall {wall/n/1e3:.2f} ms")
    for k, x in kt.most_common(16): print(f"   {k[:42]:42} {x/n:8.1f} us  ({kc[k]/n:5.1f} calls)")
