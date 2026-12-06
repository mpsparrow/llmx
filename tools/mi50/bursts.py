# bursts.py <kernel_trace.csv>: a drafted run's reruns (runs of causal_conv_silu / gated_delta_rule kernels, batched or not, between
# other kernels): count, wall time each, and the cycle's other kernels for scale.
import csv, sys
ev = sorted((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Kernel_Name"]) for r in csv.DictReader(open(sys.argv[1])))
rer = lambda n: "causal_conv_silu" in n or "gated_delta_rule" in n
bursts, cur = [], []
for s, e, n in ev:
    if rer(n): cur.append((s, e, n))
    elif cur: bursts.append(cur); cur = []
big = [b for b in bursts if (max(e for _, e, _ in b) - min(s for s, _, _ in b)) > 30e3 or len(b) >= 2]
walls = [max(e for _, e, _ in b) - min(s for s, _, _ in b) for b in big]
print(f"{len(big)} reruns, {sum(walls)/len(big)/1e3:.0f} us wall each, {sum(len(b) for b in big)/len(big):.1f} kernels each, total {sum(walls)/1e6:.1f} ms of {(ev[-1][1]-ev[0][0])/1e6:.0f} ms")
