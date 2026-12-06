# gaps.py <kernel_trace.csv>: for the decode part of a plain bench trace (passes ending at a full head), the wall time of a pass,
# the kernels' time in it, and the gaps between consecutive kernels by size.
import csv, sys, collections
rows = sorted(csv.DictReader(open(sys.argv[1])), key=lambda r: int(r["Start_Timestamp"]))
ev = [(int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Kernel_Name"]) for r in rows]
heads = [i for i, e in enumerate(ev) if "q6_k_head" in e[2] or "q6_k_rows8_1" in e[2]]
passes = list(zip(heads[-40:-1], heads[-39:]))   # the last 39 decode passes
wall = busy = 0; gaps = collections.Counter(); gap_t = collections.Counter(); n = 0; after = collections.Counter()
for a, b in passes:
    seg = ev[a + 1:b + 1]
    wall += seg[-1][1] - ev[a][1]
    busy += sum(e[1] - e[0] for e in seg)
    prev_end = ev[a][1]; prev_name = ev[a][2]
    for s, e, nm in seg:
        g = (s - prev_end) / 1e3
        bucket = "<1us" if g < 1 else "1-2us" if g < 2 else "2-5us" if g < 5 else "5-20us" if g < 20 else ">20us"
        gaps[bucket] += 1; gap_t[bucket] += g
        if g >= 5: after[prev_name[:40]] += g
        prev_end = e; prev_name = nm
    n += len(seg)
P = len(passes)
print(f"{P} passes: wall {wall/P/1e6:.3f} ms, kernels {busy/P/1e6:.3f} ms, {n/P:.0f} kernels a pass")
for k in ["<1us", "1-2us", "2-5us", "5-20us", ">20us"]: print(f"  gaps {k:7} {gaps[k]/P:7.1f} a pass, {gap_t[k]/P:8.1f} us a pass")
print("  big gaps after:", [(k, round(v / P, 1)) for k, v in after.most_common(6)])
