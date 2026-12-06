# kdiff.py <trace A> <trace B>: per decode pass (the last 39, each ending at a 1-column head), kernel time by name, A vs B
import csv, sys, collections
def per_pass(f):
    ev = sorted(((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Kernel_Name"]) for r in csv.DictReader(open(f))))
    heads = [i for i, e in enumerate(ev) if "q6_k_head1" in e[2] or "q6_k_rows8_1" in e[2]]
    t = collections.Counter(); c = collections.Counter()
    for a, b in zip(heads[-40:-1], heads[-39:]):
        for s, e, n in ev[a + 1:b + 1]: t[n] += (e - s) / 1e3 / 39; c[n] += 1 / 39
    return t, c
(ta, ca), (tb, cb) = per_pass(sys.argv[1]), per_pass(sys.argv[2])
print(f"total {sum(ta.values()):.0f} vs {sum(tb.values()):.0f} us a pass")
for n in sorted(set(ta) | set(tb), key=lambda n: -abs(tb[n] - ta[n]))[:14]:
    print(f"  {n[:44]:44} {ta[n]:7.1f} us ({ca[n]:5.1f})  {tb[n]:7.1f} us ({cb[n]:5.1f})  {tb[n]-ta[n]:+7.1f}")
