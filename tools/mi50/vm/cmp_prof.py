# cmp_prof.py <traceA.csv> <traceB.csv> [marker]: decode-phase us a token per kernel for two runs, the mode factor B/A over
# reference kernels the change does not touch (dense Q8_0 rows, hcx, MoE steps, head), and each kernel's ratio after it
import csv, sys, collections
REF = ("llmx_q8_0_half8_1h2", "llmx_q8_0_half8_1h4", "llmx_hcx_entry", "llmx_moe_step_up_q4_k_c2_w", "llmx_moe_step_down_q6_k_c2", "llmx_q6_k_head1")
def load(p, mark):
    rows = sorted(csv.DictReader(open(p)), key=lambda r: int(r["Start_Timestamp"]))
    last = max(i for i, r in enumerate(rows) if r["Kernel_Name"].startswith(mark))
    tail = rows[last + 1:]
    toks = sum(1 for r in tail if r["Kernel_Name"].startswith("llmx_q6_k_head1")) or 1
    d = collections.defaultdict(float)
    for r in tail: d[r["Kernel_Name"][:44]] += (int(r["End_Timestamp"]) - int(r["Start_Timestamp"])) / 1e3 / toks
    wall = (int(tail[-1]["End_Timestamp"]) - int(tail[0]["Start_Timestamp"])) / 1e3 / toks
    return d, wall
mark = sys.argv[3] if len(sys.argv) > 3 else "llmx_q8_0_tile8_tall"
a, wa = load(sys.argv[1], mark); b, wb = load(sys.argv[2], mark)
ra = sum(a[k] for k in a if k.startswith(REF)); rb = sum(b[k] for k in b if k.startswith(REF))
m = rb / ra if ra else 1.0
print(f"wall us/tok A {wa:.0f} B {wb:.0f}; kernels A {sum(a.values()):.0f} B {sum(b.values()):.0f}; mode factor B/A on reference kernels {m:.3f}")
print(f"B's kernels at A's mode: {sum(b.values())/m:.0f} us/tok (A {sum(a.values()):.0f})")
keys = sorted(set(a) | set(b), key=lambda k: -max(a.get(k, 0), b.get(k, 0)))[:24]
for k in keys:
    x, y = a.get(k, 0.0), b.get(k, 0.0)
    print(f"{k:44} A {x:7.1f}  B {y:7.1f}  B/A {y / x if x else float('nan'):6.3f}  B/A/mode {y / x / m if x else float('nan'):6.3f}")
