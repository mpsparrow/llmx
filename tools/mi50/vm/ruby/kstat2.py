# kstat2.py <kernel_stats.csv> [n]: top kernels by total time
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
n = int(sys.argv[2]) if len(sys.argv) > 2 else 30
tot = sum(float(r["TotalDurationNs"]) for r in rows)
print(f"kernels total {tot/1e6:.2f} ms")
for r in sorted(rows, key=lambda r: -float(r["TotalDurationNs"]))[:n]:
    print(f'{r["Name"][:60]:60} calls {int(r["Calls"]):6}  avg {float(r["AverageNs"])/1e3:7.2f} us  total {float(r["TotalDurationNs"])/1e6:7.2f} ms')
