import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
tot = sum(float(r["TotalDurationNs"]) for r in rows)
print(f"total {tot/1e6:.1f} ms")
for r in sorted(rows, key=lambda r: -float(r["TotalDurationNs"]))[:int(sys.argv[2]) if len(sys.argv)>2 else 32]:
    print(f'{r["Name"][:44]:44} calls {int(r["Calls"]):6}  avg {float(r["AverageNs"])/1e3:7.2f} us  {100*float(r["TotalDurationNs"])/tot:5.1f}%')
