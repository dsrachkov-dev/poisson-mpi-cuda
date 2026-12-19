import argparse
import csv
import math
from pathlib import Path
import sys

parser = argparse.ArgumentParser(description="Summarize one Polus comparison job")
parser.add_argument("folder", type=Path)
parser.add_argument("--steps",type=int)
args = parser.parse_args()
cases = [("seq",1,1), ("omp",1,20), ("mpi",20,1), ("hybrid",20,8),
         ("gpu",1,1), ("gpu",2,1)]
rows = []
for mode,p,t in cases:
    path = args.folder / "{}-{}-{}.csv".format(mode,p,t)
    with path.open() as stream:
        row, = csv.DictReader(stream)
    if (row["mode"],int(row["processes"]),int(row["threads"])) != (mode,p,t):
        sys.exit("Unexpected configuration in " + str(path))
    if args.steps:
        if int(row["iterations"])!=args.steps or int(row["restarts"]) or row["converged"]!="0":
            sys.exit("Unexpected iteration count or status in " + str(path))
    elif row["converged"] != "1" or not float(row["step_norm"]) < float(row["delta"]):
        sys.exit("No convergence in " + str(path))
    if not all(math.isfinite(float(v)) and float(v)>=0 for k,v in row.items() if k!="mode"):
        sys.exit("Invalid diagnostic in " + str(path))
    if rows and any(rows[0][k]!=row[k] for k in ("m","n","delta","epsilon")):
        sys.exit("Grid or tolerance mismatch in " + str(path))
    for k in ("total","seconds","program"):
        if k not in row:
            continue
        time = float(row[k])
        if time<=0:
            sys.exit("Invalid time in " + str(path))
        speedup = float(rows[0][k])/time if rows else 1.0
        row[k+"_speedup"] = speedup
        row[k+"_efficiency"] = speedup/(p*t)
    rows.append(row)
writer = csv.DictWriter(sys.stdout,fieldnames=list(rows[0]))
writer.writeheader()
writer.writerows(rows)
