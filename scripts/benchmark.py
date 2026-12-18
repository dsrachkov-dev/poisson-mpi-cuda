#!/usr/bin/env python3
import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import shlex
import socket
import subprocess

parser = argparse.ArgumentParser(description="Run one configuration inside a cluster allocation")
parser.add_argument("--mode", choices=("seq", "omp", "mpi", "hybrid"), required=True)
parser.add_argument("--m", type=int, default=80)
parser.add_argument("--n", type=int, default=80)
parser.add_argument("--processes", type=int, default=1)
parser.add_argument("--threads", type=int, default=1)
parser.add_argument("--delta", default="1e-8")
parser.add_argument("--repeats", type=int, default=5)
parser.add_argument("--launcher", default="mpirun")
parser.add_argument("--wrapper", default="")
parser.add_argument("--np-flag", default="-np")
parser.add_argument("--site", required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
if min(args.m, args.n) < 2 or min(args.processes, args.threads, args.repeats) < 1:
    parser.error("Grid sizes, process/thread counts and repetitions must be positive")
if args.mode in ("seq", "omp") and args.processes != 1:
    parser.error("seq and omp use one process")
if args.mode in ("seq", "mpi") and args.threads != 1:
    parser.error("seq and mpi use one thread per process")
try:
    delta = float(args.delta)
except ValueError:
    parser.error("delta must be a positive finite number")
if not math.isfinite(delta) or delta <= 0:
    parser.error("delta must be a positive finite number")

root = Path(__file__).resolve().parents[1]
os.makedirs(str(args.out))
command = [str(root / "build" / "poisson_{}".format(args.mode)), "--m", str(args.m), "--n", str(args.n),
           "--delta", args.delta]
command = shlex.split(args.wrapper) + command
if args.mode in ("mpi", "hybrid"):
    command = shlex.split(args.launcher) + [args.np_flag, str(args.processes)] + command
environment = dict(os.environ, OMP_NUM_THREADS=str(args.threads), OMP_DYNAMIC="FALSE")
metadata = {"site": args.site, "hostname": socket.gethostname(), "platform": platform.platform(),
            "utc": datetime.now(timezone.utc).isoformat(), "command": command,
            "environment": {k: v for k, v in environment.items()
                            if k.startswith(("OMP_", "GOMP_", "SLURM_", "LSB_", "PBS_"))},
            "repeats": args.repeats}
metadata["python"] = platform.python_version()

def write_text(path, text):
    with path.open("w") as stream:
        stream.write(text)

write_text(args.out / "metadata.json", json.dumps(metadata, indent=2) + "\n")


def execute(extra):
    process = subprocess.Popen(command + extra, cwd=str(root), env=environment, universal_newlines=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    stdout, stderr = process.communicate()
    if process.returncode:
        raise RuntimeError("Exit {}\n{}\n{}".format(process.returncode, stdout, stderr))
    if stderr:
        with (args.out / "stderr.log").open("a") as stream:
            stream.write(stderr)
    rows = list(csv.DictReader(stdout.splitlines()))
    if len(rows) != 1 or rows[0].get("converged") != "1":
        raise RuntimeError(stdout)
    row = rows[0]
    if int(row["processes"]) != args.processes or int(row["threads"]) != args.threads:
        raise RuntimeError("Actual process/thread counts differ from requested counts")
    if row["mode"] != args.mode or int(row["m"]) != args.m or int(row["n"]) != args.n:
        raise RuntimeError("Actual mode or grid differs from requested configuration")
    for key in ("seconds", "step_norm", "relative_residual"):
        if not math.isfinite(float(row[key])) or float(row[key]) < 0:
            raise RuntimeError("Invalid solver diagnostic: " + key)
    if float(row["delta"]) != delta:
        raise RuntimeError("Actual delta differs from requested value")
    return row


execute([])
with (args.out / "timings.csv").open("w", newline="") as stream:
    writer = None
    for repetition in range(1, args.repeats + 1):
        row = execute([])
        row = dict(site=args.site, repetition=repetition, **row)
        if writer is None:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)
        stream.flush()
saved = execute(["--output", str((args.out / "solution.csv").absolute()),
                 "--history", str((args.out / "history.csv").absolute())])
write_text(args.out / "solution-stats.json", json.dumps(saved, indent=2) + "\n")
write_text(args.out / "COMPLETED", datetime.now(timezone.utc).isoformat() + "\n")
print(args.out / "timings.csv")
