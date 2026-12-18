#!/usr/bin/env python3
import csv
import json
import math
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "local-check"
OUT.mkdir(parents=True, exist_ok=True)


def run(mode, m, n, processes=1, threads=1, delta="1e-8"):
    name = f"{mode}-{m}-{n}-p{processes}-t{threads}-d{delta}"
    solution = OUT / f"{name}.csv"
    history = OUT / f"{name}-history.csv"
    cmd = [str(ROOT / "build" / f"poisson_{mode}"), "--m", str(m), "--n", str(n),
           "--delta", delta, "--output", str(solution), "--history", str(history)]
    if mode in ("mpi", "hybrid"):
        cmd = ["mpirun", "--oversubscribe", "--bind-to", "none", "-np", str(processes)] + cmd
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE")
    completed = subprocess.run(cmd, cwd=ROOT, env=env, universal_newlines=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
    if completed.returncode:
        raise RuntimeError(f"{' '.join(cmd)}\n{completed.stdout}\n{completed.stderr}")
    rows = list(csv.DictReader(completed.stdout.splitlines()))
    assert len(rows) == 1, completed.stdout
    stats = rows[0]
    assert stats["converged"] == "1"
    assert int(stats["threads"]) == threads and int(stats["processes"]) == processes
    assert float(stats["step_norm"]) < float(delta)
    assert float(stats["relative_residual"]) < 1e-7
    with solution.open() as stream:
        grid = list(csv.DictReader(stream))
    assert len(grid) == (m + 1) * (n + 1)
    values = [float(row["w"]) for row in grid]
    assert all(math.isfinite(value) for value in values)
    for row in grid:
        if int(row["i"]) in (0, m) or int(row["j"]) in (0, n):
            assert abs(float(row["w"]) - math.sin(float(row["x"]) + float(row["y"]))) < 2e-15
    with history.open() as stream:
        energies = [float(row["energy"]) for row in csv.DictReader(stream)]
    assert all(b <= a + 1e-11 * max(1, abs(a)) for a, b in zip(energies, energies[1:]))
    print(f"{name}: {stats['iterations']} iterations, residual {stats['relative_residual']}", flush=True)
    return stats, values


records = []
sequential = {}
for grid in (20, 40, 80, 160):
    stats, values = run("seq", grid, grid)
    records.append(stats)
    sequential[grid] = values

for mode, processes, threads in (
    ("omp", 1, 1), ("omp", 1, 4), ("omp", 1, 16),
    ("mpi", 1, 1), ("mpi", 2, 1), ("mpi", 4, 1),
    ("hybrid", 1, 4), ("hybrid", 2, 4),
):
    stats, values = run(mode, 80, 80, processes, threads)
    difference = max(abs(a - b) for a, b in zip(values, sequential[80]))
    assert difference < 1e-9, (mode, difference)
    stats["difference_from_seq"] = difference
    records.append(stats)

stats, irregular = run("seq", 37, 53)
records.append(stats)
for mode, processes, threads in (("mpi", 4, 1), ("hybrid", 4, 2)):
    stats, values = run(mode, 37, 53, processes, threads)
    difference = max(abs(a - b) for a, b in zip(values, irregular))
    assert difference < 1e-9, (mode, difference)
    stats["difference_from_seq"] = difference
    records.append(stats)

stats, tight = run("seq", 80, 80, delta="1e-10")
records.append(stats)
delta_effect = max(abs(a - b) for a, b in zip(tight, sequential[80]))
assert delta_effect < 1e-7, delta_effect

for m, n in ((400,600),(800,1200)):
    large = subprocess.run([str(ROOT/"build/poisson_seq"),"--m",str(m),"--n",str(n),
                            "--max-iterations","3000"],universal_newlines=True,
                           stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=180)
    assert large.returncode == 0, (large.stdout,large.stderr)
    stats = list(csv.DictReader(large.stdout.splitlines()))[0]
    assert stats["converged"]=="1" and int(stats["restarts"])==0,stats
    assert float(stats["step_norm"])<1e-8 and float(stats["relative_residual"])<1e-9,stats
    records.append(stats)
    print("seq-{}-{}: {} iterations, no restarts".format(m,n,stats["iterations"]),flush=True)

for mode, processes, threads in (("omp",1,4),("mpi",4,1),("hybrid",2,4)):
    command = [str(ROOT/"build"/("poisson_"+mode)),"--m","800","--n","1200",
               "--max-iterations","3000"]
    if mode in ("mpi","hybrid"):
        command = ["mpirun","--oversubscribe","--bind-to","none","-np",str(processes)]+command
    large = subprocess.run(command,env=dict(os.environ,OMP_NUM_THREADS=str(threads)),
                           universal_newlines=True,stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE,timeout=180)
    assert large.returncode==0,(large.stdout,large.stderr)
    stats = list(csv.DictReader(large.stdout.splitlines()))[0]
    assert stats["converged"]=="1" and int(stats["restarts"])==0,stats
    assert float(stats["step_norm"])<1e-8 and float(stats["relative_residual"])<1e-9,stats
    records.append(stats)
    print("{}-800-1200: {} iterations, no restarts".format(mode,stats["iterations"]),flush=True)

refinement = []
for coarse in (20, 40, 80):
    fine = 2 * coarse
    error2, error_max = 0.0, 0.0
    for j in range(1, coarse):
        for i in range(1, coarse):
            x, y = -2.5 + 5 * i / coarse, -2.5 + 5 * j / coarse
            if abs(x) + abs(y) < 2 and y < 1:
                error = abs(sequential[coarse][j * (coarse + 1) + i]
                            - sequential[fine][2 * j * (fine + 1) + 2 * i])
                error2 += (5 / coarse) ** 2 * error ** 2
                error_max = max(error_max, error)
    refinement.append({"coarse": coarse, "fine": fine, "l2_difference": math.sqrt(error2),
                       "max_difference": error_max})

for a, b in zip(refinement, refinement[1:]):
    assert b["l2_difference"] < a["l2_difference"], refinement
    assert b["max_difference"] < a["max_difference"], refinement

for arguments in (("--m", "2147483647"), ("--n", "2147483647"),
                  ("--m", "1"), ("--delta", "nan"), ("--delta", "0")):
    invalid = subprocess.run([str(ROOT / "build/poisson_seq")] + list(arguments),
                             universal_newlines=True, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, timeout=10)
    assert invalid.returncode == 1, (arguments, invalid.returncode, invalid.stderr)

failed = subprocess.run([str(ROOT / "build/poisson_seq"), "--max-iterations", "1"],
                        universal_newlines=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
assert failed.returncode == 2, failed.stderr
assert list(csv.DictReader(failed.stdout.splitlines()))[0]["converged"] == "0"

summary = {"purpose": "Local correctness checks; not cluster performance measurements",
           "runs": records, "delta_effect": delta_effect, "refinement": refinement}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(f"All checks passed; delta effect: {delta_effect:.3e}")
print(json.dumps(refinement, indent=2))
