#!/usr/bin/env python3
import argparse
import csv
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def make_job(row):
    mode = row["mode"]
    m, n, processes, threads = (int(row[k]) for k in ("m", "n", "processes", "threads"))
    per_core = 2 if mode == "omp" and threads == 32 else 1
    cores = (threads+per_core-1)//per_core
    slots = processes*cores
    if slots > 20:
        ranks_per_node = 20//cores
        ranks_per_node = min(ranks_per_node, processes//2)
        placement = "span[ptile={}]".format(ranks_per_node*cores)
        mapping = "ppr:{}:node:PE={}".format(ranks_per_node, cores)
    else:
        placement = "span[hosts=1]"
        mapping = "slot:PE={}".format(cores)
    name = "{}-{}x{}-p{}-t{}".format(mode,m,n,processes,threads)
    text = '''#!/bin/bash
#BSUB -J {name}
#BSUB -q short
#BSUB -n {slots}
#BSUB -R "{placement}"
#BSUB -x
#BSUB -W 00:20
#BSUB -oo results/{name}-%J.out
#BSUB -eo results/{name}-%J.err

set -eo pipefail
source /etc/profile.d/modules.sh
module load OpenMPI/4.0.2
export LC_ALL=C
export OMP_DYNAMIC=FALSE
export OMP_PROC_BIND=true
cd "$LS_SUBCWD"
run_dir="results/polus-{name}-${{LSB_JOBID}}"
python3 scripts/benchmark.py --site Polus --mode {mode} --m {m} --n {n} \\
  --processes {processes} --threads {threads} --repeats 5 \\
  --wrapper "python3 $PWD/scripts/pin_rank.py --threads-per-core {per_core}" \\
  --launcher "mpirun --bind-to core --map-by {mapping} --report-bindings" \\
  --out "$run_dir"
python3 --version > "$run_dir/python.txt" 2>&1
hostname > "$run_dir/hostname.txt"
lscpu > "$run_dir/cpu.txt"
g++ --version > "$run_dir/compiler.txt"
mpirun --version > "$run_dir/mpi.txt"
find src scripts tests -type f ! -path '*/__pycache__/*' -exec sha256sum {{}} \\; > "$run_dir/source-sha256.txt"
sha256sum Makefile >> "$run_dir/source-sha256.txt"
'''.format(name=name,slots=slots,placement=placement,mode=mode,m=m,n=n,
           processes=processes,threads=threads,per_core=per_core,mapping=mapping)
    return name, text


def main():
    parser = argparse.ArgumentParser(description="Prepare LSF files without submitting jobs")
    parser.add_argument("--suite", choices=("main","appendix","all"), default="all")
    parser.add_argument("--out", type=Path, default=ROOT/"results/jobs")
    args = parser.parse_args()
    os.makedirs(str(args.out), exist_ok=True)
    with (ROOT/"scripts/cases.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if args.suite != "all" and row["suite"] != args.suite:
            continue
        name, text = make_job(row)
        path = args.out/(name+".lsf")
        with path.open("w") as stream:
            stream.write(text)
        print(path)


if __name__ == "__main__":
    main()
