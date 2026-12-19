#!/usr/bin/env python3
import argparse
import os
from pathlib import Path
import sys

def select_cpus(allowed, threads, per_core=1, base=Path("/sys/devices/system/cpu")):
    if threads < 1 or per_core < 1:
        raise ValueError("Thread counts must be positive")
    cores = {}
    for cpu in sorted(allowed):
        topology = base / "cpu{}".format(cpu) / "topology"
        with (topology / "physical_package_id").open() as stream:
            package_id = stream.read().strip()
        with (topology / "core_id").open() as stream:
            core_id = stream.read().strip()
        key = (package_id, core_id)
        cores.setdefault(key, []).append(cpu)
    selected = []
    for key in sorted(cores, key=lambda k: cores[k][0]):
        selected.extend(cores[key][:per_core])
        if len(selected) >= threads:
            return selected[:threads]
    raise ValueError("Insufficient cores or hardware threads in the affinity mask")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads-per-core", type=int, default=1)
    parser.add_argument("--split-local", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command:
        parser.error("An executable is required")
    try:
        threads = int(os.environ.get("OMP_NUM_THREADS", "1"))
        mask = os.sched_getaffinity(0)
        if args.split_local:
            rank = int(os.environ["OMPI_COMM_WORLD_LOCAL_RANK"])
            ranks = int(os.environ["OMPI_COMM_WORLD_LOCAL_SIZE"])
            cpus = select_cpus(mask, threads*ranks, args.threads_per_core)
            selected = cpus[rank*threads:(rank+1)*threads]
            print("Local rank {} CPUs {}".format(rank,selected),file=sys.stderr,flush=True)
        else:
            selected = select_cpus(mask, threads, args.threads_per_core)
    except (ValueError, OSError) as error:
        sys.exit(str(error))
    os.sched_setaffinity(0, selected)
    os.environ["GOMP_CPU_AFFINITY"] = " ".join(map(str, selected))
    os.environ["OMP_PROC_BIND"] = "true"
    os.execvp(args.command[0], args.command)


if __name__ == "__main__":
    main()
