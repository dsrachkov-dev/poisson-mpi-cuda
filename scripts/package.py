#!/usr/bin/env python3
import argparse
import hashlib
import io
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "Makefile", "README.md", "src/main.cpp", "src/gpu.cuh", "scripts/gpu.lsf", "scripts/compare.lsf", "scripts/compare.py", "src/geometry.hpp", "src/solver.hpp",
    "scripts/benchmark.py", "scripts/build_mac.sh", "scripts/pin_rank.py",
    "scripts/polus.lsf", "scripts/cases.csv", "scripts/prepare_jobs.py", "scripts/package.py",
    "tests/test_core.cpp", "tests/check_versions.py", "tests/check_reference.py",
    "tests/test_helpers.py", "report/main.tex", "report/results.csv", "report/profile.csv", "report/Rachkov_617_MPI_CUDA.pdf",
)


def main():
    parser = argparse.ArgumentParser(description="Create the source archive")
    parser.add_argument("--out", type=Path, default=ROOT/"dist/poisson-v7.tar.gz")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    contents = [(name,(ROOT/name).read_bytes()) for name in FILES]
    manifest = "".join(hashlib.sha256(data).hexdigest()+"  "+name+"\n" for name,data in contents)
    contents.append(("SHA256SUMS",manifest.encode("utf-8")))
    with tarfile.open(str(args.out),"w:gz",format=tarfile.USTAR_FORMAT) as archive:
        for name,data in contents:
            item = tarfile.TarInfo("poisson-v7/"+name)
            item.size = len(data)
            item.mode = 0o644
            archive.addfile(item,io.BytesIO(data))
    print(args.out)


if __name__ == "__main__":
    main()
