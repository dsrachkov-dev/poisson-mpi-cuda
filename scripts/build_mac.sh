#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
omp_prefix="$(brew --prefix libomp)"
make -B all test CXX=clang++ MPICXX=mpicxx \
  OMPFLAGS="-Xpreprocessor -fopenmp -I${omp_prefix}/include" \
  OMPLIBS="-L${omp_prefix}/lib -lomp"
