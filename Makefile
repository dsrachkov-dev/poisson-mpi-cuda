CXX = c++
MPICXX = mpicxx
CXXFLAGS = -O3 -std=c++11 -Wall -Wextra -Wpedantic
OMPFLAGS = -fopenmp
OMPLIBS =
LDFLAGS =
HEADERS = src/solver.hpp src/geometry.hpp

.PHONY: all seq omp mpi hybrid test clean
all: seq omp mpi hybrid
seq: build/poisson_seq
omp: build/poisson_omp
mpi: build/poisson_mpi
hybrid: build/poisson_hybrid

build:
	mkdir -p build

build/poisson_seq: src/main.cpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

build/poisson_omp: src/main.cpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $< -o $@ $(LDFLAGS) $(OMPLIBS)

build/poisson_mpi: src/main.cpp $(HEADERS) | build
	$(MPICXX) $(CXXFLAGS) -DUSE_MPI $< -o $@ $(LDFLAGS)

build/poisson_hybrid: src/main.cpp $(HEADERS) | build
	$(MPICXX) $(CXXFLAGS) $(OMPFLAGS) -DUSE_MPI $< -o $@ $(LDFLAGS) $(OMPLIBS)

build/test_core: tests/test_core.cpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -Isrc $< -o $@ $(LDFLAGS)

test: build/test_core
	./build/test_core

clean:
	rm -rf build

ARCH = sm_60
HOST_COMP = mpicc
NVCC = nvcc

.PHONY: gpu
gpu: build/poisson_gpu

build/poisson_gpu: src/main.cpp src/gpu.cuh $(HEADERS) Makefile | build
	$(NVCC) -x cu -std=c++11 -O3 -arch=$(ARCH) -ccbin $(HOST_COMP) -DUSE_MPI -DUSE_GPU -DOMPI_SKIP_MPICXX=1 $< -o $@ -lstdc++ -lm
