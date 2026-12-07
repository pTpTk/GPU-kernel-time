CXX ?= g++
CXXFLAGS ?= -std=c++17 -g -Wall -Wextra -Wpedantic
NVCC ?= nvcc
NVCCFLAGS ?= -O3 -std=c++17 -lineinfo
# RTX PRO 6000 Blackwell is SM120, not datacenter Blackwell SM100.
CUDA_ARCH ?= sm_120
CUTLASS_DIR ?=

.PHONY: all benchmark check check-cuda clean
all: gpu

gpu: main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

benchmark: gemm_bench

gemm_bench: benchmark.cu benchmark_options.hpp
	@test -n "$(CUTLASS_DIR)" || { echo "Set CUTLASS_DIR to a CUTLASS 3.8+ checkout" >&2; exit 1; }
	@test -f "$(CUTLASS_DIR)/include/cutlass/gemm/device/gemm_batched.h" || { echo "CUTLASS_DIR does not contain the CUTLASS headers" >&2; exit 1; }
	$(NVCC) $(NVCCFLAGS) -arch=$(CUDA_ARCH) -I"$(CUTLASS_DIR)/include" $< -o $@ -lcublasLt -lcublas

benchmark_options_test: tests/benchmark_options_test.cpp benchmark_options.hpp
	$(CXX) $(CXXFLAGS) -I. $< -o $@

check: benchmark_options_test
	./benchmark_options_test

# Requires an SM120 GPU. Ragged tiles and uneven split counts exercise masking
# and the FP32 split-K reduction, as well as every candidate's output check.
check-cuda: gemm_bench
	./gemm_bench --m 40 --n 72 --k 120 --iterations 2 --trials 1 --warmup 1 --lt-algorithms 4 --split-k 1,3,5
	./gemm_bench --m 40 --n 72 --k 120 --iterations 2 --trials 1 --warmup 1 --lt-algorithms 4 --split-k 1,3,5 --flush-l2 0

clean:
	rm -f gpu gemm_bench benchmark_options_test
