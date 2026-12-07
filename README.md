# GPU kernel time estimator and GEMM benchmark

`main.cpp` contains the original event-based estimator. Build and run it with
`make && ./gpu`; its existing optional bandwidth and memory latency arguments
are unchanged.

`benchmark.cu` measures **BF16 inputs/output with FP32 accumulation**, computing
`D[M,N] = A[M,K] * B[K,N]`, with alpha=1 and beta=0. Its default dimensions are
**M=64, N=16384, K=4096**, matching the estimator. A and D are row-major; B is
column-major. The two libraries receive the same input buffers and produce the
same output layout. No conversion or transposition kernel is needed.

The estimator does not specify a numerical datatype. Its reads and writes count
one byte per element; BF16 requires two. Its hardware parameters also remain
independent of the detected GPU. Account for these differences when comparing
its prediction with measured times.

## Build and run on RTX PRO 6000 Blackwell

Requirements: an RTX PRO 6000 Blackwell GPU (compute capability **12.0**), an
appropriate NVIDIA driver, **CUDA 12.8+**, and a **CUTLASS 3.8+** source checkout.
CUTLASS is header-only for this benchmark; its profiler and tools library do not
need to be built. cuBLAS and cuBLASLt come with CUDA.

```sh
make benchmark CUTLASS_DIR=/path/to/cutlass
./gemm_bench --csv results.csv

# Configure the GEMM dimensions and sweep limits.
./gemm_bench --m 64 --n 16384 --k 4096 \
  --lt-algorithms 128 --split-k 1,2,4,8,16,32 \
  --workspace-mib 256 --iterations 100 --trials 7 --csv results.csv

# Compare against reused-input, warm-cache measurements.
./gemm_bench --flush-l2 0 --csv warm-results.csv

./gemm_bench --help
```

M, N, and K must be positive multiples of 8 for the vectorized BF16 loads and
stores. They do not have to be multiples of a threadblock tile. A split-K count
is eligible only when K divided by the split count is also a multiple of 8.
Configurations exceeding the workspace or shared-memory limit are skipped.
`--backend cublas` runs the cuBLAS and cuBLASLt sweep;
`--backend cutlass` runs the CUTLASS sweep. Both use cuBLAS to form the reference.

The build uses `-arch=sm_120`. CUTLASS selects its established SM80-style BF16
`mma.sync`/`cp.async` implementation, whose instructions execute natively on
SM120. This is a BF16 implementation for this GPU; it does not use SM90 WGMMA,
SM100-specific kernels, FP8, or block-scaled FP4. The program checks the selected
device's compute capability before running and prints the actual GPU name and
SM count instead of assuming a particular SKU's SM count.

## What is swept and timed

- A standard `cublasGemmEx` tensor-core call, followed by up to 64 cuBLASLt
  heuristic configurations by default. The output identifies each algorithm,
  tile, pipeline stage, swizzle, reduction scheme, and split count. Heuristics
  provide a bounded candidate set; they are not exhaustive enumeration of all
  possible cuBLASLt settings. Reduced-precision intermediate reductions are
  disabled so split-K accumulation also retains FP32 precision.
- 18 CUTLASS threadblock/warp/pipeline combinations, including the estimator's
  64x256x64 threadblock shape, and split-K counts 1, 2, 4, 8, and 16 by default.
  Split-K uses batched disjoint K slices, FP32 partial output matrices, and a
  reduction to BF16. The GEMM and reduction are both timed. Direct GEMMs write
  BF16 without an additional reduction kernel.

Before timing, the cuBLAS reference passes 128 independent CPU dot-product
checks. Each candidate must match **every** reference output element, with
absolute tolerance 0.02 and relative tolerance 0.01, and contain no NaNs or
infinities. The output buffer is filled with NaNs before validation to detect
missing writes. Timed outputs are checked again after graph replay. Inputs are
deterministic, signed, exactly representable BF16 values.

**L2 flushing is enabled by default.** Before each GEMM invocation, including
warmups, a GPU kernel reads and writes a separate buffer four times the detected
L2 cache size to evict the previous invocation's data. This allocation is
separate from the GEMM workspace limit. The startup log reports both sizes;
CSV records `flush_l2` and `l2_flush_bytes`. This is cache eviction through memory
traffic, rather than a hardware cache invalidation. `--flush-l2 0` disables it
for reused-input, steady-state cache measurements.

Each graph contains `flush -> start event -> GEMM -> stop event` for every
invocation. Timing-enabled external CUDA event nodes record each GEMM's latency
inside the graph, **excluding the flush**. Defaults: 50 individually timed GEMMs
per graph and 5 measured graph replays. Each replay's GEMM times are averaged;
the reported latency is the median of those per-replay means. Graphs avoid host
launch gaps. Warmups, graph creation, allocation, initialization, reference
calculation, validation, heuristic selection, and host transfers are excluded.
Reported TFLOP/s uses `2*M*N*K` operations.

Flushing occurs between complete GEMM invocations. For a split-K implementation,
the GEMM and its reduction remain one timed operation: there is no eviction
between the partial GEMM and its dependent reduction, including any internal
cuBLAS/cuBLASLt kernels.

The program prints `BEST cuBLAS`, `BEST cuBLASLt`, `BEST CUTLASS`, and
`BEST overall` with the winning configuration and its workspace requirement.
The winner is the fastest validated configuration in this sweep on the selected
GPU. Close timings can vary with clocks, temperature, contention, and cache
state; repeat a sweep on an otherwise idle GPU before choosing a deployment
configuration. CSV includes all validated results. Unsupported or incorrect
candidates are reported as `SKIP` and excluded from selection. The program exits
with an error if a requested backend has no valid implementation.

## Checks

```sh
make check                                     # CPU-only CLI/default checks
make check-cuda CUTLASS_DIR=/path/to/cutlass     # SM120 correctness smoke sweep
```

The GPU smoke sweep uses M=40, N=72, K=120 and split counts 1, 3, and 5 to cover
tile boundaries and K slices shorter than a mainloop tile, with L2 flushing
both enabled and disabled. The full default sweep also validates the estimator's
problem size.
