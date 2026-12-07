// Build/run instructions and timing conventions are in README.md.
#include "benchmark_options.hpp"

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>

#include <cutlass/bfloat16.h>
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/gemm/device/gemm_batched.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>

#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>

using BF16 = cutlass::bfloat16_t;
static_assert(sizeof(BF16) == 2, "BF16 must occupy two bytes");

void cuda_check(cudaError_t status, char const* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}
#define CUDA_CHECK(call) cuda_check((call), #call)

void blas_check(cublasStatus_t status, char const* what) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(what) + ": cuBLAS status " + std::to_string(int(status)));
}
#define BLAS_CHECK(call) blas_check((call), #call)

struct Unsupported : std::runtime_error { using std::runtime_error::runtime_error; };

void launch_check(cublasStatus_t status) {
    if (status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_INVALID_VALUE)
        throw Unsupported("cuBLAS does not support this configuration");
    blas_check(status, "GEMM launch");
}

void cutlass_check(cutlass::Status status) {
    if (status != cutlass::Status::kSuccess)
        throw Unsupported(cutlassGetStatusString(status));
}

template <class T> struct DeviceBuffer {
    T* ptr = nullptr;
    explicit DeviceBuffer(std::size_t count) {
        if (count) CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr), checked_product(count, sizeof(T))));
    }
    ~DeviceBuffer() { if (ptr) cudaFree(ptr); }
    DeviceBuffer(DeviceBuffer const&) = delete;
    DeviceBuffer& operator=(DeviceBuffer const&) = delete;
};

struct Stream {
    cudaStream_t value{};
    Stream() { CUDA_CHECK(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
};

struct Event {
    cudaEvent_t value{};
    Event() { CUDA_CHECK(cudaEventCreate(&value)); }
    ~Event() { cudaEventDestroy(value); }
};

struct Blas {
    cublasHandle_t handle{};
    cublasLtHandle_t lt{};
    Blas(cudaStream_t stream, void* workspace, std::size_t bytes) {
        BLAS_CHECK(cublasCreate(&handle));
        BLAS_CHECK(cublasLtCreate(&lt));
        BLAS_CHECK(cublasSetStream(handle, stream));
        BLAS_CHECK(cublasSetMathMode(handle, static_cast<cublasMath_t>(
            CUBLAS_DEFAULT_MATH | CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION)));
        // SetStream resets the cuBLAS workspace, so set it afterwards.
        BLAS_CHECK(cublasSetWorkspace(handle, workspace, bytes));
    }
    ~Blas() { cublasLtDestroy(lt); cublasDestroy(handle); }
};

// Exactly representable BF16 inputs, with signs and different row/column
// patterns. Shared host/device generation lets the CPU spot check full dot
// products without copying the large input matrices back from the GPU.
__host__ __device__ float input_value(std::size_t index, unsigned seed) {
    std::uint32_t x = static_cast<std::uint32_t>(index) ^ seed;
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return (static_cast<int>(x % 9) - 4) * 0.125f;
}

__global__ void initialize(BF16* data, std::size_t count, unsigned seed) {
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += std::size_t(gridDim.x) * blockDim.x)
        data[i] = BF16(input_value(i, seed));
}

__global__ void reduce_split_k(float const* partial, BF16* output,
                             std::size_t count, int slices) {
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += std::size_t(gridDim.x) * blockDim.x) {
        float sum = 0;
        for (int s = 0; s < slices; ++s) sum += partial[std::size_t(s) * count + i];
        output[i] = BF16(sum);
    }
}

constexpr float absolute_tolerance = 0.02f;
constexpr float relative_tolerance = 0.01f;

__global__ void compare(BF16 const* actual, BF16 const* expected,
                        std::size_t count, unsigned long long* errors) {
    unsigned long long local = 0;
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += std::size_t(gridDim.x) * blockDim.x) {
        float a = float(actual[i]), b = float(expected[i]);
        if (!isfinite(a) || !isfinite(b) ||
            fabsf(a - b) > absolute_tolerance + relative_tolerance * fabsf(b)) ++local;
    }
    if (local) atomicAdd(errors, local);
}

int grid_size(std::size_t count) { return static_cast<int>(std::min<std::size_t>((count + 255) / 256, 65535)); }

// Read and write every cache line of a separate allocation larger than L2.
// The resulting stores are observable, so the sweep cannot be optimized away.
__global__ void evict_l2(uint4* buffer, std::size_t count) {
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += std::size_t(gridDim.x) * blockDim.x) {
        uint4 value = buffer[i];
        // Vary the contents across addresses instead of sweeping uniform,
        // highly compressible cache lines.
        auto index = static_cast<std::uint32_t>(i);
        value.x = (value.x + index + 1u) * 0x7feb352du;
        value.y = (value.y + index + 2u) * 0x846ca68bu;
        value.z = (value.z + index + 3u) * 0x9e3779b9u;
        value.w = (value.w + index + 4u) * 0x85ebca6bu;
        buffer[i] = value;
    }
}

struct L2Flusher {
    std::size_t bytes;
    DeviceBuffer<uint4> buffer;

    static std::size_t required_bytes(bool enabled, int l2_size) {
        if (!enabled) return 0;
        if (l2_size <= 0) throw std::runtime_error("device did not report an L2 cache size");
        auto bytes = checked_product(std::size_t(l2_size), 4);
        return (bytes + sizeof(uint4) - 1) / sizeof(uint4) * sizeof(uint4);
    }

    L2Flusher(bool enabled, int l2_size, cudaStream_t stream)
        : bytes(required_bytes(enabled, l2_size)), buffer(bytes / sizeof(uint4)) {
        if (bytes) CUDA_CHECK(cudaMemsetAsync(buffer.ptr, 0, bytes, stream));
    }

    void flush(cudaStream_t stream) const {
        if (!bytes) return;
        auto count = bytes / sizeof(uint4);
        evict_l2<<<grid_size(count), 256, 0, stream>>>(buffer.ptr, count);
        CUDA_CHECK(cudaGetLastError());
    }
};

// Owns graph capture as well as the resulting graph, so an unsupported library
// candidate cannot leave the stream in capture mode for subsequent candidates.
struct CapturedGraph {
    cudaStream_t stream;
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    bool capturing = false;
    explicit CapturedGraph(cudaStream_t s) : stream(s) {
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        capturing = true;
    }
    void finish() {
        auto status = cudaStreamEndCapture(stream, &graph);
        capturing = false;
        CUDA_CHECK(status);
        CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    }
    ~CapturedGraph() {
        if (capturing) cudaStreamEndCapture(stream, &graph);
        if (executable) cudaGraphExecDestroy(executable);
        if (graph) cudaGraphDestroy(graph);
    }
};

double time_operation(std::function<void()> const& run, BenchmarkOptions const& o,
                      cudaStream_t stream, L2Flusher const& flusher) {
    for (int i = 0; i < o.warmup; ++i) {
        flusher.flush(stream);
        run();
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    struct Interval { Event start, stop; };
    auto intervals = std::make_unique<Interval[]>(o.iterations);
    CapturedGraph graph(stream);
    for (int i = 0; i < o.iterations; ++i) {
        flusher.flush(stream);
        // External records create actual graph event nodes. Default capture
        // records only express dependencies and cannot provide these timings.
        CUDA_CHECK(cudaEventRecordWithFlags(intervals[i].start.value, stream, cudaEventRecordExternal));
        run();
        CUDA_CHECK(cudaEventRecordWithFlags(intervals[i].stop.value, stream, cudaEventRecordExternal));
    }
    graph.finish();
    // Upload/first-use costs stay outside the timed region.
    CUDA_CHECK(cudaGraphLaunch(graph.executable, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<double> times;
    for (int t = 0; t < o.trials; ++t) {
        CUDA_CHECK(cudaGraphLaunch(graph.executable, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        double total_microseconds = 0;
        for (int i = 0; i < o.iterations; ++i) {
            float milliseconds = 0;
            CUDA_CHECK(cudaEventElapsedTime(&milliseconds, intervals[i].start.value, intervals[i].stop.value));
            total_microseconds += double(milliseconds) * 1000;
        }
        times.push_back(total_microseconds / o.iterations);
    }
    std::sort(times.begin(), times.end());
    auto middle = times.size() / 2;
    return times.size() % 2 ? times[middle] : (times[middle - 1] + times[middle]) / 2;
}

struct Result {
    std::string backend, config;
    int split_k;
    std::size_t workspace;
    double microseconds;
};

struct Benchmark {
    BenchmarkOptions const& o;
    cudaStream_t stream;
    BF16 const* reference;
    BF16* output;
    std::size_t count;
    L2Flusher const& flusher;
    DeviceBuffer<unsigned long long> errors{1};
    std::ofstream csv;
    std::vector<Result> results;
    int rejected = 0;

    Benchmark(BenchmarkOptions const& options, cudaStream_t s, BF16 const* ref, BF16* out,
              L2Flusher const& cache_flusher)
        : o(options), stream(s), reference(ref), output(out), count(std::size_t(o.m) * o.n),
          flusher(cache_flusher) {
        if (!o.csv.empty()) {
            csv.open(o.csv);
            if (!csv) throw std::runtime_error("cannot open CSV: " + o.csv);
            csv << "backend,config,m,n,k,split_k,workspace_bytes,flush_l2,l2_flush_bytes,median_us,tflops,validated\n";
        }
    }

    void candidate(std::string const& backend, std::string const& name, int slices,
                   std::size_t workspace, std::function<void()> const& run) {
        try {
            // A missed/partial write must fail validation, including at entries
            // whose reference is zero. 0xffff is a BF16 NaN.
            CUDA_CHECK(cudaMemsetAsync(output, 0xff, count * sizeof(BF16), stream));
            flusher.flush(stream);
            run();
            CUDA_CHECK(cudaMemsetAsync(errors.ptr, 0, sizeof(*errors.ptr), stream));
            compare<<<grid_size(count), 256, 0, stream>>>(output, reference, count, errors.ptr);
            CUDA_CHECK(cudaGetLastError());
            unsigned long long bad = 0;
            CUDA_CHECK(cudaMemcpyAsync(&bad, errors.ptr, sizeof(bad), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (bad) throw Unsupported("validation failed at " + std::to_string(bad) + " elements");
            double us = time_operation(run, o, stream, flusher);
            if (!std::isfinite(us) || us <= 0) throw std::runtime_error("invalid event timing");
            // Also check the output of the timed graph, not just the first call.
            CUDA_CHECK(cudaMemsetAsync(errors.ptr, 0, sizeof(*errors.ptr), stream));
            compare<<<grid_size(count), 256, 0, stream>>>(output, reference, count, errors.ptr);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpyAsync(&bad, errors.ptr, sizeof(bad), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (bad) throw Unsupported("validation failed after graph replay");
            double tflops = 2.0 * o.m * o.n * o.k / (us * 1e6);
            std::cout << std::left << std::setw(9) << backend << ' ' << std::setw(58) << name
                      << std::right << " split=" << std::setw(2) << slices
                      << "  " << std::fixed << std::setprecision(3) << std::setw(10) << us
                      << " us  " << std::setw(8) << tflops << " TFLOP/s  PASS\n";
            if (csv.is_open()) {
                csv << backend << ',' << name << ',' << o.m << ',' << o.n << ',' << o.k << ','
                    << slices << ',' << workspace << ',' << int(o.flush_l2) << ',' << flusher.bytes << ','
                    << std::setprecision(10) << us << ','
                    << tflops << ",true\n";
                csv.flush();
                if (!csv) throw std::runtime_error("failed to write CSV");
            }
            results.push_back({backend, name, slices, workspace, us});
        } catch (Unsupported const& e) {
            ++rejected;
            std::cout << "SKIP " << backend << ' ' << name << " split=" << slices << ": " << e.what() << '\n';
        }
    }

    void summary() const {
        for (auto const& backend : {"cuBLAS", "cuBLASLt", "CUTLASS", "overall"}) {
            Result const* best = nullptr;
            for (auto const& r : results) {
                if (std::string(backend) != "overall" && r.backend != backend) continue;
                if (!best || r.microseconds < best->microseconds) best = &r;
            }
            if (best)
                std::cout << "BEST " << backend << ": " << best->backend << ' ' << best->config
                          << " split=" << best->split_k << " workspace=" << best->workspace
                          << " bytes, " << best->microseconds << " us\n";
        }
        std::cout << results.size() << " valid configurations; " << rejected << " rejected.\n";
        for (auto const& backend : {"cuBLAS", "CUTLASS"}) {
            bool required = o.backend == "all" ||
                (o.backend == "cublas" && std::string(backend) == "cuBLAS") ||
                (o.backend == "cutlass" && std::string(backend) == "CUTLASS");
            bool found = std::any_of(results.begin(), results.end(), [&](Result const& r) {
                return r.backend == backend;
            });
            if (required && !found) throw std::runtime_error(std::string("no valid ") + backend + " candidates");
        }
    }
};

// A is row-major MxK, B is column-major KxN, and D is row-major MxN.
// cuBLAS computes D^T = B^T * A^T as a column-major NxM problem.
cublasStatus_t baseline(Blas const& blas, BenchmarkOptions const& o,
                        BF16 const* a, BF16 const* b, BF16* d) {
    float alpha = 1, beta = 0;
    return cublasGemmEx(blas.handle, CUBLAS_OP_T, CUBLAS_OP_N, o.n, o.m, o.k,
                        &alpha, b, CUDA_R_16BF, o.k, a, CUDA_R_16BF, o.k,
                        &beta, d, CUDA_R_16BF, o.n, CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

void check_cpu_reference(BenchmarkOptions const& o, BF16 const* reference, cudaStream_t stream) {
    constexpr int samples = 128;
    std::size_t count = std::size_t(o.m) * o.n;
    for (int s = 0; s < samples; ++s) {
        std::size_t index = std::size_t(s) * (count - 1) / (samples - 1);
        int row = static_cast<int>(index / o.n), col = static_cast<int>(index % o.n);
        double sum = 0;
        for (int k = 0; k < o.k; ++k)
            sum += double(input_value(std::size_t(row) * o.k + k, 17)) *
                   input_value(std::size_t(col) * o.k + k, 73);
        BF16 actual;
        CUDA_CHECK(cudaMemcpyAsync(&actual, reference + index, sizeof(actual), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        float expected = float(BF16(float(sum)));
        if (!std::isfinite(float(actual)) ||
            std::abs(float(actual) - expected) > absolute_tolerance + relative_tolerance * std::abs(expected))
            throw std::runtime_error("cuBLAS reference failed CPU check at (" + std::to_string(row) +
                                     "," + std::to_string(col) + ")");
    }
    std::cout << "Reference: 128 CPU dot-product checks passed; all candidates check every output element.\n";
}

struct LtProblem {
    cublasLtMatmulDesc_t operation{};
    cublasLtMatrixLayout_t a{}, b{}, d{};
    cublasLtMatmulPreference_t preference{};
    explicit LtProblem(BenchmarkOptions const& o) {
        BLAS_CHECK(cublasLtMatmulDescCreate(&operation, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t trans_a = CUBLAS_OP_T, trans_b = CUBLAS_OP_N;
        BLAS_CHECK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)));
        BLAS_CHECK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)));
        BLAS_CHECK(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, o.k, o.n, o.k));
        BLAS_CHECK(cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, o.k, o.m, o.k));
        BLAS_CHECK(cublasLtMatrixLayoutCreate(&d, CUDA_R_16BF, o.n, o.m, o.n));
        BLAS_CHECK(cublasLtMatmulPreferenceCreate(&preference));
        BLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(preference,
            CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &o.workspace_bytes, sizeof(o.workspace_bytes)));
        // Exclude split-K reductions through BF16 intermediates. NONE (no
        // split-K) is always eligible; split-K scratch must use compute type.
        std::uint32_t reduction_mask = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
        BLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(preference,
            CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &reduction_mask, sizeof(reduction_mask)));
    }
    ~LtProblem() {
        cublasLtMatmulPreferenceDestroy(preference);
        cublasLtMatrixLayoutDestroy(d); cublasLtMatrixLayoutDestroy(b); cublasLtMatrixLayoutDestroy(a);
        cublasLtMatmulDescDestroy(operation);
    }
};

int algo_attribute(cublasLtMatmulAlgo_t const& algo, cublasLtMatmulAlgoConfigAttributes_t key) {
    int value = -1;
    std::size_t written = 0;
    BLAS_CHECK(cublasLtMatmulAlgoConfigGetAttribute(&algo, key, &value, sizeof(value), &written));
    return value;
}

void sweep_cublas(Benchmark& bench, Blas const& blas, BF16 const* a, BF16 const* b,
                  void* workspace) {
    auto const& o = bench.o;
    bench.candidate("cuBLAS", "GemmEx-default-tensor-op", 1, o.workspace_bytes,
                    [&] { launch_check(baseline(blas, o, a, b, bench.output)); });
    LtProblem problem(o);
    std::vector<cublasLtMatmulHeuristicResult_t> heuristics(o.lt_algorithms);
    int returned = 0;
    auto status = cublasLtMatmulAlgoGetHeuristic(blas.lt, problem.operation, problem.a, problem.b,
        problem.d, problem.d, problem.preference, o.lt_algorithms, heuristics.data(), &returned);
    if (status == CUBLAS_STATUS_NOT_SUPPORTED) returned = 0;
    else BLAS_CHECK(status);
    std::cout << "cuBLASLt returned " << returned << " heuristic configurations.\n";
    for (int i = 0; i < returned; ++i) {
        auto const& h = heuristics[i];
        if (h.state != CUBLAS_STATUS_SUCCESS || h.workspaceSize > o.workspace_bytes) continue;
        auto attr = [&](cublasLtMatmulAlgoConfigAttributes_t key) { return algo_attribute(h.algo, key); };
        std::ostringstream name;
        name << "algo=" << attr(CUBLASLT_ALGO_CONFIG_ID)
             << "/tile=" << attr(CUBLASLT_ALGO_CONFIG_TILE_ID)
             << "/stages=" << attr(CUBLASLT_ALGO_CONFIG_STAGES_ID)
             << "/swizzle=" << attr(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING)
             << "/reduction=" << attr(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME);
        int slices = std::max(1, attr(CUBLASLT_ALGO_CONFIG_SPLITK_NUM));
        float alpha = 1, beta = 0;
        bench.candidate("cuBLASLt", name.str(), slices, h.workspaceSize, [&] {
            launch_check(cublasLtMatmul(blas.lt, problem.operation, &alpha, b, problem.a, a, problem.b,
                &beta, bench.output, problem.d, bench.output, problem.d, &h.algo,
                workspace, o.workspace_bytes, bench.stream));
        });
    }
}

// SM80-style BF16 mma.sync + cp.async instructions execute natively on SM120.
// ArchTag selects this CUTLASS implementation; nvcc still builds an SM120
// binary. SM90 WGMMA and datacenter Blackwell SM100 kernels are incompatible
// with the RTX PRO 6000. No Hopper/SM100 kernel is used here.
template <class Output, int TM, int TN, int TK, int WM, int WN, int Stages>
using CutlassGemm = cutlass::gemm::device::GemmBatched<
    BF16, cutlass::layout::RowMajor,
    BF16, cutlass::layout::ColumnMajor,
    Output, cutlass::layout::RowMajor,
    float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<TM, TN, TK>,
    cutlass::gemm::GemmShape<WM, WN, TK>,
    cutlass::gemm::GemmShape<16, 8, 16>,
    cutlass::epilogue::thread::LinearCombination<Output, 128 / cutlass::sizeof_bits<Output>::value, float, float>,
    cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle,
    Stages, 8, 8>;

template <int TM, int TN, int TK, int WM, int WN, int Stages>
void sweep_cutlass_config(Benchmark& bench, BF16 const* a, BF16 const* b,
                          void* workspace, std::size_t shared_memory_limit) {
    auto const& o = bench.o;
    using Direct = CutlassGemm<BF16, TM, TN, TK, WM, WN, Stages>;
    using Partial = CutlassGemm<float, TM, TN, TK, WM, WN, Stages>;
    std::string name = "tile=" + std::to_string(TM) + "x" + std::to_string(TN) + "x" + std::to_string(TK) +
        "/warp=" + std::to_string(WM) + "x" + std::to_string(WN) + "x" + std::to_string(TK) +
        "/stages=" + std::to_string(Stages);
    std::int64_t count = std::int64_t(o.m) * o.n;
    for (int slices : o.split_k) {
        std::size_t bytes = 0;
        try {
            if (o.k % slices || (o.k / slices) % 8)
                throw Unsupported("K/split must be a multiple of 8");
            if (slices == 1) {
                if (sizeof(typename Direct::GemmKernel::SharedStorage) > shared_memory_limit)
                    throw Unsupported("shared memory exceeds device limit");
                Direct gemm;
                typename Direct::Arguments args(
                    {o.m, o.n, o.k}, {a, o.k}, 0, {b, o.k}, 0,
                    {bench.output, o.n}, count, {bench.output, o.n}, count, {1.0f, 0.0f}, 1);
                cutlass_check(Direct::can_implement(args));
                if (Direct::get_workspace_size(args)) throw Unsupported("unexpected batched GEMM workspace");
                cutlass_check(gemm.initialize(args, nullptr, bench.stream));
                bench.candidate("CUTLASS", name, slices, 0, [&] { cutlass_check(gemm(bench.stream)); });
            } else {
                if (sizeof(typename Partial::GemmKernel::SharedStorage) > shared_memory_limit)
                    throw Unsupported("shared memory exceeds device limit");
                bytes = checked_product(checked_product(std::size_t(count), slices), sizeof(float));
                if (bytes > o.workspace_bytes) throw Unsupported("FP32 split-K partials exceed workspace limit");
                auto partial = static_cast<float*>(workspace);
                int slice_k = o.k / slices;
                Partial gemm;
                // Every batch reads a disjoint K segment, retaining the full K
                // leading dimensions, and writes a separate FP32 MxN matrix.
                typename Partial::Arguments args(
                    {o.m, o.n, slice_k}, {a, o.k}, slice_k, {b, o.k}, slice_k,
                    {partial, o.n}, count, {partial, o.n}, count, {1.0f, 0.0f}, slices);
                cutlass_check(Partial::can_implement(args));
                if (Partial::get_workspace_size(args)) throw Unsupported("unexpected batched GEMM workspace");
                cutlass_check(gemm.initialize(args, nullptr, bench.stream));
                bench.candidate("CUTLASS", name, slices, bytes, [&] {
                    cutlass_check(gemm(bench.stream));
                    reduce_split_k<<<grid_size(count), 256, 0, bench.stream>>>(partial, bench.output, count, slices);
                    CUDA_CHECK(cudaGetLastError());
                });
            }
        } catch (Unsupported const& e) {
            ++bench.rejected;
            std::cout << "SKIP CUTLASS " << name << " split=" << slices << ": " << e.what() << '\n';
        }
    }
}

void sweep_cutlass(Benchmark& bench, BF16 const* a, BF16 const* b,
                   void* workspace, std::size_t shared_memory_limit) {
#define SWEEP(TM, TN, TK, WM, WN, STAGES) \
    sweep_cutlass_config<TM, TN, TK, WM, WN, STAGES>(bench, a, b, workspace, shared_memory_limit)
    SWEEP(32, 64, 32, 32, 32, 2);
    SWEEP(32, 64, 32, 32, 32, 3);
    SWEEP(32, 128, 32, 32, 64, 2);
    SWEEP(32, 128, 32, 32, 64, 3);
    SWEEP(64, 64, 32, 32, 32, 2);
    SWEEP(64, 64, 32, 32, 32, 3);
    SWEEP(64, 128, 32, 32, 64, 2);
    SWEEP(64, 128, 32, 32, 64, 3);
    SWEEP(64, 256, 32, 32, 64, 2);
    SWEEP(64, 256, 32, 32, 64, 3);
    SWEEP(64, 128, 64, 32, 64, 2);
    SWEEP(64, 128, 64, 32, 64, 3);
    SWEEP(64, 256, 64, 32, 64, 2);
    SWEEP(128, 64, 32, 64, 32, 2);
    SWEEP(128, 64, 32, 64, 32, 3);
    SWEEP(128, 128, 32, 64, 64, 2);
    SWEEP(128, 128, 32, 64, 64, 3);
    SWEEP(128, 256, 32, 64, 64, 2);
#undef SWEEP
}

int main(int argc, char** argv) {
    try {
        auto o = parse_options(argc, argv);
        if (o.help) { std::cout << benchmark_usage(); return 0; }
        CUDA_CHECK(cudaSetDevice(o.device));
        cudaDeviceProp props{};
        CUDA_CHECK(cudaGetDeviceProperties(&props, o.device));
        if (props.major != 12 || props.minor != 0)
            throw std::runtime_error("this binary targets SM120 (RTX PRO 6000 Blackwell); selected device is SM" +
                                     std::to_string(props.major) + std::to_string(props.minor));
        int runtime = 0, driver = 0;
        CUDA_CHECK(cudaRuntimeGetVersion(&runtime)); CUDA_CHECK(cudaDriverGetVersion(&driver));
        std::cout << "GPU: " << props.name << " (SM" << props.major << props.minor << ", "
                  << props.multiProcessorCount << " SMs), CUDA runtime=" << runtime << " driver=" << driver << '\n'
                  << "M=" << o.m << " N=" << o.n << " K=" << o.k
                  << ", BF16 inputs/output, FP32 accumulation; alpha=1 beta=0\n"
                  << "CUDA graphs: " << o.iterations << " individually timed GEMMs/replay, median of " << o.trials
                  << " per-replay means; workspace limit=" << o.workspace_bytes << " bytes\n"
                  << "CUTLASS parallel split-K includes FP32 partial writes and BF16 reduction in timing.\n";
        Stream stream;
        L2Flusher flusher(o.flush_l2, props.l2CacheSize, stream.value);
        std::cout << "L2 cache=" << props.l2CacheSize << " bytes; eviction buffer=" << flusher.bytes << " bytes; "
                  << (o.flush_l2 ? "flush before every GEMM (excluded from timing)"
                                 : "flushing disabled; reused inputs and steady-state cache") << '\n';
        DeviceBuffer<BF16> a(std::size_t(o.m) * o.k), b(std::size_t(o.k) * o.n);
        DeviceBuffer<BF16> d(std::size_t(o.m) * o.n), reference(std::size_t(o.m) * o.n);
        DeviceBuffer<std::uint8_t> workspace(o.workspace_bytes);
        Blas blas(stream.value, workspace.ptr, o.workspace_bytes);
        int blas_version = 0;
        BLAS_CHECK(cublasGetVersion(blas.handle, &blas_version));
        std::cout << "cuBLAS version=" << blas_version << '\n';
        initialize<<<grid_size(std::size_t(o.m) * o.k), 256, 0, stream.value>>>(a.ptr, std::size_t(o.m) * o.k, 17);
        CUDA_CHECK(cudaGetLastError());
        initialize<<<grid_size(std::size_t(o.k) * o.n), 256, 0, stream.value>>>(b.ptr, std::size_t(o.k) * o.n, 73);
        CUDA_CHECK(cudaGetLastError());
        BLAS_CHECK(baseline(blas, o, a.ptr, b.ptr, reference.ptr));
        check_cpu_reference(o, reference.ptr, stream.value);
        Benchmark bench(o, stream.value, reference.ptr, d.ptr, flusher);
        if (o.backend != "cutlass") sweep_cublas(bench, blas, a.ptr, b.ptr, workspace.ptr);
        if (o.backend != "cublas")
            sweep_cutlass(bench, a.ptr, b.ptr, workspace.ptr, props.sharedMemPerBlockOptin);
        bench.summary();
        return 0;
    } catch (std::exception const& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
