#pragma once

#include <algorithm>
#include <climits>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// These defaults match M, N, K in main.cpp. The estimator counts one byte
// per element; the BF16 benchmark transfers two bytes per element.
struct BenchmarkOptions {
    int m = 64, n = 16384, k = 4096;
    int device = 0, warmup = 5, iterations = 50, trials = 5;
    int lt_algorithms = 64;
    std::size_t workspace_bytes = std::size_t(256) << 20;
    std::vector<int> split_k{1, 2, 4, 8, 16};
    std::string backend = "all", csv;
    bool flush_l2 = true, help = false;
};

inline int parse_integer(std::string const& value, std::string const& name,
                         int minimum = 1, int maximum = INT_MAX) {
    std::size_t consumed = 0;
    long long parsed;
    try {
        parsed = std::stoll(value, &consumed);
    } catch (std::exception const&) {
        throw std::invalid_argument(name + ": expected an integer");
    }
    if (consumed != value.size() || parsed < minimum || parsed > maximum)
        throw std::invalid_argument(name + ": integer out of range");
    return static_cast<int>(parsed);
}

inline std::size_t checked_product(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b)
        throw std::invalid_argument("matrix/workspace size overflows size_t");
    return a * b;
}

inline BenchmarkOptions parse_options(int argc, char** argv) {
    BenchmarkOptions o;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (key == "--help" || key == "-h") {
            o.help = true;
            continue;
        }
        if (i + 1 == argc) throw std::invalid_argument("missing value for " + key);
        std::string value = argv[++i];
        if (key == "--m") o.m = parse_integer(value, key);
        else if (key == "--n") o.n = parse_integer(value, key);
        else if (key == "--k") o.k = parse_integer(value, key);
        else if (key == "--device") o.device = parse_integer(value, key, 0);
        else if (key == "--warmup") o.warmup = parse_integer(value, key, 1);
        else if (key == "--iterations") o.iterations = parse_integer(value, key);
        else if (key == "--trials") o.trials = parse_integer(value, key);
        else if (key == "--lt-algorithms") o.lt_algorithms = parse_integer(value, key, 1, 4096);
        else if (key == "--flush-l2") o.flush_l2 = parse_integer(value, key, 0, 1) != 0;
        else if (key == "--workspace-mib")
            o.workspace_bytes = checked_product(parse_integer(value, key, 0), std::size_t(1) << 20);
        else if (key == "--backend") {
            if (value != "all" && value != "cublas" && value != "cutlass")
                throw std::invalid_argument("--backend must be all, cublas, or cutlass");
            o.backend = value;
        } else if (key == "--csv") {
            if (value.empty()) throw std::invalid_argument("--csv requires a path");
            o.csv = value;
        } else if (key == "--split-k") {
            o.split_k.clear();
            std::size_t begin = 0;
            do {
                auto end = value.find(',', begin);
                o.split_k.push_back(parse_integer(value.substr(begin, end - begin), key, 1, 65535));
                if (end == std::string::npos) break;
                begin = end + 1;
            } while (true);
            std::sort(o.split_k.begin(), o.split_k.end());
            o.split_k.erase(std::unique(o.split_k.begin(), o.split_k.end()), o.split_k.end());
        } else throw std::invalid_argument("unknown option " + key);
    }
    if (o.m % 8 || o.n % 8 || o.k % 8)
        throw std::invalid_argument("M, N, and K must be positive multiples of 8 (BF16 vector alignment)");
    for (auto pair : {std::pair<int, int>{o.m, o.k}, {o.k, o.n}, {o.m, o.n}})
        checked_product(checked_product(pair.first, pair.second), sizeof(float));
    return o;
}

inline char const* benchmark_usage() {
    return R"(BF16 GEMM: D[M,N] = A[M,K] * B[K,N], FP32 accumulation, alpha=1, beta=0.
Target: NVIDIA RTX PRO 6000 Blackwell (SM120); dimensions must be multiples of 8.

  --m M --n N --k K      Default: 64, 16384, 4096 (same as main.cpp)
  --backend NAME        all (default), cublas, or cutlass
  --device ID           CUDA device ordinal (default 0)
  --workspace-mib MiB   Scratch limit, allocated once (default 256; 0 allowed)
  --lt-algorithms COUNT cuBLASLt heuristic candidates (default 64)
  --split-k LIST        CUTLASS split counts (default 1,2,4,8,16)
  --warmup COUNT        Untimed calls per candidate (default 5)
  --flush-l2 0|1        Evict L2 before each GEMM, outside timing (default 1)
  --iterations COUNT    Individually timed GEMMs per CUDA graph (default 50)
  --trials COUNT        Graph replays; median of per-replay means (default 5)
  --csv PATH            Write valid configurations and timings to CSV
  --help                Show this help
)";
}
