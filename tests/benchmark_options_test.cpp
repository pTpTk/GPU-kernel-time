#include "benchmark_options.hpp"

#include <cassert>
#include <fstream>
#include <iostream>
#include <iterator>

BenchmarkOptions parse(std::initializer_list<char const*> values) {
    std::vector<std::string> storage;
    for (auto value : values) storage.emplace_back(value);
    std::vector<char*> argv;
    for (auto& value : storage) argv.push_back(value.data());
    return parse_options(static_cast<int>(argv.size()), argv.data());
}

int main() {
    auto defaults = parse({"bench"});
    assert(defaults.m == 64 && defaults.n == 16384 && defaults.k == 4096);
    assert(defaults.flush_l2);
    // Protect the promised correspondence with the existing estimator.
    std::ifstream source("main.cpp");
    assert(source);
    std::string estimator((std::istreambuf_iterator<char>(source)), {});
    for (auto dimension : {std::pair<char, int>{'M', defaults.m}, {'N', defaults.n}, {'K', defaults.k}})
        assert(estimator.find(std::string("constexpr int ") + dimension.first + " = " +
                              std::to_string(dimension.second) + ";") != std::string::npos);

    auto custom = parse({"bench", "--m", "40", "--n", "72", "--k", "120",
                         "--backend", "cutlass", "--split-k", "5,1,3,3",
                         "--workspace-mib", "0", "--device", "2", "--csv", "results.csv",
                         "--iterations", "2", "--trials", "1", "--warmup", "1", "--lt-algorithms", "4",
                         "--flush-l2", "0"});
    assert(custom.m == 40 && custom.n == 72 && custom.k == 120);
    assert(custom.backend == "cutlass" && custom.workspace_bytes == 0 && custom.device == 2);
    assert((custom.split_k == std::vector<int>{1, 3, 5}));
    assert(custom.csv == "results.csv" && custom.iterations == 2 && custom.trials == 1);
    assert(custom.warmup == 1 && custom.lt_algorithms == 4);
    assert(!custom.flush_l2);
    assert(parse({"bench", "--flush-l2", "1"}).flush_l2);
    assert(parse({"bench", "--help"}).help);

    for (auto values : {
            std::initializer_list<char const*>{"bench", "--m", "0"},
            {"bench", "--m", "7"}, {"bench", "--n", "-8"},
            {"bench", "--k", "8oops"}, {"bench", "--m", "999999999999999999999"},
            {"bench", "--k"}, {"bench", "--unknown", "1"},
            {"bench", "--split-k", "1,"}, {"bench", "--split-k", ""},
            {"bench", "--split-k", "0"}, {"bench", "--split-k", "65536"},
            {"bench", "--workspace-mib", "-1"}, {"bench", "--backend", "bogus"},
            {"bench", "--iterations", "0"}, {"bench", "--trials", "0"},
            {"bench", "--flush-l2", "2"}, {"bench", "--flush-l2", "-1"},
            {"bench", "--lt-algorithms", "4097"}}) {
        bool rejected = false;
        try { parse(values); } catch (std::invalid_argument const&) { rejected = true; }
        assert(rejected);
    }
    assert(checked_product(0, std::numeric_limits<std::size_t>::max()) == 0);
    bool overflow = false;
    try { checked_product(std::numeric_limits<std::size_t>::max(), 2); }
    catch (std::invalid_argument const&) { overflow = true; }
    assert(overflow);
    std::cout << "benchmark option checks passed\n";
}
