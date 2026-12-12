// Smoke run of a small timed kernel that shows the benchmark harness builds and runs.

#include "doctest.h"

#include <chrono>
#include <cstddef>
#include <vector>

namespace {

// Dot-product loop large enough to be timed and small enough to stay cheap under ctest.
double smoke_kernel(std::size_t n_iters, std::size_t vec_size) {
    std::vector<double> a(vec_size, 1.0);
    std::vector<double> b(vec_size, 2.0);
    double acc = 0.0;
    for (std::size_t i = 0; i < n_iters; ++i) {
        for (std::size_t j = 0; j < vec_size; ++j) {
            acc += a[j] * b[j];
        }
        // perturb so the optimiser cannot fold the loop
        a[i % vec_size] += 1e-12;
    }
    return acc;
}

}  // namespace

TEST_CASE("smoke kernel runs and reports its timing") {
    constexpr std::size_t n_iters  = 1'000;
    constexpr std::size_t vec_size = 1'024;

    const auto t0 = std::chrono::steady_clock::now();
    const double result = smoke_kernel(n_iters, vec_size);
    const auto t1 = std::chrono::steady_clock::now();
    const auto elapsed_us =
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();

    MESSAGE("smoke_kernel result = " << result << ", elapsed_us = " << elapsed_us
            << ", iters = " << n_iters << ", vec_size = " << vec_size);
}
