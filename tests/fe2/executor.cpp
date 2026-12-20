// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Unit tests for the micro-problem executors and the coupling communicator defaults.

#include <atomic>
#include <vector>

#include "doctest.h"

#include <fall_n/fe2/Executor.hh>

namespace {

using namespace fall_n;

template <typename ExecutorType>
std::vector<int> visit_counts(const ExecutorType& executor, std::size_t n)
{
    std::vector<std::atomic<int>> counts(n);
    for (auto& count : counts) {
        count.store(0);
    }

    executor.for_each(n,
                      [&](std::size_t i) { counts.at(i).fetch_add(1, std::memory_order_relaxed); });

    std::vector<int> out(n, 0);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = counts[i].load(std::memory_order_relaxed);
    }
    return out;
}

} // namespace

TEST_CASE("serial executor visits each index once")
{
    const auto counts = visit_counts(fe2::SerialExecutor{}, 32);
    bool all_once = true;
    for (const int count : counts) {
        all_once = all_once && (count == 1);
    }

    CHECK(all_once);
}

TEST_CASE("OpenMP executor matches the serial schedule")
{
    const auto serial_counts = visit_counts(fe2::SerialExecutor{}, 128);
    const auto omp_counts = visit_counts(fe2::OpenMPExecutor{4}, 128);

    CHECK(omp_counts == serial_counts);
    // The configured thread count is kept.
    CHECK(fe2::OpenMPExecutor{4}.num_threads() == 4);
}

TEST_CASE("coupling communicators have explicit defaults")
{
    fall_n::fe2::Communicators comms;
    CHECK(comms.macro_comm == MPI_COMM_WORLD);
    CHECK(comms.micro_comm == MPI_COMM_WORLD);
    CHECK(comms.shared_memory);
}
