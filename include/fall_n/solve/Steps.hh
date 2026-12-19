#pragma once

/// \file
/// Requested steps solve::Steps of an incremental solve of NonlinearAnalysis.

namespace fall_n::solve {

/// Requested steps of an incremental solve from p = 0 to p = 1.
///
/// The fields follow the order of use: the number of requested steps, then the bisection levels
/// that a failed sub-increment may use, for example Steps{.count = 20, .max_bisections = 6}.
struct Steps {
    /// Number of requested steps, positive [-]; 1 by default, a single step to p = 1.
    int count{1};
    /// Bisection levels allowed per sub-increment [-]; 4 by default. A failed sub-increment is
    /// split into halves, recursively, at most this many times.
    int max_bisections{4};

    /// Memberwise equality.
    [[nodiscard]] constexpr bool operator==(const Steps&) const = default;
};

}  // namespace fall_n::solve
