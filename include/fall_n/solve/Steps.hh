// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Requested steps solve::Steps of an incremental solve of NonlinearAnalysis, the displacement
/// solve::Start that a run starts from, and solve::AdaptiveSteps, the adaptive increment that
/// splits each requested step.

#include <optional>

namespace fall_n::solve {

/// Displacement u at p = 0 of an incremental run of NonlinearAnalysis.
enum class Start {
    /// u = 0 on the free degrees of freedom. The default.
    zero,
    /// u of the free degrees of freedom of Model::displacement(), which an analysis writes
    /// after every accepted step, so a run continues from where the run before it stopped.
    converged
};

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

/// Adaptive increment of the incremental path of NonlinearAnalysis.
///
/// The analysis holds it as std::optional<AdaptiveSteps>, empty by default: a requested step is
/// then tried whole, with bisection only. When present, a requested step is split into
/// sub-increments of size Δp, clamped to [min_dt, max_dt]. A sub-increment that fails after
/// bisection is retried with its size times cut_factor, at most max_cuts times per requested
/// step. After a step, Δp grows by grow_factor once easy_steps easy steps have come in a row, and
/// after a hard step it becomes the size of the last sub-increment. A step is easy when its SNES
/// iterations per accepted sub-increment are at most easy_iter, and hard when they are at least
/// hard_iter or when it needed a cut or a bisection.
///
/// The fields follow the order of use: the bounds of Δp, the cut and growth factors, the cut
/// count, then the iteration thresholds and the streak, for example
/// AdaptiveSteps{.max_dt = 0.05, .max_cuts = 4}. Δp₀ below is the increment of the requested
/// steps, 1 / Steps::count, set by begin_incremental.
struct AdaptiveSteps {
    /// Smallest Δp, positive [-]; empty, the default, selects Δp₀ · 2^−(max_bisections+3), three
    /// halvings finer than bisection alone reaches, and at least 1e-12.
    std::optional<double> min_dt{};
    /// Largest Δp, positive [-]; empty, the default, selects Δp₀, or 1 before begin_incremental.
    std::optional<double> max_dt{};
    /// Factor on Δp after a failed sub-increment [-], in (0, 1); 0.5 by default.
    double cut_factor{0.5};
    /// Factor on Δp after easy_steps easy steps [-], above 1; 1.25 by default.
    double grow_factor{1.25};
    /// Cutbacks allowed per requested step [-]; 8 by default.
    int max_cuts{8};
    /// SNES iterations per sub-increment at or below which a step is easy [-]; 6 by default.
    int easy_iter{6};
    /// SNES iterations per sub-increment at or above which a step is hard [-]; 12 by default.
    int hard_iter{12};
    /// Easy steps in a row before Δp grows [-]; 2 by default, and at least 1 is used.
    int easy_steps{2};

    /// Memberwise equality.
    [[nodiscard]] constexpr bool operator==(const AdaptiveSteps&) const = default;
};

} // namespace fall_n::solve
