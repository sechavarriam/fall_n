// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Time interval solve::TimeSpan of a run of DynamicAnalysis.

#include <optional>

namespace fall_n::solve {

/// Time interval and time step of a dynamic run.
///
/// The fields follow the order of use: the final time and the step, then the initial time, for
/// example TimeSpan{.end = 10.0, .dt = 0.01}.
struct TimeSpan {
    /// Final time [T]; 0 by default.
    double end{0.0};
    /// Time step Δt > 0 [T]; 0 by default, which the caller must replace.
    double dt{0.0};
    /// Initial time [T]; empty, the default, starts from the current time of the analysis, 0
    /// before the first step.
    std::optional<double> start{};

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const TimeSpan&) const = default;
};

} // namespace fall_n::solve
