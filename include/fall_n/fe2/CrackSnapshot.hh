// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Cracks of one local model of a two-scale site at one step, fe2::CrackSnapshot: the crack
/// records of its points (mat::CrackRecord) and their summary (mat::CrackReport).

#include <vector>

#include <fall_n/mat/CrackRecord.hh>

namespace fall_n::fe2 {

/// Cracks of one local model of a two-scale (FE²) site at one step.
struct CrackSnapshot {
    /// Per-point crack records; empty when the collector does not retain the detail.
    std::vector<mat::CrackRecord> cracks{};
    /// Summary over the points of the local model.
    mat::CrackReport report{};
};

} // namespace fall_n::fe2
