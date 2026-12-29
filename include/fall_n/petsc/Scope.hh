// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// petsc::Scope, which part of a model on several ranks a reading covers.

#include <array>
#include <cstdint>

#include <fall_n/util/Label.hh>

namespace fall_n::petsc {

/// Part of a model on several ranks that a reading covers. On one rank both are the same.
enum class Scope : std::uint8_t {
    /// The whole model. Every rank of its communicator makes the call and receives the same
    /// value; a rank that does not make it leaves the others waiting.
    all_ranks,
    /// The part of the calling rank. Nothing is communicated, and to read a node that the rank
    /// does not have is a usage error.
    this_rank
};

/// Label table of Scope. Found by argument-dependent lookup (util::Labelled).
[[nodiscard]] constexpr std::array<util::Label<Scope>, 2> labels(Scope) noexcept
{
    return {{{Scope::all_ranks, "all_ranks"}, {Scope::this_rank, "this_rank"}}};
}
static_assert(util::is_complete(labels(Scope{})));

} // namespace fall_n::petsc
