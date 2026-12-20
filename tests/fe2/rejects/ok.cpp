// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Positive control of fe2::Analysis: OpenMPExecutor with AffineLocal, which declares
// thread_safe_local; the default SerialExecutor with a local model that does not; and step()
// with a macro solver that models solve::TrialControllable, as every analysis requires.

#include <fall_n/fe2/AffineLocal.hh>
#include <fall_n/fe2/Analysis.hh>
#include <fall_n/fe2/Executor.hh>

#include "harness.hh"

namespace harness = fall_n_test;

using Parallel = fall_n::fe2::Analysis<harness::TrialMacroSolver,
                                       harness::Bridge,
                                       fall_n::fe2::AffineLocal,
                                       fall_n::fe2::OpenMPExecutor>;
using Serial =
    fall_n::fe2::Analysis<harness::TrialMacroSolver, harness::Bridge, harness::UndeclaredLocal>;
using TwoWay =
    fall_n::fe2::Analysis<harness::TrialMacroSolver, harness::Bridge, fall_n::fe2::AffineLocal>;

static_assert(sizeof(Parallel) > 0);
static_assert(sizeof(Serial) > 0);

[[maybe_unused]] constexpr auto step = &TwoWay::step;
