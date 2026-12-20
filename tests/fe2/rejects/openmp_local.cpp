// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// fe2::Analysis runs the local models concurrently under OpenMPExecutor, and PETSc is not
// thread safe, so it accepts that executor only for a local model type that declares
// thread_safe_local. UndeclaredLocal does not.

#include <fall_n/fe2/Analysis.hh>
#include <fall_n/fe2/Executor.hh>

#include "harness.hh"

namespace harness = fall_n_test;

using Rejected = fall_n::fe2::Analysis<harness::TrialMacroSolver,
                                       harness::Bridge,
                                       harness::UndeclaredLocal,
                                       fall_n::fe2::OpenMPExecutor>;

static_assert(sizeof(Rejected) > 0);
