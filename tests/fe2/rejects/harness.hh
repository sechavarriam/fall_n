// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

// Macro solvers, bridge and local model for the compile checks of fe2::Analysis. The members
// are declared and not defined: the sources that include this header are compiled, never
// linked.

#include <cstddef>

#include <fall_n/fe2/AffineLocal.hh>
#include <fall_n/fe2/Coordinator.hh>
#include <fall_n/fe2/SectionResponse.hh>
#include <fall_n/solve/Steppable.hh>

namespace fall_n_test {

/// State of the macro solvers.
struct SolverCheckpoint {};

/// Macro solver that models solve::Checkpointable and not solve::TrialControllable.
struct MacroSolver {
    using checkpoint_type = SolverCheckpoint;

    bool step();
    fall_n::solve::StepVerdict step_n(int n);
    fall_n::solve::StepVerdict step_until(double target);
    [[nodiscard]] checkpoint_type checkpoint() const;
    void restore(const checkpoint_type& checkpoint);
    [[nodiscard]] double time() const noexcept;
    [[nodiscard]] int num_steps() const noexcept;
};

/// Macro solver with the trial-commit control of solve::TrialControllable.
struct TrialMacroSolver : MacroSolver {
    void set_commit_rule(fall_n::solve::CommitRule rule);
    void commit();
};

/// Bridge with the four members that fe2::Analysis calls.
struct Bridge {
    [[nodiscard]] fall_n::fe2::BeamEnds extract_ends(std::size_t element_id) const;
    [[nodiscard]] fall_n::fe2::SectionState extract(const fall_n::fe2::Site& site) const;
    void inject(const fall_n::fe2::SectionResponse& response);
    void clear(const fall_n::fe2::Site& site);
};

/// Local model that behaves as AffineLocal but does not declare thread_safe_local, which a
/// derived type does not inherit.
struct UndeclaredLocal : fall_n::fe2::AffineLocal {
    using AffineLocal::AffineLocal;
};

} // namespace fall_n_test
