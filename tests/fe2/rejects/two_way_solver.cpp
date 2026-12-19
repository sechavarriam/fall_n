// The two-way coupling of fe2::Analysis leaves the macro steps as trial states and commits them
// itself, so step() needs a macro solver that models solve::TrialControllable. The mode is
// chosen at run time, so any use of step() checks it.

#include <fall_n/fe2/AffineLocal.hh>
#include <fall_n/fe2/Analysis.hh>

#include "harness.hh"

namespace probe = fall_n_test::fe2_rejects;

using Rejected = fall_n::fe2::Analysis<probe::MacroSolver, probe::Bridge, fall_n::fe2::AffineLocal>;

[[maybe_unused]] constexpr auto step = &Rejected::step;
