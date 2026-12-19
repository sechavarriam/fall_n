// The two-way coupling of fe2::Analysis leaves the macro steps as trial states and commits them
// itself. The mode is chosen at run time, so the class requires a macro solver that models
// solve::TrialControllable in every mode, and naming the analysis of one that does not fails.

#include <fall_n/fe2/AffineLocal.hh>
#include <fall_n/fe2/Analysis.hh>

#include "harness.hh"

namespace probe = fall_n_test::fe2_rejects;

using Rejected = fall_n::fe2::Analysis<probe::MacroSolver, probe::Bridge, fall_n::fe2::AffineLocal>;

static_assert(sizeof(Rejected) > 0);
