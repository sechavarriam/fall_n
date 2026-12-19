// Positive control of fe2::Analysis: OpenMPExecutor with AffineLocal, which declares
// thread_safe_local; the default SerialExecutor with a local model that does not; and step()
// with a macro solver that models solve::TrialControllable, as every analysis requires.

#include <fall_n/fe2/AffineLocal.hh>
#include <fall_n/fe2/Analysis.hh>
#include <fall_n/fe2/Executor.hh>

#include "harness.hh"

namespace probe = fall_n_test::fe2_rejects;

using Parallel = fall_n::fe2::Analysis<probe::TrialMacroSolver, probe::Bridge,
                                       fall_n::fe2::AffineLocal, fall_n::fe2::OpenMPExecutor>;
using Serial = fall_n::fe2::Analysis<probe::TrialMacroSolver, probe::Bridge,
                                     probe::UndeclaredLocal>;
using TwoWay = fall_n::fe2::Analysis<probe::TrialMacroSolver, probe::Bridge,
                                     fall_n::fe2::AffineLocal>;

static_assert(sizeof(Parallel) > 0);
static_assert(sizeof(Serial) > 0);

[[maybe_unused]] constexpr auto step = &TwoWay::step;
