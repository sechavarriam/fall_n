// fe2::Analysis runs the local models concurrently under OpenMPExecutor, and PETSc is not
// thread safe, so it accepts that executor only for a local model type that declares
// thread_safe_local. UndeclaredLocal does not.

#include <fall_n/fe2/Analysis.hh>
#include <fall_n/fe2/Executor.hh>

#include "harness.hh"

namespace probe = fall_n_test::fe2_rejects;

using Rejected = fall_n::fe2::Analysis<probe::TrialMacroSolver, probe::Bridge,
                                       probe::UndeclaredLocal, fall_n::fe2::OpenMPExecutor>;

static_assert(sizeof(Rejected) > 0);
