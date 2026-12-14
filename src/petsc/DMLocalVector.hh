#ifndef FALL_N_PETSC_DM_LOCAL_VECTOR_HH
#define FALL_N_PETSC_DM_LOCAL_VECTOR_HH

// ═══════════════════════════════════════════════════════════════════════
//  DMLocalVector — a local work vector borrowed from a DM for one scope.
//
//  DMGetLocalVector lends a vector that must go back through
//  DMRestoreLocalVector; a DM destroyed with a vector still out reports an
//  error, and each vector not returned is a new allocation. The borrow is
//  returned when the scope ends, also when an exception leaves it (a trial
//  state outside a material's domain, which the solver survives).
// ═══════════════════════════════════════════════════════════════════════

#include <petscdm.h>

#include "check.hh"

namespace fall_n::petsc {

class DMLocalVector {
    DM  dm_{nullptr};
    Vec v_{nullptr};

public:
    explicit DMLocalVector(DM dm) : dm_(dm) {
        FALL_N_PETSC_CHECK(DMGetLocalVector(dm_, &v_));
    }
    ~DMLocalVector() {
        if (v_) DMRestoreLocalVector(dm_, &v_);
    }

    DMLocalVector(const DMLocalVector&)            = delete;
    DMLocalVector& operator=(const DMLocalVector&) = delete;

    /// The borrowed vector (non-owning view).
    [[nodiscard]] Vec get() const noexcept { return v_; }
    operator Vec() const noexcept { return v_; }
};

}  // namespace fall_n::petsc

#endif // FALL_N_PETSC_DM_LOCAL_VECTOR_HH
