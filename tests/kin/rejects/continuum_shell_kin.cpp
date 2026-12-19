// elem::Continuum accepts only the formulations registered with a run-time path for the
// continuum_solid_3d family (kin::FamilyRuntimeKinematicPolicy). A shell formulation is not
// registered for that family.

#include <fall_n/elem/Continuum.hh>
#include <fall_n/kin.hh>
#include <fall_n/mat/ConstitutiveSpace.hh>

using Rejected = fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::shell::SmallRotation>;

static_assert(sizeof(Rejected) > 0);
