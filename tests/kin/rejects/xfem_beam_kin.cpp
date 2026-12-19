// xfem::Continuum accepts only the continuum formulations for which the shifted-Heaviside
// kinematics exist (xfem::Formulation, which refines kin::Formulation).
// kin::beam::SmallRotation is a beam formulation and models neither.

#include <fall_n/kin.hh>
#include <fall_n/mat/ConstitutiveSpace.hh>
#include <fall_n/xfem/Continuum.hh>

using Rejected = fall_n::xfem::Continuum<fall_n::mat::Solid3D, fall_n::kin::beam::SmallRotation>;

static_assert(sizeof(Rejected) > 0);
