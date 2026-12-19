// The fourth parameter of elem::Shell is the kinematic formulation and the assembly policy
// comes after it. An assembly policy in the formulation slot does not model
// kin::shell::Formulation.

#include <fall_n/elem/Shell.hh>
#include <fall_n/elem/detail/AssemblyPolicy.hh>
#include <fall_n/kin.hh>
#include <fall_n/mat/ConstitutiveSpace.hh>

using Rejected = fall_n::elem::Shell<4, fall_n::mat::Shell3D, fall_n::kin::shell::MITC4Shear,
                                     assembly::DirectAssembly>;

static_assert(sizeof(Rejected) > 0);
