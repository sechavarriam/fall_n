// The third parameter of elem::Beam is the kinematic formulation and the assembly policy comes
// after it. An assembly policy in the formulation slot does not model kin::beam::Formulation.

#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/detail/AssemblyPolicy.hh>
#include <fall_n/mat/ConstitutiveSpace.hh>

using Rejected = fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3, assembly::CondensedAssembly>;

static_assert(sizeof(Rejected) > 0);
