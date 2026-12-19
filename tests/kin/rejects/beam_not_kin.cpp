// The third parameter of elem::Beam is the kinematic formulation. A type without the members of
// a beam formulation in that slot does not model kin::beam::Formulation.

#include <fall_n/elem/Beam.hh>
#include <fall_n/mat/ConstitutiveSpace.hh>

namespace {

struct NotAFormulation {};

}  // namespace

using Rejected = fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3, NotAFormulation>;

static_assert(sizeof(Rejected) > 0);
