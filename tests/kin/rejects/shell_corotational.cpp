// kin::shell::Corotational is kept out of the public surface (known limitation T2): its tension
// stiffness does not have the units of the element tangent. The tag passes the family
// constraint of elem::Shell so that the static_assert that names the limitation is the
// diagnostic.

#include <fall_n/elem/Shell.hh>
#include <fall_n/kin.hh>
#include <fall_n/mat/ConstitutiveSpace.hh>

using Rejected = fall_n::elem::MITC4<fall_n::mat::Shell3D, fall_n::kin::shell::Corotational>;

static_assert(sizeof(Rejected) > 0);
