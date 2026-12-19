// Positive control of the beam family: elem::Beam compiles with the two beam formulations, in 2D
// and 3D, and with an assembly policy in its own slot after the formulation.

#include <fall_n/FiniteElement.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/detail/AssemblyPolicy.hh>
#include <fall_n/kin.hh>
#include <fall_n/mat/ConstitutiveSpace.hh>

namespace {

namespace beam = fall_n::kin::beam;
using fall_n::elem::Beam;
using fall_n::mat::Timoshenko2D;
using fall_n::mat::Timoshenko3D;

}  // namespace

static_assert(fall_n::FiniteElement<Beam<Timoshenko3D, 3, beam::SmallRotation>>);
static_assert(fall_n::FiniteElement<Beam<Timoshenko3D, 3, beam::Corotational>>);
static_assert(fall_n::FiniteElement<Beam<Timoshenko2D, 2, beam::SmallRotation>>);
static_assert(fall_n::FiniteElement<Beam<Timoshenko2D, 2, beam::Corotational>>);
static_assert(fall_n::FiniteElement<
              Beam<Timoshenko3D, 3, beam::SmallRotation, assembly::CondensedAssembly>>);
