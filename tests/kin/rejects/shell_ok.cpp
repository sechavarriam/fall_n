// Positive control of the shell family: the MITC shells compile with kin::shell::SmallRotation,
// MITC4 with the corotational implementation kin::shell::detail::Corotational, and elem::Shell
// with an assembly policy in its own slot after the formulation.

#include <fall_n/FiniteElement.hh>
#include <fall_n/elem/Shell.hh>
#include <fall_n/elem/detail/AssemblyPolicy.hh>
#include <fall_n/kin.hh>
#include <fall_n/mat/ConstitutiveSpace.hh>

namespace {

namespace shell = fall_n::kin::shell;
using fall_n::mat::Shell3D;

}  // namespace

static_assert(fall_n::FiniteElement<fall_n::elem::MITC4<Shell3D, shell::SmallRotation>>);
static_assert(fall_n::FiniteElement<fall_n::elem::MITC9<Shell3D, shell::SmallRotation>>);
static_assert(fall_n::FiniteElement<fall_n::elem::MITC16<Shell3D, shell::SmallRotation>>);
static_assert(fall_n::FiniteElement<fall_n::elem::MITC4<Shell3D, shell::detail::Corotational>>);
static_assert(fall_n::FiniteElement<fall_n::elem::Shell<4, Shell3D, shell::MITC4Shear,
                                                        shell::SmallRotation,
                                                        assembly::DirectAssembly>>);
