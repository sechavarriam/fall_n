// elem::Shell accepts only the formulations that the shell_2d family supports
// (kin::FamilyNormativelySupportedKinematicPolicy). kin::beam::Corotational has the two flags of
// kin::shell::Formulation but is a beam formulation, registered for no shell.

#include <fall_n/elem/Shell.hh>
#include <fall_n/kin.hh>
#include <fall_n/mat/ConstitutiveSpace.hh>

using Rejected = fall_n::elem::MITC4<fall_n::mat::Shell3D, fall_n::kin::beam::Corotational>;

static_assert(sizeof(Rejected) > 0);
