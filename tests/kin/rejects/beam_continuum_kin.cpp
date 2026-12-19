// elem::Beam accepts only the formulations that the beam_1d family supports
// (kin::FamilyNormativelySupportedKinematicPolicy). kin::TotalLagrangian has the two flags of
// kin::beam::Formulation but is a continuum formulation, registered for no beam.

#include <fall_n/elem/Beam.hh>
#include <fall_n/kin.hh>
#include <fall_n/mat/ConstitutiveSpace.hh>

using Rejected = fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3, fall_n::kin::TotalLagrangian>;

static_assert(sizeof(Rejected) > 0);
