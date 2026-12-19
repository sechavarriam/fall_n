// mat::Plasticity integrates the three-dimensional space and uniaxial stress. A plane space is
// rejected: plane strain needs the out-of-plane stress and plane stress a non-radial return,
// and its three Voigt components carry neither.

#include <fall_n/mat/ConstitutiveSpace.hh>
#include <fall_n/mat/Plasticity.hh>

static_assert(sizeof(fall_n::mat::J2Plasticity<fall_n::mat::Plane2D>) > 0);
