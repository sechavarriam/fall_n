#ifndef INELASTIC_RELATION_HH
#define INELASTIC_RELATION_HH

/// \file
/// Short names of the J₂ composition of mat::Plasticity: J2Plasticity (von Mises,
/// linear isotropic hardening, associative flow, radial return) and J2InternalVariables, its
/// state. Both aliases are declared in fall_n::mat. Implements J₂ flow theory with
/// linear isotropic hardening [SimoHughes1998_ComputationalInelasticity].

#include "PlasticityRelation.hh"


namespace fall_n::mat {

/// J₂ plasticity: mat::Plasticity with VonMises, LinearIsotropicHardening and AssociatedFlow.
///
/// The yield function is EquivalentYield (f = q − σ_y) and the return algorithm RadialReturn,
/// the defaults of mat::Plasticity. The law is constructible as
/// J2Plasticity<P>{E, ν, σ_y0, H}.
///
/// \tparam MaterialPolicy  Solid3D (ContinuumSpace<6>) or Uniaxial (ContinuumSpace<1>)
template <class MaterialPolicy>
using J2Plasticity = fall_n::mat::Plasticity<
    MaterialPolicy, fall_n::mat::VonMises, fall_n::mat::LinearIsotropicHardening, fall_n::mat::AssociatedFlow>;


/// State of J2Plasticity: plastic strain εᵖ and the equivalent plastic strain ε̄ᵖ.
///
/// alpha.plastic_strain and alpha.eps_p() give εᵖ in engineering Voigt form;
/// alpha.hardening.eps_bar_p and alpha.eps_bar_p() give ε̄ᵖ.
///
/// \tparam N  number of Voigt components, 6 or 1
template <std::size_t N>
using J2InternalVariables = fall_n::mat::PlasticState<N, IsotropicHardeningState>;


// Compile-time checks: J2Plasticity<Solid3D> models Law and InelasticLaw.

static_assert(
    fall_n::mat::Law<J2Plasticity<fall_n::mat::Solid3D>>,
    "J2PlasticityRelation<3D> must satisfy ConstitutiveRelation");

static_assert(
    fall_n::mat::InelasticLaw<J2Plasticity<fall_n::mat::Solid3D>>,
    "J2PlasticityRelation<3D> must satisfy InelasticConstitutiveRelation");

}  // namespace fall_n::mat


#endif // INELASTIC_RELATION_HH
