#ifndef FALL_N_CONTINUUM_HH
#define FALL_N_CONTINUUM_HH

// =============================================================================
//  Continuum.hh — Master include for the continuum mechanics tensor algebra
// =============================================================================
//
//  #include "src/continuum/Continuum.hh"  brings the full module:
//
//    • Tensor2<dim>            — general second-order tensor (F, R, L, P)
//    • SymmetricTensor2<dim>   — symmetric tensor with Voigt storage (C, b, E, σ, S)
//    • Tensor4<dim>            — fourth-order tensor / Voigt matrix (ℂ, 𝕔)
//    • TensorOperations        — polar decomposition, push-forward / pull-back
//    • StrainMeasures          — Green-Lagrange, Hencky, Seth-Hill, Almansi, …
//    • StressMeasures          — Cauchy ↔ 2nd PK ↔ 1st PK ↔ Kirchhoff ↔ Mandel
//    • KinematicPolicy         — SmallStrain, TotalLagrangian (compile-time)
//    • ConstitutiveKinematics  — continuum constitutive carrier for large
//                                displacements / finite strains
//    • HyperelasticModel       — SVK, compressible Neo-Hookean (energy-based)
//    • FiniteStrainDamage*     — first finite-strain inelastic continuum law
//
// =============================================================================

#include <fall_n/math/Tensor2.hh>
#include <fall_n/math/SymmetricTensor2.hh>
#include <fall_n/math/Tensor4.hh>
#include <fall_n/math/stress.hh>
#include <fall_n/math/strain.hh>
#include <fall_n/kin/StrainMeasure.hh>
#include <fall_n/kin/detail/scope.hh>
#include <fall_n/kin.hh>
#include <fall_n/kin/Measures.hh>
#include <fall_n/mat/StoredEnergy.hh>
#include <fall_n/mat/DamageProblem.hh>
#include <fall_n/mat/FiniteStrainDamage.hh>

#endif // FALL_N_CONTINUUM_HH
