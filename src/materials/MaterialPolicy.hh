
#ifndef FALL_N_MATERIAL_POLICY_HH
#define FALL_N_MATERIAL_POLICY_HH

// =============================================================================
//  Constitutive-space descriptors (legacy: MaterialPolicy)
// =============================================================================
//
//  Each policy is a non-instantiable struct that carries type aliases used by
//  constitutive relations (ElasticRelation, etc.) and the state machinery
//  (MaterialState, MaterialPoint) to select the correct measure types.
//
//  Two families:
//
//    SolidMaterial<N>       — Continuum mechanics (Voigt notation)
//    BeamMaterial<N, Dim>   — Structural beams (generalized strains / forces)
//
// =============================================================================

#include "Strain.hh"
#include "Stress.hh"
#include "beam/BeamGeneralizedStrain.hh"
#include "beam/BeamSectionForces.hh"
#include "shell/ShellGeneralizedStrain.hh"
#include "shell/ShellResultants.hh"


// =============================================================================
//  SolidMaterial<N> — legacy name for a continuum constitutive space
// =============================================================================

namespace fall_n::mat {

template <std::size_t N>
class ContinuumSpace {
public:
    using strain_type        = Strain<N>;
    using stress_type        = Stress<N>;
    using StateVariableT = strain_type;

    static constexpr std::size_t dim = strain_type::dim;
    static constexpr bool is_continuum = true;
    static constexpr bool is_structural_space = false;

private:
    constexpr ContinuumSpace()  = default;
    constexpr ~ContinuumSpace() = default;
};

template <std::size_t N>
using ContinuumConstitutiveSpace = ContinuumSpace<N>;

using UniaxialConstitutiveSpace         = ContinuumConstitutiveSpace<1>;
using PlaneConstitutiveSpace            = ContinuumConstitutiveSpace<3>; // Plane Stress or Plane Strain
using AxisymmetricConstitutiveSpace     = ContinuumConstitutiveSpace<4>;
using ThreeDimensionalConstitutiveSpace = ContinuumConstitutiveSpace<6>;

// Legacy aliases kept for backward compatibility.
using Uniaxial          = UniaxialConstitutiveSpace;
using Plane2D             = PlaneConstitutiveSpace;
using AxisymmetricMaterial      = AxisymmetricConstitutiveSpace;
using Solid3D  = ThreeDimensionalConstitutiveSpace;


// =============================================================================
//  BeamMaterial<N, Dim> — legacy name for a beam constitutive space
// =============================================================================
//
//  Parameters:
//    N   — number of generalized strain/force components at the section
//    Dim — spatial dimension (2D or 3D)
//
//  Provides the same interface as SolidMaterial so that generic code
//  (ElasticRelation, MaterialState, etc.) works without specialization:
//    StrainT  → BeamGeneralizedStrain<N, Dim>  (satisfies KinematicMeasure)
//    StressT  → BeamSectionForces<N>           (satisfies TensionalConjugate)
//
    
template <std::size_t N, std::size_t Dim> requires (N > 0 && Dim > 0 && Dim <= 3)
class BeamSpace {
public:
    using strain_type        = BeamStrain<N, Dim>;
    using stress_type        = BeamResultants<N>;
    using StateVariableT = strain_type;

    static constexpr std::size_t dim = Dim;
    static constexpr bool is_continuum = false;
    static constexpr bool is_structural_space = true;

private:
    constexpr BeamSpace()  = default;
    constexpr ~BeamSpace() = default;
};

// 3D Timoshenko beam: 6 generalized strains {ε, κ_y, κ_z, γ_y, γ_z, θ'}
template <std::size_t N, std::size_t Dim>
using BeamConstitutiveSpace = BeamSpace<N, Dim>;

using TimoshenkoBeamConstitutiveSpace3D = BeamConstitutiveSpace<6, 3>;

// 2D Timoshenko beam: 3 generalized strains {ε, κ, γ}
using TimoshenkoBeamConstitutiveSpace2D = BeamConstitutiveSpace<3, 2>;

// 2D Euler-Bernoulli beam: 2 generalized strains {ε, κ} (no shear)
using EulerBernoulliBeamConstitutiveSpace2D = BeamConstitutiveSpace<2, 2>;

// Legacy aliases kept for backward compatibility.
using Timoshenko3D       = TimoshenkoBeamConstitutiveSpace3D;
using Timoshenko2D       = TimoshenkoBeamConstitutiveSpace2D;
using EulerBernoulli2D   = EulerBernoulliBeamConstitutiveSpace2D;


// =============================================================================
//  ShellMaterial<N, Dim> — legacy name for a shell constitutive space
// =============================================================================
//
//  Parameters:
//    N   — number of generalized strain components at the section
//    Dim — spatial dimension (always 3 for physical shells)
//
//  Provides the same interface as SolidMaterial / BeamMaterial so that
//  generic code (ElasticRelation, MaterialState, etc.) works uniformly:
//    StrainT  → ShellGeneralizedStrain<N, Dim>  (KinematicMeasure)
//    StressT  → ShellResultants<N>              (TensionalConjugate)
//

template <std::size_t N, std::size_t Dim>
    requires (N > 0 && Dim > 0 && Dim <= 3)
class ShellSpace {
public:
    using strain_type        = ShellStrain<N, Dim>;
    using stress_type        = ShellResultants<N>;
    using StateVariableT = strain_type;

    static constexpr std::size_t dim = Dim;
    static constexpr bool is_continuum = false;
    static constexpr bool is_structural_space = true;

private:
    constexpr ShellSpace()  = default;
    constexpr ~ShellSpace() = default;
};

// Mindlin-Reissner shell in 3D: 8 generalized strains
//   { ε₁₁, ε₂₂, γ₁₂, κ₁₁, κ₂₂, κ₁₂, γ₁₃, γ₂₃ }
template <std::size_t N, std::size_t Dim>
using ShellConstitutiveSpace = ShellSpace<N, Dim>;

using MindlinReissnerShellConstitutiveSpace3D = ShellConstitutiveSpace<8, 3>;

// Legacy alias kept for backward compatibility.
using Shell3D = MindlinReissnerShellConstitutiveSpace3D;

}  // namespace fall_n::mat


#endif // FALL_N_MATERIAL_POLICY_HH
