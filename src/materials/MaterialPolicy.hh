
#ifndef FALL_N_MATERIAL_POLICY_HH
#define FALL_N_MATERIAL_POLICY_HH

/// \file
/// Constitutive spaces of fall_n::mat: tag types that pair a strain measure with its work
/// conjugate for continuum laws (ContinuumSpace, Voigt notation [Belytschko2014_NonlinearFEM]),
/// beam sections (BeamSpace [Timoshenko1921]) and Mindlin–Reissner shell sections (ShellSpace
/// [zienkiewicz2]). Laws, material points and elements are written against the named spaces
/// Uniaxial, Plane2D, Solid3D, Timoshenko3D, Timoshenko2D, EulerBernoulli2D and Shell3D.

#include "Strain.hh"
#include "Stress.hh"
#include "beam/BeamGeneralizedStrain.hh"
#include "beam/BeamSectionForces.hh"
#include "shell/ShellGeneralizedStrain.hh"
#include "shell/ShellResultants.hh"


namespace fall_n::mat {

/// Constitutive space of a continuum law whose strain and stress have N Voigt components.
///
/// A space is a tag type: it carries the measure types and a few constants and is never
/// instantiated (constructor and destructor are private). Laws, constitutive states, material
/// points and elements read the measure types through the space, so one generic code path
/// serves continua and structural sections. Component order and the engineering shear
/// convention are those of VoigtVector [Belytschko2014_NonlinearFEM].
///
/// \tparam N  number of independent Voigt components. Strain<N> is instantiable only for
///            N ∈ {1, 3, 6} (the constraint of VoigtVector), so only those values give a
///            usable space.
template <std::size_t N>
class ContinuumSpace {
public:
    /// Small strain ε in Voigt notation, shear stored as engineering strain γ_ij = 2ε_ij [-].
    using strain_type        = Strain<N>;
    /// Stress σ in Voigt notation, the work conjugate of strain_type [F/L²].
    using stress_type        = Stress<N>;
    /// Alias of strain_type: the state variable that material points store and elements read.
    using StateVariableT = strain_type;

    /// Spatial dimension of the space: 1, 2 or 3 for N = 1, 3 or 6.
    static constexpr std::size_t dim = strain_type::dim;
    /// True: the constitutive integrator offers the overloads that take the full continuum
    /// kinematics (kin::Measures of dimension dim) besides the strain alone.
    static constexpr bool is_continuum = true;
    /// False: the measures are point values of a continuum, not section quantities of a
    /// structural element.
    static constexpr bool is_structural_space = false;

private:
    /// Private: a space is a tag type and has no objects.
    constexpr ContinuumSpace()  = default;
    /// Private: a space is a tag type and has no objects.
    constexpr ~ContinuumSpace() = default;
};

/// Alias of ContinuumSpace<N>, the continuum space with N Voigt components.
template <std::size_t N>
using ContinuumConstitutiveSpace = ContinuumSpace<N>;

/// Uniaxial continuum space: one component, the axial strain ε_xx and stress σ_xx.
using UniaxialConstitutiveSpace         = ContinuumConstitutiveSpace<1>;
/// Plane continuum space (plane stress or plane strain): components xx, yy, xy. Which of the
/// two plane states holds is a property of the law, not of the space.
using PlaneConstitutiveSpace            = ContinuumConstitutiveSpace<3>;
/// Axisymmetric continuum space with four components. Not usable: Strain<4> violates the
/// constraint N ∈ {1, 3, 6} of VoigtVector, and no law or element of the library uses it.
using AxisymmetricConstitutiveSpace     = ContinuumConstitutiveSpace<4>;
/// Three-dimensional continuum space: components xx, yy, zz, yz, xz, xy.
using ThreeDimensionalConstitutiveSpace = ContinuumConstitutiveSpace<6>;

/// Short name of UniaxialConstitutiveSpace: fibers, trusses and uniaxial laws.
using Uniaxial          = UniaxialConstitutiveSpace;
/// Short name of PlaneConstitutiveSpace: two-dimensional continuum laws.
using Plane2D             = PlaneConstitutiveSpace;
/// Short name of AxisymmetricConstitutiveSpace (see its limitation).
using AxisymmetricMaterial      = AxisymmetricConstitutiveSpace;
/// Short name of ThreeDimensionalConstitutiveSpace: three-dimensional continuum laws.
using Solid3D  = ThreeDimensionalConstitutiveSpace;


/// Constitutive space of a beam section with N generalized strains in a Dim-dimensional model.
///
/// The space pairs the section strain BeamStrain<N, Dim> with the stress resultants
/// BeamResultants<N> that are its work conjugate, and exposes the same members as
/// ContinuumSpace, so generic code (laws, constitutive states, material points) serves both
/// without specialization. Like every space it is a tag type and is never instantiated.
///
/// \tparam N    number of generalized strain and resultant components of the section.
/// \tparam Dim  spatial dimension of the structural model, 1 ≤ Dim ≤ 3.
template <std::size_t N, std::size_t Dim> requires (N > 0 && Dim > 0 && Dim <= 3)
class BeamSpace {
public:
    /// Section strain (axial strain, curvatures, shear strains, twist rate); see BeamStrain.
    using strain_type        = BeamStrain<N, Dim>;
    /// Section resultants (axial force, moments, shear forces, torque), the work conjugate of
    /// strain_type; see BeamResultants.
    using stress_type        = BeamResultants<N>;
    /// Alias of strain_type: the state variable that sections store and beam elements read.
    using StateVariableT = strain_type;

    /// Spatial dimension of the structural model.
    static constexpr std::size_t dim = Dim;
    /// False: the integrator overloads that take continuum kinematics do not apply.
    static constexpr bool is_continuum = false;
    /// True: the measures are section quantities of a structural element.
    static constexpr bool is_structural_space = true;

private:
    /// Private: a space is a tag type and has no objects.
    constexpr BeamSpace()  = default;
    /// Private: a space is a tag type and has no objects.
    constexpr ~BeamSpace() = default;
};

/// Alias of BeamSpace<N, Dim>, the beam section space with N generalized strains.
template <std::size_t N, std::size_t Dim>
using BeamConstitutiveSpace = BeamSpace<N, Dim>;

/// Three-dimensional Timoshenko beam section [Timoshenko1921]: six generalized strains
/// (ε, κ_y, κ_z, γ_y, γ_z, θ') conjugate to (N, M_y, M_z, V_y, V_z, T).
using TimoshenkoBeamConstitutiveSpace3D = BeamConstitutiveSpace<6, 3>;

/// Two-dimensional Timoshenko beam section [Timoshenko1921]: three generalized strains
/// (ε, κ, γ) conjugate to (N, M, V).
using TimoshenkoBeamConstitutiveSpace2D = BeamConstitutiveSpace<3, 2>;

/// Two-dimensional Euler–Bernoulli beam section: two generalized strains (ε, κ) conjugate to
/// (N, M), without shear deformation.
using EulerBernoulliBeamConstitutiveSpace2D = BeamConstitutiveSpace<2, 2>;

/// Short name of TimoshenkoBeamConstitutiveSpace3D.
using Timoshenko3D       = TimoshenkoBeamConstitutiveSpace3D;
/// Short name of TimoshenkoBeamConstitutiveSpace2D.
using Timoshenko2D       = TimoshenkoBeamConstitutiveSpace2D;
/// Short name of EulerBernoulliBeamConstitutiveSpace2D.
using EulerBernoulli2D   = EulerBernoulliBeamConstitutiveSpace2D;


/// Constitutive space of a shell section with N generalized strains in a Dim-dimensional model.
///
/// The space pairs the mid-surface strain ShellStrain<N, Dim> with the stress resultants
/// ShellResultants<N> that are its work conjugate, with the same members as ContinuumSpace
/// and BeamSpace. Like every space it is a tag type and is never instantiated.
///
/// \tparam N    number of generalized strain and resultant components of the section.
/// \tparam Dim  spatial dimension of the structural model, 1 ≤ Dim ≤ 3 (3 for a physical
///              shell).
template <std::size_t N, std::size_t Dim>
    requires (N > 0 && Dim > 0 && Dim <= 3)
class ShellSpace {
public:
    /// Mid-surface strain (membrane strains, curvatures, transverse shear strains); see
    /// ShellStrain.
    using strain_type        = ShellStrain<N, Dim>;
    /// Section resultants per unit length (membrane forces, moments, transverse shear
    /// forces), the work conjugate of strain_type; see ShellResultants.
    using stress_type        = ShellResultants<N>;
    /// Alias of strain_type: the state variable that sections store and shell elements read.
    using StateVariableT = strain_type;

    /// Spatial dimension of the structural model.
    static constexpr std::size_t dim = Dim;
    /// False: the integrator overloads that take continuum kinematics do not apply.
    static constexpr bool is_continuum = false;
    /// True: the measures are section quantities of a structural element.
    static constexpr bool is_structural_space = true;

private:
    /// Private: a space is a tag type and has no objects.
    constexpr ShellSpace()  = default;
    /// Private: a space is a tag type and has no objects.
    constexpr ~ShellSpace() = default;
};

/// Alias of ShellSpace<N, Dim>, the shell section space with N generalized strains.
template <std::size_t N, std::size_t Dim>
using ShellConstitutiveSpace = ShellSpace<N, Dim>;

/// Mindlin–Reissner shell section in three dimensions [zienkiewicz2]: eight generalized strains
/// (ε₁₁, ε₂₂, γ₁₂, κ₁₁, κ₂₂, κ₁₂, γ₁₃, γ₂₃) conjugate to (N₁₁, N₂₂, N₁₂, M₁₁, M₂₂, M₁₂, Q₁, Q₂).
using MindlinReissnerShellConstitutiveSpace3D = ShellConstitutiveSpace<8, 3>;

/// Short name of MindlinReissnerShellConstitutiveSpace3D.
using Shell3D = MindlinReissnerShellConstitutiveSpace3D;

}  // namespace fall_n::mat


#endif // FALL_N_MATERIAL_POLICY_HH
