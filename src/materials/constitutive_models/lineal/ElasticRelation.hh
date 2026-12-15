
#ifndef FALL_N_CONSTITUTIVE_LINEAL_RELATION
#define FALL_N_CONSTITUTIVE_LINEAL_RELATION

/// \file
/// Linear elastic constitutive law σ = D ε with a constant tangent D over any constitutive space.
/// mat::detail::LinearElastic<Space> stores D and evaluates the law; its specialization for
/// mat::Uniaxial stores the Young's modulus E alone. LinearElastic3D, ElasticSection3D,
/// ElasticSection2D and ElasticShellSection derive from it and fill D from their parameters.
/// Implements linear elasticity as stated in [Hughes2000_FEMlinearStaticDynamic].

#include <iostream>
#include <cstddef>
#include <type_traits>
#include <concepts>

#include "../../MaterialPolicy.hh"
#include "../../ConstitutiveState.hh"
#include "../../ConstitutiveRelation.hh"

#include <fall_n/util/index.hh>


namespace fall_n::mat::detail {

/// Linear elastic law σ = D ε with a constant tangent D, generic over the constitutive space.
///
/// D_ starts at zero and this template never writes it. A derived class fills it from its own
/// parameters: LinearElastic3D from E and ν, ElasticSection3D and ElasticSection2D from the beam
/// section properties, ElasticShellSection from E, ν and t. The law is path-independent, so
/// tangent(ε) and tangent() return the same D and the class models mat::LinearLaw. The units of
/// D are those of the pair (stress_type, strain_type) of the space, [F/L²] for a continuum and
/// mixed section units for beams and shells (see the derived classes).
///
/// \tparam MaterialPolicy  constitutive space (mat::ContinuumSpace, mat::BeamSpace or
///                         mat::ShellSpace) whose strain_type and stress_type model
///                         mat::ConjugatePair
template <class MaterialPolicy>
class LinearElastic {

public:
    /// Constitutive space of the law, the template argument.
    using space_type = MaterialPolicy;

    /// Strain measure ε the law reads, MaterialPolicy::strain_type.
    using strain_type = typename MaterialPolicy::strain_type;
    /// Stress measure σ the law returns, MaterialPolicy::stress_type.
    using stress_type = typename MaterialPolicy::stress_type;
    /// Tangent D = ∂σ/∂ε, an n × n Eigen matrix with n the number of components.
    using tangent_type   = TangentMatrix<strain_type, stress_type>;

    /// Alias of strain_type.
    using StrainT        = strain_type;
    /// Alias of stress_type.
    using StressT        = stress_type;
    /// Alias of tangent_type.
    using MatrixT        = tangent_type;
    /// Storage of the last committed strain at one site, CommittedConstitutiveState<strain_type>.
    using storage_type = CommittedConstitutiveState<strain_type>;
    /// Alias of storage_type.
    using MaterialStateT = storage_type;
    /// Value that storage_type keeps, the same type as strain_type.
    using StateVariableT = typename storage_type::StateVariableT;

    /// Spatial dimension of strain_type: 1, 2 or 3.
    static constexpr std::size_t dim           = strain_type::dim;
    /// Number n of strain components.
    static constexpr std::size_t num_strains_  = strain_type::num_components;
    /// Number of stress components, equal to num_strains_ for a conjugate pair.
    static constexpr std::size_t num_stresses_ = stress_type::num_components;

protected:
    /// Constant tangent D, zero until a derived class fills it in its build_tangent().
    tangent_type D_ = tangent_type::Zero();

public:
    /// Stress σ = D ε.
    ///
    /// \param strain  strain ε in the component order of strain_type
    /// \return        σ = D ε, in the component order of stress_type
    stress_type stress(const strain_type& strain) const {
        stress_type stress;
        stress.set_components(D_ * strain.components());
        return stress;
    }

    /// Tangent ∂σ/∂ε = D. The argument is ignored because D does not depend on ε.
    ///
    /// \param k  strain at which the tangent is requested (unused)
    /// \return   a copy of D
    tangent_type tangent([[maybe_unused]] const strain_type& k) const {
        return D_;
    }

    /// Constant tangent D without a strain argument, the overload mat::LinearLaw requires.
    tangent_type tangent() const { return D_; }

    /// Read access to D without a copy.
    const tangent_type& stiffness_matrix() const { return D_; }

    /// Law with D = 0.
    constexpr LinearElastic() = default;
    /// Destructor.
    constexpr ~LinearElastic() = default;
};

// Compile-time check that the 3D instantiation models mat::Law and mat::LinearLaw.
static_assert(
    Law<LinearElastic<Solid3D>>,
    "ElasticRelation<ThreeDimensionalMaterial> must satisfy ConstitutiveRelation");
static_assert(
    LinearLaw<LinearElastic<Solid3D>>,
    "ElasticRelation<ThreeDimensionalMaterial> must satisfy ElasticConstitutiveRelation");


/// Uniaxial linear elastic law σ = E ε, storing the Young's modulus E as a scalar.
///
/// The tangent is the 1 × 1 matrix [E]. E is zero for a default-constructed law. The class
/// models mat::LinearLaw and is the law that mat::UniaxialIsotropicRelation names.
template <>
class LinearElastic<Uniaxial> {

public:
    /// Uniaxial strain ε [-].
    using strain_type     = Strain<1>;
    /// Uniaxial stress σ [F/L²].
    using stress_type     = Stress<1>;
    /// Tangent [E] as a 1 × 1 Eigen matrix [F/L²].
    using tangent_type       = Eigen::Matrix<double, 1, 1>;

    /// Constitutive space of the law, mat::Uniaxial.
    using space_type = Uniaxial;

    /// Alias of space_type.
    using MaterialPolicy = Uniaxial;
    /// Alias of strain_type.
    using StrainT        = strain_type;
    /// Alias of stress_type.
    using StressT        = stress_type;
    /// Alias of tangent_type.
    using MatrixT        = tangent_type;
    /// Storage of the last committed strain at one site, CommittedConstitutiveState<strain_type>.
    using storage_type = CommittedConstitutiveState<strain_type>;
    /// Alias of storage_type.
    using MaterialStateT = storage_type;
    /// Value that storage_type keeps, alias of strain_type.
    using StateVariableT = strain_type;

    /// Spatial dimension of the strain, 1.
    static constexpr std::size_t dim           = strain_type::dim;
    /// Number of strain components, 1.
    static constexpr std::size_t num_strains_  = strain_type::num_components;
    /// Number of stress components, 1.
    static constexpr std::size_t num_stresses_ = stress_type::num_components;

private:
    /// Young's modulus E [F/L²].
    double E_{0.0};

public:
    /// Stress σ = E ε.
    ///
    /// \param strain  uniaxial strain ε [-]
    /// \return        σ = E ε [F/L²]
    stress_type stress(const strain_type& strain) const {
        stress_type stress;
        stress.set_components(E_ * strain.components());
        return stress;
    }

    /// Tangent [E]. The argument is ignored because E does not depend on ε.
    ///
    /// \param k  strain at which the tangent is requested (unused)
    /// \return   the 1 × 1 matrix [E] [F/L²]
    tangent_type tangent([[maybe_unused]] const strain_type& k) const {
        tangent_type C;
        C(0, 0) = E_;
        return C;
    }

    /// Constant tangent [E] without a strain argument, the overload mat::LinearLaw requires.
    tangent_type tangent() const {
        tangent_type C;
        C(0, 0) = E_;
        return C;
    }

    /// Sets the Young's modulus E [F/L²]. Same effect as update_elasticity().
    constexpr void set_parameter(double value)         { E_ = value; }
    /// Sets the Young's modulus E [F/L²]. Same effect as set_parameter().
    constexpr void update_elasticity(double young_mod) { E_ = young_mod; }

    /// Law with Young's modulus E. Not explicit, so a double converts to the law.
    ///
    /// \param young_modulus  Young's modulus E [F/L²]
    constexpr LinearElastic(double young_modulus) : E_{young_modulus} {}
    /// Law with E = 0.
    constexpr LinearElastic() = default;
    /// Destructor.
    constexpr ~LinearElastic() = default;

    /// Writes E to std::cout.
    void print_constitutive_parameters() const {
        std::cout << "Young's modulus (E): " << E_ << std::endl;
    }
};

// Compile-time check that the uniaxial specialization models mat::LinearLaw.
static_assert(
    LinearLaw<LinearElastic<Uniaxial>>,
    "ElasticRelation<UniaxialMaterial> must satisfy ElasticConstitutiveRelation");

}  // namespace fall_n::mat::detail


#endif // FALL_N_CONSTITUTIVE_LINEAL_RELATION
