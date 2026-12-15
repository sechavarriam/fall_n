
#ifndef FALL_N_CONSTITUTIVE_LINEAL_RELATION
#define FALL_N_CONSTITUTIVE_LINEAL_RELATION

#include <iostream>
#include <cstddef>
#include <type_traits>
#include <concepts>

#include "../../MaterialPolicy.hh"
#include "../../ConstitutiveState.hh"
#include "../../ConstitutiveRelation.hh"

#include <fall_n/util/index.hh>


// =============================================================================
//  ElasticRelation<MaterialPolicy>  —  General linear-elastic relation
// =============================================================================
//
//  This class implements a generic linear-elastic constitutive relation
//  parameterized by a MaterialPolicy (e.g. SolidMaterial<6>).
//
//  It satisfies both ConstitutiveRelation and ElasticConstitutiveRelation
//  concepts defined in ConstitutiveRelation.hh.
//
//  The relation is:   σ = C · ε   (linear, path-independent)
//
//  The tangent operator C is constant (does not depend on ε), so both
//  tangent() and tangent(k) return the same matrix.
//
// -----------------------------------------------------------------------------

namespace fall_n::mat::detail {

template <class MaterialPolicy>
class LinearElastic {

public:
    // --- Policy alias (exposes template parameter as nested type) -------------
    using space_type = MaterialPolicy;

    // --- Type aliases required by ConstitutiveRelation concept ----------------
    using strain_type = typename MaterialPolicy::strain_type;
    using stress_type = typename MaterialPolicy::stress_type;
    using tangent_type   = TangentMatrix<strain_type, stress_type>;

    // --- Legacy aliases (kept for backward compatibility) ---------------------
    using StrainT        = strain_type;
    using StressT        = stress_type;
    using MatrixT        = tangent_type;
    using storage_type = CommittedConstitutiveState<strain_type>;
    using MaterialStateT = storage_type; // legacy alias
    using StateVariableT = typename storage_type::StateVariableT;

    static constexpr std::size_t dim           = strain_type::dim;
    static constexpr std::size_t num_strains_  = strain_type::num_components;
    static constexpr std::size_t num_stresses_ = stress_type::num_components;

protected:
    // The tangent stiffness matrix C. Protected so that derived
    // classes (e.g. ContinuumIsotropicRelation) can populate it directly.
    tangent_type D_ = tangent_type::Zero();

public:
    // --- ConstitutiveRelation interface --------------------------------------

    // compute_response(k): computes σ = C · ε
    stress_type stress(const strain_type& strain) const {
        stress_type stress;
        stress.set_components(D_ * strain.components());
        return stress;
    }

    // tangent(k): returns ∂σ/∂ε evaluated at k. For linear elasticity,
    // the tangent is constant — the argument is ignored.
    tangent_type tangent([[maybe_unused]] const strain_type& k) const {
        return D_;
    }

    // --- ElasticConstitutiveRelation interface --------------------------------

    // tangent(): returns the constant tangent operator (no kinematic argument).
    tangent_type tangent() const { return D_; }

    // Direct read access to the stiffness matrix.
    const tangent_type& stiffness_matrix() const { return D_; }

    // --- Constructors --------------------------------------------------------
    constexpr LinearElastic() = default;
    constexpr ~LinearElastic() = default;
};

// Static verification that the general template satisfies concepts
static_assert(
    Law<LinearElastic<Solid3D>>,
    "ElasticRelation<ThreeDimensionalMaterial> must satisfy ConstitutiveRelation");
static_assert(
    LinearLaw<LinearElastic<Solid3D>>,
    "ElasticRelation<ThreeDimensionalMaterial> must satisfy ElasticConstitutiveRelation");


// =============================================================================
//  ElasticRelation<UniaxialMaterial>  —  Specialization for 1D (scalar E)
// =============================================================================
//
//  For uniaxial stress, the stiffness "matrix" is just the Young's modulus E.
//  This specialization avoids matrix overhead entirely.
//
// -----------------------------------------------------------------------------

template <>
class LinearElastic<Uniaxial> {

public:
    // --- Concept-required type aliases ----------------------------------------
    using strain_type     = Strain<1>;
    using stress_type     = Stress<1>;
    using tangent_type       = Eigen::Matrix<double, 1, 1>;

    // --- Policy alias --------------------------------------------------------
    using space_type = Uniaxial;

    // --- Legacy aliases ------------------------------------------------------
    using MaterialPolicy = Uniaxial;
    using StrainT        = strain_type;
    using StressT        = stress_type;
    using MatrixT        = tangent_type;
    using storage_type = CommittedConstitutiveState<strain_type>;
    using MaterialStateT = storage_type; // legacy alias
    using StateVariableT = strain_type;

    static constexpr std::size_t dim           = strain_type::dim;
    static constexpr std::size_t num_strains_  = strain_type::num_components;
    static constexpr std::size_t num_stresses_ = stress_type::num_components;

private:
    double E_{0.0};

public:
    // --- ConstitutiveRelation interface --------------------------------------

    stress_type stress(const strain_type& strain) const {
        stress_type stress;
        stress.set_components(E_ * strain.components());
        return stress;
    }

    tangent_type tangent([[maybe_unused]] const strain_type& k) const {
        tangent_type C;
        C(0, 0) = E_;
        return C;
    }

    // --- ElasticConstitutiveRelation interface --------------------------------

    tangent_type tangent() const {
        tangent_type C;
        C(0, 0) = E_;
        return C;
    }

    // --- Parameter access ----------------------------------------------------

    constexpr void set_parameter(double value)         { E_ = value; }
    constexpr void update_elasticity(double young_mod) { E_ = young_mod; }

    // --- Constructors --------------------------------------------------------

    constexpr LinearElastic(double young_modulus) : E_{young_modulus} {}
    constexpr LinearElastic() = default;
    constexpr ~LinearElastic() = default;

    // --- Testing -------------------------------------------------------------

    void print_constitutive_parameters() const {
        std::cout << "Young's modulus (E): " << E_ << std::endl;
    }
};

// Static verification for the uniaxial specialization
static_assert(
    LinearLaw<LinearElastic<Uniaxial>>,
    "ElasticRelation<UniaxialMaterial> must satisfy ElasticConstitutiveRelation");

}  // namespace fall_n::mat::detail


#endif // FALL_N_CONSTITUTIVE_LINEAL_RELATION
