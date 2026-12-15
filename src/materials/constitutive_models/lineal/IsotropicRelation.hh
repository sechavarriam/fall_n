
#ifndef FALL_N_CONSTITUTIVE_ISOTROPIC_LINEAL_RELATION
#define FALL_N_CONSTITUTIVE_ISOTROPIC_LINEAL_RELATION

#include "ElasticRelation.hh"

// =============================================================================
//  ContinuumIsotropicRelation — 3D isotropic linear-elastic relation
// =============================================================================
//
//  Derives from ElasticRelation<ThreeDimensionalMaterial> and populates the
//  tangent (stiffness) matrix using two parameters: E (Young's modulus) and
//  ν (Poisson's ratio).
//
//  Inherits full ConstitutiveRelation / ElasticConstitutiveRelation conformance
//  from the base class. The only responsibility here is parameter management.
//
// -----------------------------------------------------------------------------

namespace fall_n::mat {

class LinearElastic3D : public detail::LinearElastic<Solid3D> {

public:
    using MaterialPolicy = Solid3D;

    // Inherit concept-conforming aliases from base
    using Base = detail::LinearElastic<Solid3D>;
    using Base::strain_type;
    using Base::stress_type;
    using Base::tangent_type;

    using MaterialStateT = Base::MaterialStateT;
    using StateVariableT = Base::StateVariableT;
    using StrainT        = Base::StrainT;
    using StressT        = Base::StressT;

private:
    double E_{0.0};
    double nu_{0.0};

public:
    // --- Elastic parameter accessors -----------------------------------------

    constexpr void set_E(double E) { E_ = E; }
    constexpr void set_v(double v) { nu_ = v; }

    constexpr double young_modulus()  const { return E_; }
    constexpr double poisson_ratio()  const { return nu_; }

    constexpr double c11()    const { return E_ * (1.0 - nu_) / ((1.0 + nu_) * (1.0 - 2.0 * nu_)); }
    constexpr double c12()    const { return E_ * nu_         / ((1.0 + nu_) * (1.0 - 2.0 * nu_)); }
    constexpr double G()      const { return E_ / (2.0 * (1.0 + nu_)); }
    constexpr double bulk_modulus()      const { return E_ / (3.0 * (1.0 - 2.0 * nu_)); }
    constexpr double lam() const { return E_ * nu_ / ((1.0 + nu_) * (1.0 - 2.0 * nu_)); }
    constexpr double mu()     const { return E_ / (2.0 * (1.0 + nu_)); }

    // --- Build the tangent matrix from E, ν ----------------------------------

    constexpr void build_tangent() {
        D_(0, 0) = c11();
        D_(1, 1) = c11();
        D_(2, 2) = c11();
        D_(3, 3) = (c11() - c12()) / 2.0;
        D_(4, 4) = (c11() - c12()) / 2.0;
        D_(5, 5) = (c11() - c12()) / 2.0;
        D_(0, 1) = c12();
        D_(0, 2) = c12();
        D_(1, 0) = c12();
        D_(1, 2) = c12();
        D_(2, 0) = c12();
        D_(2, 1) = c12();
    }

    constexpr void build_tangent(double young_modulus, double poisson_ratio) {
        E_ = young_modulus;
        nu_ = poisson_ratio;
        build_tangent();
    }

    // --- Testing -------------------------------------------------------------

    void print_constitutive_parameters() const {
        std::cout << "E = " << E_ << ", ν = " << nu_ << std::endl;
    }

    // --- Constructors --------------------------------------------------------

    constexpr LinearElastic3D(double young_modulus, double poisson_ratio)
        : E_{young_modulus}, nu_{poisson_ratio}
    {
        build_tangent();
    }

    constexpr LinearElastic3D() = default;
};

using UniaxialIsotropicRelation = detail::LinearElastic<Uniaxial>;

}  // namespace fall_n::mat

#endif // FALL_N_CONSTITUTIVE_ISOTROPIC_LINEAL_RELATION
