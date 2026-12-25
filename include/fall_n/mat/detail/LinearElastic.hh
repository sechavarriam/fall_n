// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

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

#include <fall_n/mat/spaces.hh>
#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/detail/ConstitutiveState.hh>
#include <fall_n/mat/Law.hh>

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
/// \tparam Space  constitutive space (mat::ContinuumSpace, mat::BeamSpace or
///                         mat::ShellSpace) whose strain_type and stress_type model
///                         mat::ConjugatePair
template <class Space>
class LinearElastic {

public:
    /// Constitutive space of the law, the template argument.
    using space_type = Space;

    /// Strain measure ε the law reads, Space::strain_type.
    using strain_type = typename Space::strain_type;
    /// Stress measure σ the law returns, Space::stress_type.
    using stress_type = typename Space::stress_type;
    /// Tangent D = ∂σ/∂ε, an n × n Eigen matrix with n the number of components.
    using tangent_type = TangentMatrix<strain_type, stress_type>;

    /// Storage of the last committed strain at one site, LastStorage<strain_type>.
    using storage_type = LastStorage<strain_type>;

    /// Spatial dimension of strain_type: 1, 2 or 3.
    static constexpr std::size_t dim = strain_type::dim;
    /// Number n of strain components.
    static constexpr std::size_t num_strains_ = strain_type::num_components;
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
    stress_type stress(const strain_type& strain) const
    {
        stress_type stress;
        stress.set_components(D_ * strain.components());
        return stress;
    }

    /// Tangent ∂σ/∂ε = D. The argument is ignored because D does not depend on ε.
    ///
    /// \param k  strain at which the tangent is requested (unused)
    /// \return   a copy of D
    tangent_type tangent([[maybe_unused]] const strain_type& k) const { return D_; }

    /// Constant tangent D without a strain argument, the overload mat::LinearLaw requires.
    tangent_type tangent() const { return D_; }

    /// Response at a strain. See mat::ConstitutiveLaw.
    ///
    /// \tparam LawType  this law or one derived from it
    /// \param in   strain ε
    /// \param out  stress σ = D ε and, when requested, the tangent D
    /// \return  LawStatus::solved, because the response is explicit
    template <std::derived_from<LinearElastic> LawType>
    LawStatus respond(const LawInput<LawType>& in, LawOutput<LawType>& out) const
    {
        out.stress.set_components(D_ * in.strain.components());
        if (out.tangent != nullptr) {
            *out.tangent = D_;
        }
        return LawStatus::solved;
    }

    /// Tangent D, which no trial changes.
    ///
    /// \tparam LawType  this law or one derived from it
    /// \param tangent  D to write
    template <std::derived_from<LinearElastic> LawType>
    void linearize(const LawInput<LawType>&, const LawTrial<LawType>&, tangent_type& tangent) const
    {
        tangent = D_;
    }

    /// Read access to D without a copy.
    const tangent_type& stiffness_matrix() const { return D_; }

    /// Law with D = 0.
    constexpr LinearElastic() = default;
    /// Destructor.
    constexpr ~LinearElastic() = default;
};

// Compile-time check that the 3D instantiation models mat::Law and mat::LinearLaw.
static_assert(Law<LinearElastic<Solid3D>>, "LinearElastic<Solid3D> must satisfy Law");
static_assert(LinearLaw<LinearElastic<Solid3D>>, "LinearElastic<Solid3D> must satisfy LinearLaw");
static_assert(LinearizableLaw<LinearElastic<Solid3D>>,
              "LinearElastic<Solid3D> must satisfy LinearizableLaw");

/// Uniaxial linear elastic law σ = E ε, storing the Young's modulus E as a scalar.
///
/// The tangent is the 1 × 1 matrix [E]. E is zero for a default-constructed law. The class
/// models mat::LinearLaw and is the law that mat::LinearElastic1D names.
template <>
class LinearElastic<Uniaxial> {

public:
    /// Uniaxial strain ε [-].
    using strain_type = Strain<1>;
    /// Uniaxial stress σ [F/L²].
    using stress_type = Stress<1>;
    /// Tangent [E] as a 1 × 1 Eigen matrix [F/L²].
    using tangent_type = Eigen::Matrix<double, 1, 1>;

    /// Constitutive space of the law, mat::Uniaxial.
    using space_type = Uniaxial;

    /// Storage of the last committed strain at one site, LastStorage<strain_type>.
    using storage_type = LastStorage<strain_type>;

    /// Spatial dimension of the strain, 1.
    static constexpr std::size_t dim = strain_type::dim;
    /// Number of strain components, 1.
    static constexpr std::size_t num_strains_ = strain_type::num_components;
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
    stress_type stress(const strain_type& strain) const
    {
        stress_type stress;
        stress.set_components(E_ * strain.components());
        return stress;
    }

    /// Tangent [E]. The argument is ignored because E does not depend on ε.
    ///
    /// \param k  strain at which the tangent is requested (unused)
    /// \return   the 1 × 1 matrix [E] [F/L²]
    tangent_type tangent([[maybe_unused]] const strain_type& k) const
    {
        tangent_type C;
        C(0, 0) = E_;
        return C;
    }

    /// Constant tangent [E] without a strain argument, the overload mat::LinearLaw requires.
    tangent_type tangent() const
    {
        tangent_type C;
        C(0, 0) = E_;
        return C;
    }

    /// Response at a strain. See mat::ConstitutiveLaw.
    ///
    /// \tparam LawType  this law or one derived from it
    /// \param in   strain ε
    /// \param out  stress σ = D ε and, when requested, the tangent D
    /// \return  LawStatus::solved, because the response is explicit
    template <std::derived_from<LinearElastic> LawType>
    LawStatus respond(const LawInput<LawType>& in, LawOutput<LawType>& out) const
    {
        out.stress.set_components(E_ * in.strain.components());
        if (out.tangent != nullptr) {
            (*out.tangent)(0, 0) = E_;
        }
        return LawStatus::solved;
    }

    /// Tangent D, which no trial changes.
    ///
    /// \tparam LawType  this law or one derived from it
    /// \param tangent  D to write
    template <std::derived_from<LinearElastic> LawType>
    void linearize(const LawInput<LawType>&, const LawTrial<LawType>&, tangent_type& tangent) const
    {
        tangent(0, 0) = E_;
    }

    /// Sets the Young's modulus E [F/L²]. Same effect as update_elasticity().
    constexpr void set_parameter(double value) { E_ = value; }
    /// Sets the Young's modulus E [F/L²]. Same effect as set_parameter().
    constexpr void update_elasticity(double young_mod) { E_ = young_mod; }

    /// Law with Young's modulus E.
    ///
    /// \param young_modulus  Young's modulus E [F/L²]
    constexpr explicit LinearElastic(double young_modulus) : E_{young_modulus} {}
    /// Law with E = 0.
    constexpr LinearElastic() = default;
    /// Destructor.
    constexpr ~LinearElastic() = default;

    /// Writes E to a stream.
    ///
    /// \param os  stream that receives the text, std::cout by default
    void print_parameters(std::ostream& os = std::cout) const
    {
        os << "Young's modulus (E): " << E_ << std::endl;
    }
};

// Compile-time check that the uniaxial specialization models mat::LinearLaw.
static_assert(LinearLaw<LinearElastic<Uniaxial>>, "LinearElastic<Uniaxial> must satisfy LinearLaw");
static_assert(LinearizableLaw<LinearElastic<Uniaxial>>,
              "LinearElastic<Uniaxial> must satisfy LinearizableLaw");

} // namespace fall_n::mat::detail
