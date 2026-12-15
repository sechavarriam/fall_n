#ifndef FALL_N_CONSTITUTIVE_ORTHOTROPIC_BIMODULAR_CONCRETE_PROXY_HH
#define FALL_N_CONSTITUTIVE_ORTHOTROPIC_BIMODULAR_CONCRETE_PROXY_HH

/// \file
/// Path-independent bimodular elastic law for a 3D concrete host. OrthotropicBimodularConcreteProxy
/// gives each normal axis a tension modulus and a compression modulus, chosen by the sign of the
/// normal strain, and each shear component its own shear modulus, with no Poisson coupling. The
/// law is defined in this library and has no bibliography source.

#include "ElasticRelation.hh"

#include <array>
#include <algorithm>

/// Bimodular elastic concrete law, σᵢ = Eᵢ(sign εᵢ) εᵢ on the normal axes and τⱼ = Gⱼ γⱼ in shear.
///
/// On each normal axis i ∈ {xx, yy, zz} the modulus is the tension modulus E_t,i when εᵢ ≥ 0 and
/// the compression modulus E_c,i when εᵢ < 0. Each engineering shear strain γⱼ with
/// j ∈ {yz, xz, xy} has its own modulus Gⱼ. D is diagonal in Voigt space, hence symmetric, and the
/// moduli may differ per axis, which is what the orthotropic label refers to. The law has no
/// internal variables: it is a function of the current strain, nonlinear only through the switch
/// of modulus at εᵢ = 0, and unloading retraces loading.
///
/// It serves as a reinforced-concrete host that is stiff in compression and soft in tension and
/// leaves all hysteresis to the embedded steel, to check the kinematics and the host–rebar
/// coupling of a model before a path-dependent concrete law is used. Moduli are in MPa, as the
/// member names state.
class OrthotropicBimodularConcreteProxy {

public:
    /// Constitutive space, mat::Solid3D.
    using space_type = fall_n::mat::Solid3D;
    /// Strain<6> in engineering Voigt order {xx, yy, zz, yz, xz, xy} [-].
    using strain_type = typename space_type::strain_type;
    /// Stress<6> in the same order [F/L²].
    using stress_type = typename space_type::stress_type;
    /// 6 × 6 tangent D [F/L²].
    using tangent_type = fall_n::mat::TangentMatrix<strain_type, stress_type>;

    /// Alias of strain_type.
    using StrainT = strain_type;
    /// Alias of stress_type.
    using StressT = stress_type;
    /// Storage of the last committed strain at one site, CommittedConstitutiveState<strain_type>.
    using storage_type = CommittedConstitutiveState<strain_type>;
    /// Alias of storage_type.
    using MaterialStateT = storage_type;
    /// Value that storage_type keeps, the same type as strain_type.
    using StateVariableT = typename storage_type::StateVariableT;

    /// Spatial dimension, 3.
    static constexpr std::size_t dim = strain_type::dim;
    /// Number of Voigt components, 6.
    static constexpr std::size_t num_components = strain_type::num_components;

private:
    /// Compression moduli E_c,i of the normal axes xx, yy, zz [F/L²].
    std::array<double, 3> compression_moduli_mpa_{};
    /// Tension moduli E_t,i of the normal axes xx, yy, zz [F/L²].
    std::array<double, 3> tension_moduli_mpa_{};
    /// Shear moduli Gⱼ of the shear components yz, xz, xy [F/L²].
    std::array<double, 3> shear_moduli_mpa_{};

    /// Modulus of a normal axis for the sign of its strain: E_t,i when εᵢ ≥ 0, E_c,i otherwise.
    ///
    /// \param axis              normal axis index 0, 1 or 2 (xx, yy, zz)
    /// \param strain_component  normal strain εᵢ [-]
    /// \return                  E_t,i or E_c,i [F/L²]
    /// \pre   axis < 3 (not checked)
    [[nodiscard]] double normal_modulus_for_axis(
        std::size_t axis,
        double strain_component) const noexcept
    {
        return strain_component >= 0.0
                   ? tension_moduli_mpa_[axis]
                   : compression_moduli_mpa_[axis];
    }

public:
    /// Law with all moduli zero, so D = 0.
    OrthotropicBimodularConcreteProxy() = default;

    /// Law with moduli given per axis, stored without bounds.
    ///
    /// \param compression_moduli_mpa  E_c,i of the normal axes xx, yy, zz [F/L²]
    /// \param tension_moduli_mpa      E_t,i of the normal axes xx, yy, zz [F/L²]
    /// \param shear_moduli_mpa        Gⱼ of the shear components yz, xz, xy [F/L²]
    OrthotropicBimodularConcreteProxy(
        const std::array<double, 3>& compression_moduli_mpa,
        const std::array<double, 3>& tension_moduli_mpa,
        const std::array<double, 3>& shear_moduli_mpa)
        : compression_moduli_mpa_{compression_moduli_mpa},
          tension_moduli_mpa_{tension_moduli_mpa},
          shear_moduli_mpa_{shear_moduli_mpa}
    {
    }

    /// Law with the same moduli on every axis, built from a compression modulus and two ratios.
    ///
    /// Sets E_c,i = E_c, E_t,i = r E_c with r clamped to [0, 1], and
    /// Gⱼ = max(s E_c/(2(1 + ν)), 0) with ν clamped to [−0.99, 0.49]. ν enters only through Gⱼ,
    /// since the law has no Poisson coupling; the clamp keeps 1 + ν away from zero and ν below the
    /// incompressible limit ½.
    ///
    /// \param compression_modulus_mpa  compression modulus E_c [F/L²]
    /// \param tension_ratio            ratio r = E_t/E_c [-]
    /// \param poisson_like_ratio       ratio ν that sets the shear modulus [-]
    /// \param shear_scale              factor s on the isotropic shear modulus [-], 1 by default
    OrthotropicBimodularConcreteProxy(
        double compression_modulus_mpa,
        double tension_ratio,
        double poisson_like_ratio,
        double shear_scale = 1.0)
    {
        const double bounded_tension_ratio =
            std::clamp(tension_ratio, 0.0, 1.0);
        const double bounded_poisson =
            std::clamp(poisson_like_ratio, -0.99, 0.49);
        const double reference_shear =
            compression_modulus_mpa / (2.0 * (1.0 + bounded_poisson));
        const double tension_modulus =
            bounded_tension_ratio * compression_modulus_mpa;
        const double shear_modulus =
            std::max(reference_shear * shear_scale, 0.0);

        compression_moduli_mpa_.fill(compression_modulus_mpa);
        tension_moduli_mpa_.fill(tension_modulus);
        shear_moduli_mpa_.fill(shear_modulus);
    }

    /// Compression moduli E_c,i of the normal axes xx, yy, zz [F/L²].
    [[nodiscard]] const auto& compression_moduli_mpa() const noexcept
    {
        return compression_moduli_mpa_;
    }

    /// Tension moduli E_t,i of the normal axes xx, yy, zz [F/L²].
    [[nodiscard]] const auto& tension_moduli_mpa() const noexcept
    {
        return tension_moduli_mpa_;
    }

    /// Shear moduli Gⱼ of the shear components yz, xz, xy [F/L²].
    [[nodiscard]] const auto& shear_moduli_mpa() const noexcept
    {
        return shear_moduli_mpa_;
    }

    /// Diagonal tangent D at the given strain.
    ///
    /// The normal entries are E_t,i or E_c,i by the sign of εᵢ, the tension modulus at εᵢ = 0,
    /// and the shear entries are Gⱼ.
    ///
    /// \param strain  strain ε in engineering Voigt order [-]
    /// \return        6 × 6 diagonal tangent [F/L²]
    [[nodiscard]] tangent_type tangent(const strain_type& strain) const
    {
        tangent_type C = tangent_type::Zero();
        C(0, 0) = normal_modulus_for_axis(0, strain[0]);
        C(1, 1) = normal_modulus_for_axis(1, strain[1]);
        C(2, 2) = normal_modulus_for_axis(2, strain[2]);
        C(3, 3) = shear_moduli_mpa_[0];
        C(4, 4) = shear_moduli_mpa_[1];
        C(5, 5) = shear_moduli_mpa_[2];
        return C;
    }

    /// Stress σ = D(ε) ε.
    ///
    /// Each branch is linear through the origin, so D(ε) is both the secant and the tangent.
    ///
    /// \param strain  strain ε in engineering Voigt order [-]
    /// \return        stress σ [F/L²]
    [[nodiscard]] stress_type stress(const strain_type& strain) const
    {
        stress_type stress;
        stress.set_components(tangent(strain) * strain.components());
        return stress;
    }
};

// Compile-time check that the law models mat::Law.
static_assert(
    fall_n::mat::Law<OrthotropicBimodularConcreteProxy>,
    "OrthotropicBimodularConcreteProxy must satisfy ConstitutiveRelation");

#endif // FALL_N_CONSTITUTIVE_ORTHOTROPIC_BIMODULAR_CONCRETE_PROXY_HH
