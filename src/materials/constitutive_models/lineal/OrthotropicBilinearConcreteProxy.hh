#ifndef FALL_N_CONSTITUTIVE_ORTHOTROPIC_BILINEAR_CONCRETE_PROXY_HH
#define FALL_N_CONSTITUTIVE_ORTHOTROPIC_BILINEAR_CONCRETE_PROXY_HH

/// \file
/// Path-independent bilinear bimodular law for a 3D concrete host. OrthotropicBilinearConcreteProxy
/// adds to the law of OrthotropicBimodularConcreteProxy a knee in tension and a knee in compression
/// on each normal axis, past which the slope drops to a fraction of the initial modulus. The
/// response is a function of the current strain only. The law is defined in this library and has
/// no bibliography source.

#include "ElasticRelation.hh"

#include <array>
#include <algorithm>
#include <cmath>

/// Bilinear bimodular concrete law, a function of the current strain with no internal variables.
///
/// On each normal axis i ∈ {xx, yy, zz}, with the knee strains ε_yt,i = σ_yt,i/E_t,i and
/// ε_yc,i = σ_yc,i/E_c,i,
///
///   σᵢ = E_t,i εᵢ                               for 0 ≤ εᵢ ≤ ε_yt,i
///   σᵢ = σ_yt,i + h_t,i E_t,i (εᵢ − ε_yt,i)     for εᵢ > ε_yt,i
///   σᵢ = E_c,i εᵢ                               for −ε_yc,i ≤ εᵢ < 0
///   σᵢ = −σ_yc,i + h_c,i E_c,i (εᵢ + ε_yc,i)    for εᵢ < −ε_yc,i
///
/// and each engineering shear strain γⱼ with j ∈ {yz, xz, xy} gives τⱼ = Gⱼ γⱼ. The knee stresses
/// σ_yt,i and σ_yc,i are positive magnitudes and the slope ratios h_t,i and h_c,i lie in [0, 1], so
/// both branches keep a non-negative slope past the knee and the law does not soften. D is
/// diagonal, with one of four moduli on each normal axis and no Poisson coupling. Unloading
/// retraces loading, so the law has no hysteresis. It serves the purpose of
/// OrthotropicBimodularConcreteProxy with a strength limit added on each axis. Moduli and stresses
/// are in MPa, as the member names state.
class OrthotropicBilinearConcreteProxy {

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
    /// Initial compression moduli E_c,i of the normal axes xx, yy, zz [F/L²].
    std::array<double, 3> compression_initial_moduli_mpa_{};
    /// Initial tension moduli E_t,i of the normal axes xx, yy, zz [F/L²].
    std::array<double, 3> tension_initial_moduli_mpa_{};

    /// Compression knee stresses σ_yc,i, positive magnitudes [F/L²].
    std::array<double, 3> compression_yield_stress_mpa_{};
    /// Tension knee stresses σ_yt,i, positive magnitudes [F/L²].
    std::array<double, 3> tension_yield_stress_mpa_{};

    /// Ratios h_c,i ∈ [0, 1] of the slope past the compression knee to E_c,i [-].
    std::array<double, 3> compression_hardening_ratio_{};
    /// Ratios h_t,i ∈ [0, 1] of the slope past the tension knee to E_t,i [-].
    std::array<double, 3> tension_hardening_ratio_{};

    /// Shear moduli Gⱼ of the shear components yz, xz, xy [F/L²].
    std::array<double, 3> shear_moduli_mpa_{};

    /// Clamps a slope ratio to [0, 1].
    [[nodiscard]] static double clamp_ratio(double value) noexcept
    {
        return std::clamp(value, 0.0, 1.0);
    }

    /// Stress and tangent of one normal axis.
    struct AxisResponse {
        double stress{0.0};   ///< Normal stress σᵢ [F/L²].
        double tangent{0.0};  ///< Tangent dσᵢ/dεᵢ [F/L²].
    };

    /// Evaluates the bilinear envelope of one normal axis.
    ///
    /// At εᵢ = 0 the tension branch applies, and at a knee the slope before the knee. A zero
    /// initial modulus sets the knee strain to zero, so that axis jumps to ±σ_y with a zero
    /// tangent for any nonzero strain of that sign.
    ///
    /// \param axis              normal axis index 0, 1 or 2 (xx, yy, zz)
    /// \param strain_component  normal strain εᵢ [-]
    /// \return                  σᵢ and dσᵢ/dεᵢ [F/L²]
    /// \pre   axis < 3 (not checked)
    [[nodiscard]] AxisResponse axis_response(
        std::size_t axis,
        double strain_component) const noexcept
    {
        if (strain_component >= 0.0) {
            const double Et = tension_initial_moduli_mpa_[axis];
            const double sy = tension_yield_stress_mpa_[axis];
            const double ht = tension_hardening_ratio_[axis];
            const double ey = (Et > 0.0) ? (sy / Et) : 0.0;
            if (strain_component <= ey) {
                return AxisResponse{Et * strain_component, Et};
            }
            const double Et_post = ht * Et;
            return AxisResponse{sy + Et_post * (strain_component - ey),
                                Et_post};
        }
        const double Ec = compression_initial_moduli_mpa_[axis];
        const double sy = compression_yield_stress_mpa_[axis];
        const double hc = compression_hardening_ratio_[axis];
        const double ey = (Ec > 0.0) ? (sy / Ec) : 0.0;
        if (-strain_component <= ey) {
            return AxisResponse{Ec * strain_component, Ec};
        }
        const double Ec_post = hc * Ec;
        return AxisResponse{-sy + Ec_post * (strain_component + ey),
                            Ec_post};
    }

public:
    /// Law with all parameters zero, so σ = 0 and D = 0.
    OrthotropicBilinearConcreteProxy() = default;

    /// Law with parameters given per axis.
    ///
    /// Moduli and knee stresses are stored as given; the slope ratios are clamped to [0, 1].
    ///
    /// \param compression_initial_moduli_mpa  E_c,i of the normal axes xx, yy, zz [F/L²]
    /// \param tension_initial_moduli_mpa      E_t,i of the normal axes xx, yy, zz [F/L²]
    /// \param compression_yield_stress_mpa    σ_yc,i, positive magnitudes [F/L²]
    /// \param tension_yield_stress_mpa        σ_yt,i, positive magnitudes [F/L²]
    /// \param compression_hardening_ratio     h_c,i [-]
    /// \param tension_hardening_ratio         h_t,i [-]
    /// \param shear_moduli_mpa                Gⱼ of the shear components yz, xz, xy [F/L²]
    /// \pre   moduli and knee stresses positive (not checked)
    OrthotropicBilinearConcreteProxy(
        const std::array<double, 3>& compression_initial_moduli_mpa,
        const std::array<double, 3>& tension_initial_moduli_mpa,
        const std::array<double, 3>& compression_yield_stress_mpa,
        const std::array<double, 3>& tension_yield_stress_mpa,
        const std::array<double, 3>& compression_hardening_ratio,
        const std::array<double, 3>& tension_hardening_ratio,
        const std::array<double, 3>& shear_moduli_mpa)
        : compression_initial_moduli_mpa_{compression_initial_moduli_mpa},
          tension_initial_moduli_mpa_{tension_initial_moduli_mpa},
          compression_yield_stress_mpa_{compression_yield_stress_mpa},
          tension_yield_stress_mpa_{tension_yield_stress_mpa},
          shear_moduli_mpa_{shear_moduli_mpa}
    {
        for (std::size_t i = 0; i < 3; ++i) {
            compression_hardening_ratio_[i] =
                clamp_ratio(compression_hardening_ratio[i]);
            tension_hardening_ratio_[i] =
                clamp_ratio(tension_hardening_ratio[i]);
        }
    }

    /// Law with the same parameters on every axis, in the form of the bimodular constructor.
    ///
    /// Sets E_c,i = E_c and E_t,i = r E_c with r clamped to [0, 1], the knee stresses to
    /// max(σ_y, 0), the slope ratios clamped to [0, 1], and Gⱼ = max(s E_c/(2(1 + ν)), 0) with ν
    /// clamped to [−0.99, 0.49]. ν enters only through Gⱼ, since the law has no Poisson coupling.
    ///
    /// \param compression_modulus_mpa       compression modulus E_c [F/L²]
    /// \param compression_yield_stress_mpa  compression knee stress σ_yc [F/L²]
    /// \param compression_hardening         slope ratio h_c past the compression knee [-]
    /// \param tension_modulus_ratio         ratio r = E_t/E_c [-]
    /// \param tension_yield_stress_mpa      tension knee stress σ_yt [F/L²]
    /// \param tension_softening             slope ratio h_t past the tension knee [-]; clamped to
    ///                                      [0, 1], so the tensile slope stays non-negative, and a
    ///                                      small value such as 1e-2 keeps a nonzero tangent
    /// \param poisson_like_ratio            ratio ν that sets the shear modulus [-], 0.20 by default
    /// \param shear_scale                   factor s on the isotropic shear modulus [-], 1 by default
    OrthotropicBilinearConcreteProxy(
        double compression_modulus_mpa,
        double compression_yield_stress_mpa,
        double compression_hardening,
        double tension_modulus_ratio,
        double tension_yield_stress_mpa,
        double tension_softening,
        double poisson_like_ratio = 0.20,
        double shear_scale = 1.0)
    {
        const double bounded_tension_ratio =
            std::clamp(tension_modulus_ratio, 0.0, 1.0);
        const double bounded_poisson =
            std::clamp(poisson_like_ratio, -0.99, 0.49);
        const double tension_modulus =
            bounded_tension_ratio * compression_modulus_mpa;
        const double reference_shear =
            compression_modulus_mpa / (2.0 * (1.0 + bounded_poisson));
        const double shear_modulus =
            std::max(reference_shear * shear_scale, 0.0);

        compression_initial_moduli_mpa_.fill(compression_modulus_mpa);
        tension_initial_moduli_mpa_.fill(tension_modulus);
        compression_yield_stress_mpa_.fill(
            std::max(compression_yield_stress_mpa, 0.0));
        tension_yield_stress_mpa_.fill(
            std::max(tension_yield_stress_mpa, 0.0));
        compression_hardening_ratio_.fill(clamp_ratio(compression_hardening));
        tension_hardening_ratio_.fill(clamp_ratio(tension_softening));
        shear_moduli_mpa_.fill(shear_modulus);
    }

    /// Initial compression moduli E_c,i of the normal axes xx, yy, zz [F/L²].
    [[nodiscard]] const auto& compression_initial_moduli_mpa() const noexcept
    {
        return compression_initial_moduli_mpa_;
    }

    /// Initial tension moduli E_t,i of the normal axes xx, yy, zz [F/L²].
    [[nodiscard]] const auto& tension_initial_moduli_mpa() const noexcept
    {
        return tension_initial_moduli_mpa_;
    }

    /// Compression knee stresses σ_yc,i [F/L²].
    [[nodiscard]] const auto& compression_yield_stress_mpa() const noexcept
    {
        return compression_yield_stress_mpa_;
    }

    /// Tension knee stresses σ_yt,i [F/L²].
    [[nodiscard]] const auto& tension_yield_stress_mpa() const noexcept
    {
        return tension_yield_stress_mpa_;
    }

    /// Slope ratios h_c,i past the compression knee [-].
    [[nodiscard]] const auto& compression_hardening_ratio() const noexcept
    {
        return compression_hardening_ratio_;
    }

    /// Slope ratios h_t,i past the tension knee [-].
    [[nodiscard]] const auto& tension_hardening_ratio() const noexcept
    {
        return tension_hardening_ratio_;
    }

    /// Shear moduli Gⱼ of the shear components yz, xz, xy [F/L²].
    [[nodiscard]] const auto& shear_moduli_mpa() const noexcept
    {
        return shear_moduli_mpa_;
    }

    /// Diagonal tangent D at the given strain: the envelope slopes on the normal axes, Gⱼ in shear.
    ///
    /// \param strain  strain ε in engineering Voigt order [-]
    /// \return        6 × 6 diagonal tangent [F/L²]
    [[nodiscard]] tangent_type tangent(const strain_type& strain) const
    {
        tangent_type C = tangent_type::Zero();
        C(0, 0) = axis_response(0, strain[0]).tangent;
        C(1, 1) = axis_response(1, strain[1]).tangent;
        C(2, 2) = axis_response(2, strain[2]).tangent;
        C(3, 3) = shear_moduli_mpa_[0];
        C(4, 4) = shear_moduli_mpa_[1];
        C(5, 5) = shear_moduli_mpa_[2];
        return C;
    }

    /// Stress σ: the bilinear envelope on the normal axes and τⱼ = Gⱼ γⱼ in shear.
    ///
    /// \param strain  strain ε in engineering Voigt order [-]
    /// \return        stress σ [F/L²]
    [[nodiscard]] stress_type stress(const strain_type& strain) const
    {
        stress_type stress;
        Eigen::Matrix<double, 6, 1> s = Eigen::Matrix<double, 6, 1>::Zero();
        s[0] = axis_response(0, strain[0]).stress;
        s[1] = axis_response(1, strain[1]).stress;
        s[2] = axis_response(2, strain[2]).stress;
        s[3] = shear_moduli_mpa_[0] * strain[3];
        s[4] = shear_moduli_mpa_[1] * strain[4];
        s[5] = shear_moduli_mpa_[2] * strain[5];
        stress.set_components(s);
        return stress;
    }
};

// Compile-time check that the law models mat::Law.
static_assert(
    fall_n::mat::Law<OrthotropicBilinearConcreteProxy>,
    "OrthotropicBilinearConcreteProxy must satisfy ConstitutiveRelation");

#endif // FALL_N_CONSTITUTIVE_ORTHOTROPIC_BILINEAR_CONCRETE_PROXY_HH
