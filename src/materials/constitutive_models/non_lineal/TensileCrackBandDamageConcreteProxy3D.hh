#ifndef FALL_N_TENSILE_CRACK_BAND_DAMAGE_CONCRETE_PROXY_3D_HH
#define FALL_N_TENSILE_CRACK_BAND_DAMAGE_CONCRETE_PROXY_3D_HH

/// \file
/// Concrete proxy TensileCrackBandDamageConcreteProxy3D and its state: diagonal bimodular
/// stiffness in engineering Voigt form, a scalar tensile damage driven by the equivalent strain
/// of Mazars, and exponential softening regularized by a crack-band width
/// [BazantOh1983_CrackBandConcrete]. Compression stays linear elastic.

#include "../../ConstitutiveRelation.hh"
#include "../../ConstitutiveState.hh"
#include "../../MaterialPolicy.hh"
#include "../../MaterialBranch.hh"
#include "../../InternalFieldSnapshot.hh"
#include "../../DeformationLaw.hh"

#include <algorithm>
#include <array>
#include <cmath>

#include <Eigen/Dense>

/// Committed history of one TensileCrackBandDamageConcreteProxy3D material point.
///
/// Once the damage is positive the law records one smeared crack, normal to the direction of
/// the largest principal strain at the last commit where that strain was tensile.
struct TensileCrackBandDamageConcreteProxy3DState {
    /// Voigt vector of six components.
    using Vec6 = Eigen::Matrix<double, 6, 1>;

    /// Largest equivalent tensile strain κ reached at a commit [-].
    double kappa{0.0};
    /// Tensile damage d(κ) in [0, 1 − r_t] [-].
    double damage{0.0};

    /// Strain of the last commit, [ε_xx, ε_yy, ε_zz, γ_yz, γ_xz, γ_xy] with engineering shear [-].
    Vec6 eps_committed = Vec6::Zero();
    /// Stress of the last commit, [σ_xx, σ_yy, σ_zz, σ_yz, σ_xz, σ_xy] [F/L²].
    Vec6 sigma_committed = Vec6::Zero();

    /// Number of cracks: 1 once d > 10⁻¹², 0 before.
    int num_cracks{0};
    /// Unit crack normals. The law sets the first one; the others keep their initial values.
    std::array<Eigen::Vector3d, 3> crack_normals{
        Eigen::Vector3d::UnitZ(),
        Eigen::Vector3d::UnitX(),
        Eigen::Vector3d::UnitY()};
    /// First entry: tensile principal strain past cracking, max(ε_I − ε_cr, 0), at the last
    /// commit. The other entries are zero [-].
    std::array<double, 3> crack_strain{0.0, 0.0, 0.0};
    /// Running maximum of each crack_strain entry [-].
    std::array<double, 3> crack_strain_max{0.0, 0.0, 0.0};
    /// First entry: ε_I ≤ 0 at the last commit. The other entries are true once cracked.
    std::array<bool, 3> crack_closed{false, false, false};

    /// Meaning of max_principal and max_shear: peaks of the principal stresses.
    static constexpr fall_n::mat::PeakMeasure fracture_history_measure =
        fall_n::mat::PeakMeasure::principal_peak;
    /// Largest tensile principal stress max(σ₁, 0) reached at a commit [F/L²].
    double max_principal{0.0};
    /// Largest Tresca radius (σ₁ − σ₃)/2 reached at a commit [F/L²].
    double max_shear{0.0};

    /// Tensile damage d [-].
    [[nodiscard]] double d() const noexcept { return damage; }
};

namespace fall_n::mat {

/// Writes the damage, the smeared crack and the stress peaks into an output snapshot.
///
/// \param s    committed state of one material point
/// \param out  snapshot that receives damage, the crack fields and the fracture history
inline void fields(const TensileCrackBandDamageConcreteProxy3DState& s, FieldSnapshot& out)
{
    out.damage = s.damage;
    set_cracks(out, s);
    set_fracture_history(out, s.max_principal, s.max_shear, s.fracture_history_measure);
}
static_assert(FieldSource<TensileCrackBandDamageConcreteProxy3DState>);

}  // namespace fall_n::mat

/// Concrete proxy with diagonal bimodular stiffness and a scalar tensile damage.
///
/// In the engineering Voigt order [ε_xx, ε_yy, ε_zz, γ_yz, γ_xz, γ_xy] the stiffness is diagonal,
/// without Poisson coupling between normal components; ν enters only through G = E_c/(2(1 + ν)):
///   σ_i = max((1 − d) E_t, r_t E_t) ε_i  for ε_i ≥ 0,   σ_i = E_c ε_i  for ε_i < 0,
///   τ_j = max(r_s, 1 − d) G γ_j.
/// The damage is driven by the equivalent strain of Mazars, the norm of the positive parts of
/// the principal strains ε_k, through its largest value κ over the history:
///   ε̃ = √(Σ_k ⟨ε_k⟩₊²),   κ = max ε̃,
///   d(κ) = 1 − f_t exp(−(κ − ε_cr)/ε_f) / (E_t κ)  for κ > ε_cr,  0 otherwise,
///   ε_cr = f_t/E_t,   ε_f = G_f/(f_t h),
/// clamped to [0, 1 − r_t]. Under uniaxial tension the stress past the peak is
/// σ = f_t exp(−(ε − ε_cr)/ε_f), whose area beyond ε_cr is G_f/h per unit volume, which makes
/// the dissipated energy independent of the element size h [BazantOh1983_CrackBandConcrete].
///
/// Deviation from [BazantOh1983_CrackBandConcrete]: the softening branch is exponential instead
/// of linear. ε_f sets the area beyond ε_cr to G_f/h, so the energy dissipated per unit volume
/// at full softening, the whole area under the curve, is G_f/h + f_t²/(2E_t).
///
/// tangent() returns the secant stiffness at the trial damage, so that σ = D ε; it omits the
/// derivative of d and is not the consistent tangent once the damage grows.
class TensileCrackBandDamageConcreteProxy3D {

public:
    /// Three-dimensional constitutive space of the law.
    using space_type = fall_n::mat::Solid3D;
    /// Small strain ε in engineering Voigt form [ε_xx, ε_yy, ε_zz, γ_yz, γ_xz, γ_xy] [-].
    using strain_type = typename space_type::strain_type;
    /// Stress σ in Voigt form [σ_xx, σ_yy, σ_zz, σ_yz, σ_xz, σ_xy] [F/L²].
    using stress_type = typename space_type::stress_type;
    /// 6×6 material tangent D [F/L²].
    using tangent_type = fall_n::mat::TangentMatrix<strain_type, stress_type>;
    /// Committed history of one material point.
    using state_type = TensileCrackBandDamageConcreteProxy3DState;

    /// Alias of strain_type.
    using StrainT = strain_type;
    /// Alias of stress_type.
    using StressT = stress_type;
    /// Storage of the last committed strain at a material point that holds this law.
    using storage_type = CommittedConstitutiveState<strain_type>;
    /// Alias of storage_type.
    using MaterialStateT = storage_type;
    /// Alias of storage_type::StateVariableT, the stored strain type, equal to strain_type.
    using StateVariableT = typename storage_type::StateVariableT;

    /// Spatial dimension, three.
    static constexpr std::size_t dim = strain_type::dim;
    /// Number of Voigt components, six.
    static constexpr std::size_t num_components = strain_type::num_components;

private:
    /// Voigt vector of six components.
    using Vec6 = Eigen::Matrix<double, 6, 1>;
    /// 3×3 tensor.
    using Mat3 = Eigen::Matrix3d;

    /// Principal strains of a trial strain and the quantities derived from them.
    struct PrincipalStrainState {
        /// Principal strains in ascending order, ε_III ≤ ε_II ≤ ε_I [-].
        Eigen::Vector3d values = Eigen::Vector3d::Zero();
        /// Principal directions, one unit column per entry of values.
        Mat3 vectors = Mat3::Identity();
        /// Equivalent strain of Mazars, √(Σ_k ⟨ε_k⟩₊²) [-].
        double equivalent_tensile_strain{0.0};
        /// Largest principal strain ε_I [-].
        double max_principal_strain{0.0};
        /// Unit direction of ε_I.
        Eigen::Vector3d max_principal_direction = Eigen::Vector3d::UnitZ();
    };

    /// Normal modulus in compression E_c [F/L²]; it also sets G.
    double compression_modulus_mpa_{1.0};
    /// Normal modulus in tension before damage, E_t [F/L²].
    double tension_modulus_mpa_{0.1};
    /// Elastic shear modulus G = E_c/(2(1 + ν)) [F/L²].
    double G_{1.0};
    /// Tensile strength f_t [F/L²].
    double tensile_strength_mpa_{0.1};
    /// Fracture energy G_f [F/L].
    double fracture_energy_nmm_{0.06};
    /// Crack-band width h, the characteristic length of the element [L].
    double characteristic_length_mm_{100.0};
    /// Lower bound r_t of the retained tensile stiffness fraction 1 − d [-].
    double residual_tension_stiffness_ratio_{1.0e-4};
    /// Lower bound r_s of the retained shear stiffness fraction [-].
    double residual_shear_stiffness_ratio_{0.20};

    /// Symmetric strain tensor from an engineering Voigt strain; the shear entries are γ/2.
    [[nodiscard]] static Mat3 strain_tensor_from_voigt(
        const strain_type& strain) noexcept
    {
        Mat3 eps = Mat3::Zero();
        eps(0, 0) = strain[0];
        eps(1, 1) = strain[1];
        eps(2, 2) = strain[2];
        eps(1, 2) = eps(2, 1) = 0.5 * strain[3];
        eps(0, 2) = eps(2, 0) = 0.5 * strain[4];
        eps(0, 1) = eps(1, 0) = 0.5 * strain[5];
        return eps;
    }

    /// Symmetric stress tensor from a Voigt stress; the shear entries are copied without factors.
    [[nodiscard]] static Mat3 stress_tensor_from_voigt(
        const Vec6& stress) noexcept
    {
        Mat3 sig = Mat3::Zero();
        sig(0, 0) = stress(0);
        sig(1, 1) = stress(1);
        sig(2, 2) = stress(2);
        sig(1, 2) = sig(2, 1) = stress(3);
        sig(0, 2) = sig(2, 0) = stress(4);
        sig(0, 1) = sig(1, 0) = stress(5);
        return sig;
    }

    /// Principal strains, their directions and the equivalent strain of Mazars of a trial strain.
    [[nodiscard]] static PrincipalStrainState principal_strain_state(
        const strain_type& strain)
    {
        PrincipalStrainState out;
        Eigen::SelfAdjointEigenSolver<Mat3> solver{
            strain_tensor_from_voigt(strain)};

        out.values = solver.eigenvalues();
        out.vectors = solver.eigenvectors();
        out.max_principal_strain = out.values(2);
        out.max_principal_direction = out.vectors.col(2).normalized();

        double positive_norm_sq = 0.0;
        for (Eigen::Index i = 0; i < 3; ++i) {
            const double positive_part = std::max(out.values(i), 0.0);
            positive_norm_sq += positive_part * positive_part;
        }
        out.equivalent_tensile_strain = std::sqrt(positive_norm_sq);
        return out;
    }

    /// Cracking strain ε_cr = f_t/E_t [-].
    [[nodiscard]] double cracking_strain() const noexcept
    {
        return tensile_strength_mpa_ /
               std::max(tension_modulus_mpa_, 1.0e-12);
    }

    /// Decay strain ε_f = G_f/(f_t h) of the exponential softening [-].
    [[nodiscard]] double softening_strain_scale() const noexcept
    {
        return fracture_energy_nmm_ /
               std::max(
                   tensile_strength_mpa_ * characteristic_length_mm_,
                   1.0e-12);
    }

    /// Secant damage d(κ) of the exponential softening curve, clamped to [0, 1 − r_t].
    ///
    /// \param kappa  equivalent tensile strain κ [-]
    /// \return       damage d [-]; zero for κ ≤ ε_cr
    [[nodiscard]] double damage_from_kappa(double kappa) const noexcept
    {
        const double eps0 = cracking_strain();
        if (kappa <= eps0 || eps0 <= 0.0) {
            return 0.0;
        }

        const double eps_f = std::max(softening_strain_scale(), 1.0e-12);
        const double softening_stress =
            tensile_strength_mpa_ *
            std::exp(-(kappa - eps0) / eps_f);
        const double secant_damage =
            1.0 - softening_stress /
                      std::max(tension_modulus_mpa_ * kappa, 1.0e-12);
        const double max_damage =
            1.0 - std::clamp(
                      residual_tension_stiffness_ratio_, 1.0e-8, 1.0);

        return std::clamp(secant_damage, 0.0, max_damage);
    }

    /// Damage at a trial strain, d(max(κ, ε̃)), without changing the committed state [-].
    [[nodiscard]] double trial_damage(
        const strain_type& strain,
        const state_type& alpha) const
    {
        const auto principal = principal_strain_state(strain);
        return damage_from_kappa(
            std::max(alpha.kappa, principal.equivalent_tensile_strain));
    }

    /// Secant normal modulus of one axis: max((1 − d) E_t, r_t E_t) in tension, E_c in compression.
    ///
    /// \param axis              index of the normal component; the modulus does not depend on it
    /// \param strain_component  normal strain of the axis [-]
    /// \param damage            tensile damage d [-]
    /// \return                  secant modulus [F/L²]
    [[nodiscard]] double normal_modulus_for_axis(
        std::size_t axis,
        double strain_component,
        double damage) const noexcept
    {
        (void)axis;
        if (strain_component >= 0.0) {
            return std::max(
                (1.0 - damage) * tension_modulus_mpa_,
                residual_tension_stiffness_ratio_ * tension_modulus_mpa_);
        }
        return compression_modulus_mpa_;
    }

    /// Damaged shear modulus max(r_s, 1 − d) G [F/L²].
    [[nodiscard]] double damaged_shear_modulus(double damage) const noexcept
    {
        const double retained_fraction =
            std::max(residual_shear_stiffness_ratio_, 1.0 - damage);
        return retained_fraction * G_;
    }

    /// Diagonal secant stiffness at a strain and a damage value [F/L²].
    [[nodiscard]] tangent_type secant_tangent(
        const strain_type& strain,
        double damage) const
    {
        tangent_type C = tangent_type::Zero();
        C(0, 0) = normal_modulus_for_axis(0, strain[0], damage);
        C(1, 1) = normal_modulus_for_axis(1, strain[1], damage);
        C(2, 2) = normal_modulus_for_axis(2, strain[2], damage);
        const double Gd = damaged_shear_modulus(damage);
        C(3, 3) = Gd;
        C(4, 4) = Gd;
        C(5, 5) = Gd;
        return C;
    }

    /// Voigt stress σ = D_sec ε at a strain and a damage value [F/L²].
    [[nodiscard]] Vec6 stress_components(
        const strain_type& strain,
        double damage) const
    {
        return secant_tangent(strain, damage) * strain.components();
    }

    /// State after a commit at a converged strain: κ, d, the crack fields and the stress peaks.
    ///
    /// \param strain  converged strain ε [-]
    /// \param alpha   committed state before the commit
    /// \return        committed state after the commit
    [[nodiscard]] state_type evolved_state(
        const strain_type& strain,
        const state_type& alpha) const
    {
        auto next = alpha;
        const auto principal = principal_strain_state(strain);

        next.kappa = std::max(
            alpha.kappa,
            principal.equivalent_tensile_strain);
        next.damage = damage_from_kappa(next.kappa);

        const Vec6 stress = stress_components(strain, next.damage);
        next.eps_committed = strain.components();
        next.sigma_committed = stress;

        // The 1e-12 threshold separates round-off damage from a crack.
        if (next.damage > 1.0e-12) {
            next.num_cracks = 1;
            if (principal.max_principal_strain > 0.0) {
                next.crack_normals[0] = principal.max_principal_direction;
            }
            next.crack_strain[0] =
                std::max(principal.max_principal_strain -
                             cracking_strain(),
                         0.0);
            next.crack_strain_max[0] =
                std::max(alpha.crack_strain_max[0], next.crack_strain[0]);
            next.crack_closed[0] = principal.max_principal_strain <= 0.0;

            for (std::size_t i = 1; i < 3; ++i) {
                next.crack_strain[i] = 0.0;
                next.crack_strain_max[i] = alpha.crack_strain_max[i];
                next.crack_closed[i] = true;
            }
        } else {
            next.num_cracks = 0;
            next.crack_strain = {0.0, 0.0, 0.0};
            next.crack_closed = {false, false, false};
        }

        // Eigenvalues in ascending order: stress_principal(2) = σ₁, stress_principal(0) = σ₃.
        Eigen::SelfAdjointEigenSolver<Mat3> stress_solver{
            stress_tensor_from_voigt(stress)};
        const auto stress_principal = stress_solver.eigenvalues();
        const double sigma_o =
            std::max(stress_principal(2), 0.0);
        const double tau_o =
            0.5 * std::max(
                      stress_principal(2) - stress_principal(0),
                      0.0);
        next.max_principal = std::max(alpha.max_principal, sigma_o);
        next.max_shear = std::max(alpha.max_shear, tau_o);

        return next;
    }

public:
    /// Law with placeholder parameters (E_c = 1, E_t = 0.1, G = 1, f_t = 0.1); use the parameter
    /// constructor for concrete.
    TensileCrackBandDamageConcreteProxy3D() = default;

    /// Proxy from moduli, strength and fracture energy.
    ///
    /// \param compression_modulus_mpa           E_c > 0 [F/L²], floored at 1e-12
    /// \param tension_stiffness_ratio           E_t/E_c, clamped to [0, 1] [-]; E_t is floored
    ///                                          at 1e-12
    /// \param poisson_like_ratio                ν that sets G only, clamped to [−0.99, 0.49] [-]
    /// \param tensile_strength_mpa              f_t > 0 [F/L²], floored at 1e-12
    /// \param fracture_energy_nmm               G_f > 0 [F/L], floored at 1e-12
    /// \param characteristic_length_mm          crack-band width h > 0 [L], floored at 1e-9
    /// \param residual_tension_stiffness_ratio  r_t, clamped to [1e-8, 1] [-]
    /// \param residual_shear_stiffness_ratio    r_s, clamped to [1e-8, 1] [-]
    TensileCrackBandDamageConcreteProxy3D(
        double compression_modulus_mpa,
        double tension_stiffness_ratio,
        double poisson_like_ratio,
        double tensile_strength_mpa,
        double fracture_energy_nmm,
        double characteristic_length_mm,
        double residual_tension_stiffness_ratio = 1.0e-4,
        double residual_shear_stiffness_ratio = 0.20)
        : compression_modulus_mpa_{
              std::max(compression_modulus_mpa, 1.0e-12)},
          tension_modulus_mpa_{
              std::max(compression_modulus_mpa, 1.0e-12) *
              std::clamp(tension_stiffness_ratio, 0.0, 1.0)},
          tensile_strength_mpa_{std::max(tensile_strength_mpa, 1.0e-12)},
          fracture_energy_nmm_{std::max(fracture_energy_nmm, 1.0e-12)},
          characteristic_length_mm_{std::max(characteristic_length_mm, 1.0e-9)},
          residual_tension_stiffness_ratio_{
              std::clamp(residual_tension_stiffness_ratio, 1.0e-8, 1.0)},
          residual_shear_stiffness_ratio_{
              std::clamp(residual_shear_stiffness_ratio, 1.0e-8, 1.0)}
    {
        const double bounded_poisson =
            std::clamp(poisson_like_ratio, -0.99, 0.49);
        G_ =
            compression_modulus_mpa_ / (2.0 * (1.0 + bounded_poisson));
        tension_modulus_mpa_ =
            std::max(tension_modulus_mpa_, 1.0e-12);
    }

    /// Normal modulus in compression E_c [F/L²].
    [[nodiscard]] double compression_modulus_mpa() const noexcept
    {
        return compression_modulus_mpa_;
    }

    /// Normal modulus in tension before damage E_t [F/L²].
    [[nodiscard]] double tension_modulus_mpa() const noexcept
    {
        return tension_modulus_mpa_;
    }

    /// Tensile strength f_t [F/L²].
    [[nodiscard]] double tensile_strength_mpa() const noexcept
    {
        return tensile_strength_mpa_;
    }

    /// Fracture energy G_f [F/L].
    [[nodiscard]] double fracture_energy_nmm() const noexcept
    {
        return fracture_energy_nmm_;
    }

    /// Crack-band width h [L].
    [[nodiscard]] double characteristic_length_mm() const noexcept
    {
        return characteristic_length_mm_;
    }

    /// Stress at a trial strain from a committed state, which is not changed.
    ///
    /// The damage takes its trial value d(max(κ, ε̃)) at the trial strain.
    ///
    /// \param strain  trial strain ε [-]
    /// \param alpha   committed history
    /// \return        stress σ [F/L²]
    [[nodiscard]] stress_type stress(
        const strain_type& strain,
        const state_type& alpha) const
    {
        stress_type stress;
        stress.set_components(
            stress_components(strain, trial_damage(strain, alpha)));
        return stress;
    }

    /// Secant stiffness at a trial strain from a committed state, which is not changed.
    ///
    /// \param strain  trial strain ε [-]
    /// \param alpha   committed history
    /// \return        diagonal secant stiffness D [F/L²]
    [[nodiscard]] tangent_type tangent(
        const strain_type& strain,
        const state_type& alpha) const
    {
        return secant_tangent(strain, trial_damage(strain, alpha));
    }

    /// Advances a committed state to a converged strain.
    ///
    /// \param alpha   committed history, updated in place
    /// \param strain  converged strain ε [-]
    void commit(state_type& alpha, const strain_type& strain) const
    {
        alpha = evolved_state(strain, alpha);
    }

    /// Stress at the active strain of the kinematic measures, read as the small strain ε.
    ///
    /// \param kin    kinematic measures of the integration point
    /// \param alpha  committed history
    /// \return       stress σ [F/L²]
    [[nodiscard]] stress_type stress(
        const fall_n::kin::Measures<3>& kin,
        const state_type& alpha) const
    {
        return stress(
            fall_n::mat::make_strain<strain_type>(kin),
            alpha);
    }

    /// Secant stiffness at the active strain of the kinematic measures.
    ///
    /// \param kin    kinematic measures of the integration point
    /// \param alpha  committed history
    /// \return       diagonal secant stiffness D [F/L²]
    [[nodiscard]] tangent_type tangent(
        const fall_n::kin::Measures<3>& kin,
        const state_type& alpha) const
    {
        return tangent(
            fall_n::mat::make_strain<strain_type>(kin),
            alpha);
    }

    /// Advances a committed state to the active strain of the kinematic measures.
    ///
    /// \param alpha  committed history, updated in place
    /// \param kin    kinematic measures at convergence
    void commit(
        state_type& alpha,
        const fall_n::kin::Measures<3>& kin) const
    {
        commit(alpha, fall_n::mat::make_strain<strain_type>(kin));
    }

    /// Stress at a trial strain from the law's own committed state.
    ///
    /// \param strain  trial strain ε [-]
    /// \return        stress σ [F/L²]
    [[nodiscard]] stress_type stress(const strain_type& strain) const
    {
        return stress(strain, state_);
    }

    /// Secant stiffness at a trial strain from the law's own committed state.
    ///
    /// \param strain  trial strain ε [-]
    /// \return        diagonal secant stiffness D [F/L²]
    [[nodiscard]] tangent_type tangent(const strain_type& strain) const
    {
        return tangent(strain, state_);
    }

    /// Stress at the active strain of the kinematic measures from the law's own committed state.
    ///
    /// \param kin  kinematic measures of the integration point
    /// \return     stress σ [F/L²]
    [[nodiscard]] stress_type stress(
        const fall_n::kin::Measures<3>& kin) const
    {
        return stress(
            fall_n::mat::make_strain<strain_type>(kin));
    }

    /// Secant stiffness at the active strain of the kinematic measures from the law's own state.
    ///
    /// \param kin  kinematic measures of the integration point
    /// \return     diagonal secant stiffness D [F/L²]
    [[nodiscard]] tangent_type tangent(
        const fall_n::kin::Measures<3>& kin) const
    {
        return tangent(fall_n::mat::make_strain<strain_type>(kin));
    }

    /// Advances the law's own committed state to a converged strain.
    ///
    /// \param strain  converged strain ε [-]
    void commit(const strain_type& strain)
    {
        commit(state_, strain);
    }

    /// Advances the law's own committed state to the active strain of the kinematic measures.
    ///
    /// \param kin  kinematic measures at convergence
    void commit(const fall_n::kin::Measures<3>& kin)
    {
        commit(fall_n::mat::make_strain<strain_type>(kin));
    }

    /// The law's own committed state.
    [[nodiscard]] const state_type& state() const
    {
        return state_;
    }

    /// Replaces the law's own committed state, for example with a state built by another model.
    ///
    /// \param state  committed state to copy
    void set_state(const state_type& state)
    {
        state_ = state;
    }

private:
    /// Committed state read by the overloads that take no state argument.
    state_type state_{};
};

static_assert(
    fall_n::mat::Law<TensileCrackBandDamageConcreteProxy3D>,
    "TensileCrackBandDamageConcreteProxy3D must satisfy ConstitutiveRelation");

static_assert(
    fall_n::mat::InelasticLaw<TensileCrackBandDamageConcreteProxy3D>,
    "TensileCrackBandDamageConcreteProxy3D must satisfy InelasticConstitutiveRelation");

static_assert(
    fall_n::mat::DrivenLaw<
        TensileCrackBandDamageConcreteProxy3D>,
    "TensileCrackBandDamageConcreteProxy3D must support external state");

#endif // FALL_N_TENSILE_CRACK_BAND_DAMAGE_CONCRETE_PROXY_3D_HH
