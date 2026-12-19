#pragma once

/// \file
/// Rotating smeared-crack concrete law fall_n::mat::CyclicCrackBand3D, its state, its tangent
/// modes and its damage drivers: a scalar tensile damage driven by an equivalent strain and
/// regularized by a crack-band width [BazantOh1983_CrackBandConcrete], normal stresses per
/// coordinate axis with crack closure toward a Kent–Park compression envelope
/// [KentPark1971_FlexuralMembersConfinedConcrete], and shear retention by the crack shear law.

#include <fall_n/mat/Law.hh>
#include <fall_n/mat/detail/ConstitutiveState.hh>
#include <fall_n/mat/ConstitutiveSpace.hh>
#include <fall_n/mat/Branch.hh>
#include <fall_n/mat/FieldSnapshot.hh>
#include <fall_n/mat/DeformationLaw.hh>
#include <fall_n/mat/ShearRetention.hh>
#include <fall_n/mat/CrackBandParameters.hh>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include <Eigen/Dense>

/// Committed history of one fall_n::mat::CyclicCrackBand3D material point.
///
/// Once the damage is positive the law records one rotating smeared crack. Its normal follows
/// the direction of the largest principal strain while that strain is tensile and keeps its last
/// direction otherwise.
struct CyclicCrackBandConcrete3DState {
    /// Voigt vector of six components.
    using Vec6 = Eigen::Matrix<double, 6, 1>;

    /// Largest equivalent tensile strain κ reached at a commit, after shielding [-].
    double kappa{0.0};
    /// Tensile damage d(κ) in [0, 1 − r_t] [-].
    double damage{0.0};
    /// Most compressive principal strain ε_III reached at a commit [-]; the shielded damage
    /// driver reads it.
    double eps_min{0.0};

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
inline void fields(const CyclicCrackBandConcrete3DState& s, FieldSnapshot& out)
{
    out.damage = s.damage;
    set_cracks(out, s);
    set_fracture_history(out, s.max_principal, s.max_shear, s.fracture_history_measure);
}
static_assert(FieldSource<CyclicCrackBandConcrete3DState>);

/// Tangent that CyclicCrackBand3D::tangent() returns.
enum class CyclicCrackBandConcrete3DTangentMode {
    /// Diagonal positive stiffness: the damaged secant in tension, the closure-weighted envelope
    /// slope in compression and the retained shear modulus. The default.
    SecantPositive,
    /// Central differences of the stress with two step sizes, taking the finer one. Captures
    /// softening, including negative entries, and is in general not symmetric.
    AdaptiveCentralDifference,
    /// The same central differences, except that a column keeps the SecantPositive column when
    /// its two step sizes differ by more than the validation tolerance, as near a kink.
    AdaptiveCentralDifferenceWithSecantFallback
};

/// Equivalent tensile strain ε̃ that drives the damage of CyclicCrackBand3D.
enum class EquivalentStrain {
    /// Equivalent strain of Mazars, ε̃ = √(Σ_k ⟨ε_k⟩₊²) of the principal strains ε_k. The default.
    mazars,
    /// Modified von Mises strain of de Vree, Brekelmans and van Gils (1995) with k = f_c/f_t and
    /// ν = 0, because the normal stiffness of the law is diagonal:
    ///   ε̃ = [(k − 1) I₁ + √((k − 1)² I₁² + 12 k J₂)]/(2k),
    /// I₁ = tr ε and J₂ the second invariant of the strain deviator. It gives ε under uniaxial
    /// tensile strain and |ε|/k under uniaxial compressive strain.
    de_vree,
    /// Strain of Mazars times a shielding factor of the most compressive principal strain:
    ///   γ = 1 − (1 − γ_res) s(−min(ε_III, ε_min)/ε_sh),   s(t) = t²(3 − 2t),  t in [0, 1],
    /// with γ = 1 without compression. It holds back the damage of a strongly compressed zone
    /// that splits. Because it reads the committed minimum ε_min, a point that has reached
    /// −ε_sh stays shielded after the compression is released.
    mazars_shielded
};

/// Damage driver and tangent of CyclicCrackBand3D.
///
/// The fields follow the order of use: the equivalent strain that drives the damage with its
/// constants, then the tangent that tangent() returns with the steps of its central
/// differences. A field that is not finite, or outside the range its documentation gives, is
/// ignored and the law keeps the default.
struct CyclicCrackBand3DOptions {
    /// Equivalent strain that drives the damage; EquivalentStrain::mazars by default.
    EquivalentStrain driver{EquivalentStrain::mazars};
    /// Ratio k = f_c/f_t of the de Vree equivalent strain [-]; 10 by default, used when > 1.
    double de_vree_k{10.0};
    /// Compressive strain ε_sh at which the compression shield of the shielded driver reaches
    /// γ_res [-]; 10⁻³ by default, used when > 0.
    double shield_strain{1.0e-3};
    /// Residual shielding factor γ_res of the shielded driver [-]; 0 by default, used when in
    /// [0, 1].
    double shield_residual{0.0};
    /// Tangent that tangent() returns; CyclicCrackBandConcrete3DTangentMode::SecantPositive by
    /// default.
    CyclicCrackBandConcrete3DTangentMode tangent{
        CyclicCrackBandConcrete3DTangentMode::SecantPositive};
    /// Relative step of the central differences [-]; 10⁻⁴ by default, used when > 0 and clamped
    /// to [10⁻⁸, 10⁻²] where it is used.
    double h_rel{1.0e-4};
    /// Largest relative difference between the two step sizes for which a finite-difference
    /// column replaces the secant column, in the fallback mode [-]; 0.5 by default, used when
    /// > 0.
    double fd_rtol{0.50};

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const CyclicCrackBand3DOptions&) const = default;
};

/// Rotating smeared-crack concrete with scalar tensile damage, crack-band softening and closure.
///
/// In the engineering Voigt order [ε_xx, ε_yy, ε_zz, γ_yz, γ_xz, γ_xy], a scalar damage is
/// driven by an equivalent tensile strain ε̃ (see EquivalentStrain) through its largest value κ:
///   d(κ) = 1 − f_t exp(−(κ − ε_cr)/ε_f)/(E κ)  for κ > ε_cr,   ε_cr = f_t/E,   ε_f = G_f/(f_t h),
/// clamped to [0, 1 − r_t] [BazantOh1983_CrackBandConcrete]. The normal stresses act per
/// coordinate axis, without Poisson coupling between normal components:
///   σ_i = max((1 − d) E, r_t E) ε_i     for ε_i ≥ 0,
///   σ_i = c(ε_i, κ) σ_KP(ε_i)           for ε_i < 0,
/// with σ_KP the unconfined Kent–Park envelope with peak f'c at ε_c0, descending slope Z and
/// residual r_c f'c [KentPark1971_FlexuralMembersConfinedConcrete], and the closure factor
///   c = ρ + (1 − ρ) s(−ε_i/ε_cl),   ε_cl = max(κ − ε_cr, m ε_cr),   s(t) = t²(3 − 2t),
/// with t clamped to [0, 1] when κ > ε_cr, and c = 1 otherwise; ρ is the fraction of compression
/// carried across an open crack. The shear stresses are τ = β G γ with G = E/(2(1 + ν)) and β
/// the retention of the crack shear transfer law for the opening κ − ε_cr, the damage d, the
/// strain across the crack (closure-gated law) and ε_III (strut shield).
///
/// The crack normal rotates with the largest principal strain direction while that strain is
/// tensile [RotsBlaauwendraad1989_CrackModels] and keeps its last direction otherwise. stress()
/// and commit() share this rule, so committing a converged state does not change its stress.
///
/// Deviation from [BazantOh1983_CrackBandConcrete]: the softening branch is exponential instead
/// of linear. ε_f sets the area beyond ε_cr to G_f/h, so the energy dissipated per unit volume
/// at full softening is G_f/h + f_t²/(2E).
///
/// Known limitations: the damage degrades the tensile stiffness of every coordinate axis in
/// tension, not only across the crack. Compression has no history, so unloading retraces the
/// Kent–Park envelope. The slope of the envelope at the origin, 2 f'c/|ε_c0|, equals E only
/// when E is chosen so. Inputs follow the N–mm–MPa system named by the members; f'c must be in
/// MPa because Z comes from an empirical formula in MPa.
class CyclicCrackBand3D {

public:
    /// Three-dimensional constitutive space of the law.
    using space_type = Solid3D;
    /// Small strain ε in engineering Voigt form [ε_xx, ε_yy, ε_zz, γ_yz, γ_xz, γ_xy] [-].
    using strain_type = typename space_type::strain_type;
    /// Stress σ in Voigt form [σ_xx, σ_yy, σ_zz, σ_yz, σ_xz, σ_xy] [F/L²].
    using stress_type = typename space_type::stress_type;
    /// 6×6 material tangent D [F/L²].
    using tangent_type = TangentMatrix<strain_type, stress_type>;
    /// Committed history of one material point.
    using state_type = CyclicCrackBandConcrete3DState;
    /// Constants of the law.
    using parameters_type = CrackBandParameters;
    /// Damage driver and tangent of the law.
    using options_type = CyclicCrackBand3DOptions;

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
        /// Equivalent strain ε̃ of the damage driver, before shielding [-].
        double equivalent_tensile_strain{0.0};
        /// Largest principal strain ε_I [-].
        double max_principal_strain{0.0};
        /// Unit direction of ε_I.
        Eigen::Vector3d max_principal_direction = Eigen::Vector3d::UnitZ();
    };

    /// Peak compressive strength f'c > 0, in MPa [F/L²].
    double fpc_mpa_{30.0};
    /// Elastic modulus E of the undamaged material [F/L²].
    double elastic_modulus_mpa_{30000.0};
    /// Elastic shear modulus G = E/(2(1 + ν)) [F/L²].
    double G_{12500.0};
    /// Tensile strength f_t [F/L²].
    double tensile_strength_mpa_{0.6};
    /// Fracture energy G_f [F/L].
    double fracture_energy_nmm_{0.06};
    /// Crack-band width h, the characteristic length of the element [L].
    double characteristic_length_mm_{100.0};
    /// Strain at the peak compressive stress ε_c0 < 0 [-].
    double peak_compressive_strain_{-0.002};
    /// Residual compressive strength as a fraction r_c of f'c [-].
    double residual_compressive_strength_ratio_{0.20};
    /// Lower bound r_t of the retained tensile stiffness fraction 1 − d [-].
    double residual_tension_stiffness_ratio_{1.0e-6};
    /// Shear retention of the crack, after admissible(); closure_scale is also the lower bound
    /// m of the closure strain ε_cl in units of ε_cr.
    ShearRetention shear_{};
    /// Fraction ρ of the compressive stress carried across a fully open crack [-].
    double open_crack_compression_transfer_ratio_{0.05};
    /// Slope Z of the descending compression branch, per unit strain [-].
    double kent_park_z_slope_{0.0};
    /// Equivalent strain that drives the damage.
    EquivalentStrain damage_driver_{
        EquivalentStrain::mazars};
    /// Ratio k = f_c/f_t of the de Vree equivalent strain [-].
    double de_vree_k_ratio_{10.0};
    /// Compressive strain ε_sh at which the shield of the shielded driver reaches γ_res [-].
    double compression_shield_strain_{1.0e-3};
    /// Residual shielding factor γ_res of the shielded driver [-].
    double compression_shield_residual_{0.0};
    /// Tangent that tangent() returns.
    CyclicCrackBandConcrete3DTangentMode tangent_mode_{
        CyclicCrackBandConcrete3DTangentMode::SecantPositive};
    /// Relative step of the central differences, clamped to [1e-8, 1e-2] where it is used [-].
    double numerical_tangent_relative_step_{1.0e-4};
    /// Largest relative difference between the two step sizes for which a finite-difference
    /// column replaces the secant column, in the fallback mode [-].
    double numerical_tangent_validation_tolerance_{0.50};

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

    /// Equivalent strain of Mazars, √(Σ_k ⟨ε_k⟩₊²), of the principal strains [-].
    [[nodiscard]] static double mazars_equivalent_strain(
        const Eigen::Vector3d& values) noexcept
    {
        double positive_norm_sq = 0.0;
        for (Eigen::Index i = 0; i < 3; ++i) {
            const double positive_part = std::max(values(i), 0.0);
            positive_norm_sq += positive_part * positive_part;
        }
        return std::sqrt(positive_norm_sq);
    }

    /// Modified von Mises strain of de Vree et al. with ν = 0, of the principal strains [-].
    ///
    /// With a = k − 1: ε̃ = [a I₁ + √(a² I₁² + 12 k J₂)]/(2k), J₂ = ½ Σ_k (ε_k − I₁/3)².
    [[nodiscard]] double de_vree_equivalent_strain(
        const Eigen::Vector3d& values) const noexcept
    {
        const double k = de_vree_k_ratio_;
        const double i1 = values.sum();
        const double mean = i1 / 3.0;
        const double j2 = 0.5 * ((values.array() - mean).square().sum());
        const double a = k - 1.0;
        const double radicand = a * a * i1 * i1 + 12.0 * k * j2;
        return (a * i1 + std::sqrt(std::max(radicand, 0.0))) / (2.0 * k);
    }

    /// Shielding factor γ = 1 − (1 − γ_res) s(−ε/ε_sh) of a compressive principal strain ε [-].
    ///
    /// \return  γ in [γ_res, 1]; 1 for ε ≥ 0 or ε_sh ≤ 0
    [[nodiscard]] double compression_shield_factor(
        double min_principal_strain) const noexcept
    {
        if (min_principal_strain >= 0.0 ||
            compression_shield_strain_ <= 0.0) {
            return 1.0;
        }
        const double t = std::clamp(
            -min_principal_strain / compression_shield_strain_, 0.0, 1.0);
        const double smooth = t * t * (3.0 - 2.0 * t);
        return 1.0 - (1.0 - compression_shield_residual_) * smooth;
    }

    /// Equivalent strain that drives the damage at a trial strain, after shielding [-].
    ///
    /// For the shielded driver the factor γ reads min(ε_III, ε_min), the smaller of the trial
    /// and the committed most compressive principal strains, so the shield stays active after
    /// the compression is released without any further state variable.
    [[nodiscard]] double effective_equivalent_strain(
        const PrincipalStrainState& principal,
        const state_type& alpha) const noexcept
    {
        if (damage_driver_ !=
            EquivalentStrain::mazars_shielded) {
            return principal.equivalent_tensile_strain;
        }
        const double sticky_min = std::min(
            alpha.eps_min, principal.values(0));
        return compression_shield_factor(sticky_min) *
               principal.equivalent_tensile_strain;
    }

    /// Principal strains and directions of a trial strain, with ε̃ of the driver before shielding.
    [[nodiscard]] PrincipalStrainState principal_strain_state(
        const strain_type& strain) const
    {
        PrincipalStrainState out;
        Eigen::SelfAdjointEigenSolver<Mat3> solver{
            strain_tensor_from_voigt(strain)};

        out.values = solver.eigenvalues();
        out.vectors = solver.eigenvectors();
        out.max_principal_strain = out.values(2);
        out.max_principal_direction = out.vectors.col(2).normalized();

        out.equivalent_tensile_strain =
            damage_driver_ ==
                    EquivalentStrain::de_vree
                ? de_vree_equivalent_strain(out.values)
                : mazars_equivalent_strain(out.values);
        return out;
    }

    /// Cracking strain ε_cr = f_t/E [-]; the public cracking_strain() returns it.
    [[nodiscard]] double crack_onset_strain() const noexcept
    {
        return tensile_strength_mpa_ /
               std::max(elastic_modulus_mpa_, 1.0e-12);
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
        const double eps0 = crack_onset_strain();
        if (kappa <= eps0 || eps0 <= 0.0) {
            return 0.0;
        }

        const double eps_f = std::max(softening_strain_scale(), 1.0e-12);
        const double softening_stress =
            tensile_strength_mpa_ *
            std::exp(-(kappa - eps0) / eps_f);
        const double secant_damage =
            1.0 - softening_stress /
                      std::max(elastic_modulus_mpa_ * kappa, 1.0e-12);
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
        return damage_from_kappa(std::max(
            alpha.kappa, effective_equivalent_strain(principal, alpha)));
    }

    /// κ at a trial strain, max(κ, ε̃), without changing the committed state [-].
    [[nodiscard]] double trial_kappa(
        const strain_type& strain,
        const state_type& alpha) const
    {
        const auto principal = principal_strain_state(strain);
        return std::max(
            alpha.kappa, effective_equivalent_strain(principal, alpha));
    }

    /// Unconfined Kent–Park envelope σ_KP(ε) ≤ 0 for ε < 0, and zero for ε ≥ 0 [F/L²].
    [[nodiscard]] double compression_stress(double eps) const noexcept
    {
        if (eps >= 0.0) {
            return 0.0;
        }

        const double eta = eps / peak_compressive_strain_;
        if (eps >= peak_compressive_strain_) {
            return -fpc_mpa_ * (2.0 * eta - eta * eta);
        }

        const double descent =
            1.0 - kent_park_z_slope_ * (peak_compressive_strain_ - eps);
        if (descent >= residual_compressive_strength_ratio_) {
            return -fpc_mpa_ * descent;
        }

        return -residual_compressive_strength_ratio_ * fpc_mpa_;
    }

    /// Positive slope of the compression envelope for the SecantPositive stiffness [F/L²].
    ///
    /// The exact slope on the parabola floored at 10⁻⁶ E, the secant on the descending branch,
    /// 10⁻⁶ E on the residual plateau, and E for ε ≥ 0.
    [[nodiscard]] double compression_tangent(double eps) const noexcept
    {
        if (eps >= 0.0) {
            return elastic_modulus_mpa_;
        }

        const double eta = eps / peak_compressive_strain_;
        if (eps >= peak_compressive_strain_) {
            const double tangent =
                -fpc_mpa_ * (2.0 - 2.0 * eta) /
                peak_compressive_strain_;
            return std::max(tangent, 1.0e-6 * elastic_modulus_mpa_);
        }

        const double descent =
            1.0 - kent_park_z_slope_ * (peak_compressive_strain_ - eps);
        if (descent >= residual_compressive_strength_ratio_) {
            return compression_secant_modulus(eps);
        }

        return 1.0e-6 * elastic_modulus_mpa_;
    }

    /// Secant σ_KP(ε)/ε of the compression envelope, floored at 10⁻⁶ E; E for ε ≥ −1e-14 [F/L²].
    [[nodiscard]] double compression_secant_modulus(double eps) const noexcept
    {
        if (eps >= -1.0e-14) {
            return elastic_modulus_mpa_;
        }
        return std::max(compression_stress(eps) / eps, 1.0e-6 * elastic_modulus_mpa_);
    }

    /// Closure strain ε_cl = max(κ − ε_cr, m ε_cr) over which the crack recloses in compression [-].
    [[nodiscard]] double crack_closure_strain(double kappa) const noexcept
    {
        const double historical_opening =
            std::max(kappa - crack_onset_strain(), 0.0);
        const double floor =
            shear_.closure_scale * crack_onset_strain();
        return std::max(historical_opening, floor);
    }

    /// Closure factor c = ρ + (1 − ρ) s(−ε/ε_cl) of the compressive stress across the crack [-].
    ///
    /// \param strain_component  normal strain ε of the axis [-]
    /// \param kappa             largest equivalent tensile strain κ [-]
    /// \return                  c in [ρ, 1]; 1 for ε ≥ 0, before cracking and for −ε ≥ ε_cl
    [[nodiscard]] double crack_closure_factor(
        double strain_component,
        double kappa) const noexcept
    {
        if (strain_component >= 0.0 || kappa <= crack_onset_strain()) {
            return 1.0;
        }

        const double closure_strain = crack_closure_strain(kappa);
        if (closure_strain <= 1.0e-14) {
            return 1.0;
        }
        if (strain_component <= -closure_strain) {
            return 1.0;
        }

        const double t =
            std::clamp((-strain_component) / closure_strain, 0.0, 1.0);
        const double smooth = t * t * (3.0 - 2.0 * t);
        return open_crack_compression_transfer_ratio_ +
               (1.0 - open_crack_compression_transfer_ratio_) * smooth;
    }

    /// Derivative dc/dε of the closure factor with respect to the normal strain [-].
    [[nodiscard]] double crack_closure_factor_derivative(
        double strain_component,
        double kappa) const noexcept
    {
        if (strain_component >= 0.0 || kappa <= crack_onset_strain()) {
            return 0.0;
        }

        const double closure_strain = crack_closure_strain(kappa);
        if (closure_strain <= 1.0e-14 ||
            strain_component <= -closure_strain) {
            return 0.0;
        }

        const double t =
            std::clamp((-strain_component) / closure_strain, 0.0, 1.0);
        const double dsmooth_dt = 6.0 * t * (1.0 - t);
        return -(1.0 - open_crack_compression_transfer_ratio_) *
               dsmooth_dt / closure_strain;
    }

    /// Secant normal modulus of one axis: max((1 − d) E, r_t E) in tension, c times the
    /// compression secant in compression [F/L²].
    [[nodiscard]] double normal_secant_modulus(
        double strain_component,
        double damage,
        double kappa) const noexcept
    {
        if (strain_component >= 0.0) {
            return std::max(
                (1.0 - damage) * elastic_modulus_mpa_,
                residual_tension_stiffness_ratio_ * elastic_modulus_mpa_);
        }
        return crack_closure_factor(strain_component, kappa) *
               compression_secant_modulus(strain_component);
    }

    /// Normal entry of the SecantPositive stiffness [F/L²].
    ///
    /// The damaged secant in tension; in compression c E_KP + (dc/dε) σ_KP with E_KP from
    /// compression_tangent(), floored at 10⁻⁶ E.
    [[nodiscard]] double normal_algorithmic_modulus(
        double strain_component,
        double damage,
        double kappa) const noexcept
    {
        if (strain_component >= 0.0) {
            return normal_secant_modulus(strain_component, damage, kappa);
        }

        const double closure = crack_closure_factor(strain_component, kappa);
        const double dclosure =
            crack_closure_factor_derivative(strain_component, kappa);
        const double tangent =
            closure * compression_tangent(strain_component) +
            dclosure * compression_stress(strain_component);
        return std::max(tangent, 1.0e-6 * elastic_modulus_mpa_);
    }

    /// Normal stress of one axis: the damaged secant times ε in tension, c σ_KP(ε) in
    /// compression [F/L²].
    [[nodiscard]] double normal_stress(
        double strain_component,
        double damage,
        double kappa) const noexcept
    {
        if (strain_component >= 0.0) {
            return normal_secant_modulus(strain_component, damage, kappa) *
                   strain_component;
        }
        return crack_closure_factor(strain_component, kappa) *
               compression_stress(strain_component);
    }

    /// Shear retention of the law: the stirrup floor and the strut shield keep their defaults
    /// when not finite or out of range, as the retention fields of the law document.
    ///
    /// \param shear  shear retention given to the constructor
    /// \return       the same retention, with stirrup_floor_ratio ≥ 0, shield_strain ≥ 0 and
    ///               shield_ratio in (0, 1] or their defaults
    [[nodiscard]] static ShearRetention cyclic_shear(ShearRetention shear) noexcept
    {
        if (!(std::isfinite(shear.stirrup_floor_ratio) && shear.stirrup_floor_ratio >= 0.0)) {
            shear.stirrup_floor_ratio = 0.0;
        }
        if (!(std::isfinite(shear.shield_strain) && shear.shield_strain >= 0.0)) {
            shear.shield_strain = 0.0;
        }
        if (!(std::isfinite(shear.shield_ratio) && shear.shield_ratio > 0.0
              && shear.shield_ratio <= 1.0)) {
            shear.shield_ratio = 1.0;
        }
        return shear;
    }

    /// Shear retention of the crack, as stored, with the stirrup floor and the strut shield.
    [[nodiscard]] ShearRetention
    shear_transfer_parameters() const noexcept
    {
        return shear_;
    }

    /// Whether the crack normal follows the largest principal strain direction.
    ///
    /// It does when ε_I > 0 or no crack exists; otherwise the stored normal stays.
    /// crack_normal_strain() and evolved_state() share this rule, so the shear stress of a
    /// converged state does not change when it is committed.
    [[nodiscard]] static bool follows_principal(
        const PrincipalStrainState& principal,
        const state_type& alpha) noexcept
    {
        return principal.max_principal_strain > 0.0 || alpha.num_cracks <= 0;
    }

    /// Normal strain across the crack, with the normal that a commit of this strain would store.
    ///
    /// \return  ε_I when the normal follows the principal direction, n · ε n with the stored
    ///          normal n otherwise [-]
    [[nodiscard]] double crack_normal_strain(
        const strain_type& strain,
        const PrincipalStrainState& principal,
        const state_type& alpha) const
    {
        if (follows_principal(principal, alpha)) {
            return principal.max_principal_strain;
        }
        const Eigen::Vector3d n = alpha.crack_normals[0].normalized();
        return n.dot(strain_tensor_from_voigt(strain) * n);
    }

    /// Shear modulus β G, with β the retention of the crack shear transfer law [F/L²].
    ///
    /// \param damage  trial damage d [-]
    /// \param kappa   trial κ; the opening strain is κ − ε_cr [-]
    /// \param strain  trial strain ε [-]
    /// \param alpha   committed state that supplies the stored crack normal
    [[nodiscard]] double damaged_shear_modulus(
        double damage,
        double kappa,
        const strain_type& strain,
        const state_type& alpha) const
    {
        const double opening = std::max(kappa - crack_onset_strain(), 0.0);
        // Only the closure-gated law and the strut shield read the principal strains of the
        // trial strain; for the other laws the eigenvalue problem is skipped.
        const bool gate_reads_normal_strain =
            shear_.kind ==
            CrackShearTransferLawKind::
                closure_gated;
        const bool strut_shield_armed = shear_.shield_strain > 0.0;
        double normal_strain = 0.0;
        // The strut shield reads the smallest principal strain ε_III, not the strain across the
        // crack, which stays positive when the concrete splits.
        double strut_strain = 0.0;
        if (gate_reads_normal_strain || strut_shield_armed) {
            const auto principal = principal_strain_state(strain);
            if (gate_reads_normal_strain) {
                normal_strain =
                    crack_normal_strain(strain, principal, alpha);
            }
            if (strut_shield_armed) {
                strut_strain = principal.values(0);
            }
        }
        const double retained_fraction =
            retention(
                shear_transfer_parameters(),
                {.opening_strain = opening,
                 .normal_strain = normal_strain,
                 .damage = damage,
                 .cracking_strain = crack_onset_strain(),
                 .strut_strain = strut_strain});
        return retained_fraction * G_;
    }

    /// Diagonal positive stiffness of the SecantPositive mode at a trial strain [F/L²].
    [[nodiscard]] tangent_type secant_tangent(
        const strain_type& strain,
        const state_type& alpha,
        double damage,
        double kappa) const
    {
        tangent_type C = tangent_type::Zero();
        C(0, 0) = normal_algorithmic_modulus(strain[0], damage, kappa);
        C(1, 1) = normal_algorithmic_modulus(strain[1], damage, kappa);
        C(2, 2) = normal_algorithmic_modulus(strain[2], damage, kappa);
        const double Gd =
            damaged_shear_modulus(damage, kappa, strain, alpha);
        C(3, 3) = Gd;
        C(4, 4) = Gd;
        C(5, 5) = Gd;
        return C;
    }

    /// Whether every entry of a Voigt vector is finite.
    [[nodiscard]] static bool is_finite_vector(const Vec6& values) noexcept
    {
        return values.allFinite();
    }

    /// Whether every entry of a 6×6 matrix is finite.
    [[nodiscard]] static bool is_finite_matrix(const tangent_type& values) noexcept
    {
        return values.allFinite();
    }

    /// Trial strain with one Voigt component shifted by a perturbation [-].
    [[nodiscard]] strain_type perturbed_strain(
        const strain_type& strain,
        std::size_t component,
        double perturbation) const
    {
        Vec6 values = strain.components();
        values(static_cast<Eigen::Index>(component)) += perturbation;
        strain_type out;
        out.set_components(values);
        return out;
    }

    /// Central difference [σ(ε + h e_j) − σ(ε − h e_j)]/(2h) of the stress, column j [F/L²].
    [[nodiscard]] Vec6 central_difference_column(
        const strain_type& strain,
        const state_type& alpha,
        std::size_t component,
        double step) const
    {
        const auto plus_stress = stress(
            perturbed_strain(strain, component, step),
            alpha);
        const auto minus_stress = stress(
            perturbed_strain(strain, component, -step),
            alpha);
        const Vec6 plus = plus_stress.components();
        const Vec6 minus = minus_stress.components();
        return (plus - minus) / (2.0 * step);
    }

    /// Finite-difference tangent of the two AdaptiveCentralDifference modes [F/L²].
    ///
    /// Column j uses the step h = max(r max(|ε_j|, s), 1e-10), with r the relative step and
    /// s = max(ε_cr, 1e-6, κ), and takes the difference with h/2. A column that is not finite
    /// keeps the SecantPositive column; with the fallback, so does a column whose steps h and
    /// h/2 differ by more than the validation tolerance relative to
    /// max(|col_h|, |col_h/2|, |secant col|, 1). A matrix that is not finite falls back to the
    /// secant stiffness as a whole.
    ///
    /// \param strain                 trial strain ε [-]
    /// \param alpha                  committed state
    /// \param allow_secant_fallback  whether the validation test applies
    [[nodiscard]] tangent_type adaptive_central_tangent(
        const strain_type& strain,
        const state_type& alpha,
        bool allow_secant_fallback) const
    {
        const double damage = trial_damage(strain, alpha);
        const double kappa = trial_kappa(strain, alpha);
        const tangent_type secant = secant_tangent(strain, alpha, damage, kappa);
        tangent_type tangent = secant;

        const double strain_scale_floor =
            std::max({crack_onset_strain(), 1.0e-6, alpha.kappa});
        const double rel_step =
            std::clamp(numerical_tangent_relative_step_, 1.0e-8, 1.0e-2);

        for (std::size_t j = 0; j < num_components; ++j) {
            const double strain_scale = std::max(
                std::abs(strain[static_cast<int>(j)]),
                strain_scale_floor);
            const double h = std::max(rel_step * strain_scale, 1.0e-10);
            const Vec6 coarse =
                central_difference_column(strain, alpha, j, h);
            const Vec6 fine =
                central_difference_column(strain, alpha, j, 0.5 * h);

            if (!is_finite_vector(coarse) || !is_finite_vector(fine)) {
                continue;
            }

            if (allow_secant_fallback) {
                const Vec6 secant_col =
                    secant.col(static_cast<Eigen::Index>(j));
                const double scale =
                    std::max({fine.norm(), coarse.norm(), secant_col.norm(), 1.0});
                const double relative_change =
                    (fine - coarse).norm() / scale;
                if (relative_change >
                    numerical_tangent_validation_tolerance_) {
                    continue;
                }
            }

            tangent.col(static_cast<Eigen::Index>(j)) = fine;
        }

        return is_finite_matrix(tangent) ? tangent : secant;
    }

    /// Voigt stress at a strain with given damage and κ [F/L²].
    ///
    /// \param strain  strain ε [-]
    /// \param alpha   state that supplies the stored crack normal
    /// \param damage  damage d [-]
    /// \param kappa   κ [-]
    [[nodiscard]] Vec6 stress_components(
        const strain_type& strain,
        const state_type& alpha,
        double damage,
        double kappa) const
    {
        Vec6 stress = Vec6::Zero();
        stress(0) = normal_stress(strain[0], damage, kappa);
        stress(1) = normal_stress(strain[1], damage, kappa);
        stress(2) = normal_stress(strain[2], damage, kappa);
        const double Gd =
            damaged_shear_modulus(damage, kappa, strain, alpha);
        stress(3) = Gd * strain[3];
        stress(4) = Gd * strain[4];
        stress(5) = Gd * strain[5];
        return stress;
    }

    /// State after a commit at a converged strain: κ, d, ε_min, the crack fields and the peaks.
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
            effective_equivalent_strain(principal, alpha));
        next.damage = damage_from_kappa(next.kappa);
        next.eps_min =
            std::min(alpha.eps_min, principal.values(0));

        const Vec6 stress =
            stress_components(strain, next, next.damage, next.kappa);
        next.eps_committed = strain.components();
        next.sigma_committed = stress;

        // The 1e-12 threshold separates round-off damage from a crack.
        if (next.damage > 1.0e-12) {
            next.num_cracks = 1;
            // Same rule as crack_normal_strain(), so the stress at this strain is the same
            // before and after the commit.
            if (follows_principal(principal, alpha)) {
                next.crack_normals[0] = principal.max_principal_direction;
            }
            next.crack_strain[0] =
                std::max(principal.max_principal_strain -
                             crack_onset_strain(),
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
        const double sigma_o = std::max(stress_principal(2), 0.0);
        const double tau_o =
            0.5 * std::max(stress_principal(2) - stress_principal(0), 0.0);
        next.max_principal = std::max(alpha.max_principal, sigma_o);
        next.max_shear = std::max(alpha.max_shear, tau_o);

        return next;
    }

public:
    /// Law from its constants and options, for example
    /// CyclicCrackBand3D{{.fc = 30.0, .E = 30000.0, .ft = 2.0, .Gf = 0.06, .band_width = 100.0}}.
    ///
    /// \param parameters  constants of the law; each field is floored or clamped as it says
    /// \param options     damage driver and tangent; a field that its documentation calls
    ///                    ignored keeps its default
    explicit CyclicCrackBand3D(
        const CrackBandParameters& parameters,
        const CyclicCrackBand3DOptions& options = {})
        : fpc_mpa_{std::max(parameters.fc, 1.0e-12)},
          elastic_modulus_mpa_{std::max(parameters.E, 1.0e-12)},
          tensile_strength_mpa_{std::max(parameters.ft, 1.0e-12)},
          fracture_energy_nmm_{std::max(parameters.Gf, 1.0e-12)},
          characteristic_length_mm_{std::max(parameters.band_width, 1.0e-9)},
          peak_compressive_strain_{-std::max(
              std::abs(parameters.peak_strain), 1.0e-12)},
          residual_compressive_strength_ratio_{
              std::clamp(parameters.residual_strength, 1.0e-8, 1.0)},
          residual_tension_stiffness_ratio_{
              std::clamp(parameters.tension_floor, 1.0e-8, 1.0)},
          shear_{admissible(cyclic_shear(parameters.shear))},
          open_crack_compression_transfer_ratio_{
              std::clamp(parameters.compression_transfer, 1.0e-6, 1.0)},
          damage_driver_{options.driver},
          de_vree_k_ratio_{
              std::isfinite(options.de_vree_k) && options.de_vree_k > 1.0
                  ? options.de_vree_k
                  : 10.0},
          compression_shield_strain_{
              std::isfinite(options.shield_strain) && options.shield_strain > 0.0
                  ? options.shield_strain
                  : 1.0e-3},
          compression_shield_residual_{
              std::isfinite(options.shield_residual) && options.shield_residual >= 0.0
                      && options.shield_residual <= 1.0
                  ? options.shield_residual
                  : 0.0},
          tangent_mode_{options.tangent},
          numerical_tangent_relative_step_{
              std::isfinite(options.h_rel) && options.h_rel > 0.0 ? options.h_rel : 1.0e-4},
          numerical_tangent_validation_tolerance_{
              std::isfinite(options.fd_rtol) && options.fd_rtol > 0.0 ? options.fd_rtol : 0.50}
    {
        const double bounded_poisson =
            std::clamp(parameters.nu, -0.99, 0.49);
        G_ =
            elastic_modulus_mpa_ / (2.0 * (1.0 + bounded_poisson));
        if (parameters.z_slope && *parameters.z_slope > 0.0
            && std::isfinite(*parameters.z_slope)) {
            kent_park_z_slope_ = *parameters.z_slope;
        } else {
            init_z_slope();
        }
    }

    /// Sets Z from f'c and ε_c0 with the unconfined Kent–Park formula
    /// Z = 0.5/(ε_50u − |ε_c0|), ε_50u = (3 + 0.29 f'c)/(145 f'c − 1000) with f'c in MPa
    /// [KentPark1971_FlexuralMembersConfinedConcrete]. The 1e-6 floors keep Z finite.
    void init_z_slope() noexcept
    {
        const double eps_50u = std::max(
            (3.0 + 0.29 * fpc_mpa_) / (145.0 * fpc_mpa_ - 1000.0),
            1.0e-6);
        const double denom_z =
            std::max(eps_50u + peak_compressive_strain_, 1.0e-6);
        kent_park_z_slope_ = 0.5 / denom_z;
    }

    /// Peak compressive strength f'c [F/L²].
    [[nodiscard]] double fpc_mpa() const noexcept { return fpc_mpa_; }

    /// Elastic modulus E [F/L²].
    [[nodiscard]] double elastic_modulus_mpa() const noexcept
    {
        return elastic_modulus_mpa_;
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

    /// Cracking strain ε_cr = f_t/E [-].
    [[nodiscard]] double cracking_strain() const noexcept
    {
        return crack_onset_strain();
    }

    /// Strain at the peak compressive stress ε_c0 < 0 [-].
    [[nodiscard]] double peak_compressive_strain() const noexcept
    {
        return peak_compressive_strain_;
    }

    /// Residual compressive strength as a fraction r_c of f'c [-].
    [[nodiscard]] double residual_compressive_strength_ratio() const noexcept
    {
        return residual_compressive_strength_ratio_;
    }

    /// Shear retention β₀ of the crack at zero opening [-].
    [[nodiscard]] double residual_shear_stiffness_ratio() const noexcept
    {
        return shear_.residual_ratio;
    }

    /// Shear retention β_∞ of the crack at large opening [-].
    [[nodiscard]] double large_opening_residual_shear_stiffness_ratio()
        const noexcept
    {
        return shear_.large_opening_ratio;
    }

    /// Crack opening w = max(κ − ε_cr, 0) h of a committed state [L].
    [[nodiscard]] double crack_opening(
        const state_type& alpha) const noexcept
    {
        return std::max(alpha.kappa - crack_onset_strain(), 0.0) *
               characteristic_length_mm_;
    }

    /// Shear retention max(β_floor, 1 − d) of a committed state [-].
    ///
    /// The floor treats the crack as open and leaves out the strut shield.
    [[nodiscard]] double shear_ratio(
        const state_type& alpha) const noexcept
    {
        return std::max(
            retention_floor(
                shear_transfer_parameters(),
                {.opening_strain =
                     std::max(alpha.kappa - crack_onset_strain(), 0.0),
                 .normal_strain =
                     std::max(alpha.kappa - crack_onset_strain(), 0.0),
                 .damage = alpha.damage,
                 .cracking_strain = crack_onset_strain()}),
            1.0 - alpha.damage);
    }

    /// Opening strain over which the retention decays from β₀ to β_∞ [-].
    [[nodiscard]] double shear_retention_decay_strain() const noexcept
    {
        return shear_.opening_decay_strain;
    }

    /// Slope Z of the descending compression branch [-].
    [[nodiscard]] double z_slope() const noexcept
    {
        return kent_park_z_slope_;
    }

    /// Stress at a trial strain from a committed state, which is not changed.
    ///
    /// κ and d take their trial values at the trial strain.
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
            stress_components(
                strain,
                alpha,
                trial_damage(strain, alpha),
                trial_kappa(strain, alpha)));
        return stress;
    }

    /// Tangent of the selected mode at a trial strain from a committed state.
    ///
    /// \param strain  trial strain ε [-]
    /// \param alpha   committed history
    /// \return        tangent D [F/L²]
    [[nodiscard]] tangent_type tangent(
        const strain_type& strain,
        const state_type& alpha) const
    {
        switch (tangent_mode_) {
        case CyclicCrackBandConcrete3DTangentMode::
            AdaptiveCentralDifference:
            return adaptive_central_tangent(strain, alpha, false);
        case CyclicCrackBandConcrete3DTangentMode::
            AdaptiveCentralDifferenceWithSecantFallback:
            return adaptive_central_tangent(strain, alpha, true);
        case CyclicCrackBandConcrete3DTangentMode::SecantPositive:
        default:
            return secant_tangent(
                strain,
                alpha,
                trial_damage(strain, alpha),
                trial_kappa(strain, alpha));
        }
    }

    /// Tangent that tangent() returns.
    [[nodiscard]] CyclicCrackBandConcrete3DTangentMode
    material_tangent_mode() const noexcept
    {
        return tangent_mode_;
    }

    /// Whether tangent() returns a finite-difference tangent, any mode other than SecantPositive.
    [[nodiscard]] bool uses_consistent_tangent() const noexcept
    {
        return tangent_mode_ !=
               CyclicCrackBandConcrete3DTangentMode::SecantPositive;
    }

    /// Options as stored, with the ignored fields at their defaults.
    [[nodiscard]] CyclicCrackBand3DOptions options() const noexcept
    {
        return {.driver = damage_driver_,
                .de_vree_k = de_vree_k_ratio_,
                .shield_strain = compression_shield_strain_,
                .shield_residual = compression_shield_residual_,
                .tangent = tangent_mode_,
                .h_rel = numerical_tangent_relative_step_,
                .fd_rtol = numerical_tangent_validation_tolerance_};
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
            make_strain<strain_type>(kin),
            alpha);
    }

    /// Tangent at the active strain of the kinematic measures.
    ///
    /// \param kin    kinematic measures of the integration point
    /// \param alpha  committed history
    /// \return       tangent D [F/L²]
    [[nodiscard]] tangent_type tangent(
        const fall_n::kin::Measures<3>& kin,
        const state_type& alpha) const
    {
        return tangent(
            make_strain<strain_type>(kin),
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
        commit(alpha, make_strain<strain_type>(kin));
    }

    /// Stress at a trial strain from the law's own committed state.
    ///
    /// \param strain  trial strain ε [-]
    /// \return        stress σ [F/L²]
    [[nodiscard]] stress_type stress(const strain_type& strain) const
    {
        return stress(strain, state_);
    }

    /// Tangent at a trial strain from the law's own committed state.
    ///
    /// \param strain  trial strain ε [-]
    /// \return        tangent D [F/L²]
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
            make_strain<strain_type>(kin));
    }

    /// Tangent at the active strain of the kinematic measures from the law's own state.
    ///
    /// \param kin  kinematic measures of the integration point
    /// \return     tangent D [F/L²]
    [[nodiscard]] tangent_type tangent(
        const fall_n::kin::Measures<3>& kin) const
    {
        return tangent(make_strain<strain_type>(kin));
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
        commit(make_strain<strain_type>(kin));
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
    Law<CyclicCrackBand3D>,
    "CyclicCrackBand3D must satisfy Law");

static_assert(
    InelasticLaw<CyclicCrackBand3D>,
    "CyclicCrackBand3D must satisfy InelasticLaw");

static_assert(
    DrivenLaw<CyclicCrackBand3D>,
    "CyclicCrackBand3D must support external state");

}  // namespace fall_n::mat
