#ifndef FALL_N_CYCLIC_CRACK_BAND_CONCRETE_3D_HH
#define FALL_N_CYCLIC_CRACK_BAND_CONCRETE_3D_HH

/// \file
/// Rotating smeared-crack concrete law fall_n::mat::CyclicCrackBand3D, its state, its tangent
/// modes and its damage drivers: a scalar tensile damage driven by an equivalent strain and
/// regularized by a crack-band width [BazantOh1983_CrackBandConcrete], normal stresses per
/// coordinate axis with crack closure toward a Kent–Park compression envelope
/// [KentPark1971_FlexuralMembersConfinedConcrete], and shear retention by the crack shear law.

#include "../../ConstitutiveRelation.hh"
#include "../../ConstitutiveState.hh"
#include "../../MaterialPolicy.hh"
#include "../../MaterialBranch.hh"
#include "../../InternalFieldSnapshot.hh"
#include "../../DeformationLaw.hh"
#include "../../../fracture/CrackShearTransferLaw.hh"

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
    /// Shear retention β₀ of the crack at zero opening [-].
    double residual_shear_stiffness_ratio_{0.20};
    /// Shear retention β_∞ of the crack at large opening [-].
    double large_opening_residual_shear_stiffness_ratio_{0.20};
    /// Opening strain over which the retention decays exponentially from β₀ to β_∞ [-].
    double shear_retention_decay_strain_{1.0};
    /// Shear retention law of the crack.
    CrackShearTransferLawKind shear_transfer_law_kind_{
        CrackShearTransferLawKind::exponential};
    /// Fraction of the lost shear stiffness that a closed crack recovers under the
    /// closure-gated law [-].
    double crack_closure_shear_gain_{1.0};
    /// Fraction ρ of the compressive stress carried across a fully open crack [-].
    double open_crack_compression_transfer_ratio_{0.05};
    /// Lower bound m of the closure strain ε_cl in units of ε_cr, also the closure scale of the
    /// shear transfer law [-].
    double crack_closure_strain_floor_multiplier_{1.0};
    /// Slope Z of the descending compression branch, per unit strain [-].
    double kent_park_z_slope_{0.0};
    /// Additional shear retention floor from transverse reinforcement, read by the
    /// stirrup_floor law [-]; zero by default.
    double stirrup_shear_floor_ratio_{0.0};
    /// Equivalent strain that drives the damage.
    EquivalentStrain damage_driver_{
        EquivalentStrain::mazars};
    /// Ratio k = f_c/f_t of the de Vree equivalent strain [-].
    double de_vree_k_ratio_{10.0};
    /// Compressive strain ε_sh at which the shield of the shielded driver reaches γ_res [-].
    double compression_shield_strain_{1.0e-3};
    /// Residual shielding factor γ_res of the shielded driver [-].
    double compression_shield_residual_{0.0};
    /// Magnitude of ε_III at which the strut shield of the shear retention is fully engaged
    /// [-]; zero switches the shield off.
    double strut_shield_reference_strain_{0.0};
    /// Shear retention that the strut shield reaches when fully engaged [-].
    double strut_shield_max_ratio_{1.0};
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
            crack_closure_strain_floor_multiplier_ * crack_onset_strain();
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

    /// Opening-dependent shear retention floor at κ [-]; the law does not call it.
    [[nodiscard]] double residual_shear_stiffness_ratio(
        double kappa) const noexcept
    {
        return opening_floor(
            shear_transfer_parameters(),
            {.opening_strain = std::max(kappa - crack_onset_strain(), 0.0),
             .normal_strain = std::max(kappa - crack_onset_strain(), 0.0),
             .damage = damage_from_kappa(kappa),
             .cracking_strain = crack_onset_strain()});
    }

    /// Parameters of the crack shear transfer law, with the stirrup floor and the strut shield.
    [[nodiscard]] ShearRetention
    shear_transfer_parameters() const noexcept
    {
        return {
            .kind = shear_transfer_law_kind_,
            .residual_ratio = residual_shear_stiffness_ratio_,
            .large_opening_ratio =
                large_opening_residual_shear_stiffness_ratio_,
            .opening_decay_strain = shear_retention_decay_strain_,
            .closure_shear_gain = crack_closure_shear_gain_,
            .max_closed_ratio = 1.0,
            .closure_scale =
                crack_closure_strain_floor_multiplier_,
            .stirrup_floor_ratio = stirrup_shear_floor_ratio_,
            .shield_strain = strut_shield_reference_strain_,
            .shield_ratio = strut_shield_max_ratio_};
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
            shear_transfer_law_kind_ ==
            CrackShearTransferLawKind::
                closure_gated;
        const bool strut_shield_armed = strut_shield_reference_strain_ > 0.0;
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
    /// Law with the default parameters of the members (f'c = 30 MPa, E = 30000 MPa, f_t = 0.6 MPa,
    /// G_f = 0.06 N/mm, h = 100 mm) and Z from f'c.
    CyclicCrackBand3D()
    {
        init_z_slope();
    }

    /// Law from strengths, moduli, fracture energy and crack-band width.
    ///
    /// \param fpc_mpa                                       f'c > 0, in MPa [F/L²], floored at 1e-12
    /// \param elastic_modulus_mpa                           E > 0 [F/L²], floored at 1e-12
    /// \param poisson_like_ratio                            ν that sets G only, clamped to
    ///                                                      [−0.99, 0.49] [-]
    /// \param tensile_strength_mpa                          f_t > 0 [F/L²], floored at 1e-12
    /// \param fracture_energy_nmm                           G_f > 0 [F/L], floored at 1e-12
    /// \param characteristic_length_mm                      crack-band width h > 0 [L], floored
    ///                                                      at 1e-9
    /// \param residual_tension_stiffness_ratio              r_t, clamped to [1e-8, 1] [-]
    /// \param residual_shear_stiffness_ratio                β₀, clamped to [1e-8, 1] [-]
    /// \param open_crack_compression_transfer_ratio         ρ, clamped to [1e-6, 1] [-]
    /// \param peak_compressive_strain                       ε_c0; its magnitude is used,
    ///                                                      floored at 1e-12 [-]
    /// \param residual_compressive_strength_ratio           r_c, clamped to [1e-8, 1] [-]
    /// \param kent_park_z_slope                             Z [-]; a value that is not positive
    ///                                                      and finite selects Z from f'c
    /// \param large_opening_residual_shear_stiffness_ratio  β_∞ [-]; a negative value selects β₀;
    ///                                                      clamped to [1e-8, 1]
    /// \param shear_retention_decay_strain                  decay strain of the retention [-],
    ///                                                      floored at 1e-12
    /// \param shear_transfer_law_kind                       shear retention law of the crack
    /// \param crack_closure_shear_gain                      clamped to [0, 1] [-]
    CyclicCrackBand3D(
        double fpc_mpa,
        double elastic_modulus_mpa,
        double poisson_like_ratio,
        double tensile_strength_mpa,
        double fracture_energy_nmm,
        double characteristic_length_mm,
        double residual_tension_stiffness_ratio = 1.0e-6,
        double residual_shear_stiffness_ratio = 0.20,
        double open_crack_compression_transfer_ratio = 0.05,
        double peak_compressive_strain = -0.002,
        double residual_compressive_strength_ratio = 0.20,
        double kent_park_z_slope = 0.0,
        double large_opening_residual_shear_stiffness_ratio = -1.0,
        double shear_retention_decay_strain = 1.0,
        CrackShearTransferLawKind
            shear_transfer_law_kind =
                CrackShearTransferLawKind::
                    exponential,
        double crack_closure_shear_gain = 1.0)
        : fpc_mpa_{std::max(fpc_mpa, 1.0e-12)},
          elastic_modulus_mpa_{std::max(elastic_modulus_mpa, 1.0e-12)},
          tensile_strength_mpa_{std::max(tensile_strength_mpa, 1.0e-12)},
          fracture_energy_nmm_{std::max(fracture_energy_nmm, 1.0e-12)},
          characteristic_length_mm_{std::max(characteristic_length_mm, 1.0e-9)},
          peak_compressive_strain_{-std::max(
              std::abs(peak_compressive_strain), 1.0e-12)},
          residual_compressive_strength_ratio_{
              std::clamp(residual_compressive_strength_ratio, 1.0e-8, 1.0)},
          residual_tension_stiffness_ratio_{
              std::clamp(residual_tension_stiffness_ratio, 1.0e-8, 1.0)},
          residual_shear_stiffness_ratio_{
              std::clamp(residual_shear_stiffness_ratio, 1.0e-8, 1.0)},
          large_opening_residual_shear_stiffness_ratio_{
              std::clamp(
                  large_opening_residual_shear_stiffness_ratio >= 0.0
                      ? large_opening_residual_shear_stiffness_ratio
                      : residual_shear_stiffness_ratio,
                  1.0e-8,
                  1.0)},
          shear_retention_decay_strain_{
              std::max(shear_retention_decay_strain, 1.0e-12)},
          shear_transfer_law_kind_{shear_transfer_law_kind},
          crack_closure_shear_gain_{
              std::clamp(crack_closure_shear_gain, 0.0, 1.0)},
          open_crack_compression_transfer_ratio_{
              std::clamp(open_crack_compression_transfer_ratio, 1.0e-6, 1.0)}
    {
        const double bounded_poisson =
            std::clamp(poisson_like_ratio, -0.99, 0.49);
        G_ =
            elastic_modulus_mpa_ / (2.0 * (1.0 + bounded_poisson));
        if (kent_park_z_slope > 0.0 && std::isfinite(kent_park_z_slope)) {
            kent_park_z_slope_ = kent_park_z_slope;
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
        return residual_shear_stiffness_ratio_;
    }

    /// Shear retention β_∞ of the crack at large opening [-].
    [[nodiscard]] double large_opening_residual_shear_stiffness_ratio()
        const noexcept
    {
        return large_opening_residual_shear_stiffness_ratio_;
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
        return shear_retention_decay_strain_;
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

    /// Selects the tangent that tangent() returns.
    void set_material_tangent_mode(
        CyclicCrackBandConcrete3DTangentMode mode) noexcept
    {
        tangent_mode_ = mode;
    }

    /// Tangent that tangent() returns.
    [[nodiscard]] CyclicCrackBandConcrete3DTangentMode
    material_tangent_mode() const noexcept
    {
        return tangent_mode_;
    }

    /// Selects AdaptiveCentralDifferenceWithSecantFallback when enabled, SecantPositive otherwise.
    void set_consistent_tangent(bool enabled) noexcept
    {
        tangent_mode_ = enabled
            ? CyclicCrackBandConcrete3DTangentMode::
                  AdaptiveCentralDifferenceWithSecantFallback
            : CyclicCrackBandConcrete3DTangentMode::SecantPositive;
    }

    /// Sets the additional shear retention floor of the stirrup_floor law [-].
    ///
    /// Typically ρ_v f_yv/τ_ref, the transverse reinforcement ratio times its yield stress over a
    /// reference shear stress. It does not decay with the opening. A value that is not finite
    /// and ≥ 0 is ignored; zero, the default, adds nothing.
    void set_stirrup_shear_floor_ratio(double ratio) noexcept
    {
        if (std::isfinite(ratio) && ratio >= 0.0) {
            stirrup_shear_floor_ratio_ = ratio;
        }
    }

    /// Selects the equivalent strain that drives the damage; EquivalentStrain::mazars by default.
    void set_damage_driver(EquivalentStrain driver) noexcept
    {
        damage_driver_ = driver;
    }

    /// Sets k = f_c/f_t of the de Vree equivalent strain; a value that is not finite and > 1 is
    /// ignored.
    void set_de_vree_k_ratio(double k) noexcept
    {
        if (std::isfinite(k) && k > 1.0) {
            de_vree_k_ratio_ = k;
        }
    }

    /// Sets the strain ε_sh and the residual factor γ_res of the shielded damage driver.
    ///
    /// \param shield_strain  ε_sh [-]; ignored unless finite and > 0
    /// \param residual       γ_res [-]; ignored unless finite and in [0, 1]
    void set_compression_shield(double shield_strain,
                                double residual = 0.0) noexcept
    {
        if (std::isfinite(shield_strain) && shield_strain > 0.0) {
            compression_shield_strain_ = shield_strain;
        }
        if (std::isfinite(residual) && residual >= 0.0 && residual <= 1.0) {
            compression_shield_residual_ = residual;
        }
    }

    /// Sets the strut shield of the shear retention.
    ///
    /// The retention rises toward max_ratio as ε_III goes from 0 to −reference_strain, so a
    /// compressed strut keeps its shear stiffness. reference_strain = 0, the default, switches
    /// the shield off.
    ///
    /// \param reference_strain  magnitude of ε_III for full engagement [-]; ignored unless
    ///                          finite and ≥ 0
    /// \param max_ratio         retention at full engagement [-]; ignored unless finite and in
    ///                          (0, 1]
    void set_strut_shear_shield(double reference_strain,
                                double max_ratio = 1.0) noexcept
    {
        if (std::isfinite(reference_strain) && reference_strain >= 0.0) {
            strut_shield_reference_strain_ = reference_strain;
        }
        if (std::isfinite(max_ratio) && max_ratio > 0.0 &&
            max_ratio <= 1.0) {
            strut_shield_max_ratio_ = max_ratio;
        }
    }

    /// Whether tangent() returns a finite-difference tangent, any mode other than SecantPositive.
    [[nodiscard]] bool uses_consistent_tangent() const noexcept
    {
        return tangent_mode_ !=
               CyclicCrackBandConcrete3DTangentMode::SecantPositive;
    }

    /// Sets the relative step of the central differences [-]; ignored unless finite and > 0.
    void set_numerical_tangent_relative_step(double step) noexcept
    {
        if (std::isfinite(step) && step > 0.0) {
            numerical_tangent_relative_step_ = step;
        }
    }

    /// Sets the validation tolerance of the fallback mode [-]; ignored unless finite and > 0.
    void set_numerical_tangent_validation_tolerance(
        double tolerance) noexcept
    {
        if (std::isfinite(tolerance) && tolerance > 0.0) {
            numerical_tangent_validation_tolerance_ = tolerance;
        }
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
    "CyclicCrackBandConcrete3D must satisfy ConstitutiveRelation");

static_assert(
    InelasticLaw<CyclicCrackBand3D>,
    "CyclicCrackBandConcrete3D must satisfy InelasticConstitutiveRelation");

static_assert(
    DrivenLaw<CyclicCrackBand3D>,
    "CyclicCrackBandConcrete3D must support external state");

}  // namespace fall_n::mat

#endif // FALL_N_CYCLIC_CRACK_BAND_CONCRETE_3D_HH
