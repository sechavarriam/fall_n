#pragma once

/// \file
/// Fixed smeared-crack concrete law fall_n::mat::FixedCrackBand3D and its state: up to three
/// crack normals fixed in the material at initiation [RotsBlaauwendraad1989_CrackModels], normal
/// softening per crack axis regularized by a crack-band width [BazantOh1983_CrackBandConcrete],
/// unilateral closure toward a Kent–Park compression envelope
/// [KentPark1971_FlexuralMembersConfinedConcrete], and shear retention per pair of crack axes.

#include <fall_n/mat/Law.hh>
#include <fall_n/mat/detail/ConstitutiveState.hh>
#include <fall_n/mat/ConstitutiveSpace.hh>
#include <fall_n/mat/Branch.hh>
#include <fall_n/mat/FieldSnapshot.hh>
#include <fall_n/mat/DeformationLaw.hh>
#include <fall_n/mat/ShearRetention.hh>

#include <algorithm>
#include <array>
#include <cmath>

#include <Eigen/Dense>

/// Committed history of one fall_n::mat::FixedCrackBand3D material point.
///
/// The arrays of three are indexed by the axes of the crack basis of the law, whose first axis
/// is the first crack normal. An axis is updated at every commit while it carries a crack, and
/// at any commit where its normal strain exceeds the cracking strain ε_cr. The second crack turns
/// the other two axes about the first one, and their history turns with them.
struct FixedCrackBandConcrete3DState {
    /// Voigt vector of six components.
    using Vec6 = Eigen::Matrix<double, 6, 1>;

    /// Largest normal strain κ_a reached on each crack-basis axis [-].
    std::array<double, 3> kappa{0.0, 0.0, 0.0};
    /// Tensile damage d(κ_a) of each crack-basis axis [-].
    std::array<double, 3> damage{0.0, 0.0, 0.0};

    /// Strain of the last commit, [ε_xx, ε_yy, ε_zz, γ_yz, γ_xz, γ_xy] with engineering shear [-].
    Vec6 eps_committed = Vec6::Zero();
    /// Stress of the last commit, [σ_xx, σ_yy, σ_zz, σ_yz, σ_xz, σ_xy] [F/L²].
    Vec6 sigma_committed = Vec6::Zero();

    /// Number of cracks, 0 to 3.
    int num_cracks{0};
    /// Unit crack normals, fixed at initiation; entries past num_cracks keep their initial axes.
    std::array<Eigen::Vector3d, 3> crack_normals{
        Eigen::Vector3d::UnitX(),
        Eigen::Vector3d::UnitY(),
        Eigen::Vector3d::UnitZ()};
    /// Tensile strain past cracking of each crack-basis axis, max(ε'_a − ε_cr, 0), at the last
    /// update of the axis [-].
    std::array<double, 3> crack_strain{0.0, 0.0, 0.0};
    /// Running maximum of crack_strain per axis [-].
    std::array<double, 3> crack_strain_max{0.0, 0.0, 0.0};
    /// Per axis: the normal strain of the axis was ≤ 0 at its last update.
    std::array<bool, 3> crack_closed{false, false, false};

    /// Meaning of max_principal and max_shear: peaks of the principal stresses.
    static constexpr fall_n::mat::PeakMeasure fracture_history_measure =
        fall_n::mat::PeakMeasure::principal_peak;
    /// Largest tensile principal stress max(σ₁, 0) reached at a commit [F/L²].
    double max_principal{0.0};
    /// Largest Tresca radius (σ₁ − σ₃)/2 reached at a commit [F/L²].
    double max_shear{0.0};

    /// Largest damage of the three crack-basis axes [-].
    [[nodiscard]] double d() const noexcept
    {
        return std::max({damage[0], damage[1], damage[2]});
    }
};

namespace fall_n::mat {

/// Writes the damage, the smeared cracks and the stress peaks into an output snapshot.
///
/// \param s    committed state of one material point
/// \param out  snapshot that receives damage, the crack fields and the fracture history
inline void fields(const FixedCrackBandConcrete3DState& s, FieldSnapshot& out)
{
    out.damage = s.d();
    set_cracks(out, s);
    set_fracture_history(out, s.max_principal, s.max_shear, s.fracture_history_measure);
}
static_assert(FieldSource<FixedCrackBandConcrete3DState>);

/// Fixed smeared-crack concrete: up to three crack normals fixed in the material, softening per axis.
///
/// Crack initiation: the principal strains of the trial strain are visited from the largest. A
/// principal strain above ε_cr = f_t/E starts a crack along its direction when fewer than three
/// cracks exist and |cos θ| ≤ 0.35 (θ ≥ 69.5°) with every stored normal. Stored normals do not
/// rotate afterwards [RotsBlaauwendraad1989_CrackModels].
///
/// Crack basis R = [e₀ e₁ e₂], orthonormal: the identity without cracks; otherwise e₀ = n₀,
/// e₁ is the second normal (or a fallback axis) made orthogonal to e₀, and e₂ = e₀ × e₁. With
/// three cracks the third normal, made orthogonal to e₀, replaces e₂ when it is closer to e₂
/// than to e₁.
///
/// With ε' the strain in the crack basis (engineering Voigt form), each axis a has
///   σ'_a = max((1 − d_a) E, r_t E) ε'_a     for ε'_a ≥ 0,
///   σ'_a = c_a σ_KP(ε'_a)                    for ε'_a < 0,
///   τ'_ab = max(√(β_a β_b), √((1 − d_a)(1 − d_b))) G γ'_ab,
/// and σ = R σ' Rᵀ. An axis without a crack also softens once its normal strain passes ε_cr, which
/// happens when the principal direction is too close to a stored normal to start a crack. When
/// the second crack turns e₁ and e₂ to e₁' and e₂', their κ turns like a normal strain,
///   κ'_a = (e'_a · e₁)² κ₁ + (e'_a · e₂)² κ₂,
/// so the new crack starts from the history of its own direction. The damage of an axis follows an
/// exponential crack-band curve [BazantOh1983_CrackBandConcrete]:
///   d(κ) = 1 − f_t exp(−(κ − ε_cr)/ε_f)/(E κ)  for κ > ε_cr,   ε_f = G_f/(f_t h),
/// clamped to [0, 1 − r_t]. σ_KP is the unconfined Kent–Park envelope with peak f'c at ε_c0,
/// descending slope Z and residual r_c f'c [KentPark1971_FlexuralMembersConfinedConcrete]. Its
/// slope at the origin, 2 f'c/|ε_c0|, equals E only when E is chosen so. The closure factor of an
/// axis with κ_a > ε_cr is
///   c_a = ρ + (1 − ρ) s(−ε'_a/ε_cl),   ε_cl = max(κ_a − ε_cr, m ε_cr),   s(t) = t²(3 − 2t),
/// with t clamped to [0, 1], and c_a = 1 otherwise; ρ is the fraction of compression carried
/// across an open crack. β_a is the retention floor of the crack shear transfer law for the
/// opening κ_a − ε_cr and the normal strain ε'_a.
///
/// Deviation from [BazantOh1983_CrackBandConcrete]: the softening branch is exponential instead
/// of linear. ε_f sets the area beyond ε_cr to G_f/h, so the energy dissipated per unit volume
/// at full softening of an axis is G_f/h + f_t²/(2E).
///
/// Known limitations: compression has no history, so unloading retraces the Kent–Park envelope
/// and dissipates no energy. tangent() returns the secant stiffness, the diagonal of local secant
/// moduli rotated to the global axes; it is symmetric positive definite and satisfies D ε = σ, and
/// it is not the consistent tangent. Inputs follow the N–mm–MPa system named by the members;
/// f'c must be in MPa because Z comes from an empirical formula in MPa.
class FixedCrackBand3D {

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
    using state_type = FixedCrackBandConcrete3DState;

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

    /// Principal strains of a trial strain.
    struct PrincipalStrainState {
        /// Principal strains in ascending order, ε_III ≤ ε_II ≤ ε_I [-].
        Eigen::Vector3d values = Eigen::Vector3d::Zero();
        /// Principal directions, one unit column per entry of values.
        Mat3 vectors = Mat3::Identity();
    };

    /// Peak compressive strength f'c > 0, in MPa [F/L²].
    double fpc_mpa_{30.0};
    /// Elastic modulus E of the uncracked material [F/L²].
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
    /// Shear retention β₀ of a crack at zero opening [-].
    double residual_shear_stiffness_ratio_{0.20};
    /// Shear retention β_∞ of a crack at large opening [-].
    double large_opening_residual_shear_stiffness_ratio_{0.20};
    /// Opening strain over which the retention decays exponentially from β₀ to β_∞ [-].
    double shear_retention_decay_strain_{1.0};
    /// Shear retention law of a crack.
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
    /// Largest |cos θ| between a principal direction and a stored crack normal for that
    /// direction to start another crack [-]; 0.35 requires θ ≥ 69.5°.
    double max_alignment{0.35};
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

    /// Symmetric stress tensor from a Voigt stress; the shear entries are copied without factors,
    /// unlike strain_tensor_from_voigt.
    [[nodiscard]] static Mat3 stress_tensor_from_voigt(const Vec6& s) noexcept
    {
        Mat3 sig = Mat3::Zero();
        sig(0, 0) = s(0);
        sig(1, 1) = s(1);
        sig(2, 2) = s(2);
        sig(1, 2) = sig(2, 1) = s(3);
        sig(0, 2) = sig(2, 0) = s(4);
        sig(0, 1) = sig(1, 0) = s(5);
        return sig;
    }

    /// Voigt vector of a symmetric tensor with the shear entries copied, the stress convention.
    [[nodiscard]] static Vec6 voigt_from_tensor(
        const Mat3& tensor) noexcept
    {
        Vec6 out = Vec6::Zero();
        out(0) = tensor(0, 0);
        out(1) = tensor(1, 1);
        out(2) = tensor(2, 2);
        out(3) = tensor(1, 2);
        out(4) = tensor(0, 2);
        out(5) = tensor(0, 1);
        return out;
    }

    /// Engineering Voigt strain of a symmetric strain tensor; the shear entries are 2 ε_ij.
    [[nodiscard]] static Vec6 strain_voigt_from_tensor(
        const Mat3& tensor) noexcept
    {
        Vec6 out = Vec6::Zero();
        out(0) = tensor(0, 0);
        out(1) = tensor(1, 1);
        out(2) = tensor(2, 2);
        out(3) = 2.0 * tensor(1, 2);
        out(4) = 2.0 * tensor(0, 2);
        out(5) = 2.0 * tensor(0, 1);
        return out;
    }

    /// Principal strains and directions of a trial strain.
    [[nodiscard]] static PrincipalStrainState principal_strain_state(
        const strain_type& strain)
    {
        PrincipalStrainState out;
        Eigen::SelfAdjointEigenSolver<Mat3> solver{
            strain_tensor_from_voigt(strain)};
        out.values = solver.eigenvalues();
        out.vectors = solver.eigenvectors();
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
    /// \param kappa  largest normal strain κ of an axis [-]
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

    /// Secant σ_KP(ε)/ε of the compression envelope, floored at 10⁻⁶ E; E for ε ≥ −1e-14 [F/L²].
    [[nodiscard]] double compression_secant_modulus(double eps) const noexcept
    {
        if (eps >= -1.0e-14) {
            return elastic_modulus_mpa_;
        }
        return std::max(
            compression_stress(eps) / eps,
            1.0e-6 * elastic_modulus_mpa_);
    }

    /// Closure strain ε_cl = max(κ − ε_cr, m ε_cr) over which a crack recloses in compression [-].
    [[nodiscard]] double crack_closure_strain(double kappa) const noexcept
    {
        const double historical_opening =
            std::max(kappa - crack_onset_strain(), 0.0);
        const double floor =
            crack_closure_strain_floor_multiplier_ * crack_onset_strain();
        return std::max(historical_opening, floor);
    }

    /// Closure factor c = ρ + (1 − ρ) s(−ε/ε_cl) of the compressive stress across a crack [-].
    ///
    /// \param strain_component  normal strain ε of the axis [-]
    /// \param kappa             largest normal strain κ of the axis [-]
    /// \return                  c in [ρ, 1]; 1 for ε ≥ 0, for an uncracked axis and for
    ///                          −ε ≥ ε_cl
    [[nodiscard]] double crack_closure_factor(
        double strain_component,
        double kappa) const noexcept
    {
        if (strain_component >= 0.0 || kappa <= crack_onset_strain()) {
            return 1.0;
        }

        const double closure_strain = crack_closure_strain(kappa);
        if (closure_strain <= 1.0e-14 ||
            strain_component <= -closure_strain) {
            return 1.0;
        }

        const double t =
            std::clamp((-strain_component) / closure_strain, 0.0, 1.0);
        const double smooth = t * t * (3.0 - 2.0 * t);
        return open_crack_compression_transfer_ratio_ +
               (1.0 - open_crack_compression_transfer_ratio_) * smooth;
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

    /// Parameters of the crack shear transfer law, without stirrup floor and strut shield.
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
                crack_closure_strain_floor_multiplier_};
    }

    /// Shear retention floor β of one axis from the crack shear transfer law [-].
    ///
    /// \param kappa          largest normal strain κ of the axis; the opening is κ − ε_cr [-]
    /// \param normal_strain  normal strain of the axis in the crack basis [-]
    /// \param damage         damage of the axis [-]
    [[nodiscard]] double crack_shear_floor(
        double kappa,
        double normal_strain,
        double damage) const noexcept
    {
        return retention_floor(
            shear_transfer_parameters(),
            {.opening_strain = std::max(kappa - crack_onset_strain(), 0.0),
             .normal_strain = normal_strain,
             .damage = damage,
             .cracking_strain = crack_onset_strain()});
    }

    /// Shear modulus of the crack-basis pair (a, b): max(√(β_a β_b), √((1 − d_a)(1 − d_b))) G.
    ///
    /// The factors 1 − d are floored at 1e-8.
    ///
    /// \param alpha         trial state that supplies κ and d of the axes
    /// \param a             first axis of the pair
    /// \param b             second axis of the pair
    /// \param local_strain  strain in the crack basis, engineering Voigt form [-]
    /// \return              shear modulus [F/L²]
    [[nodiscard]] double damaged_shear_modulus(
        const state_type& alpha,
        int a,
        int b,
        const Vec6& local_strain) const noexcept
    {
        const double intact_pair = std::sqrt(
            std::max(1.0 - alpha.damage[a], 1.0e-8) *
            std::max(1.0 - alpha.damage[b], 1.0e-8));
        const double floor_pair = std::sqrt(
            crack_shear_floor(
                alpha.kappa[a],
                local_strain(a),
                alpha.damage[a]) *
            crack_shear_floor(
                alpha.kappa[b],
                local_strain(b),
                alpha.damage[b]));
        const double retained =
            std::max(floor_pair, intact_pair);
        return retained * G_;
    }

    /// Unit vector along value, or fallback when |value| ≤ 1e-14.
    [[nodiscard]] static Eigen::Vector3d normalized_or(
        const Eigen::Vector3d& value,
        const Eigen::Vector3d& fallback) noexcept
    {
        const double n = value.norm();
        if (n <= 1.0e-14) {
            return fallback;
        }
        return value / n;
    }

    /// Whether a unit direction makes |cos θ| ≤ max_alignment with every stored crack normal.
    [[nodiscard]] bool is_new_crack_direction(
        const state_type& alpha,
        const Eigen::Vector3d& candidate) const noexcept
    {
        for (int i = 0; i < alpha.num_cracks; ++i) {
            const double alignment =
                std::abs(alpha.crack_normals[i].normalized().dot(candidate));
            if (alignment > max_alignment) {
                return false;
            }
        }
        return true;
    }

    /// Stores a crack along a principal direction whose principal strain exceeds ε_cr.
    ///
    /// Nothing happens when the strain is ≤ ε_cr, when three cracks exist, or when the direction
    /// is closer than max_alignment to a stored normal.
    ///
    /// \param next              trial state, updated in place
    /// \param direction         principal direction
    /// \param principal_strain  principal strain along it [-]
    void add_crack_if_needed(
        state_type& next,
        const Eigen::Vector3d& direction,
        double principal_strain) const noexcept
    {
        if (principal_strain <= crack_onset_strain() ||
            next.num_cracks >= 3) {
            return;
        }
        const auto normal = normalized_or(direction, Eigen::Vector3d::UnitX());
        if (!is_new_crack_direction(next, normal)) {
            return;
        }
        next.crack_normals[static_cast<std::size_t>(next.num_cracks)] = normal;
        ++next.num_cracks;
    }

    /// Coordinate axis that completes the basis: x, or y when |n · x| > 0.75.
    [[nodiscard]] static Eigen::Vector3d fallback_axis(
        const Eigen::Vector3d& normal) noexcept
    {
        Eigen::Vector3d axis = Eigen::Vector3d::UnitX();
        if (std::abs(normal.dot(axis)) > 0.75) {
            axis = Eigen::Vector3d::UnitY();
        }
        return axis;
    }

    /// Orthonormal crack basis R = [e₀ e₁ e₂] of a state, as described for the class.
    [[nodiscard]] static Mat3 crack_basis(
        const state_type& alpha) noexcept
    {
        if (alpha.num_cracks <= 0) {
            return Mat3::Identity();
        }

        const Eigen::Vector3d e0 =
            normalized_or(alpha.crack_normals[0], Eigen::Vector3d::UnitX());
        Eigen::Vector3d e1 =
            alpha.num_cracks >= 2 ? alpha.crack_normals[1]
                                  : fallback_axis(e0);
        e1 -= e0.dot(e1) * e0;
        e1 = normalized_or(e1, fallback_axis(e0).cross(e0));
        Eigen::Vector3d e2 = normalized_or(e0.cross(e1), Eigen::Vector3d::UnitZ());

        if (alpha.num_cracks >= 3) {
            const Eigen::Vector3d candidate = alpha.crack_normals[2];
            if (std::abs(candidate.normalized().dot(e2)) >
                std::abs(candidate.normalized().dot(e1))) {
                e2 = normalized_or(candidate - e0.dot(candidate) * e0, e2);
                e1 = normalized_or(e2.cross(e0), e1);
            }
        }

        Mat3 basis = Mat3::Identity();
        basis.col(0) = e0;
        basis.col(1) = e1;
        basis.col(2) = e2;
        return basis;
    }

    /// Turns the history of e₁ and e₂ to the basis of a state in which the second crack started.
    ///
    /// κ'_a = (e'_a · e₁)² κ₁ + (e'_a · e₂)² κ₂, the normal strain along e'_a of a strain with
    /// normal strains κ₁ and κ₂ and no shear between e₁ and e₂. It is exact when both maxima were
    /// reached at one such strain and an estimate otherwise. The damage and the largest opening
    /// follow from κ'.
    ///
    /// \param next   trial state with the second crack, updated in place
    /// \param alpha  committed state with one crack
    void turn_uncracked_axes(state_type& next, const state_type& alpha) const noexcept
    {
        const Mat3 from = crack_basis(alpha);
        const Mat3 to = crack_basis(next);
        for (int a = 1; a < 3; ++a) {
            double kappa = 0.0;
            for (int b = 1; b < 3; ++b) {
                const double cosine = to.col(a).dot(from.col(b));
                kappa += cosine * cosine * alpha.kappa[b];
            }
            next.kappa[a] = kappa;
            next.damage[a] = damage_from_kappa(kappa);
            next.crack_strain_max[a] = std::max(kappa - crack_onset_strain(), 0.0);
        }
    }

    /// Strain in the crack basis, ε' = Rᵀ ε R in engineering Voigt form [-].
    [[nodiscard]] Vec6 local_strain_components(
        const strain_type& strain,
        const state_type& alpha) const noexcept
    {
        const Mat3 R = crack_basis(alpha);
        return strain_voigt_from_tensor(
            R.transpose() * strain_tensor_from_voigt(strain) * R);
    }

    /// Stress in the crack basis from the strain in the crack basis [F/L²].
    [[nodiscard]] Vec6 local_stress_components(
        const Vec6& local_strain,
        const state_type& alpha) const noexcept
    {
        Vec6 stress = Vec6::Zero();
        stress(0) =
            normal_stress(local_strain(0), alpha.damage[0], alpha.kappa[0]);
        stress(1) =
            normal_stress(local_strain(1), alpha.damage[1], alpha.kappa[1]);
        stress(2) =
            normal_stress(local_strain(2), alpha.damage[2], alpha.kappa[2]);
        stress(3) =
            damaged_shear_modulus(alpha, 1, 2, local_strain) * local_strain(3);
        stress(4) =
            damaged_shear_modulus(alpha, 0, 2, local_strain) * local_strain(4);
        stress(5) =
            damaged_shear_modulus(alpha, 0, 1, local_strain) * local_strain(5);
        return stress;
    }

    /// Global Voigt stress σ = R σ' Rᵀ from the stress in the crack basis [F/L²].
    [[nodiscard]] Vec6 rotate_stress_to_global(
        const Vec6& local_stress,
        const state_type& alpha) const noexcept
    {
        const Mat3 local_tensor = stress_tensor_from_voigt(local_stress);
        const Mat3 R = crack_basis(alpha);
        return voigt_from_tensor(R * local_tensor * R.transpose());
    }

    /// Global Voigt stress at a strain with the cracks, κ and d of a trial state [F/L²].
    [[nodiscard]] Vec6 stress_components(
        const strain_type& strain,
        const state_type& trial) const noexcept
    {
        const Vec6 local_strain = local_strain_components(strain, trial);
        return rotate_stress_to_global(
            local_stress_components(local_strain, trial),
            trial);
    }

    /// Diagonal of the secant stiffness in the crack basis: normal secants and pair shear moduli.
    [[nodiscard]] Vec6 local_secant_stiffness_diagonal(
        const Vec6& local_strain,
        const state_type& trial) const noexcept
    {
        Vec6 diagonal = Vec6::Zero();
        diagonal(0) =
            normal_secant_modulus(local_strain(0), trial.damage[0], trial.kappa[0]);
        diagonal(1) =
            normal_secant_modulus(local_strain(1), trial.damage[1], trial.kappa[1]);
        diagonal(2) =
            normal_secant_modulus(local_strain(2), trial.damage[2], trial.kappa[2]);
        diagonal(3) = damaged_shear_modulus(trial, 1, 2, local_strain);
        diagonal(4) = damaged_shear_modulus(trial, 0, 2, local_strain);
        diagonal(5) = damaged_shear_modulus(trial, 0, 1, local_strain);
        return diagonal;
    }

    /// Strain tensor of a unit engineering Voigt strain in one component (shear entries 1/2).
    [[nodiscard]] static Mat3 unit_strain_tensor(Eigen::Index component) noexcept
    {
        Mat3 tensor = Mat3::Zero();
        switch (component) {
            case 0:
                tensor(0, 0) = 1.0;
                break;
            case 1:
                tensor(1, 1) = 1.0;
                break;
            case 2:
                tensor(2, 2) = 1.0;
                break;
            case 3:
                tensor(1, 2) = tensor(2, 1) = 0.5;
                break;
            case 4:
                tensor(0, 2) = tensor(2, 0) = 0.5;
                break;
            case 5:
                tensor(0, 1) = tensor(1, 0) = 0.5;
                break;
            default:
                break;
        }
        return tensor;
    }

    /// Trial state at a strain: cracks started by the strain, κ, d and crack fields per axis.
    ///
    /// Leaves the stress fields and the stress peaks as in alpha. An axis is updated when it
    /// carries a crack or its normal strain in the crack basis exceeds ε_cr.
    ///
    /// \param strain  trial strain ε [-]
    /// \param alpha   committed state
    /// \return        trial state
    [[nodiscard]] state_type trial_state_without_stress(
        const strain_type& strain,
        const state_type& alpha) const
    {
        auto next = alpha;
        const auto principal = principal_strain_state(strain);
        for (Eigen::Index i = 2; i >= 0; --i) {
            add_crack_if_needed(next, principal.vectors.col(i), principal.values(i));
        }
        if (alpha.num_cracks == 1 && next.num_cracks > 1) {
            turn_uncracked_axes(next, alpha);
        }

        const Vec6 local_strain = local_strain_components(strain, next);
        for (int i = 0; i < 3; ++i) {
            const double eps_i = local_strain(i);
            if (next.num_cracks > i || eps_i > crack_onset_strain()) {
                next.kappa[static_cast<std::size_t>(i)] =
                    std::max(next.kappa[static_cast<std::size_t>(i)], eps_i);
                next.damage[static_cast<std::size_t>(i)] =
                    damage_from_kappa(
                        next.kappa[static_cast<std::size_t>(i)]);
                next.crack_strain[static_cast<std::size_t>(i)] =
                    std::max(eps_i - crack_onset_strain(), 0.0);
                next.crack_strain_max[static_cast<std::size_t>(i)] =
                    std::max(
                        next.crack_strain_max[static_cast<std::size_t>(i)],
                        next.crack_strain[static_cast<std::size_t>(i)]);
                next.crack_closed[static_cast<std::size_t>(i)] = eps_i <= 0.0;
            }
        }
        return next;
    }

    /// State after a commit at a converged strain: the trial state plus stress and stress peaks.
    ///
    /// \param strain  converged strain ε [-]
    /// \param alpha   committed state before the commit
    /// \return        committed state after the commit
    [[nodiscard]] state_type evolved_state(
        const strain_type& strain,
        const state_type& alpha) const
    {
        auto next = trial_state_without_stress(strain, alpha);
        const Vec6 stress = stress_components(strain, next);
        next.eps_committed = strain.components();
        next.sigma_committed = stress;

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

    /// Global Voigt stress at a trial strain from a committed state [F/L²].
    [[nodiscard]] Vec6 trial_stress_components(
        const strain_type& strain,
        const state_type& alpha) const
    {
        const auto trial = trial_state_without_stress(strain, alpha);
        return stress_components(strain, trial);
    }

public:
    /// Law with the default parameters of the members (f'c = 30 MPa, E = 30000 MPa, f_t = 0.6 MPa,
    /// G_f = 0.06 N/mm, h = 100 mm) and Z from f'c.
    FixedCrackBand3D()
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
    /// \param shear_transfer_law_kind                       shear retention law of a crack
    /// \param crack_closure_shear_gain                      clamped to [0, 1] [-]
    FixedCrackBand3D(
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

    /// Shear retention β₀ of a crack at zero opening [-].
    [[nodiscard]] double residual_shear_stiffness_ratio() const noexcept
    {
        return residual_shear_stiffness_ratio_;
    }

    /// Shear retention β_∞ of a crack at large opening [-].
    [[nodiscard]] double large_opening_residual_shear_stiffness_ratio()
        const noexcept
    {
        return large_opening_residual_shear_stiffness_ratio_;
    }

    /// Slope Z of the descending compression branch [-].
    [[nodiscard]] double z_slope() const noexcept
    {
        return kent_park_z_slope_;
    }

    /// Stress at a trial strain from a committed state, which is not changed.
    ///
    /// Cracks, κ and d take their trial values at the trial strain.
    ///
    /// \param strain  trial strain ε [-]
    /// \param alpha   committed history
    /// \return        stress σ [F/L²]
    [[nodiscard]] stress_type stress(
        const strain_type& strain,
        const state_type& alpha) const
    {
        stress_type stress;
        stress.set_components(trial_stress_components(strain, alpha));
        return stress;
    }

    /// Secant stiffness at a trial strain from a committed state, which is not changed.
    ///
    /// Column j is the global stress of the local secant diagonal applied to the crack-basis
    /// strain of a unit strain j, so that D = Tᵀ D' T with T the strain rotation to the crack
    /// basis and D' the diagonal.
    ///
    /// \param strain  trial strain ε [-]
    /// \param alpha   committed history
    /// \return        symmetric secant stiffness D [F/L²]
    [[nodiscard]] tangent_type tangent(
        const strain_type& strain,
        const state_type& alpha) const
    {
        tangent_type C = tangent_type::Zero();
        const auto trial = trial_state_without_stress(strain, alpha);
        const Mat3 R = crack_basis(trial);
        const Vec6 local_strain = strain_voigt_from_tensor(
            R.transpose() * strain_tensor_from_voigt(strain) * R);
        const Vec6 diagonal =
            local_secant_stiffness_diagonal(local_strain, trial);

        for (Eigen::Index j = 0; j < 6; ++j) {
            const Vec6 local_column = strain_voigt_from_tensor(
                R.transpose() * unit_strain_tensor(j) * R);
            C.col(j) =
                rotate_stress_to_global(diagonal.cwiseProduct(local_column), trial);
        }
        return C;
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

    /// Secant stiffness at the active strain of the kinematic measures.
    ///
    /// \param kin    kinematic measures of the integration point
    /// \param alpha  committed history
    /// \return       symmetric secant stiffness D [F/L²]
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

    /// Secant stiffness at a trial strain from the law's own committed state.
    ///
    /// \param strain  trial strain ε [-]
    /// \return        symmetric secant stiffness D [F/L²]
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

    /// Secant stiffness at the active strain of the kinematic measures from the law's own state.
    ///
    /// \param kin  kinematic measures of the integration point
    /// \return     symmetric secant stiffness D [F/L²]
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
    Law<FixedCrackBand3D>,
    "FixedCrackBand3D must satisfy Law");

static_assert(
    InelasticLaw<FixedCrackBand3D>,
    "FixedCrackBand3D must satisfy InelasticLaw");

static_assert(
    DrivenLaw<FixedCrackBand3D>,
    "FixedCrackBand3D must support external state");

}  // namespace fall_n::mat
