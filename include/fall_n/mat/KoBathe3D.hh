// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Ko–Bathe plastic-fracturing concrete law in 3D [Ko-Bathe2026_NewConcreteMaterialModel]:
/// secant fracturing moduli driven by the octahedral stress history, plastic flow on three
/// surfaces in compression coordinates and up to three smeared cracks, with a crack
/// regularization for the local models of FE² sites. Provides mat::KoBathe3D, its options
/// mat::KoBathe3DOptions (crack switches and regularization), the tangent selector
/// mat::Tangent and KoBatheState3D.

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <algorithm>
#include <array>
#include <iostream>
#include <limits>
#include <optional>
#include <string_view>
#include <utility>

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <fall_n/mat/branches.hh> // KoBatheMode
#include <fall_n/mat/spaces.hh>
#include <fall_n/mat/FieldSnapshot.hh>
#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/KoBatheParameters.hh>
#include <fall_n/mat/Law.hh>
#include <fall_n/Error.hh>

// A build that defines KOBATHE_MULTI_CRACK or KOBATHE_CRACK_ANGLE_DEG stops with an error that
// names the KoBathe3DOptions field setting the same switch. The library reads no environment
// variable: a driver that takes the switches KOBATHE_CLOSURE_STIFF_FRAC or
// KOBATHE_VISCOUS_RATCHET_BETA from the environment reads them itself and passes
// KoBathe3DOptions.
#if defined(KOBATHE_MULTI_CRACK)
#error "KOBATHE_MULTI_CRACK was removed: set KoBathe3DOptions::crack.angle_deg"
#endif
#if defined(KOBATHE_CRACK_ANGLE_DEG)
#error "KOBATHE_CRACK_ANGLE_DEG was removed: set KoBathe3DOptions::crack.angle_deg"
#endif

namespace fall_n::mat {

/// cos 30°, the cosine of the default crack angle threshold [-].
///
/// The literal 0x1.bb67ae8584cabp-1 = 0.8660254037844387 is the correctly rounded cosine of the
/// double nearest to 30·π/180, the value a compiler folds for std::cos at compile time. The
/// literal keeps the default threshold independent of the run-time math library.
inline constexpr double default_crack_cos = 0x1.bb67ae8584cabp-1;

/// Cosine of a crack angle threshold.
///
/// \param deg Threshold angle [deg].
/// \return default_crack_cos for 30°, std::cos(deg·π/180) for any other angle [-].
[[nodiscard]] inline double crack_angle_cos(double deg) noexcept
{
    if (deg == 30.0) {
        return default_crack_cos;
    }
    return std::cos(deg * 3.14159265358979323846 / 180.0);
}

/// Options of the 3D Ko–Bathe law, passed to the constructor: the crack switches (crack) and
/// the crack regularization (stabilization).
///
/// The defaults select cracks 2 and 3 orthogonal to the first, full normal stiffness on crack
/// closure, a rate-independent ratchet and the stabilized regularization; paper() gives the
/// regularization of the source. The struct is an aggregate, so a caller sets only what it
/// changes, for example `KoBathe3D law{params, {.crack = {.closure_stiffness = 0.6}}}`.
struct KoBathe3DOptions {
    /// Crack directions, closure stiffness and ratchet of the law.
    struct Crack {
        /// Threshold angle of fixed multi-directional cracking [deg]. Experimental.
        ///
        /// Empty, the default, forms crack 2 orthogonal to crack 1 and crack 3 orthogonal to
        /// both, each when the stress that the open cracks leave reaches the criterion on its
        /// plane. A rotating principal direction can still lock spurious tension across the
        /// fixed cracks [RotsBlaauwendraad1989_CrackModels]. A value gives fixed
        /// multi-directional cracking with a threshold angle (de Borst and Nauta): a further
        /// crack takes the major principal stress direction when that direction is at least
        /// this angle away from every existing crack normal.
        std::optional<double> angle_deg{};

        /// φ_c, fraction of the elastic normal stiffness recovered across a closed crack [-].
        /// Experimental. Values below 1 damp the stiffness jump at load reversal and leave the
        /// closed crack softer in compression. The opening branch does not change.
        double closure_stiffness{1.0};

        /// β, relaxation factor of the crack-opening ratchet (see KoBathe3D::update_cracks)
        /// [-]. The constructor clamps it to [0, 1]; 1 is the rate-independent ratchet.
        double viscous_ratchet_beta{1.0};

        /// Memberwise equality.
        [[nodiscard]] bool operator==(const Crack&) const = default;
    };

    /// Crack regularization: retention factors, closure ramp and cap of the damage rate.
    ///
    /// [Ko-Bathe2026_NewConcreteMaterialModel] gives the retention factors η_N = 10⁻⁴ and
    /// η_S = 0.1 with an abrupt open/closed switch (KoBathe3DOptions::paper()). The defaults
    /// retain η_N = 0.20 and η_S = 0.50 and ramp the closure smoothly, which keeps the Newton
    /// iterations of the strongly coupled continuum local models of FE² sites robust. A driver
    /// selects the values without touching the constitutive algorithm.
    ///
    /// Deviation from [Ko-Bathe2026_NewConcreteMaterialModel]: the defaults retain more
    /// stiffness across open cracks and replace the closure switch by the ramp of
    /// smooth_closure.
    struct Stabilization {
        /// η_N, residual normal stress across an open crack in units of f_t [-].
        double eta_N{0.20};
        /// η_S, fraction of the shear stiffness kept across a fully open crack [-].
        double eta_S{0.50};
        /// δ_c, least width of the closure ramp of the shear retention, as a strain [-]. Read
        /// when smooth_closure is set and δ_c > 10⁻¹².
        double closure_strain{1.0e-5};
        /// Whether the open fraction α that scales the loss of shear stiffness follows the
        /// opening of the crack: the contact traction of its plane over the one at its largest
        /// opening, between 0 and 1 (KoBathe3D::crack_factors). Otherwise α = 1 for an open
        /// crack and α = 0 for a closed one, as in the source.
        bool smooth_closure{true};
        /// Largest growth of the ratcheted crack strain ê within one step from the committed
        /// state [-]; a negative value disables the cap.
        ///
        /// A delay-damage regularization that does not depend on the time step. When the
        /// softening envelope would descend further within one step, the excess stays as a
        /// Perzyna-type overstress above the inviscid envelope
        /// [SimoHughes1998_ComputationalInelasticity], which keeps the tangent positive
        /// definite through localization and lets fine meshes pass the snap-through. The
        /// response tends to the rate-independent one as the step is refined.
        double damage_rate_cap{-1.0};

        /// Memberwise equality.
        [[nodiscard]] bool operator==(const Stabilization&) const = default;
    };

    /// Crack directions, closure stiffness and ratchet; the defaults above.
    Crack crack{};
    /// Crack regularization; η_N = 0.20, η_S = 0.50, smooth closure with δ_c = 10⁻⁵ and no rate
    /// cap by default.
    Stabilization stabilization{};

    /// Options with the regularization of [Ko-Bathe2026_NewConcreteMaterialModel]: η_N = 10⁻⁴,
    /// η_S = 0.1, abrupt open/closed switch and no rate cap, and the default crack switches.
    [[nodiscard]] static constexpr KoBathe3DOptions paper() noexcept
    {
        return {.stabilization = {.eta_N = KoBatheParameters::eta_N,
                                  .eta_S = KoBatheParameters::eta_S,
                                  .closure_strain = 0.0,
                                  .smooth_closure = false}};
    }

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const KoBathe3DOptions&) const = default;
};

/// History variables of the 3D Ko–Bathe law, mat::KoBathe3D.
///
/// Strains are in Voigt order (ε_xx, ε_yy, ε_zz, γ_yz, γ_xz, γ_xy) with engineering shears.
/// Besides the history, the state keeps the stress of the evaluation that produced it and the
/// diagnostics of its update.
struct KoBatheState3D {

    /// Meaning of (sigma_o_peak, tau_o_peak) for the field export: octahedral peaks.
    static constexpr fall_n::mat::PeakMeasure peak_measure =
        fall_n::mat::PeakMeasure::octahedral_peak;
    /// σ_o,peak, most compressive octahedral normal stress reached, ≤ 0 [F/L²] in MPa.
    double sigma_o_peak{0.0};
    /// τ_o,peak, largest octahedral shear stress reached, ≥ 0 [F/L²] in MPa.
    double tau_o_peak{0.0};

    /// ε^p, plastic strain in Voigt order [-].
    Eigen::Matrix<double, 6, 1> eps_plastic = Eigen::Matrix<double, 6, 1>::Zero();

    /// ê_p1, hydrostatic effective plastic strain [-].
    double ep1{0.0};
    /// ê_p2, uniaxial effective plastic strain [-].
    double ep2{0.0};
    /// ê_p3, biaxial effective plastic strain [-].
    double ep3{0.0};

    /// Number of smeared cracks at the point, 0 to 3 [-].
    int num_cracks{0};
    /// Unit normal of each crack in the global frame; entry i belongs to crack i [-].
    std::array<Eigen::Vector3d, 3> crack_normals{Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                                                 Eigen::Vector3d::Zero()};

    /// e_nn = n·ε^e·n, elastic normal strain across each crack, positive when open [-].
    std::array<double, 3> crack_strain{0.0, 0.0, 0.0};
    /// ê, ratcheted maximum of e_nn that drives the softening of the crack [-]. The viscous
    /// ratchet and the damage rate cap may hold it below the largest e_nn reached.
    std::array<double, 3> crack_strain_max{0.0, 0.0, 0.0};
    /// Whether the intact concrete is compressed across each crack at the evaluation that produced
    /// the state, so that the crack carries its normal stress.
    std::array<bool, 3> crack_closed{false, false, false};

    /// σ_a, normal stress on the crack plane when the crack formed, at most f_t [F/L²]. The
    /// softening of the crack starts from it.
    std::array<double, 3> anchor_stress{0.0, 0.0, 0.0};
    /// e_a, normal elastic strain on the crack plane at which the intact concrete carried σ_a [-].
    std::array<double, 3> anchor_strain{0.0, 0.0, 0.0};

    /// Solution mode of the evaluation that produced the state.
    KoBatheMode last_branch{KoBatheMode::virgin};
    /// σ_o − σ_id of the trial secant stress, whose sign selected the mode [F/L²] in MPa.
    double last_sigma_o{0.0};
    /// τ_o of the trial secant stress [F/L²] in MPa.
    double last_tau_o{0.0};
    /// Plastic strain ε^p, as the field export reads it.
    ///
    /// \return Reference to eps_plastic [-].
    [[nodiscard]] const Eigen::Matrix<double, 6, 1>& eps_p() const noexcept { return eps_plastic; }
    /// Norm of the effective plastic strains, √(ê_p1² + ê_p2² + ê_p3²).
    ///
    /// \return The norm [-].
    [[nodiscard]] double eps_bar_p() const noexcept
    {
        return std::sqrt(ep1 * ep1 + ep2 * ep2 + ep3 * ep3);
    }

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const KoBatheState3D&) const = default;
};

/// Writes the fields of a 3D Ko–Bathe state into a field snapshot.
///
/// Exports the plastic strain and its effective norm, the smeared cracks, the octahedral fracture
/// history, and the solution mode and trial invariants of the evaluation that produced the state.
///
/// \param s   State to export.
/// \param out Snapshot that receives the fields.
inline void fields(const KoBatheState3D& s, FieldSnapshot& out)
{
    set_plastic_strain(out, s.eps_p());
    out.eps_bar_p = s.eps_bar_p();
    set_cracks(out, s);
    set_fracture_history(out, s.sigma_o_peak, s.tau_o_peak, s.peak_measure);
    out.solution_mode = s.last_branch;
    out.trial_sigma_o = s.last_sigma_o;
    out.trial_tau_o = s.last_tau_o;
}
static_assert(FieldSource<KoBatheState3D>);

/// Material tangent that KoBathe3D::tangent returns.
enum class Tangent {
    /// Cracked matrix of the fracturing moduli: K_c, G_c past the octahedral peaks and K_s, G_s
    /// below them. Symmetric and positive definite; it leaves out the plastic return.
    secant,
    /// Derivative of the stress, with the plastic return, for a point without cracks; not
    /// symmetric while it flows. The secant matrix for a cracked point.
    consistent,
    /// One-sided differences of the stress at steps h, symmetrized; seven evaluations.
    forward_fd,
    /// Central differences at h and h/2, symmetrized; each column takes the h/2 estimate when
    /// valid, else the h estimate, else zero.
    central_fd,
    /// Central differences that keep the column of the evaluation's own tangent unless both
    /// estimates are valid and agree with each other and with that column within the
    /// validation tolerance.
    central_fallback
};

/// Ko–Bathe plastic-fracturing concrete law in three dimensions.
///
/// The stress is σ = D_s(K_s, G_s)·ε^e with ε^e = ε − ε^p. The secant moduli follow the octahedral
/// peaks of the stress (KoBatheParameters::fracture_moduli). In compression the elastic strain
/// returns to three surfaces (plastic_return), which limit the strength and make the response
/// descend past it. Up to three smeared cracks, orthogonal to each other, add their opening
/// and slip to the strain (crack_factors) under KoBathe3DOptions::stabilization. evaluate
/// describes the steps and the deviations from the source. Strains and stresses are Voigt vectors
/// with engineering shears, stresses in MPa. Models mat::DrivenLaw and mat::InjectableLaw.
///
/// With f'c from 21 to 35 MPa the uniaxial compressive strength is within 8 % of f'c and the
/// strength in equal biaxial compression about 1.35·f'c, above the 1.16·f'c of tests.
///
/// Deviation from [Ko-Bathe2026_NewConcreteMaterialModel]: the default crack regularization
/// (KoBathe3DOptions::stabilization) retains more stiffness across open cracks and ramps the
/// closure.
class KoBathe3D {

public:
    using space_type = Solid3D;                       ///< 3D constitutive space.
    using strain_type = Strain<6>;                    ///< Strain (ε_xx, …, γ_xy) [-].
    using stress_type = Stress<6>;                    ///< Stress (σ_xx, …, τ_xy) [F/L²].
    using tangent_type = Eigen::Matrix<double, 6, 6>; ///< D = ∂σ/∂ε [F/L²].
    using state_type = KoBatheState3D;                ///< History variables.
    /// Internal variables of the law, its history.
    using variables_type = state_type;

    static constexpr std::size_t num_components = 6; ///< Voigt components [-].
    static constexpr std::size_t dim = 3;            ///< Spatial dimension [-].

private:
    /// The plane-stress law condenses the unsymmetrized differences of this law
    /// (forward_fd_columns, central_fd_columns) before it symmetrizes them.
    friend class KoBathePlaneStress;

    using Vec6 = Eigen::Matrix<double, 6, 1>; ///< Voigt vector.
    using Mat6 = Eigen::Matrix<double, 6, 6>; ///< Voigt matrix.
    using Vec3 = Eigen::Vector3d;             ///< Vector of the physical space.
    using Mat3 = Eigen::Matrix3d;             ///< Tensor or rotation of the physical space.
    using FractureModuli = KoBatheParameters::FractureModuli; ///< K_s, G_s, K_c, G_c and σ_id.

    /// Coefficients fitted from f'c.
    KoBatheParameters params_;
    /// Crack regularization policy.
    /// Options, with crack.viscous_ratchet_beta clamped to [0, 1].
    KoBathe3DOptions options_{};
    /// Cosine of options_.crack.angle_deg, read only when it is set [-].
    double crack_angle_cos_{default_crack_cos};
    /// State that commit(strain) advances; the overloads with an explicit state ignore it.
    KoBatheState3D state_{};
    /// Tangent that tangent() returns.
    Tangent tangent_mode_{Tangent::secant};
    /// Relative finite-difference step, h = rel·max(|ε_j|, 10⁻⁵) [-].
    double h_rel_{1.0e-4};
    /// Smallest finite-difference step [-].
    double h_abs_{1.0e-8};
    /// Relative agreement required between central-difference columns and, with fallback,
    /// between the estimate and the evaluation's tangent [-].
    double fd_rtol_{0.35};

    /// Absolute tolerance 10⁻¹² of the activation tests and the zero guards (MPa or [-]).
    static constexpr double atol = 1.0e-12;
    static constexpr double sqrt2 = 1.4142135623730951; ///< √2.
    static constexpr double sqrt3 = 1.7320508075688772; ///< √3.

    /// Options with crack.viscous_ratchet_beta clamped to [0, 1], whatever the caller passes.
    ///
    /// \param options  Options as given.
    /// \return The options to store.
    [[nodiscard]] static KoBathe3DOptions normalized_options_(KoBathe3DOptions options) noexcept
    {
        options.crack.viscous_ratchet_beta =
            std::clamp(options.crack.viscous_ratchet_beta, 0.0, 1.0);
        return options;
    }

    /// Octahedral invariants and Lode angle of a stress.
    struct OctahedralStress {
        double sigma_o;   ///< σ_o = tr σ/3 [F/L²].
        double tau_o;     ///< τ_o = √(2J₂/3) [F/L²].
        double cos3theta; ///< cos 3θ of the Lode angle θ, in [−1, 1] [-].
    };

    /// Octahedral invariants and Lode angle of a 3D stress [Ko-Bathe2026_NewConcreteMaterialModel].
    ///
    /// With the deviatoric principal stresses s_i: σ_o = tr σ/3, J₂ = ½(s₁² + s₂² + s₃²),
    /// τ_o = √(2J₂/3), J₃ = s₁s₂s₃ and cos 3θ = (3√3/2)·J₃/J₂^(3/2), clamped to [−1, 1].
    /// θ = 0 on the tensile meridian (uniaxial tension); cos 3θ = 0 when J₂ ≤ atol².
    ///
    /// \param stress Voigt stress [F/L²].
    /// \return σ_o, τ_o [F/L²] and cos 3θ [-].
    [[nodiscard]] static OctahedralStress octahedral_3d(const Vec6& stress)
    {
        // Build symmetric stress tensor
        Mat3 S;
        // clang-format off: one row of the tensor per line
        S(0,0) = stress[0]; S(0,1) = stress[5]; S(0,2) = stress[4];
        S(1,0) = stress[5]; S(1,1) = stress[1]; S(1,2) = stress[3];
        S(2,0) = stress[4]; S(2,1) = stress[3]; S(2,2) = stress[2];
        // clang-format on

        // Principal stresses (sorted ascending by Eigen)
        Eigen::SelfAdjointEigenSolver<Mat3> solver(S, Eigen::EigenvaluesOnly);
        Vec3 p = solver.eigenvalues(); // p[0] ≤ p[1] ≤ p[2]

        // σ_o = (σ₁ + σ₂ + σ₃) / 3
        const double sigma_o = (p[0] + p[1] + p[2]) / 3.0;

        // Deviatoric principal stresses
        const double s1 = p[0] - sigma_o;
        const double s2 = p[1] - sigma_o;
        const double s3 = p[2] - sigma_o;

        // J₂ = (s₁² + s₂² + s₃²) / 2
        const double J2 = 0.5 * (s1 * s1 + s2 * s2 + s3 * s3);

        // τ_o = √(2J₂/3), the octahedral shear stress that the fitted constants of G_s, σ_id
        // and the crack envelope assume.
        const double tau_o = std::sqrt(std::max(2.0 * J2 / 3.0, 0.0));

        // Lode angle: cos(3θ) = (3√3/2) · J₃ / J₂^(3/2)
        const double J3 = s1 * s2 * s3;
        double cos3theta = 0.0;
        if (J2 > atol * atol) {
            cos3theta = 1.5 * sqrt3 * J3 / std::pow(J2, 1.5);
            cos3theta = std::clamp(cos3theta, -1.0, 1.0);
        }

        return {sigma_o, tau_o, cos3theta};
    }

    /// σ_o and τ_o of a Voigt stress, without the Lode angle (cos3theta = 0).
    ///
    /// \param stress Voigt stress [F/L²].
    /// \return σ_o and τ_o [F/L²].
    [[nodiscard]] static OctahedralStress octahedral_pair(const Vec6& stress)
    {
        const double sigma_o = (stress[0] + stress[1] + stress[2]) / 3.0;
        const double normal = (stress.head<3>().array() - sigma_o).matrix().squaredNorm();
        const double shear = stress.tail<3>().squaredNorm();
        return {sigma_o, std::sqrt((normal + 2.0 * shear) / 3.0), 0.0};
    }

    /// Principal strains and directions of a strain.
    struct Principal {
        double eps1; ///< ε₁, largest principal strain (most tensile) [-].
        double eps2; ///< ε₂, middle principal strain [-].
        double eps3; ///< ε₃, smallest principal strain (most compressive) [-].
        Mat3 V;      ///< Unit principal directions as rows, in the order of ε₁, ε₂, ε₃ [-].
    };

    /// Principal strains of a Voigt strain, sorted ε₁ ≥ ε₂ ≥ ε₃, and their directions.
    ///
    /// The rows of V are the principal directions, so V maps global components to principal
    /// ones and ε = Vᵀ·diag(ε₁, ε₂, ε₃)·V.
    ///
    /// \param strain Voigt strain with engineering shears [-].
    /// \return ε₁, ε₂, ε₃ [-] and V.
    [[nodiscard]] static Principal principal_strains_3d(const Vec6& strain)
    {
        // Build strain tensor (divide engineering shear by 2)
        Mat3 E;
        // clang-format off: one row of the tensor per line
        E(0,0) = strain[0];              E(0,1) = strain[5] / 2.0;  E(0,2) = strain[4] / 2.0;
        E(1,0) = strain[5] / 2.0;        E(1,1) = strain[1];        E(1,2) = strain[3] / 2.0;
        E(2,0) = strain[4] / 2.0;        E(2,1) = strain[3] / 2.0;  E(2,2) = strain[2];
        // clang-format on

        Eigen::SelfAdjointEigenSolver<Mat3> solver(E);
        // Eigenvalues sorted ascending: [0] ≤ [1] ≤ [2]
        Vec3 vals = solver.eigenvalues();
        Mat3 vecs = solver.eigenvectors();

        // Return sorted: eps1 ≥ eps2 ≥ eps3 (reverse Eigen's ascending order)
        // V rows = eigenvectors (principal directions), used as rotation global→principal
        Mat3 V;
        V.row(0) = vecs.col(2).transpose(); // eigenvector for eps1 (largest)
        V.row(1) = vecs.col(1).transpose(); // eigenvector for eps2 (middle)
        V.row(2) = vecs.col(0).transpose(); // eigenvector for eps3 (smallest)
        return {vals[2], vals[1], vals[0], V};
    }

    /// Compression coordinates of an elastic strain.
    struct CompressionCoords {
        double e1; ///< |D₁|/√3 ≥ 0, hydrostatic coordinate [-].
        double e2; ///< Coordinate along uniaxial compression, ≥ 0 [-].
        double e3; ///< Coordinate along biaxial compression, ≥ 0 [-].
    };

    /// Compression coordinates of the principal elastic strains ε₁ ≥ ε₂ ≥ ε₃
    /// [Ko-Bathe2026_NewConcreteMaterialModel, Eq. (14)].
    ///
    /// e1 = |ε₁ + ε₂ + ε₃|/√3, e2 = (ε₁ + ε₂ − 2ε₃)/√6 and e3 = (ε₁ − ε₂)/√2, the components
    /// of the strain on three orthonormal axes of the principal space. With R = √(e2² + e3²) the
    /// norm of the deviatoric strain and θ its Lode angle, e2 = R·cos(π/3 − θ) and
    /// e3 = R·sin(π/3 − θ): uniaxial compression has e3 = 0.
    ///
    /// \param eps1 ε₁ [-].
    /// \param eps2 ε₂ ≤ ε₁ [-].
    /// \param eps3 ε₃ ≤ ε₂ [-].
    /// \return e1, e2, e3 [-].
    [[nodiscard]] static CompressionCoords compression_coords(double eps1, double eps2, double eps3)
    {
        constexpr double sqrt6 = 2.449489742783178;
        return {std::abs(eps1 + eps2 + eps3) / sqrt3, (eps1 + eps2 - 2.0 * eps3) / sqrt6,
                (eps1 - eps2) / sqrt2};
    }

    /// Isotropic 3D matrix of a bulk modulus K and a shear modulus G.
    ///
    /// D = λ·1⊗1 + 2G·I with λ = K − 2G/3, in Voigt form with engineering shears, so the shear
    /// diagonal is G.
    ///
    /// \param K Bulk modulus [F/L²].
    /// \param G Shear modulus [F/L²].
    /// \return D [F/L²].
    [[nodiscard]] static Mat6 isotropic_3d_tangent(double K, double G)
    {
        const double lam = K - 2.0 * G / 3.0;
        const double c11 = lam + 2.0 * G;

        Mat6 C = Mat6::Zero();
        // clang-format off: one row of the elastic matrix per line
        C(0,0) = c11;  C(0,1) = lam;  C(0,2) = lam;
        C(1,0) = lam;  C(1,1) = c11;  C(1,2) = lam;
        C(2,0) = lam;  C(2,1) = lam;  C(2,2) = c11;
        // clang-format on
        C(3, 3) = G;
        C(4, 4) = G;
        C(5, 5) = G;
        return C;
    }

    /// Completes a unit normal to a right-handed orthonormal frame (n, t₁, t₂).
    ///
    /// t₁ = n × r/|n × r| with r = e_x, or r = e_y when |n_x| ≥ 0.9 so that r is not nearly
    /// parallel to n, and t₂ = n × t₁.
    ///
    /// \param n   Unit normal [-].
    /// \param t1  Receives t₁ [-].
    /// \param t2  Receives t₂ [-].
    /// \pre |n| = 1 (not checked).
    static void build_orthonormal_basis(const Vec3& n, Vec3& t1, Vec3& t2)
    {
        Vec3 ref = (std::abs(n[0]) < 0.9) ? Vec3(1, 0, 0) : Vec3(0, 1, 0);
        t1 = n.cross(ref).normalized();
        t2 = n.cross(t1).normalized();
    }

    /// Shape coefficients of the uniaxial and biaxial failure curves: m₂, c₂, m₃, c₃ [-].
    struct FailureCurve {
        double m2, c2, m3, c3;
    };

    /// Shape coefficients at a hydrostatic plastic strain [Ko-Bathe2026_NewConcreteMaterialModel,
    /// Eqs. (C.1) and (C.2)].
    ///
    /// With e_cp2 = max(0, K_e·ê_p1 − 0.45) and e_cp3 = max(0, K_e·ê_p1 − 2.17), K_e in MPa:
    ///   α₂ = 1 + 0.575·e_cp2^0.315,  β₂ = 1 + 8.4·e_cp2^0.25,
    ///   α₃ = 1 + 0.389·e_cp3^0.315,  β₃ = 1 + 5.95·e_cp3^0.25,
    ///   m₂ = 1/ln(√(2/3)·α₂/(β₂·ε̂_p2)),  m₃ = 1/ln((1.15/√2)·α₃/(β₃·ε̂_p3)),
    ///   c₂ = β₂·ε̂_p2·m₂^(1/m₂),  c₃ = β₃·ε̂_p3·m₃^(1/m₃).
    /// atol is added to e_cp before the powers and each logarithm argument is floored at 1.001,
    /// guards that keep m₂ and m₃ finite.
    ///
    /// \param ep1 ê_p1 [-].
    /// \return m₂, c₂, m₃, c₃ [-].
    [[nodiscard]] FailureCurve failure_coefficients(double ep1) const
    {
        constexpr double eps_p2 = KoBatheParameters::eps_p2_ref;
        constexpr double eps_p3 = KoBatheParameters::eps_p3_ref;

        const double ecp2 = std::max(0.0, params_.Ke * ep1 - 0.45);
        const double ecp3 = std::max(0.0, params_.Ke * ep1 - 2.17);

        const double alpha2 = 1.0 + 0.575 * std::pow(ecp2 + atol, 0.315);
        const double beta2 = 1.0 + 8.4 * std::pow(ecp2 + atol, 0.25);
        const double alpha3 = 1.0 + 0.389 * std::pow(ecp3 + atol, 0.315);
        const double beta3 = 1.0 + 5.95 * std::pow(ecp3 + atol, 0.25);

        const double arg2 = std::sqrt(2.0 / 3.0) * alpha2 / (beta2 * eps_p2);
        const double m2 = 1.0 / std::log(std::max(arg2, 1.001));
        const double arg3 = 1.15 / sqrt2 * alpha3 / (beta3 * eps_p3);
        const double m3 = 1.0 / std::log(std::max(arg3, 1.001));

        const double c2 = (beta2 * eps_p2) * std::pow(m2, 1.0 / m2);
        const double c3 = (beta3 * eps_p3) * std::pow(m3, 1.0 / m3);

        return {m2, c2, m3, c3};
    }

    /// ê_p1 at which the confinement starts to shape fp₂, 0.45/K_e, and fp₃, 2.17/K_e [-]
    /// (failure_coefficients).
    struct ConfinementOnset {
        double curve2, curve3;
    };

    /// Onsets of the confinement of fp₂ and fp₃.
    [[nodiscard]] ConfinementOnset confinement_onset() const noexcept
    {
        return {0.45 / params_.Ke, 2.17 / params_.Ke};
    }

    /// Part of the growth of ê_p1 in a step that precedes an onset: (onset − start)/(end − start)
    /// when the step crosses it, 0 when it does not.
    ///
    /// \param start ê_p1 of the state that starts the step [-].
    /// \param end   ê_p1 that the evaluation returns [-].
    /// \param onset ê_p1 of the onset [-].
    /// \return The share, in [0, 1) [-].
    [[nodiscard]] static double preceding_share(double start, double end, double onset) noexcept
    {
        return start < onset && end > onset ? (onset - start) / (end - start) : 0.0;
    }

    /// Hydrostatic failure curve f'c·fp₁(ê_p1) = f'c·cp1·(1 + ê_p1/a)^(−s)·ê_p1
    /// [Ko-Bathe2026_NewConcreteMaterialModel, Eq. (15d)].
    ///
    /// \param ep1 ê_p1 ≥ 0 [-].
    /// \return f'c·fp₁ [F/L²] in MPa.
    [[nodiscard]] double fc_fp1(double ep1) const
    {
        constexpr double a = KoBatheParameters::hydro_a;
        constexpr double s = KoBatheParameters::hydro_s;
        return params_.fc * KoBatheParameters::cp1 * std::pow(1.0 + ep1 / a, -s) * ep1;
    }

    /// Slope of the hydrostatic failure curve,
    /// f'c·cp1·(ẽ/a)^(−s)·(s·a + (1 − s)·ẽ)/ẽ with ẽ = a + ê_p1.
    ///
    /// \param ep1 ê_p1 ≥ 0 [-].
    /// \return d(f'c·fp₁)/dê_p1 [F/L²] in MPa.
    [[nodiscard]] double dfp1_dep(double ep1) const
    {
        constexpr double a = KoBatheParameters::hydro_a;
        constexpr double s = KoBatheParameters::hydro_s;
        const double shifted = a + ep1;
        return params_.fc * KoBatheParameters::cp1 * std::pow(shifted / a, -s) *
               (s * a + (1.0 - s) * shifted) / shifted;
    }

    /// Uniaxial failure curve f'c·fp₂(ê_p2) = f'c·cp2·exp(−(ê_p2/c₂)^m₂)·ê_p2.
    ///
    /// Zero for ê_p2 ≤ 0.
    ///
    /// \param ep2 ê_p2 [-].
    /// \param fcc Shape coefficients.
    /// \return f'c·fp₂ [F/L²] in MPa.
    [[nodiscard]] double fc_fp2(double ep2, const FailureCurve& fcc) const
    {
        if (ep2 <= 0.0)
            return 0.0;
        const double r = ep2 / fcc.c2;
        return params_.fc * KoBatheParameters::cp2 * std::exp(-std::pow(r, fcc.m2)) * ep2;
    }

    /// Biaxial failure curve f'c·fp₃(ê_p3) = f'c·cp3·exp(−(ê_p3/c₃)^m₃)·ê_p3.
    ///
    /// Zero for ê_p3 ≤ 0.
    ///
    /// \param ep3 ê_p3 [-].
    /// \param fcc Shape coefficients.
    /// \return f'c·fp₃ [F/L²] in MPa.
    [[nodiscard]] double fc_fp3(double ep3, const FailureCurve& fcc) const
    {
        if (ep3 <= 0.0)
            return 0.0;
        const double r = ep3 / fcc.c3;
        return params_.fc * KoBatheParameters::cp3 * std::exp(-std::pow(r, fcc.m3)) * ep3;
    }

    /// Slope of the uniaxial failure curve, f'c·cp2·exp(−r^m₂)·(1 − m₂·r^m₂) with r = ê_p2/c₂;
    /// f'c·cp2 for ê_p2 ≤ 0.
    ///
    /// \param ep2 ê_p2 [-].
    /// \param fcc Shape coefficients.
    /// \return d(f'c·fp₂)/dê_p2 [F/L²] in MPa.
    [[nodiscard]] double dfp2_dep(double ep2, const FailureCurve& fcc) const
    {
        if (ep2 <= 0.0)
            return params_.fc * KoBatheParameters::cp2;
        const double r = ep2 / fcc.c2;
        const double rm = std::pow(r, fcc.m2);
        return params_.fc * KoBatheParameters::cp2 * std::exp(-rm) * (1.0 - fcc.m2 * rm);
    }

    /// Slope of the biaxial failure curve (as dfp2_dep with m₃, c₃ and cp3).
    ///
    /// \param ep3 ê_p3 [-].
    /// \param fcc Shape coefficients.
    /// \return d(f'c·fp₃)/dê_p3 [F/L²] in MPa.
    [[nodiscard]] double dfp3_dep(double ep3, const FailureCurve& fcc) const
    {
        if (ep3 <= 0.0)
            return params_.fc * KoBatheParameters::cp3;
        const double r = ep3 / fcc.c3;
        const double rm = std::pow(r, fcc.m3);
        return params_.fc * KoBatheParameters::cp3 * std::exp(-rm) * (1.0 - fcc.m3 * rm);
    }

    /// Stiffness factors of the cracks of a point.
    ///
    /// A factor f is the part that a crack direction keeps of the traction it would carry without
    /// its own crack strain: the crack is a spring of stiffness k·f/(1 − f) in series with the
    /// concrete, with k the stiffness of the concrete in that direction.
    struct CrackFactors {
        std::array<double, 3> normal{1.0, 1.0, 1.0};     ///< Factor of the opening [-].
        std::array<double, 3> shear{1.0, 1.0, 1.0};      ///< Factor of the two slips [-].
        std::array<bool, 3> closed{false, false, false}; ///< Whether the crack is compressed.
    };

    /// Directions of one crack as strains: the unit opening and the two unit shears.
    struct CrackDirections {
        Vec6 opening;             ///< n⊗n, engineering Voigt strain [-].
        std::array<Vec6, 2> slip; ///< ½(n⊗t + t⊗n), unit engineering shears of the plane [-].
    };

    /// Directions of a crack of a state.
    ///
    /// The product of a direction with a Voigt stress is the traction it works on: n·σ·n and
    /// n·σ·t. For cracks 2 and 3 the first tangent t is the part of the normal of crack 1 normal
    /// to n, so the pair does not depend on the axes.
    ///
    /// \param st State that supplies the normals.
    /// \param ic Index of the crack.
    /// \return The directions.
    [[nodiscard]] static CrackDirections crack_directions(const KoBatheState3D& st, int ic)
    {
        const Vec3& n = st.crack_normals[ic];
        Vec3 t1, t2;
        if (ic == 0) {
            build_orthonormal_basis(n, t1, t2);
        } else {
            const Vec3& first = st.crack_normals[0];
            t1 = (first - first.dot(n) * n).normalized();
            t2 = n.cross(t1);
        }
        const auto strain = [&n](const Vec3& t) {
            Vec6 v;
            // clang-format off: one matrix row per line
            v << n[0] * t[0], n[1] * t[1], n[2] * t[2],
                 n[1] * t[2] + n[2] * t[1], n[0] * t[2] + n[2] * t[0], n[0] * t[1] + n[1] * t[0];
            // clang-format on
            return v;
        };
        return {strain(n), {strain(t1), strain(t2)}};
    }

    /// Softening of one crack: the normal stress left at a crack strain and the damage that
    /// grades its shear stiffness.
    struct CrackSoftening {
        double stress; ///< σ_env, normal stress of the envelope [F/L²].
        double damage; ///< Shear damage, 0 at formation and 1 from 0.15·L on [-].
    };

    /// Softening envelope of a crack.
    ///
    /// σ_env = σ_a·(1 − (ê − e_a)/L), not below η_N·f_t, with L = 2G_f/(σ_a·l_b) − σ_a/M_0 and
    /// M_0 = K_e + 4G_e/3: the elastic work σ_a²/(2M_0) and the area of the envelope add up to
    /// G_f/l_b. For σ_a = f_t it is the band of KoBatheParameters::tension_softening, with the
    /// strain counted from the formation of the crack, so a lateral stress at formation does not
    /// shorten it. L is at least a tenth of σ_a/M_0.
    ///
    /// The shear stiffness fades over the first 15 % of L, tens of micrometres of opening: a
    /// hairline crack keeps nearly all its shear, while aggregate interlock fades long before the
    /// normal capacity [Walraven1981_AggregateInterlock].
    ///
    /// \param st State that supplies the crack.
    /// \param ic Index of the crack.
    /// \return The stress and the damage.
    [[nodiscard]] CrackSoftening crack_softening(const KoBatheState3D& st, int ic) const
    {
        const double modulus = params_.Ke + 4.0 / 3.0 * params_.Ge;
        const double ft = params_.tension_softening().ft;
        const double anchor = std::max(st.anchor_stress[ic], atol);
        const double length = std::max(2.0 * params_.Gf / (anchor * params_.lb) - anchor / modulus,
                                       0.1 * anchor / modulus);
        const double opening = std::max(st.crack_strain_max[ic] - st.anchor_strain[ic], 0.0);
        const double residual = std::min(options_.stabilization.eta_N * ft, anchor);
        return {std::max(anchor * (1.0 - opening / length), residual),
                std::min(opening / (0.15 * length), 1.0)};
    }

    /// Largest number of crack directions of a point: three openings and six slips.
    static constexpr int max_crack_directions = 9;
    /// Columns over the crack directions of a point, without heap storage.
    using CrackColumns = Eigen::Matrix<double, 6, Eigen::Dynamic, 0, 6, max_crack_directions>;
    /// Square matrix over the crack directions of a point, without heap storage.
    using CrackSquare = Eigen::Matrix<double,
                                      Eigen::Dynamic,
                                      Eigen::Dynamic,
                                      0,
                                      max_crack_directions,
                                      max_crack_directions>;

    /// Crack directions of a point that carry a crack strain, with the system of those strains.
    struct CrackSystem {
        CrackColumns tractions{6, 0};           ///< D·d of each direction [F/L²].
        CrackSquare matrix{0, 0};               ///< K + NᵀDN, with K the springs [F/L²].
        std::array<int, 3> opening{-1, -1, -1}; ///< Column of the opening of each crack, or −1.
        int count{0};                           ///< Number of directions.
    };

    /// System of the crack strains of a point.
    ///
    /// Every direction d with a factor f < 1 adds a strain x·d to the strain of the concrete
    /// and carries the traction κ·x, κ = (d·D·d)·f/(1 − f)
    /// [RotsBlaauwendraad1989_CrackModels]. With N those directions and K = diag(κ), the
    /// strains solve (K + NᵀDN)·x = NᵀD·ε. A factor of zero keeps 10⁻¹² of the stiffness, so
    /// that two cracks that release the same shear leave a regular matrix.
    ///
    /// \param D       Matrix before the cracks [F/L²].
    /// \param st      State that supplies the normals.
    /// \param factors Factors of the cracks.
    /// \return The tractions D·N, the matrix K + NᵀDN and the column of each opening.
    [[nodiscard]] static CrackSystem
    crack_system(const Mat6& D, const KoBatheState3D& st, const CrackFactors& factors)
    {
        CrackSystem system;
        CrackColumns directions(6, max_crack_directions);
        CrackColumns tractions(6, max_crack_directions);
        std::array<double, max_crack_directions> spring{};
        const auto add = [&](const Vec6& d, double factor) {
            if (!(factor < 1.0)) {
                return -1;
            }
            const Vec6 traction = D * d;
            directions.col(system.count) = d;
            tractions.col(system.count) = traction;
            spring[static_cast<std::size_t>(system.count)] =
                d.dot(traction) * std::max(factor, 1.0e-12) / (1.0 - factor);
            return system.count++;
        };
        for (int ic = 0; ic < st.num_cracks; ++ic) {
            const auto crack = crack_directions(st, ic);
            const auto i = static_cast<std::size_t>(ic);
            system.opening[i] = add(crack.opening, factors.normal[i]);
            add(crack.slip[0], factors.shear[i]);
            add(crack.slip[1], factors.shear[i]);
        }
        system.tractions = tractions.leftCols(system.count);
        system.matrix = directions.leftCols(system.count).transpose() * system.tractions;
        for (int k = 0; k < system.count; ++k) {
            system.matrix(k, k) += spring[static_cast<std::size_t>(k)];
        }
        return system;
    }

    /// Reduces a matrix by the crack strains of a point.
    ///
    /// With the system of crack_system, σ = D·(ε − N·x) gives
    ///   D_c = D − (D·N)·(K + NᵀDN)⁻¹·(D·N)ᵀ,
    /// symmetric and positive semidefinite. All the cracks enter at once, so the matrix does
    /// not depend on the order in which they formed.
    ///
    /// \param D       Matrix before the cracks [F/L²].
    /// \param st      State that supplies the normals.
    /// \param factors Factors of the cracks.
    /// \return The cracked matrix [F/L²].
    [[nodiscard]] static Mat6
    cracked_matrix(const Mat6& D, const KoBatheState3D& st, const CrackFactors& factors)
    {
        const CrackSystem system = crack_system(D, st, factors);
        if (system.count == 0) {
            return D;
        }
        Mat6 cracked = D;
        cracked.noalias() -=
            system.tractions * system.matrix.ldlt().solve(system.tractions.transpose());
        return cracked;
    }

    /// Contact tractions of the cracks of a point and which of them are closed.
    struct CrackContact {
        std::array<double, 3> traction{}; ///< p of each plane [F/L²].
        std::array<bool, 3> closed{};     ///< Whether p ≤ 0.
    };

    /// Solves which cracks of a point are open.
    ///
    /// The contact traction p_i of a crack is the normal traction that its plane carries
    /// without its own opening, with the strains of the other cracks as they are. The crack is
    /// open, with the factor ω_i, where p_i > 0, and closed, with the factor φ_c, where
    /// p_i ≤ 0. The opening of a crack moves the contact tractions of the others through the
    /// lateral contraction of the concrete, so the set of open cracks solves a linear
    /// complementarity problem. Its matrix is symmetric and positive definite, hence the set
    /// is unique and the stress a continuous function of the strain. The search starts from the
    /// set that the tractions of the uncracked concrete give, follows the signs of p up to
    /// once per crack and, if they do not settle, tries every set.
    ///
    /// \param D     Secant matrix before the cracks [F/L²].
    /// \param eps   ε^e [-].
    /// \param st    State that supplies the normals.
    /// \param open  ω of each crack [-].
    /// \param shear Factor of the slips of each crack [-].
    /// \return The contact tractions and the closed cracks.
    [[nodiscard]] CrackContact crack_contact(const Mat6& D,
                                             const Vec6& eps,
                                             const KoBatheState3D& st,
                                             const std::array<double, 3>& open,
                                             const std::array<double, 3>& shear) const
    {
        const int n = st.num_cracks;
        const Vec6 intact = D * eps;
        std::array<Vec6, 3> opening;
        CrackContact contact;
        for (int ic = 0; ic < n; ++ic) {
            const auto i = static_cast<std::size_t>(ic);
            opening[i] = crack_directions(st, ic).opening;
            contact.traction[i] = opening[i].dot(intact);
            contact.closed[i] = contact.traction[i] <= 0.0;
        }
        const int num_sets = 1 << n;
        for (int attempt = 0; attempt <= n + num_sets; ++attempt) {
            if (attempt > n) {
                const int set = attempt - n - 1;
                for (int ic = 0; ic < n; ++ic) {
                    contact.closed[static_cast<std::size_t>(ic)] = ((set >> ic) & 1) != 0;
                }
            }
            CrackFactors factors;
            factors.shear = shear;
            for (int ic = 0; ic < n; ++ic) {
                const auto i = static_cast<std::size_t>(ic);
                factors.normal[i] = contact.closed[i] ? options_.crack.closure_stiffness : open[i];
            }
            const CrackSystem system = crack_system(D, st, factors);
            Eigen::Matrix<double, Eigen::Dynamic, 1, 0, max_crack_directions, 1> strains(
                system.count);
            Vec6 stress = intact;
            if (system.count > 0) {
                strains = system.matrix.ldlt().solve(system.tractions.transpose() * eps);
                stress.noalias() -= system.tractions * strains;
            }
            bool settled = true;
            for (int ic = 0; ic < n; ++ic) {
                const auto i = static_cast<std::size_t>(ic);
                // With a crack strain x of its own, p = (d·D·d + κ)·x. Without one, p = n·σ·n.
                const int column = system.opening[i];
                contact.traction[i] = column >= 0 ? system.matrix(column, column) * strains[column]
                                                  : opening[i].dot(stress);
                settled = settled && contact.closed[i] == (contact.traction[i] <= 0.0);
            }
            if (settled) {
                break;
            }
            if (attempt < n) {
                for (int ic = 0; ic < n; ++ic) {
                    const auto i = static_cast<std::size_t>(ic);
                    contact.closed[i] = contact.traction[i] <= 0.0;
                }
            }
        }
        return contact;
    }

    /// Factors of the cracks of a state at an elastic strain.
    ///
    /// Each crack adds to the strain of the concrete an opening and two slips of its own
    /// [RotsBlaauwendraad1989_CrackModels], which act as springs in series with it
    /// (crack_system). With p the contact traction of the plane (crack_contact), M its
    /// stiffness and p_ref = σ_a + M·(ê − e_a) the contact traction at the largest opening:
    ///  - p > 0, open: the opening keeps ω = σ_env(ê)/p_ref ≤ 1. For a single crack σ_n = ω·p:
    ///    while the lateral strains stay those of the formation, σ_n follows σ_env as the crack
    ///    opens and a straight line to zero as it closes.
    ///  - p ≤ 0, closed: the opening keeps φ_c = KoBathe3DOptions::Crack::closure_stiffness.
    ///  - the slips keep 1 − α·damage·(1 − η_S), with α the open fraction of the crack. With
    ///    KoBathe3DOptions::Stabilization::smooth_closure it is p/p_ref between 0 and 1, the
    ///    present opening over the largest one, with p_ref not below M·δ_c. Without it α is 1
    ///    for p > 0 and 0 below, as in the source.
    /// The factors are 1 when the crack forms, σ_n vanishes when it closes and α falls to zero
    /// with the opening, so the stress is continuous through the formation and the closure of
    /// every crack, except for the shear under the abrupt closure of the source.
    ///
    /// Deviation from [Ko-Bathe2026_NewConcreteMaterialModel]: the source sets the normal
    /// stiffness of the crack frame to η_N·λ_a or −C_TS and removes its couplings with the other
    /// normal components (Eqs. (21) and (23)), which jumps the stresses when the crack forms or
    /// closes under lateral stress and leaves the cracked concrete as stiff along the crack as if
    /// it were confined across it. Here a fully open crack leaves the plane-stress stiffness,
    /// and a crack is closed by the traction that the other cracks leave on its plane.
    ///
    /// \param D   Secant matrix before the cracks [F/L²].
    /// \param eps ε^e [-].
    /// \param st  State with its cracks updated at ε^e.
    /// \return The factors.
    [[nodiscard]] CrackFactors
    crack_factors(const Mat6& D, const Vec6& eps, const KoBatheState3D& st) const
    {
        CrackFactors factors;
        const int n = st.num_cracks;
        if (n == 0) {
            return factors;
        }
        const auto& stabilization = options_.stabilization;
        std::array<double, 3> open{1.0, 1.0, 1.0};
        std::array<double, 3> damage{};
        std::array<double, 3> reference{};
        for (int ic = 0; ic < n; ++ic) {
            const auto i = static_cast<std::size_t>(ic);
            const Vec6 direction = crack_directions(st, ic).opening;
            const double stiffness = direction.dot(D * direction);
            const auto softening = crack_softening(st, ic);
            const double opening = std::max(st.crack_strain_max[i] - st.anchor_strain[i], 0.0);
            reference[i] = st.anchor_stress[i] + stiffness * opening;
            open[i] = std::min(softening.stress / reference[i], 1.0);
            damage[i] = softening.damage;
            if (stabilization.smooth_closure && stabilization.closure_strain > atol) {
                reference[i] = std::max(reference[i], stiffness * stabilization.closure_strain);
            }
        }

        // The openings alone decide which cracks are open, and how far, for the slips.
        CrackContact contact = crack_contact(D, eps, st, open, factors.shear);
        for (int ic = 0; ic < n; ++ic) {
            const auto i = static_cast<std::size_t>(ic);
            const double alpha = stabilization.smooth_closure
                                     ? std::clamp(contact.traction[i] / reference[i], 0.0, 1.0)
                                     : (contact.closed[i] ? 0.0 : 1.0);
            factors.shear[i] = 1.0 - alpha * damage[i] * (1.0 - stabilization.eta_S);
        }
        // The slips of oblique cracks move the contact tractions; those of orthogonal cracks
        // do not.
        if (options_.crack.angle_deg) {
            contact = crack_contact(D, eps, st, open, factors.shear);
        }
        for (int ic = 0; ic < n; ++ic) {
            const auto i = static_cast<std::size_t>(ic);
            factors.closed[i] = contact.closed[i];
            factors.normal[i] = contact.closed[i] ? options_.crack.closure_stiffness : open[i];
        }
        return factors;
    }

    /// Stress of an elastic strain with the moduli that this stress fixes.
    struct SecantResponse {
        FractureModuli moduli; ///< K_s, G_s, K_c, G_c and σ_id at the peaks below.
        CrackFactors cracks;   ///< Factors of the cracks at the strain.
        Vec6 stress;           ///< σ, Voigt order [F/L²].
        double sigma_o;        ///< σ_o of the stress [F/L²].
        double tau_o;          ///< τ_o of the stress [F/L²].
        double sigma_o_peak;   ///< σ_o,peak, the committed one or σ_o if it is lower [F/L²].
        double tau_o_peak;     ///< τ_o,peak, the committed one or τ_o if it is higher [F/L²].
    };

    /// Stress of an elastic strain in the cracked secant law σ = D_s(K_s, G_s)·ε^e.
    ///
    /// K_s and G_s follow the octahedral peaks (KoBatheParameters::fracture_moduli), and a stress
    /// beyond the committed peaks moves them, so the relation is implicit in σ_o and τ_o. Its
    /// solution is unique for a point without cracks, where ε_v = σ_o/K_s(σ_o) and
    /// γ_o = τ_o/(2G_s(τ_o)) grow with the stress. Newton with the slopes K_c and G_c of those
    /// laws solves it; a cracked point uses the same slopes as an approximation. Below both peaks
    /// the first iterate is the solution.
    ///
    /// Deviation from [Ko-Bathe2026_NewConcreteMaterialModel]: the source evaluates K_s and G_s at
    /// the last converged stress, K_e and G_e in tension, and adds the stress increment to the
    /// last stress (Eq. (26)). This law takes K_s and G_s at the present stress and keeps them on
    /// unloading, also into tension, which makes the stress a continuous function of the strain
    /// within a step and independent of the step size without flow.
    ///
    /// \param eps_elastic ε^e [-].
    /// \param st          State that supplies the cracks, updated at ε^e.
    /// \param committed   State that supplies the committed peaks.
    /// \return The stress, its invariants, the moduli and the advanced peaks.
    [[nodiscard]] SecantResponse secant_response(const Vec6& eps_elastic,
                                                 const KoBatheState3D& st,
                                                 const KoBatheState3D& committed) const
    {
        constexpr int max_iter = 40;
        SecantResponse r{};
        r.sigma_o_peak = committed.sigma_o_peak;
        r.tau_o_peak = committed.tau_o_peak;
        for (int it = 0; it < max_iter; ++it) {
            r.moduli = params_.fracture_moduli(r.sigma_o_peak, r.tau_o_peak);
            const Mat6 secant = isotropic_3d_tangent(r.moduli.Ks, r.moduli.Gs);
            r.cracks = crack_factors(secant, eps_elastic, st);
            r.stress = cracked_matrix(secant, st, r.cracks) * eps_elastic;
            const auto oct = octahedral_pair(r.stress);
            r.sigma_o = oct.sigma_o;
            r.tau_o = oct.tau_o;
            const double gap_o = std::min(committed.sigma_o_peak, oct.sigma_o) - r.sigma_o_peak;
            const double gap_t = std::max(committed.tau_o_peak, oct.tau_o) - r.tau_o_peak;
            if (std::abs(gap_o) + std::abs(gap_t) <= 1.0e-13 * params_.fc) {
                break;
            }
            r.sigma_o_peak = std::min(committed.sigma_o_peak,
                                      r.sigma_o_peak + gap_o * r.moduli.Kc / r.moduli.Ks);
            r.tau_o_peak =
                std::max(committed.tau_o_peak, r.tau_o_peak + gap_t * r.moduli.Gc / r.moduli.Gs);
        }
        return r;
    }

    /// Elastic strain of the intact concrete that carries a stress, ε = s/(2G_s) + σ_o·1/(3K_s)
    /// [Ko-Bathe2026_NewConcreteMaterialModel, Eq. (9a)].
    ///
    /// Without cracks it is ε^e itself. With cracks it leaves out their opening and slip.
    ///
    /// \param r Secant response that supplies the stress and the moduli.
    /// \return The strain, Voigt order with engineering shears [-].
    [[nodiscard]] static Vec6 intact_strain(const SecantResponse& r)
    {
        Vec6 eps;
        eps.head<3>() = ((r.stress.head<3>().array() - r.sigma_o) / (2.0 * r.moduli.Gs) +
                         r.sigma_o / (3.0 * r.moduli.Ks))
                            .matrix();
        eps.tail<3>() = r.stress.tail<3>() / r.moduli.Gs;
        return eps;
    }

    /// Crack strains and ratcheted maxima of the cracks of a state at an elastic strain.
    ///
    /// e_nn = n·ε^e·n with the engineering shears. With ê_c the committed maximum, the ratchet
    /// target is max(ê_c, e_nn); the viscous ratchet relaxes toward it,
    /// ê = ê_c + β·(max(ê_c, e_nn) − ê_c) with β = KoBathe3DOptions::Crack::viscous_ratchet_beta,
    /// and with damage_rate_cap > 0, ê ≤ ê_c + cap. secant_response gives the closed flags.
    ///
    /// \param st                    State whose cracks are updated.
    /// \param eps_elastic           ε^e [-].
    /// \param committed_max_strain  ê_c of each crack [-].
    void update_cracks(KoBatheState3D& st,
                       const Vec6& eps_elastic,
                       const std::array<double, 3>& committed_max_strain) const
    {
        for (int ic = 0; ic < st.num_cracks; ++ic) {
            const Vec3& n = st.crack_normals[ic];
            const double e_nn = eps_elastic[0] * n[0] * n[0] + eps_elastic[1] * n[1] * n[1] +
                                eps_elastic[2] * n[2] * n[2] + eps_elastic[3] * n[1] * n[2] +
                                eps_elastic[4] * n[0] * n[2] + eps_elastic[5] * n[0] * n[1];

            st.crack_strain[ic] = e_nn;
            double e_hat = std::max(committed_max_strain[ic], e_nn);
            // Duvaut–Lions relaxation of the ratchet [SimoHughes1998_ComputationalInelasticity]:
            // instead of jumping to the trial maximum, ê relaxes toward it by the factor
            // β = 1 − exp(−Δp/τ_v) per step, with β = 1 the rate-independent ratchet. The
            // transient overstress smooths the C0 kinks of the crack evolution that cause
            // multiple equilibria at load reversal; β → 1 (vanishing viscosity) recovers the
            // rate-independent response. β is a material parameter of the instance, already
            // clamped to [0, 1] by the constructor.
            {
                const double viscous_beta = options_.crack.viscous_ratchet_beta;
                if (viscous_beta < 1.0) {
                    e_hat = committed_max_strain[ic] +
                            viscous_beta * (e_hat - committed_max_strain[ic]);
                }
            }
            // Delay damage: cap the advance of the ratchet per step. The excess is not lost
            // from the state, since crack_strain keeps the full e_nn; only its effect on the
            // envelope is delayed, which gives the viscous overstress that stabilizes the
            // tangent. The next step starts from the committed ê and keeps advancing, so the
            // dissipated energy is preserved as the steps proceed.
            if (options_.stabilization.damage_rate_cap > 0.0) {
                e_hat = std::min(e_hat,
                                 committed_max_strain[ic] + options_.stabilization.damage_rate_cap);
            }
            st.crack_strain_max[ic] = e_hat;
        }
    }

    /// Symmetric stress tensor of a Voigt stress.
    ///
    /// \param sigma Voigt stress (σ_xx, σ_yy, σ_zz, τ_yz, τ_xz, τ_xy) [F/L²].
    /// \return σ as a 3×3 tensor [F/L²].
    [[nodiscard]] static Mat3 stress_tensor(const Vec6& sigma)
    {
        Mat3 S;
        // clang-format off: one row of the tensor per line
        S(0,0) = sigma[0]; S(0,1) = sigma[5]; S(0,2) = sigma[4];
        S(1,0) = sigma[5]; S(1,1) = sigma[1]; S(1,2) = sigma[3];
        S(2,0) = sigma[4]; S(2,1) = sigma[3]; S(2,2) = sigma[2];
        // clang-format on
        return S;
    }

    /// Voigt stress of a symmetric stress tensor, the inverse of stress_tensor.
    ///
    /// \param S σ as a 3×3 tensor [F/L²].
    /// \return Voigt stress [F/L²].
    [[nodiscard]] static Vec6 stress_voigt(const Mat3& S)
    {
        Vec6 sigma;
        sigma << S(0, 0), S(1, 1), S(2, 2), S(1, 2), S(0, 2), S(0, 1);
        return sigma;
    }

    /// Plane on which the next crack may form and the stress that decides it.
    struct CrackPlane {
        Mat3 stress;    ///< Stress at the point, as the cracks already open leave it [F/L²].
        Vec3 normal;    ///< Unit normal of the plane [-].
        double sigma_n; ///< σ_n = n·σ·n, normal stress on the plane [F/L²].
    };

    /// Plane of the next crack of a point.
    ///
    /// [Ko-Bathe2026_NewConcreteMaterialModel, Eqs. (17) and (19)]: crack 1 is normal to the
    /// major principal stress. The cracks of a point are orthogonal, an orientation already
    /// present opens no crack, and an open crack carries no normal stress when the next one is
    /// decided. With cracks the stress is therefore taken with the tractions of every open crack
    /// released, σ ← P·σ·P with P = I − n⊗n; a closed crack keeps its tractions. Crack 2 is
    /// normal to the largest normal stress in the plane of crack 1, and crack 3 to both normals.
    /// KoBathe3DOptions::Crack::angle_deg keeps the major principal stress for every crack.
    ///
    /// \param sigma σ at the point, Voigt order [F/L²].
    /// \param st    State with fewer than three cracks.
    /// \return The plane and the stress on it.
    [[nodiscard]] CrackPlane next_crack_plane(const Vec6& sigma, const KoBatheState3D& st) const
    {
        CrackPlane plane{stress_tensor(sigma), Vec3::Zero(), 0.0};
        if (st.num_cracks == 0 || options_.crack.angle_deg) {
            const Eigen::SelfAdjointEigenSolver<Mat3> solver(plane.stress);
            plane.normal = solver.eigenvectors().col(2).normalized();
            plane.sigma_n = solver.eigenvalues()[2];
            return plane;
        }
        for (int ic = 0; ic < st.num_cracks; ++ic) {
            if (!st.crack_closed[ic]) {
                const Vec3& n = st.crack_normals[ic];
                const Mat3 release = Mat3::Identity() - n * n.transpose();
                plane.stress = release * plane.stress * release;
            }
        }
        if (st.num_cracks == 1) {
            Eigen::Matrix<double, 3, 2> in_plane;
            Vec3 t1, t2;
            build_orthonormal_basis(st.crack_normals[0], t1, t2);
            in_plane.col(0) = t1;
            in_plane.col(1) = t2;
            const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> solver(in_plane.transpose() *
                                                                        plane.stress * in_plane);
            plane.normal = (in_plane * solver.eigenvectors().col(1)).normalized();
        } else {
            plane.normal = st.crack_normals[0].cross(st.crack_normals[1]).normalized();
        }
        plane.sigma_n = plane.normal.dot(plane.stress * plane.normal);
        return plane;
    }

    /// Adds the next crack to a state when the stress at the point asks for it.
    ///
    /// The crack forms with tension on its plane, σ_n > 10⁻³·f_t, when the crack envelope is
    /// exceeded or when σ_n ≥ f_t. The octahedral envelope alone fires at 1.21·f_t in uniaxial
    /// tension, above the strength that the tension band releases. Its anchor is (σ_a, e_a) = (σ_n, e_n) moved back
    /// along the stiffness of the intact concrete to σ_a = f_t when σ_n exceeds it, so the stress
    /// does not depend on how far past f_t a finite step lands.
    ///
    /// \param r           Response at the strain, before the crack.
    /// \param eps_elastic ε^e [-].
    /// \param st          State that receives the crack.
    /// \return Whether a crack was added.
    /// \pre The state has fewer than three cracks.
    [[nodiscard]] bool
    forms_crack(const SecantResponse& r, const Vec6& eps_elastic, KoBatheState3D& st) const
    {
        // A plane needs a tension that round-off cannot give: next to a free face in compression
        // the envelope is exceeded while σ_n is zero.
        constexpr double least_tension = 1.0e-3;
        const double ft = params_.tension_softening().ft;
        const CrackPlane plane = next_crack_plane(r.stress, st);
        if (plane.sigma_n <= least_tension * ft) {
            return false;
        }
        if (plane.sigma_n < ft) {
            const auto oct = octahedral_3d(stress_voigt(plane.stress));
            if (params_.crack_function(oct.sigma_o, oct.tau_o, oct.cos3theta) <= 0.0) {
                return false;
            }
        }
        if (options_.crack.angle_deg) {
            // Fixed multi-directional cracking (de Borst and Nauta): the forming crack takes the
            // actual principal direction, and only when that direction is at least the threshold
            // angle away from every existing crack. Forced orthogonality cannot follow a rotating
            // principal direction, which locks tension well above f_t. A direction within the
            // threshold of an existing crack is already represented by it.
            for (int k = 0; k < st.num_cracks; ++k) {
                if (std::abs(plane.normal.dot(st.crack_normals[k])) > crack_angle_cos_) {
                    return false;
                }
            }
        }
        const int ic = st.num_cracks;
        st.crack_normals[ic] = plane.normal;
        const Vec6 opening = crack_directions(st, ic).opening;
        const Mat6 matrix = isotropic_3d_tangent(r.moduli.Ks, r.moduli.Gs);
        const double overshoot = std::max(plane.sigma_n - ft, 0.0);
        const Vec3& n = plane.normal;
        const double eps_n = eps_elastic[0] * n[0] * n[0] + eps_elastic[1] * n[1] * n[1] +
                             eps_elastic[2] * n[2] * n[2] + eps_elastic[3] * n[1] * n[2] +
                             eps_elastic[4] * n[0] * n[2] + eps_elastic[5] * n[0] * n[1];
        st.anchor_stress[ic] = plane.sigma_n - overshoot;
        st.anchor_strain[ic] = eps_n - overshoot / opening.dot(matrix * opening);
        st.num_cracks++;
        return true;
    }

    /// Result of the plastic return.
    struct PlasticReturn {
        Vec6 eps_elastic;     ///< ε^e after the return, Voigt order [-].
        double ep1, ep2, ep3; ///< ê_p1, ê_p2, ê_p3 after the return [-].
        bool active{false};   ///< Whether some surface flowed.
        bool converged{true}; ///< Whether every scalar return met its tolerance.
    };

    /// Plastic return of an elastic strain to the three surfaces
    /// [Ko-Bathe2026_NewConcreteMaterialModel, Eqs. (15) and (27)–(30)].
    ///
    /// Surface j, f_j = e_j − f'c·fp_j(ê_pj), depends only on its own compression coordinate and
    /// on its own effective plastic strain, so the associated flow gives three scalar equations
    ///   e_j − Δλ_j − f'c·fp_j(ê_pj + √(2/3)·Δλ_j) = 0,  Δλ_j ≥ 0,
    /// each solved by surface_multiplier where f_j > atol. ê_p1 grows first because the shape of
    /// fp₂ and fp₃ depends on it. The Lode angle keeps its trial value (Eq. (30)): the volumetric
    /// strain scales by e1'/e1 and the deviatoric strain by (e2'·e2 + e3'·e3)/(e2² + e3²), so
    /// where only one of surfaces 2 and 3 flows, or they flow unequally, the returned strain still
    /// exceeds one of them by a second-order amount, which the next step returns. The return lives
    /// in strains and does not depend on the moduli.
    ///
    /// Deviation from [Ko-Bathe2026_NewConcreteMaterialModel]: in a step in which ê_p1 passes
    /// the onset of the confinement of fp₂ or fp₃, the multiplier of that surface is at least
    /// the one that the step gathers before the onset. With w the share of the step that
    /// precedes the onset (preceding_share) and F_j⁰ the curve as it is at the start of the
    /// step, the coordinate reaches e_j⁰ = F_j⁰(ê_pj) + w·(e_j − F_j⁰(ê_pj)) at the onset, on a
    /// straight path that starts on the surface, and the bound is the multiplier of e_j⁰ on
    /// F_j⁰. The fits of Eq. (C.1) start at the onset with the powers 0.25 and 0.315, whose
    /// slope is unbounded there: 10⁻⁹ of ê_p1 past the onset doubles the peak of fp₂. A return
    /// on the curve of the returned ê_p1 alone drops the flow that the step had gathered
    /// before the onset, and the stress of a trial strain jumped by several MPa where ê_p1
    /// crossed it, which every compressed point does once. The bound keeps that flow, so the
    /// stress is continuous at the crossing, and it leaves the return unchanged in a step that
    /// does not cross an onset. Where the return of a cracked point repeats (evaluate), every
    /// repetition measures the bound from the state that starts the step: the multiplier of
    /// the earlier repetitions is added to the coordinate and taken from the bound, so the
    /// repetitions settle on it.
    ///
    /// \param eps  Trial elastic strain of the intact concrete, Voigt order [-].
    /// \param st   State that supplies ê_p1, ê_p2, ê_p3 at the start of the return.
    /// \param step State that starts the step; `st` itself in the first return of a step.
    /// \return The returned strain, the effective plastic strains and the flags.
    [[nodiscard]] PlasticReturn
    plastic_return(const Vec6& eps, const KoBatheState3D& st, const KoBatheState3D& step) const
    {
        constexpr double sq23 = 0.816496580927726; // √(2/3)
        const auto pd = principal_strains_3d(eps);
        const auto trial = compression_coords(pd.eps1, pd.eps2, pd.eps3);
        PlasticReturn out{eps, st.ep1, st.ep2, st.ep3};

        // Multiplier of one surface, 0 where the surface is not reached.
        const auto flow = [&](double e, double& ep, auto&& F, auto&& dF) {
            if (e - F(ep) <= atol) {
                return 0.0;
            }
            const auto multiplier = surface_multiplier(e, ep, F, dF, atol);
            out.active = true;
            out.converged = out.converged && multiplier.converged;
            ep += sq23 * multiplier.dlam;
            return multiplier.dlam;
        };
        const double e1 =
            trial.e1 - flow(
                           trial.e1, out.ep1, [this](double ep) { return fc_fp1(ep); },
                           [this](double ep) { return dfp1_dep(ep); });
        const auto curve = failure_coefficients(out.ep1);
        double dlam2 = flow(
            trial.e2, out.ep2, [&](double ep) { return fc_fp2(ep, curve); },
            [&](double ep) { return dfp2_dep(ep, curve); });
        double dlam3 = flow(
            trial.e3, out.ep3, [&](double ep) { return fc_fp3(ep, curve); },
            [&](double ep) { return dfp3_dep(ep, curve); });

        // Flow gathered before the onset of the confinement of a curve, on the curve of the
        // start of the step.
        const auto onset = confinement_onset();
        const double share2 = preceding_share(step.ep1, out.ep1, onset.curve2);
        const double share3 = preceding_share(step.ep1, out.ep1, onset.curve3);
        if (share2 > 0.0 || share3 > 0.0) {
            const auto start = failure_coefficients(step.ep1);
            const auto keep = [&](double share, double e, double ep_step, double ep_before,
                                  double& ep, double& dlam, auto&& F, auto&& dF) {
                // Multiplier of the earlier returns of the step, which the coordinate has lost.
                const double taken = (ep_before - ep_step) / sq23;
                const double carried = F(ep_step);
                const double reached = share * (e + taken - carried);
                if (share <= 0.0 || reached <= atol) {
                    return;
                }
                const auto multiplier = surface_multiplier(carried + reached, ep_step, F, dF, atol);
                out.converged = out.converged && multiplier.converged;
                if (multiplier.dlam - taken > dlam + atol) {
                    dlam = multiplier.dlam - taken;
                    ep = ep_before + sq23 * dlam;
                    out.active = true;
                }
            };
            keep(
                share2, trial.e2, step.ep2, st.ep2, out.ep2, dlam2,
                [&](double ep) { return fc_fp2(ep, start); },
                [&](double ep) { return dfp2_dep(ep, start); });
            keep(
                share3, trial.e3, step.ep3, st.ep3, out.ep3, dlam3,
                [&](double ep) { return fc_fp3(ep, start); },
                [&](double ep) { return dfp3_dep(ep, start); });
        }
        const double e2 = trial.e2 - dlam2;
        const double e3 = trial.e3 - dlam3;
        if (!out.active) {
            return out;
        }

        const double mean = (eps[0] + eps[1] + eps[2]) / 3.0;
        const double returned_mean = trial.e1 > atol ? mean * e1 / trial.e1 : mean;
        const double radius2 = trial.e2 * trial.e2 + trial.e3 * trial.e3;
        const double scale =
            radius2 > atol * atol ? (e2 * trial.e2 + e3 * trial.e3) / radius2 : 1.0;
        out.eps_elastic = scale * eps;
        out.eps_elastic.head<3>().array() += returned_mean - scale * mean;
        return out;
    }

    // Finite-difference tangents. They differentiate the whole evaluation, with the
    // interaction of fracturing, plasticity and cracking and the plastic return correction
    // that the tangent moduli K_c, G_c of the evaluation leave out.

    /// Whether every component of a Voigt vector is finite.
    [[nodiscard]] static bool is_finite_vec_(const Vec6& v)
    {
        for (int i = 0; i < 6; ++i) {
            if (!std::isfinite(v[i])) {
                return false;
            }
        }
        return true;
    }

    /// Whether every entry of a Voigt matrix is finite.
    [[nodiscard]] static bool is_finite_mat_(const Mat6& m)
    {
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                if (!std::isfinite(m(i, j))) {
                    return false;
                }
            }
        }
        return true;
    }

    /// Finite-difference step of one strain component.
    ///
    /// h = max(abs_step, rel_step·max(|ε_j|, 10⁻⁵)), so the step follows the size of the
    /// component and never drops below abs_step.
    ///
    /// \param component ε_j [-].
    /// \return h [-].
    [[nodiscard]] double fd_step(double component) const
    {
        return std::max(h_abs_, h_rel_ * std::max(std::abs(component), 1.0e-5));
    }

    /// One column of a finite-difference tangent.
    struct FdColumn {
        Vec6 column = Vec6::Zero(); ///< ∂σ/∂ε_j estimate [F/L²].
        bool valid{false};          ///< Whether both evaluations succeeded and it is finite.
    };

    /// Central-difference column (σ(ε + h·e_j) − σ(ε − h·e_j))/(2h).
    ///
    /// A perturbed state whose
    /// plastic return did not converge, or a non-finite stress, gives no column.
    ///
    /// \param eps_total ε [-].
    /// \param state     History at the start of the step.
    /// \param component Index j of the perturbed component, 0 to 5 (assumed, not checked).
    /// \param h         Step [-].
    /// \return The column and its validity.
    [[nodiscard]] FdColumn
    fd_column(const Vec6& eps_total, const KoBatheState3D& state, int component, double h) const
    {
        // The precondition, stated to the optimizer. The only caller loops over 0 to 5, and
        // GCC 16 reports -Warray-bounds at the perturbed component when it is not stated.
        if (component < 0 || component >= 6)
            std::unreachable();
        Vec6 eps_plus = eps_total;
        Vec6 eps_minus = eps_total;
        eps_plus[component] += h;
        eps_minus[component] -= h;

        // A perturbed state whose plastic return did not converge gives no
        // column, as a non-finite one does.
        const auto plus = evaluate(eps_plus, state);
        const auto minus = evaluate(eps_minus, state);
        if (!is_finite_vec_(plus.stress) || !is_finite_vec_(minus.stress) || !plus.converged ||
            !minus.converged) {
            return {};
        }

        FdColumn estimate;
        estimate.column = (plus.stress - minus.stress) / (2.0 * h);
        estimate.valid = is_finite_vec_(estimate.column);
        return estimate;
    }

    /// Columns of the one-sided finite-difference tangent, before symmetrization
    /// (Tangent::forward_fd).
    ///
    /// Column j is (σ(ε + h·e_j) − σ(ε))/h with h = fd_step(ε_j). The convergence flags of the
    /// perturbed evaluations are not read. KoBathePlaneStress condenses these columns before it
    /// symmetrizes.
    ///
    /// \param eps_total ε [-].
    /// \param state     History at the start of the step.
    /// \return D [F/L²], not symmetric in general.
    /// \throws fall_n::DomainError when the plastic return at ε did not converge.
    [[nodiscard]] Mat6 forward_fd_columns(const Vec6& eps_total, const KoBatheState3D& state) const
    {
        auto base = evaluate_trial_(eps_total, state);
        Mat6 C;
        for (int j = 0; j < 6; ++j) {
            const double h = fd_step(eps_total[j]);
            Vec6 eps_pert = eps_total;
            eps_pert[j] += h;
            auto pert = evaluate(eps_pert, state);
            C.col(j) = (pert.stress - base.stress) / h;
        }
        return C;
    }

    /// One-sided finite-difference tangent, symmetrized (Tangent::forward_fd).
    ///
    /// ½(D + Dᵀ) of the columns of forward_fd_columns, the symmetric part that the global solver
    /// expects.
    ///
    /// \param eps_total ε [-].
    /// \param state     History at the start of the step.
    /// \return D [F/L²].
    /// \throws fall_n::DomainError when the plastic return at ε did not converge.
    [[nodiscard]] Mat6 forward_fd_tangent(const Vec6& eps_total, const KoBatheState3D& state) const
    {
        const Mat6 C = forward_fd_columns(eps_total, state);
        return 0.5 * (C + C.transpose());
    }

    /// Columns of the central finite-difference tangent at the steps h and h/2, before
    /// symmetrization (Tangent::central_fd and Tangent::central_fallback).
    ///
    /// Starts from the tangent of the trial evaluation. Without fallback, column j takes the
    /// h/2 estimate when valid, else the h estimate, else zero. With fallback, it takes the
    /// h/2 estimate only when both estimates are valid, their relative gap is at most the
    /// validation tolerance and the h/2 estimate lies within that tolerance of the evaluation's
    /// column; otherwise it keeps the evaluation's column. KoBathePlaneStress condenses these
    /// columns before it symmetrizes.
    ///
    /// \param eps_total             ε [-].
    /// \param state                 History at the start of the step.
    /// \param allow_secant_fallback Whether the evaluation's column is kept unless confirmed.
    /// \return D [F/L²], not symmetric in general; nothing when an entry is not finite.
    /// \throws fall_n::DomainError when the plastic return at ε did not converge.
    [[nodiscard]] std::optional<Mat6> central_fd_columns(const Vec6& eps_total,
                                                         const KoBatheState3D& state,
                                                         bool allow_secant_fallback) const
    {
        const auto secant_eval = evaluate_trial_(eps_total, state);
        const Mat6 secant = secant_tangent(secant_eval, state);
        Mat6 C = secant;

        for (int j = 0; j < 6; ++j) {
            const double h = fd_step(eps_total[j]);
            const auto coarse = fd_column(eps_total, state, j, h);
            const auto fine = fd_column(eps_total, state, j, 0.5 * h);

            if (!coarse.valid && !fine.valid) {
                if (!allow_secant_fallback) {
                    C.col(j).setZero();
                }
                continue;
            }

            if (allow_secant_fallback && (!coarse.valid || !fine.valid)) {
                continue;
            }

            if (coarse.valid && fine.valid) {
                const double denom =
                    std::max(fine.column.norm(), std::numeric_limits<double>::epsilon());
                const double rel_gap = (coarse.column - fine.column).norm() / denom;
                const Vec6 secant_column = secant.col(j);
                const double secant_denom =
                    std::max(secant_column.norm(), std::numeric_limits<double>::epsilon());
                const double secant_gap = (fine.column - secant_column).norm() / secant_denom;
                if (rel_gap <= fd_rtol_) {
                    if (!allow_secant_fallback || secant_gap <= fd_rtol_) {
                        C.col(j) = fine.column;
                    }
                } else if (!allow_secant_fallback) {
                    C.col(j) = fine.column;
                }
                continue;
            }

            C.col(j) = fine.valid ? fine.column : coarse.column;
        }

        if (!is_finite_mat_(C)) {
            return std::nullopt;
        }
        return C;
    }

    /// Central finite-difference tangent at the steps h and h/2, symmetrized
    /// (Tangent::central_fd and Tangent::central_fallback).
    ///
    /// ½(D + Dᵀ) of the columns of central_fd_columns, or the tangent of the trial evaluation
    /// when an entry of D is not finite.
    ///
    /// \param eps_total             ε [-].
    /// \param state                 History at the start of the step.
    /// \param allow_secant_fallback Whether the evaluation's column is kept unless confirmed.
    /// \return D [F/L²].
    /// \throws fall_n::DomainError when the plastic return at ε did not converge.
    [[nodiscard]] Mat6 central_fd_tangent(const Vec6& eps_total,
                                          const KoBatheState3D& state,
                                          bool allow_secant_fallback) const
    {
        const auto C = central_fd_columns(eps_total, state, allow_secant_fallback);
        if (!C) {
            return secant_tangent(evaluate_trial_(eps_total, state), state);
        }
        return 0.5 * (*C + C->transpose());
    }

    /// Text label of a solution mode, as the diagnostics print it.
    ///
    /// \param mode Solution mode.
    /// \return Its label from labels(KoBatheMode).
    [[nodiscard]] static std::string_view to_string(KoBatheMode mode) noexcept
    {
        return fall_n::util::to_string(mode);
    }

    /// Tangent of the selected Tangent mode at a trial strain.
    ///
    /// \param eps_total ε [-].
    /// \param state     History at the start of the step.
    /// \return D [F/L²].
    /// \throws fall_n::DomainError when the plastic return at ε did not converge.
    [[nodiscard]] Mat6 tangent_at(const Vec6& eps_total, const KoBatheState3D& state) const
    {
        switch (tangent_mode_) {
        case Tangent::secant:
            return secant_tangent(evaluate_trial_(eps_total, state), state);
        case Tangent::consistent:
            return consistent_tangent(evaluate_trial_(eps_total, state), state);
        case Tangent::forward_fd:
            return forward_fd_tangent(eps_total, state);
        case Tangent::central_fd:
            return central_fd_tangent(eps_total, state, /*allow_secant_fallback=*/false);
        case Tangent::central_fallback:
            return central_fd_tangent(eps_total, state, /*allow_secant_fallback=*/true);
        }
        return secant_tangent(evaluate_trial_(eps_total, state), state);
    }

    /// Stress, state and the data of the tangent of one evaluation.
    struct Evaluation {
        Vec6 stress;               ///< σ, Voigt order [F/L²] in MPa.
        KoBatheState3D next_state; ///< History after the evaluation.
        bool converged{true};      ///< Whether the plastic return converged.
        SecantResponse response;   ///< Moduli and peaks of the stress.
        Vec6 eps_trial;            ///< ε^e before the plastic return [-].
    };

    /// One pass of the return of a cracked point at a plastic strain of the step.
    struct ReturnPass {
        Vec6 target;       ///< Π(w(m)), the plastic strain of the step that the pass returns [-].
        Vec6 eps_elastic;  ///< ε^tr − m, Voigt order [-].
        KoBatheState3D st; ///< State with its cracks updated at that strain.
        SecantResponse response; ///< Cracked secant response at that strain.
        PlasticReturn plastic;   ///< Return of w from the hardening of the step start.
    };

    /// Evaluates one pass of the return of a cracked point.
    ///
    /// With ε^tr the trial elastic strain and m the plastic strain of the step, the concrete
    /// between the cracks carries the strain ε_i(ε^tr − m) (intact_strain), and w = ε_i + m is that
    /// strain as it would be without the flow of the step. The pass returns w to the three
    /// surfaces from the hardening of the step start (plastic_return) and takes the plastic part,
    /// Π(w) = w − ε_r(w).
    ///
    /// \param trial ε^tr, Voigt order [-].
    /// \param state History at the start of the step.
    /// \param m     Plastic strain of the step, Voigt order [-].
    /// \return The pass.
    [[nodiscard]] ReturnPass
    return_pass(const Vec6& trial, const KoBatheState3D& state, const Vec6& m) const
    {
        ReturnPass pass{Vec6::Zero(), trial - m, state, {}, {}};
        update_cracks(pass.st, pass.eps_elastic, state.crack_strain_max);
        pass.response = secant_response(pass.eps_elastic, pass.st, state);
        const Vec6 intact = intact_strain(pass.response) + m;
        pass.plastic = plastic_return(intact, state, state);
        if (pass.plastic.active) {
            pass.target = intact - pass.plastic.eps_elastic;
        }
        return pass;
    }

    /// Closes the gap g(m) = m − Π(w(m)) of the return of a cracked point from a plastic strain.
    ///
    /// Three kinds of step, each tried where the one before does not lower |g|:
    ///  - substitution m ← Π(w(m)), kept while it halves |g|. Its factor is that of ∂Π/∂w times
    ///    the share of a strain that the cracks take, below one for a hardening surface and stiff
    ///    cracks;
    ///  - Newton with the Jacobian J of g by forward differences, the step solved from
    ///    (JᵀJ + μ·s·I)·δ = −Jᵀg with s = tr(JᵀJ)/6 and μ = 0, 10⁻⁶, 10⁻⁴, 10⁻², 1, 10²
    ///    [Levenberg1944_LeastSquares; Marquardt1963_Algorithm]: open cracks that keep little
    ///    shear take the strain that the flow releases and leave J close to singular;
    ///  - the substitution damped by ½, ¼, … down to 2⁻⁹.
    /// A step is taken when it lowers |g| by the factor 1 − 10⁻⁴ times its share. The gap is
    /// closed at |g| ≤ atol. A gap that four solves do not halve, or 60 solves, end the attempt.
    ///
    /// \param trial ε^tr, Voigt order [-].
    /// \param state History at the start of the step.
    /// \param m     Plastic strain of the step [-]; the start on entry, the last iterate on exit.
    /// \param pass  Pass at `m` on entry and on exit.
    /// \param h     Step of the forward differences [-].
    /// \return Whether the gap closed.
    [[nodiscard]] bool close_return(
        const Vec6& trial, const KoBatheState3D& state, Vec6& m, ReturnPass& pass, double h) const
    {
        Vec6 gap = m - pass.target;
        double size = gap.norm();
        constexpr int max_solves = 60;
        std::array<double, 4> recent{size, size, size, size}; // |g| four solves back

        // Moves to a plastic strain that lowers the gap enough for the share of the step taken.
        const auto take = [&](const Vec6& m_try, double share) {
            ReturnPass tried = return_pass(trial, state, m_try);
            const Vec6 gap_try = m_try - tried.target;
            const double size_try = gap_try.norm();
            if (!(size_try < (1.0 - 1.0e-4 * std::min(share, 1.0)) * size)) {
                return false;
            }
            m = m_try;
            pass = std::move(tried);
            gap = gap_try;
            size = size_try;
            return true;
        };

        for (int k = 0; k < max_solves && size > atol; ++k) {
            const auto slot = static_cast<std::size_t>(k % 4);
            if (k >= 4 && size > 0.5 * recent[slot]) {
                return false;
            }
            recent[slot] = size;

            // Substitution.
            {
                const Vec6 m_next = pass.target;
                ReturnPass next = return_pass(trial, state, m_next);
                const Vec6 gap_next = m_next - next.target;
                const double size_next = gap_next.norm();
                if (size_next <= 0.5 * size) {
                    m = m_next;
                    pass = std::move(next);
                    gap = gap_next;
                    size = size_next;
                    continue;
                }
            }

            // Newton, regularized where the Jacobian is close to singular.
            Mat6 jacobian;
            for (int c = 0; c < 6; ++c) {
                Vec6 shifted = m;
                shifted[c] += h;
                jacobian.col(c) = ((shifted - return_pass(trial, state, shifted).target) - gap) / h;
            }
            const Mat6 normal = jacobian.transpose() * jacobian;
            const Vec6 slope = jacobian.transpose() * gap;
            const double scale = normal.trace() / 6.0;
            bool taken = false;
            for (const double mu : {0.0, 1.0e-6, 1.0e-4, 1.0e-2, 1.0, 1.0e2}) {
                Mat6 damped = normal;
                damped.diagonal().array() += mu * scale;
                const Eigen::LDLT<Mat6> ldlt(damped);
                if (ldlt.info() != Eigen::Success) {
                    continue;
                }
                const Vec6 step = ldlt.solve(-slope);
                if (is_finite_vec_(step) && take(m + step, 1.0)) {
                    taken = true;
                    break;
                }
            }

            // Damped substitution.
            for (double share = 0.5; !taken && share > 1.0e-3; share *= 0.5) {
                taken = take(m + share * (pass.target - m), share);
            }
            if (!taken) {
                return false;
            }
        }
        return size <= atol;
    }

    /// Plastic strain of the step of a cracked point.
    ///
    /// The strain of the concrete between the cracks depends on the stress, so the plastic strain
    /// of the step m and the crack strains are found together. With ε^tr = ε − ε^p_c, m solves
    ///   m = Π(w(m)),  w(m) = ε_i(ε^tr − m) + m,
    /// with the terms of return_pass: at the solution the returned strain is the intact strain,
    /// and the multipliers are those of one return from the state that starts the step, as the
    /// consistency conditions Δλ_j ≥ 0, f_j ≤ 0, Δλ_j·f_j = 0 ask
    /// [SimoHughes1998_ComputationalInelasticity]. close_return solves it from m = 0. Where that
    /// stalls, which a large step does, ε^tr is applied in 4, then 16, then 64 equal parts and
    /// each part starts from the plastic strain of the one before: the parts are problems of the
    /// same form, the first without flow, whose solutions lead to that of the step
    /// [Deuflhard2011_NewtonMethods]. The difference step is 10⁻⁷·(|ε^tr| + 10⁻⁶), about the
    /// square root of the rounding of g.
    ///
    /// Deviation from [Ko-Bathe2026_NewConcreteMaterialModel]: the source returns the stress of a
    /// point once per step, with the cracks of the last iteration (Table 1). Here the return and
    /// the cracks of the step are solved together, so the stress does not depend on the order in
    /// which they are evaluated.
    ///
    /// \param eps_total ε, total strain, Voigt order [-].
    /// \param state     History at the start of the step, with at least one crack.
    /// \return The pass at the solution, or nothing where no solution was found.
    [[nodiscard]] std::optional<ReturnPass> cracked_return(const Vec6& eps_total,
                                                           const KoBatheState3D& state) const
    {
        const Vec6 trial = eps_total - state.eps_plastic;
        const double h = 1.0e-7 * (trial.norm() + 1.0e-6);
        Vec6 m = Vec6::Zero();
        ReturnPass pass = return_pass(trial, state, m);
        if (close_return(trial, state, m, pass, h)) {
            return pass;
        }
        for (const int parts : {4, 16, 64}) {
            m.setZero();
            bool reached = true;
            for (int k = 1; k <= parts && reached; ++k) {
                const Vec6 part = (static_cast<double>(k) / parts) * trial;
                pass = return_pass(part, state, m);
                reached = close_return(part, state, m, pass, h);
            }
            if (reached) {
                return pass;
            }
        }
        return std::nullopt;
    }

    /// Full evaluation of the 3D law at a total strain from a given state.
    ///
    /// The solution process of [Ko-Bathe2026_NewConcreteMaterialModel, Table 1] in total form:
    ///  1. Trial ε^e = ε − ε^p and its cracked secant stress (secant_response).
    ///  2. The strain of the intact concrete returns to the three surfaces (plastic_return), the
    ///     plastic strain takes the difference and the stress follows from the returned ε^e. With
    ///     cracks the strain of the intact concrete depends on the stress, and the plastic strain
    ///     of the step is solved with the cracks (cracked_return). Where that finds no solution
    ///     the return repeats, every pass on the excess that the pass before left, until it moves
    ///     the strain by less than atol; those repetitions contract linearly, at a rate that
    ///     approaches 1 where the open cracks leave the concrete little stiffness, so their limit
    ///     only stops a return that does not settle.
    ///  3. That stress decides the next crack (forms_crack), with fewer than three cracks, and the
    ///     stress is evaluated again with it. A crack formed here lives in the returned state
    ///     only; commit keeps it.
    ///
    /// Deviations from [Ko-Bathe2026_NewConcreteMaterialModel]: the source lets the point flow
    /// when σ_o < 0 and τ_o passes its past maximum. Here flow follows from the surfaces alone, so
    /// the response can descend after the peak and stays continuous where σ_o changes sign; in
    /// tension, which cracks limit to f_t, the flow is about 1 % of the strain. The confinement
    /// stress σ_id, which the source uses only in the predictor, only labels the solution mode. A
    /// plane without tension opens no crack, so the crushing of a point (a fourth crack, zero
    /// stress) does not occur.
    ///
    /// \param eps_total ε, total strain, Voigt order [-].
    /// \param state     History at the start of the evaluation; not modified.
    /// \return Stress, advanced state and the convergence flag of the plastic return.
    [[nodiscard]] Evaluation evaluate(const Vec6& eps_total, const KoBatheState3D& state) const
    {
        KoBatheState3D st = state;
        Vec6 eps_elastic = eps_total - state.eps_plastic;
        update_cracks(st, eps_elastic, state.crack_strain_max);

        // Step 1: trial stress, and the sign of σ_o − σ_id, with σ_id left out along open cracks.
        SecantResponse r = secant_response(eps_elastic, st, state);
        int num_open = 0;
        for (int ic = 0; ic < st.num_cracks; ++ic) {
            num_open += r.cracks.closed[ic] ? 0 : 1;
        }
        st.last_sigma_o = r.sigma_o - r.moduli.sigma_id * (3 - num_open) / 3.0;
        st.last_tau_o = r.tau_o;
        const bool compression = st.last_sigma_o < -atol;

        // Step 2: plastic return. A cracked point solves the plastic strain of the step
        // (cracked_return); a point without cracks returns once.
        constexpr int max_returns = 10000;
        bool flow = false;
        bool converged = true;
        bool settled = false;
        if (st.num_cracks > 0) {
            if (const auto solved = cracked_return(eps_total, state)) {
                flow = solved->plastic.active;
                converged = solved->plastic.converged;
                eps_elastic = solved->eps_elastic;
                st.ep1 = solved->plastic.ep1;
                st.ep2 = solved->plastic.ep2;
                st.ep3 = solved->plastic.ep3;
                st.crack_strain = solved->st.crack_strain;
                st.crack_strain_max = solved->st.crack_strain_max;
                r = solved->response;
                settled = true;
            }
        }
        // Without cracks one return settles. With cracks this loop runs only where cracked_return
        // found no solution: every pass returns the excess that the pass before left and keeps
        // its multiplier.
        for (int k = 0; k < max_returns && !settled; ++k) {
            const Vec6 intact = st.num_cracks == 0 ? eps_elastic : intact_strain(r);
            const auto plastic = plastic_return(intact, st, state);
            converged = converged && plastic.converged;
            if (!plastic.active) {
                settled = true;
                break;
            }
            flow = true;
            const Vec6 correction = intact - plastic.eps_elastic;
            eps_elastic -= correction;
            st.ep1 = plastic.ep1;
            st.ep2 = plastic.ep2;
            st.ep3 = plastic.ep3;
            update_cracks(st, eps_elastic, state.crack_strain_max);
            r = secant_response(eps_elastic, st, state);
            settled = st.num_cracks == 0 || correction.norm() <= atol;
        }
        converged = converged && settled;
        st.eps_plastic = eps_total - eps_elastic;

        // Step 3: crack formation, also in trial evaluations: many points cracking at once at
        // commit would leave a large initial residual in the next step.
        st.crack_closed = r.cracks.closed;
        if (st.num_cracks < 3 && forms_crack(r, eps_elastic, st)) {
            update_cracks(st, eps_elastic, state.crack_strain_max);
            r = secant_response(eps_elastic, st, state);
            st.crack_closed = r.cracks.closed;
        }

        const bool bulk_loading = r.sigma_o_peak < state.sigma_o_peak;
        const bool shear_loading = r.tau_o_peak > state.tau_o_peak;

        st.sigma_o_peak = r.sigma_o_peak;
        st.tau_o_peak = r.tau_o_peak;
        st.last_branch = !compression                            ? KoBatheMode::tension
                         : flow || bulk_loading || shear_loading ? KoBatheMode::flow
                                                                 : KoBatheMode::unloading;
        return {r.stress, st, converged, r, eps_total - state.eps_plastic};
    }

    /// Cracked matrix of the fracturing moduli of an evaluation (Tangent::secant).
    ///
    /// Takes K_c where σ_o passes its committed peak and K_s elsewhere, and G_c where τ_o passes
    /// its committed peak and G_s elsewhere. Without flow and below both peaks it is the
    /// derivative of the stress within one crack branch; it leaves out the plastic return.
    ///
    /// \param eval  Evaluation.
    /// \param state History at the start of the evaluation.
    /// \return D [F/L²].
    [[nodiscard]] Mat6 secant_tangent(const Evaluation& eval, const KoBatheState3D& state) const
    {
        const auto& r = eval.response;
        return cracked_matrix(
            isotropic_3d_tangent(r.sigma_o_peak < state.sigma_o_peak ? r.moduli.Kc : r.moduli.Ks,
                                 r.tau_o_peak > state.tau_o_peak ? r.moduli.Gc : r.moduli.Gs),
            eval.next_state, r.cracks);
    }

    /// Derivative ∂ε^e/∂ε of plastic_return at a trial strain.
    ///
    /// Each flowing surface keeps the fraction ρ_j = q·F_j'/(1 + q·F_j') of a change of its
    /// coordinate, q = √(2/3), F_j = f'c·fp_j, and ê_p1 moves the other two through the shape of
    /// their curves, whose derivative is a central difference. A surface whose multiplier is the
    /// flow that precedes the onset of its confinement (plastic_return) keeps 1 − w·(1 − ρ_j),
    /// with w the share of the step before the onset and ρ_j on the curve of the start of the
    /// step, and ê_p1 moves it through w. With m the mean strain, ε' the deviator and t the
    /// scale of plastic_return,
    ///   ∂ε^e/∂ε = t·I + ((ρ_1 − t)/3)·1⊗1 + ε'⊗∂t/∂ε.
    ///
    /// \param eps    Trial elastic strain, Voigt order [-].
    /// \param before State at the start of the return.
    /// \param after  State after it.
    /// \return The derivative, rows and columns with engineering shears [-].
    [[nodiscard]] Mat6 return_derivative(const Vec6& eps,
                                         const KoBatheState3D& before,
                                         const KoBatheState3D& after) const
    {
        constexpr double q = 0.816496580927726; // √(2/3)
        constexpr double sqrt6 = 2.449489742783178;
        const auto pd = principal_strains_3d(eps);
        const auto trial = compression_coords(pd.eps1, pd.eps2, pd.eps3);
        const double radius2 = trial.e2 * trial.e2 + trial.e3 * trial.e3;
        Vec6 ones = Vec6::Zero();
        ones.head<3>().setOnes();

        const auto kept = [](double slope) { return q * slope / (1.0 + q * slope); };
        const double rho1 = after.ep1 > before.ep1 ? kept(dfp1_dep(after.ep1)) : 1.0;
        Mat6 M = Mat6::Zero();
        if (radius2 <= atol * atol) {
            M = Mat6::Identity();
            M += (rho1 - 1.0) / 3.0 * ones * ones.transpose();
            return M;
        }

        const auto curve = failure_coefficients(after.ep1);
        const double h = 1.0e-6 * std::max(after.ep1, 1.0e-6);
        const auto upper = failure_coefficients(after.ep1 + h);
        const auto lower = failure_coefficients(std::max(after.ep1 - h, 0.0));
        const double width = after.ep1 + h - std::max(after.ep1 - h, 0.0);

        // Change of t with the coordinate of one surface and with ê_p1.
        struct Surface {
            double value, d_own, d_ep1;
        };
        const auto surface = [&](double e, double ep_before, double ep_after, double slope,
                                 double dF_dep1) {
            if (!(ep_after > ep_before)) {
                return Surface{e, 1.0, 0.0};
            }
            return Surface{e - (ep_after - ep_before) / q, kept(slope),
                           dF_dep1 / (1.0 + q * slope)};
        };
        auto s2 = surface(trial.e2, before.ep2, after.ep2, dfp2_dep(after.ep2, curve),
                          (fc_fp2(after.ep2, upper) - fc_fp2(after.ep2, lower)) / width);
        auto s3 = surface(trial.e3, before.ep3, after.ep3, dfp3_dep(after.ep3, curve),
                          (fc_fp3(after.ep3, upper) - fc_fp3(after.ep3, lower)) / width);

        // A surface whose multiplier is the flow that precedes the onset of its confinement.
        const auto onset = confinement_onset();
        const double share2 = preceding_share(before.ep1, after.ep1, onset.curve2);
        const double share3 = preceding_share(before.ep1, after.ep1, onset.curve3);
        if (share2 > 0.0 || share3 > 0.0) {
            const auto start = failure_coefficients(before.ep1);
            const auto preceding = [&](Surface& s, double share, double e, double ep_before,
                                       double ep_after, auto&& F, auto&& dF) {
                const double carried = F(ep_before);
                if (share <= 0.0 || !(ep_after > ep_before) || share * (e - carried) <= atol) {
                    return;
                }
                const double dlam =
                    surface_multiplier(carried + share * (e - carried), ep_before, F, dF, atol)
                        .dlam;
                if (std::abs(ep_before + q * dlam - ep_after) > 1.0e-9 * ep_after) {
                    return; // the multiplier of the curve of the returned ê_p1 is the larger one
                }
                const double released = 1.0 - kept(dF(ep_after));
                s.d_own = 1.0 - share * released;
                s.d_ep1 = released * (e - carried) * share / (after.ep1 - before.ep1);
            };
            preceding(
                s2, share2, trial.e2, before.ep2, after.ep2,
                [&](double ep) { return fc_fp2(ep, start); },
                [&](double ep) { return dfp2_dep(ep, start); });
            preceding(
                s3, share3, trial.e3, before.ep3, after.ep3,
                [&](double ep) { return fc_fp3(ep, start); },
                [&](double ep) { return dfp3_dep(ep, start); });
        }
        const double t = (s2.value * trial.e2 + s3.value * trial.e3) / radius2;

        // Gradients of e2 and e3: A:dε with A = Σ a_i v_i⊗v_i, on engineering shears.
        const auto gradient = [&pd](double a1, double a2, double a3) {
            const Mat3 A = pd.V.transpose() * Vec3{a1, a2, a3}.asDiagonal() * pd.V;
            return stress_voigt(A);
        };
        const Vec6 de2 = gradient(1.0 / sqrt6, 1.0 / sqrt6, -2.0 / sqrt6);
        const Vec6 de3 = gradient(1.0 / sqrt2, -1.0 / sqrt2, 0.0);
        const double trace = eps[0] + eps[1] + eps[2];
        const Vec6 dep1 = (trace < 0.0 ? -1.0 : 1.0) / sqrt3 * q * (1.0 - rho1) * ones;
        const Vec6 dt = ((s2.d_own * trial.e2 + s2.value - 2.0 * t * trial.e2) * de2 +
                         (s3.d_own * trial.e3 + s3.value - 2.0 * t * trial.e3) * de3 +
                         (s2.d_ep1 * trial.e2 + s3.d_ep1 * trial.e3) * dep1) /
                        radius2;
        const Vec6 deviator = eps - trace / 3.0 * ones;
        M = t * Mat6::Identity();
        M += (rho1 - t) / 3.0 * ones * ones.transpose();
        M += deviator * dt.transpose();
        return M;
    }

    /// Derivative of the stress of an evaluation (Tangent::consistent).
    ///
    /// For a point without cracks, ∂σ/∂ε = D_f·∂ε^e/∂ε with D_f the derivative of the secant law,
    ///   D_f = K_t·1⊗1 + 2G_s·I_dev + 2(G_t − G_s)·n⊗n,  n = ε^e'/|ε^e'|,
    /// K_t and G_t the moduli of secant_tangent, and return_derivative the second factor. It is
    /// not symmetric while the point flows and is not positive definite on the descending branch.
    /// A cracked point returns secant_tangent.
    ///
    /// \param eval  Evaluation.
    /// \param state History at the start of the evaluation.
    /// \return D [F/L²].
    [[nodiscard]] Mat6 consistent_tangent(const Evaluation& eval, const KoBatheState3D& state) const
    {
        if (eval.next_state.num_cracks > 0) {
            return secant_tangent(eval, state);
        }
        const auto& r = eval.response;
        Mat6 D = isotropic_3d_tangent(
            r.sigma_o_peak < state.sigma_o_peak ? r.moduli.Kc : r.moduli.Ks, r.moduli.Gs);
        if (r.tau_o_peak > state.tau_o_peak) {
            // n as a stress-like Voigt vector: s = 2G_s·ε^e' is parallel to it.
            Vec6 n = r.stress;
            n.head<3>().array() -= r.sigma_o;
            const double norm =
                std::sqrt(n.head<3>().squaredNorm() + 2.0 * n.tail<3>().squaredNorm());
            if (norm > atol) {
                n /= norm;
                D += 2.0 * (r.moduli.Gc - r.moduli.Gs) * n * n.transpose();
            }
        }
        const auto& after = eval.next_state;
        const bool flow = after.ep1 > state.ep1 || after.ep2 > state.ep2 || after.ep3 > state.ep3;
        if (flow) {
            D = D * return_derivative(eval.eps_trial, state, after);
        }
        return D;
    }

    /// Evaluation of a trial state for the global solver.
    ///
    /// commit calls evaluate directly, so a state already accepted is never refused.
    ///
    /// \param eps_total ε, total strain, Voigt order [-].
    /// \param state     History at the start of the evaluation.
    /// \return The result of evaluate.
    /// \throws fall_n::DomainError when the plastic return did not converge, so that the
    ///         solver shortens the step instead of using that stress.
    [[nodiscard]] Evaluation evaluate_trial_(const Vec6& eps_total,
                                             const KoBatheState3D& state) const
    {
        auto result = evaluate(eps_total, state);
        if (!result.converged) {
            throw DomainError{
                "KoBathe3D: the plastic return to the failure surfaces did not converge"};
        }
        return result;
    }

public:
    /// What a trial keeps of its evaluation for linearize, besides the history after the
    /// increment: the stress, the secant response and the elastic strain before the plastic
    /// return.
    struct TrialData {
        Vec6 stress = Vec6::Zero();    ///< σ, Voigt order [F/L²] in MPa.
        SecantResponse response{};     ///< Moduli and peaks of the stress.
        Vec6 eps_trial = Vec6::Zero(); ///< ε^e before the plastic return [-].
    };
    /// Data that a trial keeps for linearize.
    using trial_data_type = TrialData;

    /// Response at a strain from the committed variables. See mat::ConstitutiveLaw.
    ///
    /// One evaluation gives the stress and the state that commit writes. The tangent of the
    /// secant and of the consistent mode comes from that evaluation, and that of the other modes
    /// from the differences of the law. The trial keeps what linearize needs of the evaluation.
    ///
    /// \param in   strain ε, engineering Voigt [-], and committed history
    /// \param out  stress σ [MPa], history after the increment and, when requested, the tangent of
    ///             the selected mode [MPa]
    /// \return  LawStatus::no_solution when the plastic return did not converge; the outputs then
    ///          hold its last iterate, with the secant matrix as the tangent
    LawStatus respond(const LawInput<KoBathe3D>& in, LawOutput<KoBathe3D>& out) const
    {
        const Evaluation result = evaluate(in.strain.components(), in.variables);
        out.stress.set_components(result.stress);
        out.variables = result.next_state;
        out.trial_data = TrialData{result.stress, result.response, result.eps_trial};
        if (!result.converged) {
            if (out.tangent != nullptr) {
                *out.tangent = secant_tangent(result, in.variables);
            }
            return LawStatus::no_solution;
        }
        if (out.tangent != nullptr) {
            switch (tangent_mode_) {
            case Tangent::secant:
                *out.tangent = secant_tangent(result, in.variables);
                break;
            case Tangent::consistent:
                *out.tangent = consistent_tangent(result, in.variables);
                break;
            case Tangent::forward_fd:
                *out.tangent = forward_fd_tangent(in.strain.components(), in.variables);
                break;
            case Tangent::central_fd:
                *out.tangent = central_fd_tangent(in.strain.components(), in.variables,
                                                  /*allow_secant_fallback=*/false);
                break;
            case Tangent::central_fallback:
                *out.tangent = central_fd_tangent(in.strain.components(), in.variables,
                                                  /*allow_secant_fallback=*/true);
                break;
            }
        }
        return LawStatus::solved;
    }

    /// Tangent of the selected mode of a trial that respond solved. The secant and the
    /// consistent tangent come from the evaluation that the trial keeps, with no plastic return,
    /// and they have the bits of the tangent that respond gives. The modes by differences
    /// evaluate the law again, as respond does.
    ///
    /// \param in       strain ε and committed history of the trial
    /// \param trial    history after the increment and the kept evaluation
    /// \param tangent  D [MPa]
    void linearize(const LawInput<KoBathe3D>& in,
                   const LawTrial<KoBathe3D>& trial,
                   tangent_type& tangent) const
    {
        switch (tangent_mode_) {
        case Tangent::secant:
        case Tangent::consistent: {
            const Evaluation result{trial.trial_data.stress, trial.variables, true,
                                    trial.trial_data.response, trial.trial_data.eps_trial};
            tangent = tangent_mode_ == Tangent::secant ? secant_tangent(result, in.variables)
                                                       : consistent_tangent(result, in.variables);
            break;
        }
        case Tangent::forward_fd:
            tangent = forward_fd_tangent(in.strain.components(), in.variables);
            break;
        case Tangent::central_fd:
            tangent = central_fd_tangent(in.strain.components(), in.variables,
                                         /*allow_secant_fallback=*/false);
            break;
        case Tangent::central_fallback:
            tangent = central_fd_tangent(in.strain.components(), in.variables,
                                         /*allow_secant_fallback=*/true);
            break;
        }
    }

    /// Stress at a trial strain from an explicit state; the state is not modified.
    ///
    /// \param strain Total strain ε [-].
    /// \param alpha  History at the start of the step.
    /// \return σ [F/L²] in MPa.
    /// \throws fall_n::DomainError when the plastic return did not converge.
    [[nodiscard]] stress_type stress(const strain_type& strain, const state_type& alpha) const
    {
        auto result = evaluate_trial_(strain.components(), alpha);
        stress_type stress;
        stress.set_components(result.stress);
        return stress;
    }

    /// Tangent of the selected Tangent mode at a trial strain from an explicit state.
    ///
    /// \param strain Total strain ε [-].
    /// \param alpha  History at the start of the step.
    /// \return D [F/L²] in MPa.
    /// \throws fall_n::DomainError when the plastic return did not converge.
    [[nodiscard]] tangent_type tangent(const strain_type& strain, const state_type& alpha) const
    {
        return tangent_at(strain.components(), alpha);
    }

    /// Advances an explicit state to an accepted strain, with crack formation allowed for both
    /// softening laws; never refuses the state.
    ///
    /// \param alpha  History, replaced by the history at `strain`.
    /// \param strain Accepted total strain ε [-].
    void commit(state_type& alpha, const strain_type& strain) const
    {
        alpha = evaluate(strain.components(), alpha).next_state;
    }

    /// Stress at a trial strain from the owned state.
    ///
    /// \param strain Total strain ε [-].
    /// \return σ [F/L²] in MPa.
    /// \throws fall_n::DomainError when the plastic return did not converge.
    [[nodiscard]] stress_type stress(const strain_type& strain) const
    {
        auto result = evaluate_trial_(strain.components(), state_);
        stress_type stress;
        stress.set_components(result.stress);
        return stress;
    }

    /// Tangent of the selected Tangent mode at a trial strain from the owned state.
    ///
    /// \param strain Total strain ε [-].
    /// \return D [F/L²] in MPa.
    /// \throws fall_n::DomainError when the plastic return did not converge.
    [[nodiscard]] tangent_type tangent(const strain_type& strain) const
    {
        return tangent_at(strain.components(), state_);
    }

    /// Advances the owned state to an accepted strain, as commit(alpha, strain).
    ///
    /// \param strain Accepted total strain ε [-].
    void commit(const strain_type& strain)
    {
        state_ = evaluate(strain.components(), state_).next_state;
    }

    /// Owned state, as the last commit(strain) or set_state left it.
    [[nodiscard]] const state_type& state() const { return state_; }

    /// Replaces the owned state, for the injection of a history from another model (FE² state
    /// transfer); models mat::InjectableLaw.
    ///
    /// \param s State to copy.
    void set_state(const state_type& s) { state_ = s; }

    /// Coefficients fitted from f'c.
    [[nodiscard]] const KoBatheParameters& parameters() const noexcept { return params_; }
    /// Options as stored, with crack.viscous_ratchet_beta clamped to [0, 1].
    [[nodiscard]] const KoBathe3DOptions& options() const noexcept { return options_; }

    /// f'c, compressive strength [F/L²] in MPa.
    [[nodiscard]] double compressive_strength() const noexcept { return params_.fc; }
    /// Initial Young's modulus E [F/L²] in MPa.
    [[nodiscard]] double young_modulus() const noexcept { return params_.E; }
    /// Initial Poisson's ratio ν [-].
    [[nodiscard]] double poisson_ratio() const noexcept { return params_.nu; }

    /// Selects the tangent that tangent() returns.
    ///
    /// \param mode Tangent mode.
    void set_tangent_mode(Tangent mode) noexcept { tangent_mode_ = mode; }
    /// Selected tangent mode.
    [[nodiscard]] Tangent tangent_mode() const noexcept { return tangent_mode_; }
    /// Law with the given coefficients and options, and a virgin state.
    ///
    /// \param params   Coefficients, usually KoBatheParameters({.fc_MPa = …}).
    /// \param options  Crack switches and regularization, the stabilized one by default;
    ///                 crack.viscous_ratchet_beta is clamped to [0, 1].
    explicit KoBathe3D(KoBatheParameters params, KoBathe3DOptions options = {})
        : params_(std::move(params)),
          options_(normalized_options_(options)),
          crack_angle_cos_(options_.crack.angle_deg ? crack_angle_cos(*options_.crack.angle_deg)
                                                    : default_crack_cos)
    {
    }

    /// Law from f'c alone, with the default t_p, G_f and l_b of KoBatheSpec.
    ///
    /// \param fc_MPa   f'c, compressive strength, positive [F/L²] in MPa.
    /// \param options  Crack switches and regularization, the stabilized one by default.
    explicit KoBathe3D(double fc_MPa, KoBathe3DOptions options = {})
        : KoBathe3D(KoBatheParameters({.fc_MPa = fc_MPa}), options)
    {
    }

    ~KoBathe3D() = default; ///< Defaulted; the law holds values only.
    /// Copies the coefficients, the options and the owned state.
    KoBathe3D(const KoBathe3D&) = default;
    /// Moves the coefficients, the options and the owned state.
    KoBathe3D(KoBathe3D&&) noexcept = default;
    /// Copies the coefficients, the options and the owned state.
    KoBathe3D& operator=(const KoBathe3D&) = default;
    /// Moves the coefficients, the options and the owned state.
    KoBathe3D& operator=(KoBathe3D&&) noexcept = default;

    /// Prints f'c, the elastic constants, t_p with f_t, the crack regularization, the crack count
    /// and the last solution mode of the owned state.
    ///
    /// \param os Stream to write to.
    /// \param m  Law to describe.
    /// \return `os`.
    friend std::ostream& operator<<(std::ostream& os, const KoBathe3D& m)
    {
        os << "KoBathe3D(f'c = " << m.params_.fc << " MPa)\n"
           << "  Ke = " << m.params_.Ke << " MPa,  Ge = " << m.params_.Ge << " MPa\n"
           << "  E  = " << m.params_.E << " MPa,  ν  = " << m.params_.nu << "\n"
           << "  tp = " << m.params_.tp << "  (ft = " << m.params_.tp * m.params_.fc << " MPa)\n"
           << "  crack_stab = {eta_N=" << m.options_.stabilization.eta_N
           << ", eta_S=" << m.options_.stabilization.eta_S
           << ", smooth=" << (m.options_.stabilization.smooth_closure ? "yes" : "no")
           << ", delta=" << m.options_.stabilization.closure_strain << "}\n"
           << "  Cracks: " << m.state_.num_cracks << "\n"
           << "  Last mode: " << KoBathe3D::to_string(m.state_.last_branch)
           << "  (trial sigma_o=" << m.state_.last_sigma_o
           << ", trial tau_o=" << m.state_.last_tau_o << ")\n";
        return os;
    }
};

// KoBathe3D models the constitutive concepts Law, InelasticLaw, DrivenLaw and InjectableLaw.
static_assert(Law<KoBathe3D>, "KoBathe3D must satisfy Law");

static_assert(InelasticLaw<KoBathe3D>, "KoBathe3D must satisfy InelasticLaw");

static_assert(DrivenLaw<KoBathe3D>, "KoBathe3D must satisfy DrivenLaw");

static_assert(InjectableLaw<KoBathe3D>, "KoBathe3D must satisfy InjectableLaw");

static_assert(ConstitutiveLaw<KoBathe3D>, "KoBathe3D must satisfy ConstitutiveLaw");

static_assert(LinearizableLaw<KoBathe3D>, "KoBathe3D must satisfy LinearizableLaw");

} // namespace fall_n::mat
