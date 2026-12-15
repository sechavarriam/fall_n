#pragma once

/// \file
/// Ko–Bathe plastic-fracturing concrete law in plane stress [Ko-Bathe2026_NewConcreteMaterialModel]
/// with secant fracturing moduli driven by the octahedral stress history, plasticity on three
/// surfaces in compression coordinates and up to two orthogonal smeared cracks. Provides
/// mat::KoBatheParameters (coefficients fitted from f'c, shared with the 3D law), the plastic
/// multipliers mat::hydrostatic_multiplier and mat::surface_multiplier, the history KoBatheState
/// and the law mat::KoBathePlaneStress. Stresses and moduli are in MPa, as the fits require.

#include <cmath>
#include <limits>
#include <cstddef>
#include <iostream>
#include <algorithm>
#include <array>
#include <numbers>
#include <utility>

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <fall_n/mat/ConstitutiveSpace.hh>
#include <fall_n/mat/Branch.hh>
#include <fall_n/mat/FieldSnapshot.hh>
#include <fall_n/mat/Law.hh>
#include <fall_n/mat/detail/newton_acceptance.hh>

namespace fall_n::mat {

/// Coefficients of the Ko–Bathe law, all derived from the compressive strength f'c.
///
/// The fits of [Ko-Bathe2026_NewConcreteMaterialModel] take f'c in MPa and return moduli in MPa,
/// so every stress of the law is in MPa [F/L²]. G_f in N/mm and l_b in mm keep the strain
/// ε_TU = 2G_f/(f_t·l_b) dimensionless. The constructor computes every coefficient once; the
/// plane-stress law and the 3D law share them.
struct KoBatheParameters {

    /// f'c, compressive strength, positive [F/L²] in MPa.
    double fc;

    /// K_e = 11000 + 3.2·f'c, initial bulk modulus [F/L²] in MPa
    /// [Ko-Bathe2026_NewConcreteMaterialModel, App. A].
    double Ke;
    /// G_e = 9224 + 136·f'c + 3296·10⁻¹⁵·f'c^8.273, initial shear modulus [F/L²] in MPa
    /// [Ko-Bathe2026_NewConcreteMaterialModel, App. A].
    double Ge;
    /// E = 9K_e·G_e/(3K_e + G_e), initial Young's modulus [F/L²] in MPa.
    double E;
    /// ν = (3K_e − 2G_e)/(2(3K_e + G_e)), initial Poisson's ratio [-].
    double nu;

    /// A, scale of the bulk fracturing law K_s = K_e/(1 + A·(−σ_o/f'c)^(b−1)) [-].
    double A;
    /// b, exponent of the bulk fracturing law [-].
    double b;
    /// c, scale of the shear fracturing law G_s = G_e/(1 + c·(τ_o/f'c)^(d−1)) [-].
    double c;
    /// d, exponent of the shear fracturing law [-].
    double d;

    /// k, scale of the confinement stress σ_id = k·f'c·(τ_o/f'c)^n/(1 + l·(−σ_o/f'c)^m) [-].
    double k;
    /// l, coefficient of the hydrostatic term of σ_id [-].
    double l;
    /// m, exponent of −σ_o/f'c in σ_id [-].
    double m;
    /// n, exponent of τ_o/f'c in σ_id [-].
    double n;

    /// t_p = f_t/f'c, ratio of the tensile to the compressive strength [-].
    double tp;

    /// cp1, scale of the hydrostatic failure curve fp₁ [-].
    static constexpr double cp1 = 3.0;
    /// cp2, scale of the uniaxial failure curve fp₂ [-].
    static constexpr double cp2 = 36.0;
    /// cp3, scale of the biaxial failure curve fp₃ [-].
    static constexpr double cp3 = 12.0;

    /// ε̂_p2, reference effective plastic strain of the uniaxial failure curve [-].
    static constexpr double eps_p2_ref = 0.0012;
    /// ε̂_p3, reference effective plastic strain of the biaxial failure curve [-].
    static constexpr double eps_p3_ref = 0.0025;
    /// a, reference strain of the hydrostatic failure curve fp₁ = cp1·(ê_p1/a)^(−s)·ê_p1 [-].
    static constexpr double hydro_a    = 2.5e-5;
    /// s, exponent of the hydrostatic failure curve [-].
    static constexpr double hydro_s    = 0.8;

    /// G_f, fracture energy [F/L] in N/mm; 0.06 N/mm by default.
    double Gf;
    /// l_b, length over which the crack band spreads G_f [L] in mm; 100 mm by default.
    double lb;

    /// η_N = 10⁻⁴, normal stiffness retained across an open crack
    /// [Ko-Bathe2026_NewConcreteMaterialModel] [-].
    static constexpr double eta_N = 0.0001;
    /// η_S = 0.1, shear stiffness retained across an open crack
    /// [Ko-Bathe2026_NewConcreteMaterialModel] [-].
    static constexpr double eta_S = 0.1;

    /// Computes every coefficient from f'c.
    ///
    /// The fits of A, c, d, m and n switch at f'c = 31.7 MPa; b, k and l use one fit. The
    /// tensile ratio is t_p = clamp(0.3·f'c^(−1/3), 0.05, 0.10) unless the caller gives one. A
    /// given ratio is clamped to [0.01, 0.10]: values below 0.05 give a more brittle response
    /// and serve to match the cracking threshold of another model, such as a fiber section with
    /// a low f_t. Pair them with KoBathe3DCrackStabilization::damage_rate_cap.
    ///
    /// \param fc_MPa   f'c, compressive strength, positive [F/L²] in MPa.
    /// \param tp_ratio t_p = f_t/f'c [-]; a value ≤ 0 selects the automatic ratio.
    /// \param Gf_Nmm   G_f, fracture energy [F/L] in N/mm.
    /// \param lb_mm    l_b, crack band length [L] in mm.
    /// \pre fc_MPa > 0 (not checked).
    explicit KoBatheParameters(double fc_MPa,
                               double tp_ratio = 0.0,
                               double Gf_Nmm  = 0.06,
                               double lb_mm   = 100.0)
        : fc(fc_MPa), Gf(Gf_Nmm), lb(lb_mm)
    {
        // Elastic moduli in MPa [Ko-Bathe2026_NewConcreteMaterialModel, App. A].
        Ke = 11000.0 + 3.2 * fc;
        Ge = 9224.0 + 136.0 * fc + 3296e-15 * std::pow(fc, 8.273);

        E  = 9.0 * Ke * Ge / (3.0 * Ke + Ge);
        nu = (3.0 * Ke - 2.0 * Ge) / (2.0 * (3.0 * Ke + Ge));

        // Fracturing and confinement coefficients, with one fit up to 31.7 MPa and one above.
        if (fc <= 31.7) {
            A = 0.516;
            c = 3.573;
            d = 2.12 + 0.0183 * fc;
            m = -2.415;
            n = 1.0;
        } else {
            A = 0.516 / (1.0 + 0.0027 * std::pow(fc - 31.7, 2.397));
            c = 3.573 / (1.0 + 0.0134 * std::pow(fc - 31.7, 1.414));
            d = 2.7;
            m = -3.531 + 0.0352 * fc;
            n = -0.3124 + 0.0217 * fc;
        }

        // Coefficients with a single fit for every f'c. The floor 0.1 on f'c − 15 keeps the
        // power of k defined below 15 MPa.
        b = 2.0 + 1.81e-8 * std::pow(fc, 4.461);
        k = 4.0 / (1.0 + 1.087 * std::pow(std::max(fc - 15.0, 0.1), 0.23));
        l = 0.222 + 0.01086 * fc - 0.000122 * fc * fc;

        // Tensile strength ratio: a given ratio may go down to 0.01 to match the cracking
        // threshold of another model; the automatic ratio stays in [0.05, 0.10].
        if (tp_ratio > 0.0) {
            tp = std::clamp(tp_ratio, 0.01, 0.10);
        } else {
            tp = std::clamp(0.3 * std::pow(fc, -1.0 / 3.0), 0.05, 0.10);
        }
    }

    /// Absolute tolerance 10⁻¹² of the zero guards of the functions below (MPa or [-]).
    static constexpr double atol = 1.0e-12;

    /// Secant and tangent fracturing moduli and the confinement stress of one octahedral state.
    struct FractureModuli {
        double Ks;       ///< K_s, secant bulk modulus [F/L²].
        double Gs;       ///< G_s, secant shear modulus [F/L²].
        double Kc;       ///< K_c, tangent bulk modulus [F/L²].
        double Gc;       ///< G_c, tangent shear modulus [F/L²].
        double sigma_id; ///< σ_id, confinement stress subtracted from the normal stresses [F/L²].
    };

    /// Fracturing moduli and confinement stress at an octahedral state
    /// [Ko-Bathe2026_NewConcreteMaterialModel, Eqs. (9)–(11)].
    ///
    /// With r_σ = −σ_o/f'c and r_τ = τ_o/f'c:
    ///   K_s = K_e/(1 + A·r_σ^(b−1)),  K_c = K_e/(1 + A·b·r_σ^(b−1))  for 0 < r_σ ≤ 2,
    ///   K_s = K_e/(1 + 2^(b−1)·A·b − 2^b·(b−1)·A/r_σ),  K_c = K_e/(1 + 2^(b−1)·A·b)  for r_σ > 2,
    ///   G_s = G_e/(1 + c·r_τ^(d−1)),  G_c = G_e/(1 + c·d·r_τ^(d−1)),
    ///   σ_id = k·f'c·r_τ^n/(1 + l·r_σ^m)  for σ_o < 0 and τ_o > 0, and 0 otherwise.
    /// K_s = K_c = K_e while σ_o ≥ 0 and G_s = G_c = G_e while τ_o = 0. The source writes the
    /// last term of K_s past r_σ = 2 as + 2^b·(b−1)·A·(σ_o/f'c)^(−1), negative because σ_o < 0.
    /// K_s is continuous at r_σ = 2, and K_c and G_c are the derivatives of the secant laws.
    /// Every modulus is floored at 1 % of its initial value, a guard of this implementation that
    /// keeps the matrices positive definite.
    ///
    /// \param sigma_o σ_o, octahedral normal stress, in practice σ_o,peak [F/L²] in MPa.
    /// \param tau_o   τ_o, octahedral shear stress, in practice τ_o,peak [F/L²] in MPa.
    /// \return K_s, G_s, K_c, G_c and σ_id [F/L²] in MPa.
    [[nodiscard]] FractureModuli fracture_moduli(double sigma_o, double tau_o) const
    {
        // Bulk moduli, which degrade only under octahedral compression.
        double Ks = Ke;
        double Kc = Ke;
        if (sigma_o < -atol) {
            const double ratio_s = std::abs(sigma_o) / fc;  // r_σ = −σ_o/f'c
            if (ratio_s <= 2.0) {
                const double p_s = std::pow(ratio_s, b - 1.0);
                Ks = Ke / (1.0 + A * p_s);
                Kc = Ke / (1.0 + A * b * p_s);
            } else {
                // Branch for r_σ > 2, with the tangent frozen at its value at r_σ = 2.
                const double Ab = A * b;
                const double two_bm1 = std::pow(2.0, b - 1.0);
                Ks = Ke / (1.0 + two_bm1 * Ab
                           - std::pow(2.0, b) * (b - 1.0) * A / ratio_s);
                Kc = Ke / (1.0 + two_bm1 * Ab);
            }
        }

        // Shear moduli.
        double Gs = Ge;
        double Gc = Ge;
        if (tau_o > atol) {
            const double ratio_t = tau_o / fc;
            const double p_t = std::pow(ratio_t, d - 1.0);
            Gs = Ge / (1.0 + c * p_t);
            Gc = Ge / (1.0 + c * d * p_t);
        }

        // Confinement stress σ_id.
        double sigma_id = 0.0;
        if (tau_o > atol && sigma_o < -atol) {
            const double ratio_s = std::abs(sigma_o) / fc;
            sigma_id = k * fc * std::pow(tau_o / fc, n)
                     / (1.0 + l * std::pow(ratio_s, m));
        }

        // Floor of 1 % of the initial moduli.
        Ks = std::max(Ks, 0.01 * Ke);
        Gs = std::max(Gs, 0.01 * Ge);
        Kc = std::max(Kc, 0.01 * Ke);
        Gc = std::max(Gc, 0.01 * Ge);

        return {Ks, Gs, Kc, Gc, sigma_id};
    }

    /// Crack envelope g(σ_o, τ_o, θ); a crack forms where g > 0.
    ///
    /// Envelope of [Ko-Bathe2026_NewConcreteMaterialModel, Eq. (16)],
    /// g = τ_o − 0.944·f'c·(t_p − σ_o/f'c)^0.724/w, with the eccentricity
    /// e = 0.670551·(t_p − σ_o/f'c)^0.133 and the elliptic function of the Lode angle θ
    ///   w = [4(1 − e²)cos²θ + (2e − 1)²]/[2(1 − e²)cos θ + (2e − 1)·√(4(1 − e²)cos²θ + 5e² − 4e)],
    /// the deviatoric trace of the Menetrey–Willam surface; w = 1 when its denominator vanishes.
    /// θ = acos(cos 3θ)/3 ∈ [0, π/3], 0 for one tension and π/3 for two equal tensions.
    ///
    /// The envelope ends at its tensile vertex, σ_o = f_t with τ_o = 0. Past σ_o = f_t the source
    /// leaves g undefined and this function returns g = τ_o + (σ_o − f_t), continuous at
    /// σ_o = f_t and positive beyond it, so that equal triaxial tension above f_t cracks.
    ///
    /// \param sigma_o   σ_o [F/L²] in MPa.
    /// \param tau_o     τ_o [F/L²] in MPa.
    /// \param cos3theta cos 3θ [-]; clamped to [−1, 1].
    /// \return g [F/L²] in MPa.
    [[nodiscard]] double crack_function(double sigma_o, double tau_o, double cos3theta) const
    {
        const double ratio = tp - sigma_o / fc;  // positive while σ_o < f_t
        if (ratio <= atol) return tau_o + (sigma_o - tp * fc);

        const double e = 0.670551 * std::pow(ratio, 0.133);

        // Lode angle θ = acos(cos 3θ)/3.
        const double theta = std::acos(std::clamp(cos3theta, -1.0, 1.0)) / 3.0;
        const double cos_theta = std::cos(theta);

        const double e2 = e * e;
        const double ct2 = cos_theta * cos_theta;
        const double num = 4.0 * (1.0 - e2) * ct2 + (2.0 * e - 1.0) * (2.0 * e - 1.0);
        const double disc = 4.0 * (1.0 - e2) * ct2 + 5.0 * e2 - 4.0 * e;
        const double den = 2.0 * (1.0 - e2) * cos_theta
                         + (2.0 * e - 1.0) * std::sqrt(std::max(disc, 0.0));
        const double w = (std::abs(den) > atol) ? num / den : 1.0;

        return tau_o - 0.944 * fc / w * std::pow(ratio, 0.724);
    }

    /// Constants of the tension-softening band.
    struct TensionSoftening {
        double eps_tp;  ///< ε_TP, strain at the tensile strength [-].
        double eps_tu;  ///< ε_TU, strain at the end of the band, where the stress reaches zero [-].
        double ft;      ///< f_t = t_p·f'c, tensile strength [F/L²] in MPa.
        double Cts;     ///< C_TS = f_t/(ε_TU − ε_TP) > 0, slope magnitude; 0 if no band [F/L²].
    };

    /// Tension-softening constants of the crack band.
    ///
    /// [Ko-Bathe2026_NewConcreteMaterialModel, Eqs. (22) and (23)]: f_t = t_p·f'c,
    /// ε_TP = f_t/(K_e + 4G_e/3) (the constrained modulus) and ε_TU = 2G_f/(f_t·l_b), so that
    /// the triangle of height f_t and base ε_TU holds G_f/l_b per unit volume
    /// [BazantOh1983_CrackBandConcrete]. C_TS = f_t/(ε_TU − ε_TP) when ε_TU > ε_TP + atol, else 0.
    /// The stress across the crack descends from f_t at ε_TP to zero at ε_TU with the slope
    /// −C_TS; Eq. (23) prints the difference ε_TP − ε_TU in the denominator of both the stress
    /// and the slope, which would give a negative stress inside the band.
    ///
    /// \return ε_TP, ε_TU, f_t and C_TS.
    [[nodiscard]] TensionSoftening tension_softening() const
    {
        const double ft = tp * fc;
        const double eps_tp = fc * tp / (Ke + 4.0 / 3.0 * Ge);
        const double eps_tu = 2.0 * Gf / (ft * lb);
        double Cts = 0.0;
        if (eps_tu > eps_tp + atol) {
            Cts = ft / (eps_tu - eps_tp);
        }
        return {eps_tp, eps_tu, ft, Cts};
    }
};

/// Plastic multiplier Δλ₁ of the hydrostatic surface [Ko-Bathe2026_NewConcreteMaterialModel].
///
/// Solves  ee1 − Δλ − f'c·fp₁(ep1 + √(2/3)·Δλ) = 0  for Δλ ≥ 0, where
/// f'c·fp₁(ep) = K·ep^(1−s), K = f'c·cp1·a^s and s = 0.8. That function has an
/// unbounded slope at ep = 0 and the root lies at plastic strains of 10⁻¹² to
/// 10⁻⁸, where Newton in Δλ stalls. In z = ep^(1−s) the residual
///   r(z) = ee1 − (z^p − ep1)/√(2/3) − K·z,  p = 1/(1−s),
/// is smooth, concave and decreasing. Started right of the root, at z = ee1/K,
/// Newton converges monotonically; every iterate is kept at or above z_lo = ep1^(1−s).
///
/// \param ee1      Hydrostatic elastic compression coordinate [-].
/// \param ep1      Hydrostatic effective plastic strain ê_p1 at the start of the step [-].
/// \param fc       f'c, compressive strength [F/L²] in MPa.
/// \param tol      Absolute tolerance on r and on the activation test.
/// \param max_iter Iteration cap [-]; the iterate at the cap is returned without a flag.
/// \return Δλ₁ ≥ 0 [-]; 0 when the surface is not active (ee1 − K·z_lo ≤ tol).
[[nodiscard]] inline double hydrostatic_multiplier(
    double ee1, double ep1, double fc, double tol = 1.0e-12, int max_iter = 50) noexcept
{
    constexpr double s = KoBatheParameters::hydro_s;
    constexpr double p = 1.0 / (1.0 - s);
    constexpr double sq23 = 0.816496580927726;  // √(2/3)
    const double K = fc * KoBatheParameters::cp1 * std::pow(KoBatheParameters::hydro_a, s);
    const double z_lo = std::pow(std::max(ep1, 0.0), 1.0 - s);
    if (ee1 - K * z_lo <= tol) return 0.0;
    double z = ee1 / K;
    for (int it = 0; it < max_iter; ++it) {
        const double zp = std::pow(z, p);
        const double res = ee1 - (zp - ep1) / sq23 - K * z;
        if (std::abs(res) < tol) break;
        const double J = -p * zp / z / sq23 - K;
        z = std::max(z - res / J, z_lo);
    }
    return std::max((std::pow(z, p) - ep1) / sq23, 0.0);
}

/// Plastic multiplier of the uniaxial or the biaxial surface, with its convergence flag.
struct SurfaceMultiplier {
    double dlam{0.0};        ///< Δλ ≥ 0, plastic multiplier of the surface [-].
    bool   converged{true};  ///< Whether |g| < tol, or the iterate at the cap stalled on round-off.
};

/// Plastic multiplier Δλ of the uniaxial or the biaxial surface
/// [Ko-Bathe2026_NewConcreteMaterialModel].
///
/// Solves  g(Δλ) = ee − Δλ − F(ep + √(2/3)·Δλ) = 0  for Δλ ≥ 0 by Newton from
/// Δλ = 0, where F = f'c·fp ≥ 0 is the failure curve of the surface and dF
/// its slope. The residual g is positive at Δλ = 0 (the surface is active)
/// and g(ee) = −F ≤ 0, so [0, ee] brackets a root. Each Newton step that
/// stays inside the current bracket is taken as is; a step that leaves it,
/// or a non-negative slope (a softening branch steeper than −1/√(2/3), where
/// g first grows), is replaced by bisection. Where plain Newton converges
/// the iterates are its own. The iteration stops when |g| < tol. An iterate
/// left at max_iter is still converged when its correction is at most
/// fall_n::mat::step_rtol·Δλ (a stall on round-off, see is_stalled);
/// otherwise converged is false and the caller reports the state.
///
/// \tparam FailureCurve Callable with signature double(double), F(ep) = f'c·fp(ep).
/// \tparam FailureSlope Callable with signature double(double), dF/dep.
/// \param ee       Elastic compression coordinate of the surface [-].
/// \param ep       Effective plastic strain of the surface at the start of the step [-].
/// \param F        Failure curve of the surface.
/// \param dF       Slope of the failure curve.
/// \param tol      Absolute tolerance on g.
/// \param max_iter Iteration cap [-].
/// \return Δλ and whether it converged.
template <class FailureCurve, class FailureSlope>
[[nodiscard]] SurfaceMultiplier surface_multiplier(
    double ee, double ep, FailureCurve&& F, FailureSlope&& dF,
    double tol = 1.0e-12, int max_iter = 50)
{
    constexpr double sq23 = 0.816496580927726;  // √(2/3)
    double lo = 0.0;                                     // g(lo) > 0
    double hi = std::numeric_limits<double>::infinity(); // g(hi) ≤ 0 once known
    double dlam = 0.0;
    // The residual at dlam, the bracket updated with its sign, and the next
    // iterate: the Newton step when it stays inside the bracket, else the
    // midpoint. The size of that move is the correction at dlam.
    const auto next_iterate = [&](double& res, double& correction) {
        const double ep_t = ep + sq23 * dlam;
        res = ee - dlam - F(ep_t);
        if (res > 0.0) lo = dlam; else hi = dlam;
        const double J = -1.0 - sq23 * dF(ep_t);
        const double newton = dlam - res / J;
        if (J < 0.0 && newton > lo && newton < hi) {
            correction = std::abs(newton - dlam);
            return newton;
        }
        const double upper = std::isfinite(hi) ? hi : std::max(ee, lo);
        correction = 0.5 * (upper - lo);
        return lo + correction;
    };
    double res = 0.0;
    double correction = 0.0;
    for (int it = 0; it < max_iter; ++it) {
        const double next = next_iterate(res, correction);
        if (std::abs(res) < tol) return {dlam, true};
        dlam = next;
    }
    next_iterate(res, correction);
    if (std::abs(res) < tol) return {dlam, true};
    return {dlam, is_stalled(
                      std::abs(res), correction, dlam)};
}


}  // namespace fall_n::mat

/// History variables of the plane-stress Ko–Bathe law, mat::KoBathePlaneStress.
///
/// Strains are in Voigt order (ε_xx, ε_yy, γ_xy) with the engineering shear γ_xy = 2ε_xy.
/// The type is declared in the global namespace.
struct KoBatheState {

    /// Meaning of (sigma_o_peak, tau_o_peak) for the field export: octahedral peaks.
    static constexpr fall_n::mat::PeakMeasure fracture_history_measure =
        fall_n::mat::PeakMeasure::octahedral_peak;
    /// σ_o,peak, most compressive octahedral normal stress reached, ≤ 0 [F/L²] in MPa.
    double sigma_o_peak{0.0};
    /// τ_o,peak, largest octahedral shear stress reached, ≥ 0 [F/L²] in MPa.
    double tau_o_peak{0.0};

    /// ε^p, plastic strain in Voigt order [-].
    Eigen::Vector3d eps_plastic = Eigen::Vector3d::Zero();

    /// ê_p1, hydrostatic effective plastic strain [-].
    double ep1{0.0};
    /// ê_p2, uniaxial effective plastic strain [-].
    double ep2{0.0};
    /// ê_p3, biaxial effective plastic strain [-].
    double ep3{0.0};

    /// Number of smeared cracks at the point, 0, 1 or 2 [-].
    int    num_cracks{0};
    /// Unit normal of each crack in the x–y plane; entry i belongs to crack i [-].
    std::array<Eigen::Vector2d, 2> crack_normals{
        Eigen::Vector2d::Zero(), Eigen::Vector2d::Zero()};

    /// e_nn = n·ε^e·n, elastic normal strain across each crack, positive when open [-].
    std::array<double, 2> crack_strain{0.0, 0.0};
    /// Largest e_nn reached by each crack [-]. Exported only; the tangent reads crack_strain.
    std::array<double, 2> crack_strain_max{0.0, 0.0};
    /// Whether e_nn < 0 for each crack at the evaluation that produced the state.
    std::array<bool, 2>   crack_closed{false, false};

    /// Total strain of the evaluation that produced the state, Voigt order [-].
    Eigen::Vector3d eps_committed = Eigen::Vector3d::Zero();

    /// Plastic strain ε^p, as the field export reads it.
    ///
    /// \return Reference to eps_plastic [-].
    [[nodiscard]] const Eigen::Vector3d& eps_p() const noexcept { return eps_plastic; }
    /// Norm of the effective plastic strains, √(ê_p1² + ê_p2² + ê_p3²).
    ///
    /// \return The norm [-].
    [[nodiscard]] double eps_bar_p() const noexcept {
        return std::sqrt(ep1 * ep1 + ep2 * ep2 + ep3 * ep3);
    }
};

namespace fall_n::mat {

/// Writes the fields of a plane-stress Ko–Bathe state into a field snapshot.
///
/// Exports the plastic strain and its effective norm, the smeared cracks (normals, strains,
/// maxima and closed flags) and the octahedral fracture history.
///
/// \param s   State to export.
/// \param out Snapshot that receives the fields.
inline void fields(const KoBatheState& s, FieldSnapshot& out)
{
    set_plastic_strain(out, s.eps_p());
    out.eps_bar_p = s.eps_bar_p();
    set_cracks(out, s);
    set_fracture_history(out, s.sigma_o_peak, s.tau_o_peak, s.fracture_history_measure);
}
static_assert(FieldSource<KoBatheState>);

/// Ko–Bathe plastic-fracturing concrete law in plane stress.
///
/// The law of [Ko-Bathe2026_NewConcreteMaterialModel] is strain driven. The stress is
/// σ = D_s·(ε − ε^p) − σ_id·(1, 1, 0), with D_s the plane-stress matrix of the secant
/// fracturing moduli K_s, G_s, reduced across each smeared crack. The moduli and σ_id follow
/// the octahedral history (σ_o,peak, τ_o,peak); the plastic strain grows by a return to three
/// surfaces in compression coordinates; a crack forms where the crack envelope is exceeded,
/// normal to the major principal stress, and a second one forms orthogonal to the first.
/// Strains and stresses are Voigt vectors (ε_xx, ε_yy, γ_xy) and (σ_xx, σ_yy, τ_xy), stresses
/// in MPa. Models mat::DrivenLaw: the const overloads evaluate against an external state, and
/// commit(strain) advances the state the law owns.
class KoBathePlaneStress {

public:
    using space_type    = PlaneConstitutiveSpace;         ///< Plane-stress constitutive space.
    using strain_type         = Strain<3>;                ///< Strain (ε_xx, ε_yy, γ_xy) [-].
    using stress_type         = Stress<3>;                ///< Stress (σ_xx, σ_yy, τ_xy) [F/L²].
    using tangent_type           = Eigen::Matrix<double, 3, 3>;  ///< D = ∂σ/∂ε [F/L²].
    using state_type = KoBatheState;                      ///< History variables.

    static constexpr std::size_t num_components   = 3;  ///< Voigt components [-].
    static constexpr std::size_t dim = 2;               ///< Spatial dimension [-].

private:
    /// Coefficients fitted from f'c.
    KoBatheParameters params_;

    /// State that commit(strain) advances; the overloads with an explicit state ignore it.
    KoBatheState state_{};

    /// Absolute tolerance 10⁻¹² of the activation tests and the zero guards (MPa or [-]).
    static constexpr double atol = 1.0e-12;

    /// Octahedral invariants of a stress.
    struct OctahedralStress {
        double sigma_o;    ///< σ_o = tr σ/3, octahedral normal stress [F/L²].
        double tau_o;      ///< τ_o = √(2J₂/3), octahedral shear stress [F/L²].
        double cos3theta;  ///< cos 3θ of the Lode angle θ, in [−1, 1] [-].
    };

    /// Octahedral invariants of a plane-stress state, σ_zz = 0.
    ///
    /// Invariants of [Ko-Bathe2026_NewConcreteMaterialModel]. With the principal stresses σ₁,
    /// σ₂ of the plane: σ_o = (σ₁ + σ₂)/3, J₂ = (σ₁² + σ₂² − σ₁σ₂)/3,
    /// τ_o = √(2J₂/3) = √(s : s/3), s the deviatoric stress, J₃ = det s and
    /// cos 3θ = (3√3/2)·J₃/J₂^(3/2), clamped to [−1, 1]; cos 3θ = 0 when J₂ ≤ atol².
    ///
    /// \param stress Voigt stress (σ_xx, σ_yy, τ_xy) [F/L²].
    /// \return σ_o, τ_o [F/L²] and cos 3θ [-].
    [[nodiscard]] static OctahedralStress octahedral(
        const Eigen::Vector3d& stress)
    {
        const double sxx = stress[0];
        const double syy = stress[1];
        const double sxy = stress[2];

        // Principal stresses (plane stress, σzz = 0)
        const double s_avg = 0.5 * (sxx + syy);
        const double R = std::sqrt(0.25 * (sxx - syy) * (sxx - syy) + sxy * sxy);
        const double s1 = s_avg + R;
        const double s2 = s_avg - R;
        // s3 = 0 (plane stress)

        // σ_o = σ_kk/3 = (s1 + s2 + 0)/3
        const double sigma_o = (s1 + s2) / 3.0;

        // J₂ = (s1² + s2² − s1·s2) / 3  for plane stress with s3=0
        const double J2 = (s1 * s1 + s2 * s2 - s1 * s2) / 3.0;

        // τ_o = √(2J₂/3), the octahedral shear stress.
        const double tau_o = std::sqrt(std::max(2.0 * J2 / 3.0, 0.0));

        // cos 3θ = (3√3/2)·J₃/J₂^(3/2) with J₃ = (s1 − σ_o)(s2 − σ_o)(−σ_o).
        const double J3 = -(s1 - sigma_o) * (s2 - sigma_o) * sigma_o;
        double cos3theta = 0.0;
        if (J2 > atol * atol) {
            cos3theta = std::clamp(1.5 * std::numbers::sqrt3 * J3 / std::pow(J2, 1.5), -1.0, 1.0);
        }

        return {sigma_o, tau_o, cos3theta};
    }

    /// Isotropic plane-stress matrix of a bulk modulus K and a shear modulus G.
    ///
    /// E = 9KG/(3K + G), ν = (3K − 2G)/(2(3K + G)) and
    /// D = E/(1 − ν²)·[[1, ν, 0], [ν, 1, 0], [0, 0, (1 − ν)/2]] for the engineering shear γ_xy.
    ///
    /// \param K Bulk modulus [F/L²].
    /// \param G Shear modulus [F/L²].
    /// \return D [F/L²].
    [[nodiscard]] static tangent_type plane_stress_tangent(double K, double G) {
        const double E  = 9.0 * K * G / (3.0 * K + G);
        const double nu = (3.0 * K - 2.0 * G) / (2.0 * (3.0 * K + G));
        const double factor = E / (1.0 - nu * nu);

        tangent_type C = tangent_type::Zero();
        C(0, 0) = factor;
        C(1, 1) = factor;
        C(0, 1) = factor * nu;
        C(1, 0) = factor * nu;
        C(2, 2) = factor * (1.0 - nu) / 2.0;
        return C;
    }

    /// Compression coordinates of the two in-plane principal elastic strains.
    struct CompressionCoords {
        double e1;  ///< D₂ − D₁ ≥ 0, deviatoric compression coordinate [-].
        double e2;  ///< D₁ + D₂ ≥ 0, volumetric compression coordinate [-].
    };

    /// Compression coordinates of two principal elastic strains ε₁ ≥ ε₂
    /// [Ko-Bathe2026_NewConcreteMaterialModel].
    ///
    /// With the compressive magnitudes D_i = max(−ε_i, 0), so that D₂ ≥ D₁ ≥ 0, the coordinates
    /// are e1 = D₂ − D₁ and e2 = D₁ + D₂. Tensile principal strains do not enter them.
    ///
    /// \param eps_principal_1 ε₁, major principal elastic strain [-].
    /// \param eps_principal_2 ε₂ ≤ ε₁, minor principal elastic strain [-].
    /// \return e1 and e2 [-].
    [[nodiscard]] static CompressionCoords compression_coords(
        double eps_principal_1, double eps_principal_2)
    {
        // Compressive magnitudes, positive in compression; D2 ≥ D1 since ε₁ ≥ ε₂.
        const double D1 = std::max(-eps_principal_1, 0.0);
        const double D2 = std::max(-eps_principal_2, 0.0);

        const double e1 = D2 - D1;
        const double e2 = D1 + D2;

        return {e1, e2};
    }

    /// Values of the three yield functions and of the three failure curves.
    struct YieldValues {
        double f1, f2, f3;     ///< f_j = ee_j − f'c·fp_j, hydrostatic to biaxial; ≤ 0 elastic.
        double fp1, fp2, fp3;  ///< Failure curves fp_j(ê_pj), without the factor f'c.
    };

    /// Shape coefficients of the uniaxial and biaxial failure curves.
    struct FailureCurveCoeffs {
        double m2, c2, m3, c3;  ///< Exponents m₂, m₃ [-] and strain scales c₂, c₃ [-].
    };

    /// Shape coefficients m₂, c₂, m₃, c₃ of the uniaxial and biaxial failure curves
    /// [Ko-Bathe2026_NewConcreteMaterialModel].
    ///
    /// With e_cp2 = max(0, K_e·ê_p1 − 0.45) and e_cp3 = max(0, K_e·ê_p1 − 2.17), K_e in MPa:
    ///   α₂ = 1 + 0.575·e_cp2^0.315,  β₂ = 1 + 8.4·e_cp2^0.25,
    ///   α₃ = 1 + 0.389·e_cp3^0.315,  β₃ = 1 + 5.95·e_cp3^0.25,
    ///   m₂ = 1/ln(√(2/3)·α₂/(β₂·ε̂_p2)),  m₃ = 1/ln((1.15/√2)·α₃/(β₃·ε̂_p3)),
    ///   c₂ = β₂·ε̂_p2·m₂^(1/m₂),  c₃ = β₃·ε̂_p3·m₃^(1/m₃).
    /// atol is added to e_cp before the powers and each logarithm argument is floored at 1.001,
    /// guards that keep m₂ and m₃ finite.
    ///
    /// \param ep1 ê_p1, hydrostatic effective plastic strain [-].
    /// \return m₂, c₂, m₃, c₃ [-].
    [[nodiscard]] FailureCurveCoeffs failure_coefficients(double ep1) const
    {
        constexpr double eps_p2 = KoBatheParameters::eps_p2_ref;  // 0.0012
        constexpr double eps_p3 = KoBatheParameters::eps_p3_ref;  // 0.0025

        const double ecp2 = std::max(0.0, params_.Ke * ep1 - 0.45);
        const double ecp3 = std::max(0.0, params_.Ke * ep1 - 2.17);

        const double alpha2 = 1.0 + 0.575 * std::pow(ecp2 + atol, 0.315);
        const double beta2  = 1.0 + 8.4  * std::pow(ecp2 + atol, 0.25);

        const double alpha3 = 1.0 + 0.389 * std::pow(ecp3 + atol, 0.315);
        const double beta3  = 1.0 + 5.95  * std::pow(ecp3 + atol, 0.25);

        // m2 = 1/ln(√(2/3)·α2 / (β2·ε̂p2))
        const double arg2 = std::sqrt(2.0 / 3.0) * alpha2 / (beta2 * eps_p2);
        const double m2 = 1.0 / std::log(std::max(arg2, 1.001));

        const double arg3 = 1.15 / std::sqrt(2.0) * alpha3 / (beta3 * eps_p3);
        const double m3 = 1.0 / std::log(std::max(arg3, 1.001));

        // c2 = (β2·ε̂p2)·m2^(1/m2),  c3 = (β3·ε̂p3)·m3^(1/m3)
        const double c2 = (beta2 * eps_p2) * std::pow(m2, 1.0 / m2);
        const double c3 = (beta3 * eps_p3) * std::pow(m3, 1.0 / m3);

        return {m2, c2, m3, c3};
    }

    /// Yield functions and failure curves of the three surfaces.
    ///
    /// The curves of [Ko-Bathe2026_NewConcreteMaterialModel]:
    ///   fp₁ = cp1·(ê_p1/a)^(−s)·ê_p1 (hydrostatic, increasing),
    ///   fp₂ = cp2·exp(−(ê_p2/c₂)^m₂)·ê_p2 (uniaxial, with a peak),
    ///   fp₃ = cp3·exp(−(ê_p3/c₃)^m₃)·ê_p3 (biaxial, with a peak),
    ///   f_j = ee_j − f'c·fp_j.
    /// The evaluation does not call this helper; plastic_correction uses fc_fp1, fc_fp2 and
    /// fc_fp3, which compute the same curves.
    ///
    /// \param ee1 Hydrostatic elastic compression coordinate [-].
    /// \param ee2 Uniaxial elastic compression coordinate [-].
    /// \param ee3 Biaxial elastic compression coordinate [-].
    /// \param ep1 ê_p1 [-].
    /// \param ep2 ê_p2 [-].
    /// \param ep3 ê_p3 [-].
    /// \return f_j and fp_j.
    [[nodiscard]] YieldValues yield_functions(double ee1, double ee2, double ee3,
                                               double ep1, double ep2, double ep3) const
    {
        const double fc = params_.fc;
        constexpr double a = KoBatheParameters::hydro_a;
        constexpr double s = KoBatheParameters::hydro_s;

        auto fcc = failure_coefficients(ep1);

        // Hydrostatic curve, written as cp1·(1 + (ê_p1 − a)/a)^(−s)·ê_p1.
        double fp1 = 0.0;
        if (ep1 > 0.0) {
            const double tep1 = ep1 - a;
            fp1 = KoBatheParameters::cp1 * std::pow(1.0 + tep1 / a, -s) * ep1;
        }

        // Uniaxial curve.
        double fp2 = 0.0;
        if (ep2 > atol) {
            const double r2 = ep2 / fcc.c2;
            fp2 = KoBatheParameters::cp2 * std::exp(-std::pow(r2, fcc.m2)) * ep2;
        }

        // Biaxial curve.
        double fp3 = 0.0;
        if (ep3 > atol) {
            const double r3 = ep3 / fcc.c3;
            fp3 = KoBatheParameters::cp3 * std::exp(-std::pow(r3, fcc.m3)) * ep3;
        }

        const double f1 = ee1 - fc * fp1;
        const double f2 = ee2 - fc * fp2;
        const double f3 = ee3 - fc * fp3;

        return {f1, f2, f3, fp1, fp2, fp3};
    }

    /// In-plane principal strains and the direction of the major one.
    struct PrincipalDecomp {
        double eps1;     ///< ε₁, major principal strain (algebraically larger) [-].
        double eps2;     ///< ε₂ ≤ ε₁, minor principal strain [-].
        double angle;    ///< Angle from the x axis to the direction of ε₁ [rad].
    };

    /// Principal strains of a plane Voigt strain and the angle of the major direction.
    ///
    /// ε₁,₂ = (ε_xx + ε_yy)/2 ± R with R = √(¼(ε_xx − ε_yy)² + ¼γ_xy²), and the angle
    /// ½·atan2(γ_xy, ε_xx − ε_yy), set to 0 when R ≤ atol.
    ///
    /// \param strain_voigt Strain (ε_xx, ε_yy, γ_xy) with γ_xy = 2ε_xy [-].
    /// \return ε₁, ε₂ [-] and the angle [rad].
    [[nodiscard]] static PrincipalDecomp principal_strains(
        const Eigen::Vector3d& strain_voigt)
    {
        // Voigt: (εxx, εyy, γxy)  where γxy = 2·εxy
        const double exx = strain_voigt[0];
        const double eyy = strain_voigt[1];
        const double gxy = strain_voigt[2];

        const double avg = 0.5 * (exx + eyy);
        const double R = std::sqrt(0.25 * (exx - eyy) * (exx - eyy) + 0.25 * gxy * gxy);

        const double eps1 = avg + R;
        const double eps2 = avg - R;

        double angle = 0.0;
        if (R > atol) {
            angle = 0.5 * std::atan2(gxy, exx - eyy);
        }

        return {eps1, eps2, angle};
    }

    /// Voigt transformation T of plane stresses to axes rotated by an angle.
    ///
    /// σ' = T·σ for stresses, ε' = T⁻ᵀ·ε for engineering strains, and D' = T·D·Tᵀ for a
    /// matrix that maps strains to stresses. The first local axis is the direction at the angle.
    ///
    /// \param angle Angle from the x axis to the first local axis [rad].
    /// \return T [-].
    [[nodiscard]] static tangent_type rotation_matrix(double angle) {
        const double c = std::cos(angle);
        const double s = std::sin(angle);
        const double c2 = c * c;
        const double s2 = s * s;
        const double cs = c * s;

        tangent_type T;
        T << c2,     s2,     2.0 * cs,
             s2,     c2,    -2.0 * cs,
            -cs,     cs,     c2 - s2;
        return T;
    }

    /// Reduces a plane-stress matrix across each crack of the state.
    ///
    /// Crack model of [Ko-Bathe2026_NewConcreteMaterialModel]. For each crack, in the frame of
    /// its normal n (D' = T·D·Tᵀ with rotation_matrix), the normal stiffness becomes D'_nn for a
    /// closed crack (full re-contact), C_TS for an open crack with ε_TP ≤ e_nn ≤ ε_TU and
    /// C_TS > atol, and η_N·D'_nn otherwise. The couplings of
    /// the normal component with the other two are removed and the shear stiffness becomes
    /// η_S·D'_ss, with η_N = 10⁻⁴ and η_S = 0.1. The matrix is rotated back with T⁻¹ before
    /// the next crack is applied.
    ///
    /// Deviation from [Ko-Bathe2026_NewConcreteMaterialModel]: the evaluation multiplies the
    /// whole normal elastic strain by this matrix, so inside the band σ_nn = C_TS·e_nn rises with
    /// the opening instead of descending from f_t to zero, and the stress drops when the crack
    /// leaves the band. The 3D law offers the descending envelope (Softening::damage_secant).
    ///
    /// \param C_intact Plane-stress matrix before the cracks [F/L²].
    /// \param st       State that supplies the cracks and their strains.
    /// \return The cracked matrix [F/L²].
    [[nodiscard]] tangent_type cracked_tangent(
        const tangent_type& C_intact,
        const KoBatheState& st) const
    {
        if (st.num_cracks == 0) return C_intact;

        tangent_type C = C_intact;

        for (int ic = 0; ic < st.num_cracks; ++ic) {
            const auto& n = st.crack_normals[ic];
            const double angle = std::atan2(n[1], n[0]);

            // Rotation to the crack frame, first axis along n.
            tangent_type T = rotation_matrix(angle);
            tangent_type Tinv = T.inverse();

            // C_local = T · C · T^T
            tangent_type C_local = T * C * T.transpose();

            // Normal stiffness across the crack.
            double Enn = 0.0;

            const auto ts = params_.tension_softening();
            if (st.crack_closed[ic]) {
                // Closed crack: full normal stiffness.
                Enn = C_local(0, 0);
            } else if (st.crack_strain[ic] >= ts.eps_tp
                    && st.crack_strain[ic] <= ts.eps_tu
                    && std::abs(ts.Cts) > atol) {
                // Open crack inside the softening band.
                Enn = ts.Cts;
            } else {
                // Open crack before ε_TP or beyond ε_TU: retained fraction η_N.
                Enn = KoBatheParameters::eta_N * C_local(0, 0);
            }

            // Retained shear stiffness η_S·D'_ss.
            const double G_reduced = KoBatheParameters::eta_S * C_local(2, 2);

            C_local(0, 0) = Enn;
            C_local(0, 1) = 0.0;
            C_local(0, 2) = 0.0;
            C_local(1, 0) = 0.0;
            C_local(2, 0) = 0.0;
            C_local(2, 2) = G_reduced;

            // Rotation back to x–y, C = T⁻¹·C_local·T⁻ᵀ.
            C = Tinv * C_local * Tinv.transpose();
        }

        return C;
    }


    /// Result of the plastic correction.
    struct PlasticResult {
        Eigen::Vector3d eps_plastic;          ///< ε^p after the correction, Voigt order [-].
        double ep1{0.0}, ep2{0.0}, ep3{0.0};  ///< ê_p1, ê_p2, ê_p3 after the correction [-].
        bool plastic_active{false};           ///< Whether some multiplier reached atol.
        bool converged{true};                 ///< Whether the uniaxial and biaxial returns met tol.
    };

    /// Slope of the uniaxial failure curve, d(f'c·fp₂)/dê_p2.
    ///
    /// f'c·cp2·exp(−r^m₂)·(1 − m₂·r^m₂) with r = ê_p2/c₂, and f'c·cp2 for ê_p2 < atol.
    ///
    /// \param ep2 ê_p2 [-].
    /// \param fcc Shape coefficients.
    /// \return The slope [F/L²] in MPa.
    [[nodiscard]] double dfp2_dep(double ep2, const FailureCurveCoeffs& fcc) const {
        if (ep2 < atol) return params_.fc * KoBatheParameters::cp2;
        const double r = ep2 / fcc.c2;
        const double rm = std::pow(r, fcc.m2);
        const double expr = std::exp(-rm);
        return params_.fc * KoBatheParameters::cp2 * expr * (1.0 - fcc.m2 * rm);
    }

    /// Slope of the biaxial failure curve, d(f'c·fp₃)/dê_p3 (as dfp2_dep with m₃, c₃, cp3).
    ///
    /// \param ep3 ê_p3 [-].
    /// \param fcc Shape coefficients.
    /// \return The slope [F/L²] in MPa.
    [[nodiscard]] double dfp3_dep(double ep3, const FailureCurveCoeffs& fcc) const {
        if (ep3 < atol) return params_.fc * KoBatheParameters::cp3;
        const double r = ep3 / fcc.c3;
        const double rm = std::pow(r, fcc.m3);
        const double expr = std::exp(-rm);
        return params_.fc * KoBatheParameters::cp3 * expr * (1.0 - fcc.m3 * rm);
    }

    /// Hydrostatic failure curve f'c·fp₁(ê_p1) = f'c·cp1·(ê_p1/a)^(−s)·ê_p1; zero for ê_p1 ≤ 0.
    ///
    /// \param ep1 ê_p1 [-].
    /// \return f'c·fp₁ [F/L²] in MPa.
    [[nodiscard]] double fc_fp1(double ep1) const {
        if (ep1 <= 0.0) return 0.0;
        constexpr double a = KoBatheParameters::hydro_a;
        constexpr double s = KoBatheParameters::hydro_s;
        return params_.fc * KoBatheParameters::cp1 * std::pow(ep1 / a, -s) * ep1;
    }

    /// Uniaxial failure curve f'c·fp₂(ê_p2) = f'c·cp2·exp(−(ê_p2/c₂)^m₂)·ê_p2.
    ///
    /// Zero for ê_p2 < atol.
    ///
    /// \param ep2 ê_p2 [-].
    /// \param fcc Shape coefficients.
    /// \return f'c·fp₂ [F/L²] in MPa.
    [[nodiscard]] double fc_fp2(double ep2, const FailureCurveCoeffs& fcc) const {
        if (ep2 < atol) return 0.0;
        const double r = ep2 / fcc.c2;
        return params_.fc * KoBatheParameters::cp2 * std::exp(-std::pow(r, fcc.m2)) * ep2;
    }

    /// Biaxial failure curve f'c·fp₃(ê_p3) = f'c·cp3·exp(−(ê_p3/c₃)^m₃)·ê_p3.
    ///
    /// Zero for ê_p3 < atol.
    ///
    /// \param ep3 ê_p3 [-].
    /// \param fcc Shape coefficients.
    /// \return f'c·fp₃ [F/L²] in MPa.
    [[nodiscard]] double fc_fp3(double ep3, const FailureCurveCoeffs& fcc) const {
        if (ep3 < atol) return 0.0;
        const double r = ep3 / fcc.c3;
        return params_.fc * KoBatheParameters::cp3 * std::exp(-std::pow(r, fcc.m3)) * ep3;
    }

    /// Plastic correction of the plane-stress law: return to the three surfaces
    /// [Ko-Bathe2026_NewConcreteMaterialModel].
    ///
    /// The principal elastic strains give the coordinates ee1 = (D₁ + D₂)/√3 (hydrostatic),
    /// ee2 = D₂ − D₁ (uniaxial) and ee3 = (D₁ + D₂)/2 (biaxial). Each surface with
    /// f_j = ee_j − f'c·fp_j > atol is returned on its own: hydrostatic_multiplier gives Δλ₁, the
    /// shape coefficients are re-evaluated at ê_p1 + √(2/3)·Δλ₁, and surface_multiplier gives
    /// Δλ₂ and Δλ₃. Each ê_pj grows by √(2/3)·Δλ_j. The principal plastic strain increments
    /// Δε^p₁ = −½(√3·Δλ₁ − Δλ₂) and Δε^p₂ = −½(√3·Δλ₁ + Δλ₂) lower ee1 by Δλ₁ and ee2 by Δλ₂;
    /// they are rotated back to x–y. Δλ₃ hardens ê_p3 without adding plastic strain.
    ///
    /// Deviation from [Ko-Bathe2026_NewConcreteMaterialModel]: plane stress has no third
    /// principal strain, so ee3 = (D₁ + D₂)/2 stands in for the biaxial coordinate.
    ///
    /// \param eps_elastic     ε^e = ε − ε^p before the correction, Voigt order [-].
    /// \param eps_plastic_old ε^p before the correction [-].
    /// \param st_in           State that supplies ê_p1, ê_p2, ê_p3.
    /// \return The corrected plastic strains and the flags.
    [[nodiscard]] PlasticResult plastic_correction(
        const Eigen::Vector3d& eps_elastic,
        const Eigen::Vector3d& eps_plastic_old,
        const KoBatheState& st_in) const
    {
        auto pd = principal_strains(eps_elastic);
        auto cc = compression_coords(pd.eps1, pd.eps2);

        double ep1 = st_in.ep1;
        double ep2 = st_in.ep2;
        double ep3 = st_in.ep3;

        // Elastic compression coordinates of the three surfaces.
        const double ee1 = cc.e2 / std::sqrt(3.0);  // hydrostatic, (D1 + D2)/√3
        const double ee2 = cc.e1;                     // uniaxial, D2 − D1
        const double ee3 = cc.e2 * 0.5;              // biaxial stand-in, (D1 + D2)/2

        auto fcc = failure_coefficients(ep1);

        // Yield functions f_j = ee_j − f'c·fp_j(ê_pj).
        double f1 = ee1 - fc_fp1(ep1);
        double f2 = ee2 - fc_fp2(ep2, fcc);
        double f3 = ee3 - fc_fp3(ep3, fcc);

        if (f1 <= atol && f2 <= atol && f3 <= atol) {
            return {eps_plastic_old, ep1, ep2, ep3, false};
        }

        // One scalar return per active surface:
        // ee_j − Δλ_j − f'c·fp_j(ê_pj + √(2/3)·Δλ_j) = 0 for Δλ_j ≥ 0.
        constexpr int max_iter = 50;
        constexpr double sq23 = 0.816496580927726;  // √(2/3)

        double dlam1 = 0.0, dlam2 = 0.0, dlam3 = 0.0;

        // Surface 1: hydrostatic
        if (f1 > atol) {
            dlam1 = hydrostatic_multiplier(ee1, ep1, params_.fc, atol, max_iter);
        }

        // Shape coefficients of the other two surfaces at the corrected ê_p1.
        const double ep1_new = ep1 + sq23 * dlam1;
        fcc = failure_coefficients(ep1_new);

        bool converged = true;

        // Surface 2: uniaxial
        if (f2 > atol) {
            const auto uniaxial = surface_multiplier(
                ee2, ep2,
                [&](double ep) { return fc_fp2(ep, fcc); },
                [&](double ep) { return dfp2_dep(ep, fcc); },
                atol, max_iter);
            dlam2 = uniaxial.dlam;
            converged = converged && uniaxial.converged;
        }

        // Surface 3: biaxial
        if (f3 > atol) {
            const auto biaxial = surface_multiplier(
                ee3, ep3,
                [&](double ep) { return fc_fp3(ep, fcc); },
                [&](double ep) { return dfp3_dep(ep, fcc); },
                atol, max_iter);
            dlam3 = biaxial.dlam;
            converged = converged && biaxial.converged;
        }

        if (dlam1 < atol && dlam2 < atol && dlam3 < atol) {
            return {eps_plastic_old, ep1, ep2, ep3, false, converged};
        }

        // Effective plastic strains.
        ep1 += sq23 * dlam1;
        ep2 += sq23 * dlam2;
        ep3 += sq23 * dlam3;

        // Principal plastic strain increments, then rotation to x–y with engineering shear.
        const double deps_vol = dlam1 * std::sqrt(3.0);
        const double deps_dev = dlam2;

        const double deps_p1 = -0.5 * (deps_vol - deps_dev);
        const double deps_p2 = -0.5 * (deps_vol + deps_dev);

        const double c = std::cos(pd.angle);
        const double s = std::sin(pd.angle);
        const double c2 = c * c;
        const double s2 = s * s;
        const double cs = c * s;

        Eigen::Vector3d deps_p_global;
        deps_p_global[0] = deps_p1 * c2 + deps_p2 * s2;
        deps_p_global[1] = deps_p1 * s2 + deps_p2 * c2;
        deps_p_global[2] = 2.0 * (deps_p1 - deps_p2) * cs;

        return {eps_plastic_old + deps_p_global, ep1, ep2, ep3, true, converged};
    }

    /// Stress, tangent and state of one evaluation.
    struct EvalResult {
        Eigen::Vector3d stress;                  ///< σ, Voigt order [F/L²] in MPa.
        tangent_type        tangent;             ///< D = ∂σ/∂ε as described at evaluate [F/L²].
        KoBatheState     state_new;              ///< History after the evaluation.
        bool            plastic_return_converged{true};  ///< Whether the plastic return converged.
    };

    /// Full evaluation of the plane-stress law at a total strain from a given state
    /// [Ko-Bathe2026_NewConcreteMaterialModel].
    ///
    ///  1. ε^e = ε − ε^p.
    ///  2. Secant stress σ = D_s(K_s, G_s)·ε^e − σ_id·(1, 1, 0), moduli of the stored peaks.
    ///  3. The peaks advance to the octahedral invariants of that stress, and the secant stress is
    ///     recomputed with the moduli of the advanced peaks.
    ///  4. A crack forms when σ₁ > atol, fewer than two cracks exist and crack_function > 0: the
    ///     first normal to the major principal stress, the second orthogonal to the first.
    ///  5. Each crack updates e_nn, its maximum and its closed flag, and the stress passes through
    ///     the cracked secant matrix.
    ///  6. plastic_correction; after plastic flow the stress is recomputed with the corrected ε^p.
    /// The tangent is the cracked matrix of the tangent moduli K_c, G_c when an octahedral peak
    /// advances or plastic flow occurs. Otherwise it is the cracked secant matrix, which is then
    /// the derivative of the stress within one crack branch. A crack formed here lives in the
    /// returned state only; commit keeps it.
    ///
    /// \param eps_total ε, total strain, Voigt order [-].
    /// \param state     History at the start of the evaluation; not modified.
    /// \return Stress, tangent, advanced state and the convergence flag of the plastic return.
    [[nodiscard]] EvalResult evaluate(
        const Eigen::Vector3d& eps_total,
        const KoBatheState& state) const
    {
        KoBatheState st = state;

        // Elastic strain.
        Eigen::Vector3d eps_elastic = eps_total - st.eps_plastic;

        // Principal decomposition, not used by the steps below.
        [[maybe_unused]] auto pd = principal_strains(eps_elastic);

        // Fracturing moduli of the stored peaks.
        auto fm = params_.fracture_moduli(st.sigma_o_peak, st.tau_o_peak);

        // Secant stress with the confinement stress σ_id on the in-plane normal components.
        tangent_type Cc_sec = plane_stress_tangent(fm.Ks, fm.Gs);
        Eigen::Vector3d sigma = Cc_sec * eps_elastic;
        sigma[0] -= fm.sigma_id;
        sigma[1] -= fm.sigma_id;

        // Octahedral peaks advanced by the secant stress.
        auto oct = octahedral(sigma);
        st.sigma_o_peak = std::min(st.sigma_o_peak, oct.sigma_o);
        st.tau_o_peak   = std::max(st.tau_o_peak,   oct.tau_o);

        // Secant stress with the moduli of the advanced peaks.
        fm = params_.fracture_moduli(st.sigma_o_peak, st.tau_o_peak);
        Cc_sec = plane_stress_tangent(fm.Ks, fm.Gs);
        sigma = Cc_sec * eps_elastic;
        sigma[0] -= fm.sigma_id;
        sigma[1] -= fm.sigma_id;

        // Tangent moduli. An evaluation that advances an octahedral peak moves K_s, G_s and
        // σ_id with the stress, and the tangent uses K_c, G_c. An evaluation that advances
        // neither keeps them at their history values, and the secant replaces the tangent
        // after the plastic correction.
        const bool fracture_loading = st.sigma_o_peak < state.sigma_o_peak
                                   || st.tau_o_peak   > state.tau_o_peak;
        tangent_type Cc_tan = plane_stress_tangent(fm.Kc, fm.Gc);

        // Crack formation from the secant stress of the advanced peaks.
        auto oct2 = octahedral(sigma);

        {
            const double sxx_c = sigma[0], syy_c = sigma[1], sxy_c = sigma[2];
            const double s_avg_c = 0.5 * (sxx_c + syy_c);
            const double R_c = std::sqrt(0.25 * (sxx_c - syy_c) * (sxx_c - syy_c)
                                       + sxy_c * sxy_c);
            const double s1_max = s_avg_c + R_c;

            if (st.num_cracks < 2 && s1_max > atol) {
                double g = params_.crack_function(oct2.sigma_o, oct2.tau_o, oct2.cos3theta);
                if (g > 0.0) {
                    // Normal along the major principal stress; a second crack takes the
                    // normal of the first rotated by 90°.
                    double theta_p = 0.5 * std::atan2(2.0 * sxy_c, sxx_c - syy_c);

                    Eigen::Vector2d normal;
                    normal[0] = std::cos(theta_p);
                    normal[1] = std::sin(theta_p);

                    if (st.num_cracks == 1) {
                        const auto& n1 = st.crack_normals[0];
                        normal[0] = -n1[1];
                        normal[1] =  n1[0];
                    }

                    st.crack_normals[st.num_cracks] = normal;
                    st.num_cracks++;
                }
            }
        }

        // Crack strains e_nn = n·ε^e·n (γ_xy carries the factor 2), maxima and closed flags.
        for (int ic = 0; ic < st.num_cracks; ++ic) {
            const auto& n = st.crack_normals[ic];
            double e_nn = eps_elastic[0] * n[0] * n[0]
                        + eps_elastic[1] * n[1] * n[1]
                        + eps_elastic[2] * n[0] * n[1];

            st.crack_strain[ic] = e_nn;
            st.crack_strain_max[ic] = std::max(st.crack_strain_max[ic], e_nn);
            st.crack_closed[ic] = (e_nn < 0.0);
        }

        // Cracked tangent and cracked secant stress.
        tangent_type C_tangent = cracked_tangent(Cc_tan, st);

        if (st.num_cracks > 0) {
            tangent_type Cc_sec_cracked = cracked_tangent(Cc_sec, st);
            sigma = Cc_sec_cracked * eps_elastic;
            sigma[0] -= fm.sigma_id;
            sigma[1] -= fm.sigma_id;
        }

        // Plastic correction; after flow the stress is recomputed with the corrected ε^p.
        auto pl = plastic_correction(eps_elastic, st.eps_plastic, st);
        if (pl.plastic_active) {
            st.eps_plastic = pl.eps_plastic;
            st.ep1 = pl.ep1;
            st.ep2 = pl.ep2;
            st.ep3 = pl.ep3;

            eps_elastic = eps_total - st.eps_plastic;
            sigma = Cc_sec * eps_elastic;
            sigma[0] -= fm.sigma_id;
            sigma[1] -= fm.sigma_id;
            if (st.num_cracks > 0) {
                tangent_type Cc_sec_cracked2 = cracked_tangent(Cc_sec, st);
                sigma = Cc_sec_cracked2 * eps_elastic;
                sigma[0] -= fm.sigma_id;
                sigma[1] -= fm.sigma_id;
            }
        }

        // Below both octahedral maxima and without plastic flow, Ks, Gs,
        // sigma_id and the plastic strain stay fixed. Within one crack
        // branch the stress is then the (cracked) secant times the elastic
        // strain minus sigma_id, linear in the strain, and that secant is
        // its derivative.
        if (!fracture_loading && !pl.plastic_active) {
            C_tangent = cracked_tangent(Cc_sec, st);
        }

        st.eps_committed = eps_total;

        return {sigma, C_tangent, st, pl.converged};
    }

    /// Evaluation of a trial state for the global solver.
    ///
    /// commit calls evaluate directly, so a state already accepted is never refused.
    ///
    /// \param eps_total ε, total strain, Voigt order [-].
    /// \param state     History at the start of the evaluation.
    /// \return The result of evaluate.
    /// \throws fall_n::util::DomainError when the plastic return to the uniaxial or the biaxial
    ///         surface did not converge, so that the solver shortens the step instead of using
    ///         that stress.
    [[nodiscard]] EvalResult evaluate_trial_(
        const Eigen::Vector3d& eps_total,
        const KoBatheState& state) const
    {
        auto result = evaluate(eps_total, state);
        if (!result.plastic_return_converged) {
            throw fall_n::util::DomainError(
                "KoBatheConcrete: the plastic return to the uniaxial or "
                "biaxial surface did not converge");
        }
        return result;
    }


public:

    /// Stress at a trial strain from an explicit state; the state is not modified.
    ///
    /// \param strain Total strain ε [-].
    /// \param alpha  History at the start of the step.
    /// \return σ [F/L²] in MPa.
    /// \throws fall_n::util::DomainError when the plastic return did not converge.
    [[nodiscard]] stress_type stress(
        const strain_type& strain,
        const state_type& alpha) const
    {
        auto result = evaluate_trial_(strain.components(), alpha);
        stress_type stress;
        stress.set_components(result.stress);
        return stress;
    }

    /// Tangent at a trial strain from an explicit state (see evaluate for its choice).
    ///
    /// \param strain Total strain ε [-].
    /// \param alpha  History at the start of the step.
    /// \return D [F/L²] in MPa.
    /// \throws fall_n::util::DomainError when the plastic return did not converge.
    [[nodiscard]] tangent_type tangent(
        const strain_type& strain,
        const state_type& alpha) const
    {
        return evaluate_trial_(strain.components(), alpha).tangent;
    }

    /// Advances an explicit state to an accepted strain; never refuses the state.
    ///
    /// \param alpha  History, replaced by the history at `strain`.
    /// \param strain Accepted total strain ε [-].
    void commit(state_type& alpha, const strain_type& strain) const {
        alpha = evaluate(strain.components(), alpha).state_new;
    }

    /// Stress at a trial strain from the owned state.
    ///
    /// \param strain Total strain ε [-].
    /// \return σ [F/L²] in MPa.
    /// \throws fall_n::util::DomainError when the plastic return did not converge.
    [[nodiscard]] stress_type stress(const strain_type& strain) const {
        auto result = evaluate_trial_(strain.components(), state_);
        stress_type stress;
        stress.set_components(result.stress);
        return stress;
    }

    /// Tangent at a trial strain from the owned state.
    ///
    /// \param strain Total strain ε [-].
    /// \return D [F/L²] in MPa.
    /// \throws fall_n::util::DomainError when the plastic return did not converge.
    [[nodiscard]] tangent_type tangent(const strain_type& strain) const {
        return evaluate_trial_(strain.components(), state_).tangent;
    }

    /// Advances the owned state to an accepted strain; never refuses the state.
    ///
    /// \param strain Accepted total strain ε [-].
    void commit(const strain_type& strain) {
        state_ = evaluate(strain.components(), state_).state_new;
    }

    /// Owned state, as the last commit(strain) left it.
    [[nodiscard]] const state_type& state() const {
        return state_;
    }

    /// Coefficients fitted from f'c.
    [[nodiscard]] const KoBatheParameters& parameters() const noexcept {
        return params_;
    }

    /// f'c, compressive strength [F/L²] in MPa.
    [[nodiscard]] double compressive_strength() const noexcept {
        return params_.fc;
    }

    /// Initial Young's modulus E [F/L²] in MPa.
    [[nodiscard]] double young_modulus() const noexcept {
        return params_.E;
    }

    /// Initial Poisson's ratio ν [-].
    [[nodiscard]] double poisson_ratio() const noexcept {
        return params_.nu;
    }

    /// Law with the given coefficients and a virgin state.
    ///
    /// \param params Coefficients, usually KoBatheParameters(f'c, …).
    explicit KoBathePlaneStress(KoBatheParameters params)
        : params_(std::move(params))
    {}

    /// Law from f'c alone, with the default t_p, G_f and l_b of KoBatheParameters.
    ///
    /// \param fc_MPa f'c, compressive strength, positive [F/L²] in MPa.
    explicit KoBathePlaneStress(double fc_MPa)
        : KoBathePlaneStress(KoBatheParameters(fc_MPa))
    {}

    /// Law for f'c = 30 MPa with the default coefficients.
    KoBathePlaneStress() : params_(30.0) {}

    ~KoBathePlaneStress() = default;  ///< Defaulted; the law holds values only.

    /// Copies the coefficients and the owned state.
    KoBathePlaneStress(const KoBathePlaneStress&)               = default;
    /// Moves the coefficients and the owned state.
    KoBathePlaneStress(KoBathePlaneStress&&) noexcept            = default;
    /// Copies the coefficients and the owned state.
    KoBathePlaneStress& operator=(const KoBathePlaneStress&)     = default;
    /// Moves the coefficients and the owned state.
    KoBathePlaneStress& operator=(KoBathePlaneStress&&) noexcept = default;

    /// Prints f'c, the elastic constants, t_p with f_t and the crack count of the owned state.
    ///
    /// \param os Stream to write to.
    /// \param m  Law to describe.
    /// \return `os`.
    friend std::ostream& operator<<(std::ostream& os, const KoBathePlaneStress& m) {
        os << "KoBatheConcrete(f'c = " << m.params_.fc << " MPa)\n"
           << "  Ke = " << m.params_.Ke << " MPa,  Ge = " << m.params_.Ge << " MPa\n"
           << "  E  = " << m.params_.E << " MPa,  ν  = " << m.params_.nu << "\n"
           << "  tp = " << m.params_.tp << "  (ft = " << m.params_.tp * m.params_.fc << " MPa)\n"
           << "  Cracks: " << m.state_.num_cracks << "\n";
        return os;
    }
};

}  // namespace fall_n::mat
