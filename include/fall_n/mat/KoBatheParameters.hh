// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Coefficients and scalar relations of the Ko–Bathe concrete law
/// [Ko-Bathe2026_NewConcreteMaterialModel]: mat::KoBatheSpec, the input of the fits,
/// mat::KoBatheParameters, fitted from it, with the fracturing moduli, the crack envelope and the
/// tension-softening band, and mat::surface_multiplier, the plastic multiplier of one failure
/// surface. Stresses and moduli are in MPa, as the fits require.

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

#include <fall_n/mat/detail/newton_acceptance.hh>

namespace fall_n::mat {

/// Input of the Ko–Bathe fits: the compressive strength, the tensile ratio and the crack band.
///
/// The fields follow the order of use: f'c, from which every coefficient is fitted, then the
/// tensile ratio t_p, then G_f and l_b, which the tension-softening band reads, for example
/// KoBatheSpec{.fc_MPa = 30.0, .lb_mm = 150.0}. The units are those of the fits.
struct KoBatheSpec {
    /// f'c, compressive strength, positive [F/L²] in MPa; 0 by default, which the caller must
    /// replace.
    double fc_MPa{0.0};
    /// t_p = f_t/f'c, ratio of the tensile to the compressive strength, positive [-]; empty, the
    /// default, selects the automatic ratio clamp(0.3·f'c^(−1/3), 0.05, 0.10). A given ratio is
    /// clamped to [0.01, 0.10].
    std::optional<double> ft_ratio{};
    /// G_f, fracture energy [F/L] in N/mm; 0.06 N/mm by default.
    double Gf_Nmm{0.06};
    /// l_b, length over which the crack band spreads G_f [L] in mm; 100 mm by default. It is the
    /// band of a point whose host gives none: with a source, Material{law, source}, each point
    /// reads its own mat::BandLength.
    double lb_mm{100.0};

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const KoBatheSpec&) const = default;
};

/// Coefficients of the Ko–Bathe law, all derived from the compressive strength f'c.
///
/// The fits of [Ko-Bathe2026_NewConcreteMaterialModel] take f'c in MPa and return moduli in MPa,
/// so every stress of the law is in MPa [F/L²]. G_f in N/mm and l_b in mm keep the strain
/// ε_TU = 2G_f/(f_t·l_b) dimensionless. The constructor computes every coefficient once from a
/// KoBatheSpec; the 3D law and the plane-stress law share them.
struct KoBatheParameters {
    /// Input of the fits, KoBatheSpec.
    using spec_type = KoBatheSpec;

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
    /// a, reference strain of the hydrostatic failure curve fp₁ = cp1·(1 + ê_p1/a)^(−s)·ê_p1 [-].
    static constexpr double hydro_a = 2.5e-5;
    /// s, exponent of the hydrostatic failure curve [-].
    static constexpr double hydro_s = 0.8;

    /// G_f, fracture energy [F/L] in N/mm, KoBatheSpec::Gf_Nmm.
    double Gf;
    /// l_b, length over which the crack band spreads G_f [L] in mm, KoBatheSpec::lb_mm.
    double lb;

    /// η_N = 10⁻⁴, normal stiffness retained across an open crack
    /// [Ko-Bathe2026_NewConcreteMaterialModel] [-].
    static constexpr double eta_N = 0.0001;
    /// η_S = 0.1, shear stiffness retained across an open crack
    /// [Ko-Bathe2026_NewConcreteMaterialModel] [-].
    static constexpr double eta_S = 0.1;

    /// Computes every coefficient from the input of the fits.
    ///
    /// The fits of A, c, d, m and n switch at f'c = 31.7 MPa; b, k and l use one fit. The
    /// tensile ratio is t_p = clamp(0.3·f'c^(−1/3), 0.05, 0.10) unless the spec gives one. A
    /// given ratio is clamped to [0.01, 0.10]: values below 0.05 give a more brittle response
    /// and serve to match the cracking threshold of another model, such as a fiber section with
    /// a low f_t. Pair them with KoBathe3DOptions::Stabilization::damage_rate_cap.
    ///
    /// \param spec  f'c, the tensile ratio, G_f and l_b, for example {.fc_MPa = 30.0}
    /// \pre spec.fc_MPa > 0 and a given spec.ft_ratio > 0 (not checked)
    explicit KoBatheParameters(const KoBatheSpec& spec)
        : fc(spec.fc_MPa), Gf(spec.Gf_Nmm), lb(spec.lb_mm)
    {
        // Elastic moduli in MPa [Ko-Bathe2026_NewConcreteMaterialModel, App. A].
        Ke = 11000.0 + 3.2 * fc;
        Ge = 9224.0 + 136.0 * fc + 3296e-15 * std::pow(fc, 8.273);

        E = 9.0 * Ke * Ge / (3.0 * Ke + Ge);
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
        if (spec.ft_ratio) {
            tp = std::clamp(*spec.ft_ratio, 0.01, 0.10);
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
            const double ratio_s = std::abs(sigma_o) / fc; // r_σ = −σ_o/f'c
            if (ratio_s <= 2.0) {
                const double p_s = std::pow(ratio_s, b - 1.0);
                Ks = Ke / (1.0 + A * p_s);
                Kc = Ke / (1.0 + A * b * p_s);
            } else {
                // Branch for r_σ > 2, with the tangent frozen at its value at r_σ = 2.
                const double Ab = A * b;
                const double two_bm1 = std::pow(2.0, b - 1.0);
                Ks = Ke / (1.0 + two_bm1 * Ab - std::pow(2.0, b) * (b - 1.0) * A / ratio_s);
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
            sigma_id = k * fc * std::pow(tau_o / fc, n) / (1.0 + l * std::pow(ratio_s, m));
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
        const double ratio = tp - sigma_o / fc; // positive while σ_o < f_t
        if (ratio <= atol)
            return tau_o + (sigma_o - tp * fc);

        const double e = 0.670551 * std::pow(ratio, 0.133);

        // Lode angle θ = acos(cos 3θ)/3.
        const double theta = std::acos(std::clamp(cos3theta, -1.0, 1.0)) / 3.0;
        const double cos_theta = std::cos(theta);

        const double e2 = e * e;
        const double ct2 = cos_theta * cos_theta;
        const double num = 4.0 * (1.0 - e2) * ct2 + (2.0 * e - 1.0) * (2.0 * e - 1.0);
        const double disc = 4.0 * (1.0 - e2) * ct2 + 5.0 * e2 - 4.0 * e;
        const double den =
            2.0 * (1.0 - e2) * cos_theta + (2.0 * e - 1.0) * std::sqrt(std::max(disc, 0.0));
        const double w = (std::abs(den) > atol) ? num / den : 1.0;

        return tau_o - 0.944 * fc / w * std::pow(ratio, 0.724);
    }

    /// Constants of the tension-softening band.
    struct TensionSoftening {
        double eps_tp; ///< ε_TP, strain at the tensile strength [-].
        double eps_tu; ///< ε_TU, strain at the end of the band, where the stress reaches zero [-].
        double ft;     ///< f_t, tensile strength [F/L²] in MPa.
    };

    /// Tension-softening constants of the crack band.
    ///
    /// [Ko-Bathe2026_NewConcreteMaterialModel, Eqs. (22) and (23)]: f_t = t_p·f'c,
    /// ε_TP = f_t/(K_e + 4G_e/3) (the constrained modulus) and ε_TU = 2G_f/(f_t·l_b), so that
    /// the triangle of height f_t and base ε_TU holds G_f/l_b per unit volume
    /// [BazantOh1983_CrackBandConcrete]. The stress across the crack descends from f_t at ε_TP to
    /// zero at ε_TU; Eq. (23) prints the difference ε_TP − ε_TU in the denominator of the stress,
    /// which would make it negative inside the band.
    ///
    /// Where l_b is too large for the band to exist, ε_TU < ε_TP, the strength is lowered to
    /// f_t = √(2G_f·(K_e + 4G_e/3)/l_b), for which ε_TU = ε_TP and the elastic work at cracking is
    /// G_f/l_b [BazantOh1983_CrackBandConcrete].
    ///
    /// \param band  l_b, band length of the point [L] in mm
    /// \return ε_TP, ε_TU and f_t.
    [[nodiscard]] TensionSoftening tension_softening(double band) const
    {
        const double modulus = Ke + 4.0 / 3.0 * Ge;
        const double ft = std::min(tp * fc, std::sqrt(2.0 * Gf * modulus / band));
        return {ft / modulus, 2.0 * Gf / (ft * band), ft};
    }

    /// Tension-softening constants for the band length lb of the parameters, the one of a point
    /// whose host gives none.
    ///
    /// \return ε_TP, ε_TU and f_t.
    [[nodiscard]] TensionSoftening tension_softening() const { return tension_softening(lb); }
};

/// Plastic multiplier of one surface, with its convergence flag.
struct SurfaceMultiplier {
    double dlam{0.0};     ///< Δλ ≥ 0, plastic multiplier of the surface [-].
    bool converged{true}; ///< Whether |g| < tol, or the iterate at the cap stalled on round-off.
};

/// Plastic multiplier Δλ of one surface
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
[[nodiscard]] SurfaceMultiplier surface_multiplier(double ee,
                                                   double ep,
                                                   FailureCurve&& F,
                                                   FailureSlope&& dF,
                                                   double tol = 1.0e-12,
                                                   int max_iter = 50)
{
    constexpr double sq23 = 0.816496580927726;           // √(2/3)
    double lo = 0.0;                                     // g(lo) > 0
    double hi = std::numeric_limits<double>::infinity(); // g(hi) ≤ 0 once known
    double dlam = 0.0;
    // The residual at dlam, the bracket updated with its sign, and the next
    // iterate: the Newton step when it stays inside the bracket, else the
    // midpoint. The size of that move is the correction at dlam.
    const auto next_iterate = [&](double& res, double& correction) {
        const double ep_t = ep + sq23 * dlam;
        res = ee - dlam - F(ep_t);
        if (res > 0.0)
            lo = dlam;
        else
            hi = dlam;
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
        if (std::abs(res) < tol)
            return {dlam, true};
        dlam = next;
    }
    next_iterate(res, correction);
    if (std::abs(res) < tol)
        return {dlam, true};
    return {dlam, is_stalled(std::abs(res), correction, dlam)};
}

} // namespace fall_n::mat
