// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Elastic moduli of concrete and of nonprestressed reinforcing steel, as given by
/// ACI 318-19 [ACI318_2019] and by the Colombian code NSR-10, Title C [NSR10_2010].
///
/// Every strength and modulus is in MPa and every unit mass in kg/m³: the expressions are
/// empirical and hold only in these units. Each function checks its arguments, so a
/// strength passed where a unit mass is expected (or the reverse) throws instead of
/// returning a plausible number.

#include <array>
#include <cmath>
#include <string>
#include <string_view>

#include <fall_n/Error.hh>
#include <fall_n/util/Label.hh>

namespace fall_n::rc {

/// Geological origin of the coarse aggregate. It selects the coefficient of the NSR-10
/// correlations for the elastic modulus of concrete (commentary CR8.5.1 of
/// [NSR10_2010]).
///
/// The correlations come from Colombian test series run at Pontificia Universidad
/// Javeriana. They carry a bias for the in-place strength being higher than the nominal
/// f'c used in the expression.
enum class Aggregate {
    igneous,     ///< E_c = 5500 √f'c, or w_c^1.5 · 0.047 √f'c
    metamorphic, ///< E_c = 4700 √f'c, or w_c^1.5 · 0.041 √f'c
    sedimentary, ///< E_c = 3600 √f'c, or w_c^1.5 · 0.031 √f'c
    unspecified  ///< mean of all series, any aggregate: 3900 √f'c, or w_c^1.5 · 0.034 √f'c
};

/// Label table of Aggregate, found by argument-dependent lookup (see util::Label).
///
/// The texts are the enumerator names.
[[nodiscard]] constexpr std::array<fall_n::util::Label<Aggregate>, 4> labels(Aggregate) noexcept
{
    using enum Aggregate;
    return {{{igneous, "igneous"},
             {metamorphic, "metamorphic"},
             {sedimentary, "sedimentary"},
             {unspecified, "unspecified"}}};
}
static_assert(fall_n::util::is_complete(labels(Aggregate{})));

/// Modulus of elasticity of nonprestressed reinforcing steel, E_s = 200 000 MPa
/// ([ACI318_2019, §20.2.2.2]; [NSR10_2010, C.8.5.2]).
inline constexpr double bar_modulus_MPa = 200'000.0;

namespace detail {

/// Throws a fall_n::Error of kind input unless f'c is positive and finite. `who` names the
/// caller in the message.
inline void check_strength(double fc_MPa, std::string_view who)
{
    if (!(fc_MPa > 0.0) || !std::isfinite(fc_MPa))
        throw Error{ErrorKind::input, std::string{who} +
                                          ": f'c must be positive and finite, in MPa; got " +
                                          std::to_string(fc_MPa)};
}

/// Throws a fall_n::Error of kind input unless the unit mass w_c lies in [lo, hi] kg/m³, the
/// range of the expression.
inline void check_unit_mass(double wc_kg_m3, double lo, double hi, std::string_view who)
{
    if (!(wc_kg_m3 >= lo && wc_kg_m3 <= hi))
        throw Error{ErrorKind::input, std::string{who} + ": unit mass w_c must lie in [" +
                                          std::to_string(lo) + ", " + std::to_string(hi) +
                                          "] kg/m^3; got " + std::to_string(wc_kg_m3)};
}

/// Coefficients of the NSR-10 commentary CR8.5.1 for one aggregate origin: `k` multiplies
/// √f'c, and `k_w` multiplies w_c^1.5 · √f'c.
struct NsrCoefficients {
    double k;   ///< coefficient of √f'c [MPa^½], E_c = k √f'c
    double k_w; ///< coefficient of w_c^1.5 √f'c, E_c = k_w w_c^1.5 √f'c, for w_c in kg/m³
};

/// Coefficients k and k_w of the commentary CR8.5.1 of [NSR10_2010] for one aggregate origin.
[[nodiscard]] constexpr NsrCoefficients nsr10_coefficients(Aggregate aggregate) noexcept
{
    switch (aggregate) {
    case Aggregate::igneous:
        return {5500.0, 0.047};
    case Aggregate::metamorphic:
        return {4700.0, 0.041};
    case Aggregate::sedimentary:
        return {3600.0, 0.031};
    case Aggregate::unspecified:
        return {3900.0, 0.034};
    }
    return {3900.0, 0.034}; // unreachable: every enumerator is handled above
}

} // namespace detail

/// Elastic modulus of normal-density concrete, E_c = 4700 √f'c [MPa].
///
/// This is the expression of [ACI318_2019, §19.2.2.1(b)], which [NSR10_2010, C.8.5.1]
/// adopts for normal-density concrete. E_c is the slope of the secant from zero stress to
/// 0.45 f'c, and measured values typically range from 80 to 120 percent of it
/// (commentary CR8.5.1 of [NSR10_2010]).
///
/// \param fc_MPa  specified compressive strength f'c [MPa], positive
/// \return E_c [MPa]
/// \throws fall_n::Error of kind input if fc_MPa is not positive and finite
[[nodiscard]] inline double aci_modulus(double fc_MPa)
{
    detail::check_strength(fc_MPa, "fall_n::rc::aci_modulus");
    return 4700.0 * std::sqrt(fc_MPa);
}

/// Elastic modulus of concrete of unit mass w_c, E_c = w_c^1.5 · 0.043 √f'c [MPa].
///
/// This is the expression of [ACI318_2019, §19.2.2.1(a)] and of [NSR10_2010, C.8.5.1],
/// valid for 1440 ≤ w_c ≤ 2560 kg/m³. It covers lightweight and normal-density concrete.
///
/// \param fc_MPa    specified compressive strength f'c [MPa], positive
/// \param wc_kg_m3  unit mass of the concrete w_c [kg/m³], in [1440, 2560]
/// \return E_c [MPa]
/// \throws fall_n::Error of kind input if an argument is outside its range
[[nodiscard]] inline double aci_modulus(double fc_MPa, double wc_kg_m3)
{
    detail::check_strength(fc_MPa, "fall_n::rc::aci_modulus");
    detail::check_unit_mass(wc_kg_m3, 1440.0, 2560.0, "fall_n::rc::aci_modulus");
    return wc_kg_m3 * std::sqrt(wc_kg_m3) * 0.043 * std::sqrt(fc_MPa);
}

/// Elastic modulus of concrete made with Colombian aggregate, E_c = k √f'c [MPa], from
/// the national correlations of the commentary CR8.5.1 of [NSR10_2010].
///
/// k is 5500 (igneous), 4700 (metamorphic), 3600 (sedimentary) or 3900 (mean of all
/// series, `Aggregate::unspecified`). The commentary gives this form for when the unit
/// mass of the concrete is unknown. The metamorphic value equals aci_modulus(fc_MPa).
///
/// \param fc_MPa     specified compressive strength f'c [MPa], positive
/// \param aggregate  geological origin of the coarse aggregate
/// \return E_c [MPa]
/// \throws fall_n::Error of kind input if fc_MPa is not positive and finite
[[nodiscard]] inline double nsr10_modulus(double fc_MPa, Aggregate aggregate)
{
    detail::check_strength(fc_MPa, "fall_n::rc::nsr10_modulus");
    return detail::nsr10_coefficients(aggregate).k * std::sqrt(fc_MPa);
}

/// Elastic modulus of concrete made with Colombian aggregate and of unit mass w_c,
/// E_c = w_c^1.5 · k_w √f'c [MPa], from the commentary CR8.5.1 of [NSR10_2010].
///
/// k_w is 0.047 (igneous), 0.041 (metamorphic), 0.031 (sedimentary) or 0.034 (mean of all
/// series, `Aggregate::unspecified`). The commentary states the correlation for
/// 1440 ≤ w_c ≤ 2460 kg/m³, a narrower range than the 2560 kg/m³ of the code expression
/// in aci_modulus(fc_MPa, wc_kg_m3).
///
/// \param fc_MPa     specified compressive strength f'c [MPa], positive
/// \param wc_kg_m3   unit mass of the concrete w_c [kg/m³], in [1440, 2460]
/// \param aggregate  geological origin of the coarse aggregate
/// \return E_c [MPa]
/// \throws fall_n::Error of kind input if an argument is outside its range
[[nodiscard]] inline double nsr10_modulus(double fc_MPa, double wc_kg_m3, Aggregate aggregate)
{
    detail::check_strength(fc_MPa, "fall_n::rc::nsr10_modulus");
    detail::check_unit_mass(wc_kg_m3, 1440.0, 2460.0, "fall_n::rc::nsr10_modulus");
    return wc_kg_m3 * std::sqrt(wc_kg_m3) * detail::nsr10_coefficients(aggregate).k_w *
           std::sqrt(fc_MPa);
}

} // namespace fall_n::rc
