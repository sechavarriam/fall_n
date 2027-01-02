// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// The scalar yield function of mat::Plasticity as a policy, separate from the surface
/// geometry (YieldCriterion) and the yield stress (HardeningLaw): the concepts YieldFunction
/// and UnitSlopeYield, and the default mat::EquivalentYield, f = q − σ_y.

#include <concepts>

#include <fall_n/mat/YieldCriterion.hh>

namespace fall_n::mat {

/// Scalar overstress f of a trial state; f ≤ 0 is admissible and f > 0 calls for a return.
///
/// f.value(criterion, trial, hardening, state) returns f [F/L²] from the criterion's
/// equivalent stress and the hardening law's yield stress at state. mat::Plasticity asks for a
/// UnitSlopeYield as well.
///
/// \tparam F  the yield function
/// \tparam N  number of Voigt components
/// \tparam Y  models YieldCriterion for N components
/// \tparam H  models HardeningLaw
template <typename F, std::size_t N, typename Y, typename H>
concept YieldFunction = YieldCriterion<Y, N> && HardeningLaw<H> &&
                        requires(const F& f,
                                 const Y& yield,
                                 const ElasticTrial<N>& trial,
                                 const H& hardening,
                                 const typename H::variables_type& state) {
                            {
                                f.value(yield, trial, hardening, state)
                            } -> std::convertible_to<double>;
                        };

/// Yield function of the form f = q − σ_y + c with c constant, so ∂f/∂q = 1 and ∂f/∂σ_y = −1.
///
/// The closed forms of mat::Plasticity (consistency_modulus, consistent_tangent) take these
/// slopes. A policy declares them with `static constexpr bool has_unit_slopes = true`; the
/// values that value() returns are not checked against the declaration.
///
/// \tparam F  the yield function
template <typename F>
concept UnitSlopeYield = requires { requires F::has_unit_slopes; };

/// Yield function in equivalent-stress form, f = q(trial) − σ_y(state).
///
/// \ingroup plasticity_policies
struct EquivalentYield {
    /// True: ∂f/∂q = 1 and ∂f/∂σ_y = −1 (UnitSlopeYield).
    static constexpr bool has_unit_slopes = true;

    /// Overstress f = q − σ_y [F/L²].
    ///
    /// \param yield      criterion that gives the equivalent stress q
    /// \param trial      effective trial state
    /// \param hardening  hardening law that gives σ_y
    /// \param state      hardening state at which σ_y is evaluated
    template <std::size_t N, typename Criterion, typename Hardening>
    [[nodiscard]] constexpr double value(const Criterion& yield,
                                         const ElasticTrial<N>& trial,
                                         const Hardening& hardening,
                                         const typename Hardening::variables_type& state) const
    {
        return yield.equivalent_stress(trial) - hardening.yield_stress(state);
    }
};

} // namespace fall_n::mat
