#ifndef FN_YIELD_FUNCTION_HH
#define FN_YIELD_FUNCTION_HH

/// \file
/// The scalar yield function of mat::Plasticity as a policy, separate from the surface
/// geometry (YieldCriterion) and the yield stress (HardeningLaw): the concept YieldFunction
/// and its default mat::EquivalentYield, f = q − σ_y.

#include "PlasticityConcepts.hh"

namespace fall_n::mat {

/// Scalar overstress f of a trial state; f ≤ 0 is admissible and f > 0 calls for a return.
///
/// f.value(criterion, trial, hardening, state) returns f [F/L²] from the criterion's
/// equivalent stress and the hardening law's yield stress at state. Known limitation: the
/// closed forms of mat::Plasticity (consistency_modulus, consistent_tangent) assume
/// f = q − σ_y, so with another yield function the closed-form multiplier, the analytic
/// consistency Jacobian and the tangent do not match f (not checked).
///
/// \tparam F  the yield function
/// \tparam N  number of Voigt components
/// \tparam Y  models YieldCriterion for N components
/// \tparam H  models HardeningLaw
template <typename F, std::size_t N, typename Y, typename H>
concept YieldFunction =
    YieldCriterion<Y, N> &&
    HardeningLaw<H> &&
    requires(const F& f,
             const Y& yield,
             const ElasticTrial<N>& trial,
             const H& hardening,
             const typename H::state_type& state)
{
    { f.value(yield, trial, hardening, state) } -> std::convertible_to<double>;
};


/// Yield function in equivalent-stress form, f = q(trial) − σ_y(state).
struct EquivalentYield {
    /// Overstress f = q − σ_y [F/L²].
    ///
    /// \param yield      criterion that gives the equivalent stress q
    /// \param trial      effective trial state
    /// \param hardening  hardening law that gives σ_y
    /// \param state      hardening state at which σ_y is evaluated
    template <std::size_t N, typename YieldCriterionT, typename HardeningT>
    [[nodiscard]] constexpr double value(
        const YieldCriterionT& yield,
        const ElasticTrial<N>& trial,
        const HardeningT& hardening,
        const typename HardeningT::state_type& state) const
    {
        return yield.equivalent_stress(trial) - hardening.yield_stress(state);
    }
};

}  // namespace fall_n::mat

#endif // FN_YIELD_FUNCTION_HH
