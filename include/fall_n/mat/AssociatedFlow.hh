// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// The associative flow rule mat::AssociatedFlow: the plastic potential is the yield function,
/// so the flow direction is the unit normal of the yield surface
/// [SimoHughes1998_ComputationalInelasticity].

#include <fall_n/mat/YieldCriterion.hh>

namespace fall_n::mat {

/// Associative flow rule: n̂ = yield.gradient(trial), the unit normal of the yield surface.
///
/// With the plastic potential equal to the yield function, the plastic strain rate is normal
/// to the surface; this is the flow of maximum plastic dissipation, and for von Mises it gives
/// a symmetric consistent tangent [SimoHughes1998_ComputationalInelasticity]. The rule has no
/// state and stores no reference to the criterion, which mat::Plasticity passes at each call.
/// FlowRule<AssociatedFlow, N, Y> is checked in Plasticity.hh, where the criterion is known.
///
/// \ingroup plasticity_policies
struct AssociatedFlow {

    /// Unit flow direction n̂ = yield.gradient(trial), tensor Voigt components [-].
    ///
    /// \tparam N       number of Voigt components
    /// \tparam YieldF  models YieldCriterion for N components
    /// \param yield    yield criterion of the law
    /// \param trial    effective trial state
    template <std::size_t N, typename YieldF>
    [[nodiscard]] Eigen::Vector<double, N> direction(const YieldF& yield,
                                                     const ElasticTrial<N>& trial) const
    {
        return yield.gradient(trial);
    }
};

} // namespace fall_n::mat
