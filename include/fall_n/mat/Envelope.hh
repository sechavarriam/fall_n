// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// mat::Envelope, the failure criterion with memory that follows another criterion and keeps the
/// largest demand that it ever gave at an accepted increment, with its variables
/// mat::EnvelopeVariables. The envelope is part of the state of the point, so a checkpoint of the
/// points keeps it and restoring the checkpoint brings it back.

#include <algorithm>
#include <string_view>

#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/PointCriterion.hh>
#include <fall_n/mat/archive.hh>

namespace fall_n::mat {

/// Variables of an Envelope: the largest demand accepted so far and the variables of the
/// criterion that it follows.
///
/// \tparam InnerVariables  variables of the followed criterion, Absent when it has none
template <class InnerVariables>
struct EnvelopeVariables {
    /// Largest demand over the accepted increments [-]; 0 for a virgin point.
    double peak{0.0};
    /// Variables of the followed criterion.
    [[no_unique_address]] InnerVariables inner{};

    /// Lists the fields, for the bytes of a checkpoint. See mat::Archivable.
    ///
    /// \param visit  callable that takes every field
    template <class Visitor>
    void each_variable(Visitor&& visit)
        requires Archivable<InnerVariables>
    {
        visit(peak, inner);
    }

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const EnvelopeVariables&) const = default;
};

/// The envelope of a criterion: the largest demand that it gave at an accepted increment.
///
/// Its demand never decreases. It advances the criterion it follows at each accepted increment,
/// with the variables of that criterion when it has any, and keeps the larger of its demand and
/// the envelope so far. A trial evaluation does not reach it, so a discarded step leaves no
/// trace, and a copy of the points carries the envelope along.
///
/// \code
/// const auto bars = steel.with(mat::Envelope{mat::StrainLimit{.tension = 2.1e-3,
///                                                             .compression = 2.1e-3}});
/// \endcode
///
/// \tparam Inner  the criterion to follow, a PointCriterion
template <PointCriterion Inner>
struct Envelope {
    /// Constitutive space of the points it follows.
    using space_type = typename Inner::space_type;
    /// The envelope and the variables of the followed criterion.
    using variables_type = EnvelopeVariables<VariablesOf<Inner>>;

    /// The criterion that it follows.
    Inner inner;

    /// Name of the followed criterion, empty when it declares none.
    [[nodiscard]] std::string_view name() const { return criterion_name(inner); }

    /// Advances the followed criterion and the envelope. See mat::PointCriterion.
    ///
    /// \param in   the accepted increment and the committed variables
    /// \param out  the envelope as the demand, and the next variables
    void advance(const CriterionInput<Envelope>& in, CriterionOutput<Envelope>& out) const
    {
        double demand = 0.0;
        VariablesOf<Inner> next{};
        CriterionOutput<Inner> followed{demand, next};
        inner.advance(
            CriterionInput<Inner>{in.strain, in.stress, in.law_variables, in.variables.inner},
            followed);
        out.variables.inner = next;
        out.variables.peak = std::max(in.variables.peak, demand);
        out.demand = out.variables.peak;
    }
};

} // namespace fall_n::mat
