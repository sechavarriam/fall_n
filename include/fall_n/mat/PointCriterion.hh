// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Failure criteria of a material point, apart from its law. A PointCriterion reads the strain,
/// the stress and the internal variables of an accepted increment and gives a demand, which
/// reaches 1 at the limit. One that accumulates, such as low-cycle fatigue, declares variables of
/// its own. CriterionPoints keeps them next to the points they belong to.

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <functional>
#include <string_view>
#include <utility>
#include <vector>

#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/FieldSink.hh>
#include <fall_n/mat/History.hh>
#include <fall_n/mat/HostPoint.hh>
#include <fall_n/mat/StateStorage.hh>
#include <fall_n/mat/detail/point_reads.hh>

namespace fall_n::mat {

/// What a criterion reads of an accepted increment.
///
/// `variables`, the committed variables of the criterion, is present only when it declares
/// variables_type.
///
/// \tparam Criterion  criterion type
template <class Criterion>
struct CriterionInput : detail::VariablesPart<const VariablesOf<Criterion>> {
    /// Constitutive space of the point.
    using space_type = typename Criterion::space_type;

    /// Accepted strain K_{n+1}.
    const typename space_type::strain_type& strain;
    /// Stress T_{n+1} of the increment.
    const typename space_type::stress_type& stress;
    /// Internal variables α_{n+1} of the law, empty for a law without memory.
    AnyRef law_variables;

    /// Binds the parts. An Absent stands for the variables of a criterion that has none.
    ///
    /// \param k          accepted strain
    /// \param t          stress of the increment
    /// \param alpha      internal variables of the law
    /// \param variables  committed variables of the criterion
    CriterionInput(const typename space_type::strain_type& k,
                   const typename space_type::stress_type& t,
                   AnyRef alpha,
                   const VariablesOf<Criterion>& variables) noexcept
        : detail::VariablesPart<const VariablesOf<Criterion>>{variables},
          strain{k},
          stress{t},
          law_variables{alpha}
    {
    }
};

/// Where a criterion writes the result of an accepted increment.
///
/// `variables`, the next variables of the criterion, is present only when it declares
/// variables_type.
///
/// \tparam Criterion  criterion type
template <class Criterion>
struct CriterionOutput : detail::VariablesPart<VariablesOf<Criterion>> {
    /// Demand of the point: 1 at the limit, less when the state is admissible.
    double& demand;

    /// Binds the parts. An Absent stands for the variables of a criterion that has none.
    ///
    /// \param value      demand to write
    /// \param variables  next variables of the criterion to write
    CriterionOutput(double& value, VariablesOf<Criterion>& variables) noexcept
        : detail::VariablesPart<VariablesOf<Criterion>>{variables}, demand{value}
    {
    }
};

/// A failure criterion of a material point.
///
/// On a const criterion, advance(in, out) reads an accepted increment and writes the demand and,
/// when the criterion declares variables_type, its next variables. It runs once per commit and
/// never in a trial evaluation. A value-initialized variables_type is the undamaged point.
///
/// \tparam Criterion  criterion type, with the space_type of the points it reads
template <class Criterion>
concept PointCriterion =
    requires { typename Criterion::space_type; } &&
    ConstitutiveSpace<typename Criterion::space_type> && std::copy_constructible<Criterion> &&
    InternalVariables<VariablesOf<Criterion>> &&
    requires(const Criterion& criterion,
             const CriterionInput<Criterion>& in,
             CriterionOutput<Criterion>& out) {
        { criterion.advance(in, out) } -> std::same_as<void>;
    };

namespace detail {

/// A criterion that declares its name: a member `name`, data or function without arguments,
/// that reads as text.
template <class Criterion>
concept NamedCriterion = requires(const Criterion& criterion) {
    { std::invoke(&Criterion::name, criterion) } -> std::convertible_to<std::string_view>;
};

} // namespace detail

/// Name that a criterion declares, such as the limit it measures against: its member `name`. It
/// is empty for a criterion without that member. The text belongs to the criterion.
///
/// \param criterion  the criterion
template <PointCriterion Criterion>
[[nodiscard]] std::string_view criterion_name(const Criterion& criterion)
{
    if constexpr (detail::NamedCriterion<Criterion>) {
        return std::invoke(&Criterion::name, criterion);
    } else {
        return {};
    }
}

/// Material points that carry a criterion and give, at each point, its demand and the name of
/// the criterion that gives it.
///
/// \tparam Points  type of the set of points
template <class Points>
concept DemandPoints = requires(const Points& points, std::size_t i) {
    { points.demand(i) } -> std::convertible_to<double>;
    { points.demand_name(i) } -> std::convertible_to<std::string_view>;
};

/// Points of any law with a criterion that follows their accepted increments.
///
/// The response is the one of the points it wraps. A commit accepts the increment and then
/// advances the criterion with its stress. The variables of the criterion are part of each point,
/// so a copy of the points takes them along and restoring the copy brings them back.
///
/// \tparam Points     set of material points, typed or erased
/// \tparam Criterion  the criterion
template <class Points, PointCriterion Criterion>
class CriterionPoints {
public:
    /// Constitutive space of the points.
    using space_type = typename Criterion::space_type;
    /// Strain K.
    using strain_type = typename space_type::strain_type;
    /// Stress T.
    using stress_type = typename space_type::stress_type;
    /// Tangent D.
    using tangent_type = SpaceTangent<space_type>;
    /// Variables of the criterion.
    using variables_type = VariablesOf<Criterion>;
    /// Accepted history of the points and of the criterion, as a value. A mat::History holds it.
    using history_type = detail::CriterionHistory<detail::HistoryOf<Points>, Criterion>;

    /// Follows the points with a criterion.
    ///
    /// \param points     points to wrap
    /// \param criterion  the criterion, the same for all of them
    CriterionPoints(Points points, Criterion criterion)
        : points_{std::move(points)},
          criterion_{std::move(criterion)},
          records_(points_.num_points())
    {
    }

    /// Number of points.
    [[nodiscard]] std::size_t num_points() const { return points_.num_points(); }

    /// Evaluates a trial at point i. See PointBlock::respond.
    LawStatus respond(std::size_t i,
                      const LawCause<space_type>& k,
                      stress_type& stress,
                      tangent_type* tangent = nullptr)
    {
        Record& record = records_[i];
        record.has_stress = false;
        const LawStatus status = points_.respond(i, k, stress, tangent);
        if (status == LawStatus::solved && !detail::has_carrier(k)) {
            record.strain = k.strain;
            record.stress = stress;
            record.has_stress = true;
        }
        return status;
    }

    /// Writes the tangent at k of point i. See PointBlock::linearize.
    LawStatus linearize(std::size_t i, const LawCause<space_type>& k, tangent_type& tangent)
    {
        Record& record = records_[i];
        // The points may evaluate another trial. The stress kept here stays the one of its strain.
        record.has_stress = record.has_stress && !detail::has_carrier(k) &&
                            detail::same_bits(record.strain, k.strain);
        return points_.linearize(i, k, tangent);
    }

    /// Accepts the converged kinematics k at point i and advances the criterion.
    ///
    /// \param i  point
    /// \param k  strain, or the kinematic carrier of a continuum point
    LawStatus commit(std::size_t i, const LawCause<space_type>& k)
    {
        Record& record = records_[i];
        if (!record.has_stress || detail::has_carrier(k) ||
            !detail::same_bits(record.strain, k.strain)) {
            stress_type stress{};
            (void)points_.respond(i, k, stress, nullptr);
            record.stress = stress;
        }
        const LawStatus status = points_.commit(i, k);
        record.has_stress = false;

        variables_type next{};
        double demand = 0.0;
        CriterionOutput<Criterion> out{demand, next};
        criterion_.advance(CriterionInput<Criterion>{k.strain, record.stress,
                                                     points_.variables_ref(i), record.variables},
                           out);
        record.variables = next;
        record.demand = demand;
        return status;
    }

    /// Discards the trial of every point. The criterion had not seen it.
    void revert()
    {
        points_.revert();
        for (Record& record : records_) {
            record.has_stress = false;
        }
    }

    /// Stress at k from the committed α of point i. Nothing changes.
    [[nodiscard]] stress_type stress(std::size_t i, const LawCause<space_type>& k) const
    {
        return points_.stress(i, k);
    }

    /// Tangent at k from the committed α of point i. Nothing changes.
    [[nodiscard]] tangent_type tangent(std::size_t i, const LawCause<space_type>& k) const
    {
        return points_.tangent(i, k);
    }

    /// Tangent D₀ of the virgin material at zero strain.
    [[nodiscard]] tangent_type initial_tangent() const { return points_.initial_tangent(); }

    /// Internal variables of the law at point i.
    [[nodiscard]] AnyRef variables_ref(std::size_t i) const { return points_.variables_ref(i); }

    /// Replaces the internal variables of the law at point i. The criterion keeps its own:
    /// take_history replaces both.
    void set_variables(std::size_t i, AnyRef alpha)
    {
        records_[i].has_stress = false;
        points_.set_variables(i, alpha);
    }

    /// Tangent D₀ of the virgin material of point i.
    [[nodiscard]] tangent_type initial_tangent(std::size_t i) const
    {
        return detail::point_initial_tangent(points_, i);
    }

    /// Whether point i takes the internal variables of its law through set_variables.
    [[nodiscard]] bool takes_variables(std::size_t i) const
    {
        return detail::point_takes_variables(points_, i);
    }

    /// The named record of the fields of point i: those of the law and, when the variables of
    /// the criterion export any under a name of the record, theirs.
    [[nodiscard]] FieldSnapshot named_fields(std::size_t i) const
    {
        if constexpr (FieldWriter<variables_type> || FieldSource<variables_type>) {
            FieldSink all;
            fields(i, all);
            return named_record(all);
        } else {
            return detail::point_named_fields(points_, i);
        }
    }

    /// Writes the fields of point i and, when the variables of the criterion export any, theirs.
    ///
    /// \param i    point
    /// \param out  sink that receives the fields
    void fields(std::size_t i, FieldSink& out) const
    {
        points_.fields(i, out);
        write_fields(records_[i].variables, out);
    }

    /// Largest demand at the last commit of point i, over this criterion and those below it.
    [[nodiscard]] double demand(std::size_t i) const
    {
        if constexpr (DemandPoints<Points>) {
            return std::max(records_[i].demand, points_.demand(i));
        } else {
            return records_[i].demand;
        }
    }

    /// Name of the criterion that gives demand(i): this one, or the one below it with a larger
    /// demand. Empty when that criterion declares no name.
    [[nodiscard]] std::string_view demand_name(std::size_t i) const
    {
        if constexpr (DemandPoints<Points>) {
            if (points_.demand(i) > records_[i].demand) {
                return points_.demand_name(i);
            }
        }
        return criterion_name(criterion_);
    }

    /// Accepted history of the points, with the variables and the demand of this criterion and
    /// of those below it. See mat::History. It converts to false when the points below give none.
    [[nodiscard]] history_type history() const
    {
        history_type out;
        history(out);
        return out;
    }

    /// The same into a value whose memory is used again.
    ///
    /// \param out  receives the history
    void history(history_type& out) const
    {
        if constexpr (detail::HistoryKeeping<Points>) {
            points_.history(out.points);
        }
        out.kept.resize(records_.size());
        for (std::size_t i = 0; i < records_.size(); ++i) {
            out.kept[i].variables = records_[i].variables;
            out.kept[i].demand = records_[i].demand;
        }
    }

    /// Whether take_history takes a history: the one of as many points that the points below
    /// take.
    ///
    /// \param history  history of points with a criterion of this type
    [[nodiscard]] bool can_take_history([[maybe_unused]] const history_type& history) const
    {
        if constexpr (detail::HistoryKeeping<Points>) {
            return history.kept.size() == records_.size() &&
                   points_.can_take_history(history.points);
        } else {
            return false;
        }
    }

    /// Replaces the committed α of every point, and the variables and the demand of its
    /// criteria, by those of a history, and discards the trials. The laws and the parameters of
    /// the criteria stay.
    ///
    /// \param history  history of points with a criterion of this type
    /// \return  false, and no point changed, when can_take_history(history) is false
    [[nodiscard]] bool take_history(const history_type& history)
    {
        if (!can_take_history(history)) {
            return false;
        }
        if constexpr (detail::HistoryKeeping<Points>) {
            (void)points_.take_history(history.points);
        }
        for (std::size_t i = 0; i < records_.size(); ++i) {
            records_[i].variables = history.kept[i].variables;
            records_[i].demand = history.kept[i].demand;
            records_[i].has_stress = false;
        }
        return true;
    }

    /// Committed variables of the criterion at point i.
    [[nodiscard]] const variables_type& criterion_variables(std::size_t i) const noexcept
    {
        return records_[i].variables;
    }

private:
    struct Record {
        strain_type strain{};
        stress_type stress{};
        variables_type variables{};
        double demand{0.0};
        bool has_stress{false};
    };

    Points points_;
    Criterion criterion_;
    std::vector<Record> records_;
};

} // namespace fall_n::mat
