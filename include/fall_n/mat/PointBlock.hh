// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// mat::PointBlock, the material points of one law inside one host: the integration points of an
/// element, or the fibers of one material in a section. The points share one immutable law and
/// each keeps its internal variables, the trial of its last evaluation and what the law reads
/// from the host. No point keeps a strain: it is the kinematics of the host. The type of the law
/// is known, so its response can be inlined in the loop of the host.

#include <concepts>
#include <cstddef>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include <fall_n/Error.hh>
#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/FieldSink.hh>
#include <fall_n/mat/History.hh>
#include <fall_n/mat/HostPoint.hh>
#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/mat/StateStorage.hh>
#include <fall_n/util/type_name.hh>

namespace fall_n::mat {

/// Computes what a law reads from its host: source(at) gives HostContextOf<LawType> for the
/// HostPoint at.
///
/// \tparam Source   callable type
/// \tparam LawType  law that reads the context
template <class Source, class LawType>
concept HostContextSource =
    ConstitutiveLaw<LawType> && !std::same_as<HostContextOf<LawType>, Absent> &&
    requires(const Source& source, const HostPoint& at) {
        { source(at) } -> std::convertible_to<HostContextOf<LawType>>;
    };

namespace detail {

/// A storage that says whether its point holds a solved trial and accepts it, evaluated() and
/// promote().
template <class StorageType>
concept PromotingStorage = requires(StorageType& storage) {
    { storage.evaluated() } -> std::convertible_to<bool>;
    storage.promote();
};

/// The points of a block, one after another.
template <class Point, bool keeps_nothing>
class PointArray {
public:
    PointArray() = default;
    explicit PointArray(std::size_t num_points) : points_(num_points) {}

    [[nodiscard]] std::size_t size() const noexcept { return points_.size(); }
    [[nodiscard]] Point& operator[](std::size_t i) noexcept { return points_[i]; }
    [[nodiscard]] const Point& operator[](std::size_t i) const noexcept { return points_[i]; }

private:
    std::vector<Point> points_;
};

/// The host context that a point keeps: nothing for a law that reads none.
template <class Context>
struct KeptContext {
    Context kept{};

    [[nodiscard]] const Context& context() const noexcept { return kept; }
    void set_context(const Context& value) { kept = value; }
};
template <>
struct KeptContext<Absent> {
    [[nodiscard]] static const Absent& context() noexcept { return absent; }
    static void set_context(const Absent&) noexcept {}
};

/// Points that keep nothing: only their number is kept, and every index gives the same point.
template <class Point>
class PointArray<Point, true> {
public:
    PointArray() = default;
    explicit PointArray(std::size_t num_points) noexcept : size_{num_points} {}

    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] Point& operator[](std::size_t) noexcept { return point_; }
    [[nodiscard]] const Point& operator[](std::size_t) const noexcept { return point_; }

private:
    std::size_t size_{0};
    [[no_unique_address]] Point point_{};
};

} // namespace detail

/// The material points of one law inside one host.
///
/// respond, linearize, commit and revert follow a load step: a trial evaluation starts from the
/// committed α and does not change it, commit accepts a converged strain, and revert
/// discards what was not committed. They act on one point and leave the others alone, so distinct
/// points can be evaluated from distinct threads.
///
/// The const members never touch a trial. stress, tangent and initial_tangent evaluate the law on
/// the stack, so reading an output between two iterations does not change the analysis.
///
/// A copy of a block is a set of independent points with the same law object. Assigning a copy
/// back restores the points, however many commits happened in between.
///
/// A point keeps the internal variables of its law, a trial and the context of its host. It does
/// not keep its strain: the strain of a point is the kinematics of its host, which is who gives
/// it. The points of a law without internal variables or host context keep nothing, and a block
/// of them takes no memory per point.
///
/// \tparam LawType        law of the points
/// \tparam StoragePolicy  storage of α per point, a template modeling StateStorage
template <class LawType, template <class> class StoragePolicy = DefaultStorage>
    requires ConstitutiveLaw<LawType> && StateStorage<StoragePolicy<LawType>, LawType>
class PointBlock {
public:
    /// The law.
    using law_type = LawType;
    /// Storage of α of one point.
    using storage_type = StoragePolicy<LawType>;
    /// Constitutive space of the law.
    using space_type = typename LawType::space_type;
    /// Strain K.
    using strain_type = typename space_type::strain_type;
    /// Stress T.
    using stress_type = typename space_type::stress_type;
    /// Tangent D.
    using tangent_type = SpaceTangent<space_type>;
    /// Internal variables α.
    using variables_type = VariablesOf<LawType>;
    /// What the law reads from the host.
    using host_context_type = HostContextOf<LawType>;
    /// State s = (K, α).
    using state_type = StateOf<LawType>;
    /// Accepted history of the points, as a value. A mat::History holds it.
    using history_type = detail::VariablesHistory<variables_type>;

    /// n virgin points without a source. A law that reads a host context gets its neutral one at
    /// every point.
    ///
    /// \param law         the law, copied into the block and never changed afterwards
    /// \param num_points  number of points
    PointBlock(LawType law, std::size_t num_points)
        : PointBlock{std::make_shared<const LawType>(std::move(law)), num_points}
    {
        fill_neutral();
    }

    /// n virgin points whose context comes from a source, asked once per point.
    ///
    /// \param law         the law, copied into the block and never changed afterwards
    /// \param num_points  number of points
    /// \param source      source(at) gives the host context of the HostPoint at
    /// \param host        host that the source reads, during the call only
    template <HostContextSource<LawType> Source>
    PointBlock(LawType law, std::size_t num_points, const Source& source, AnyRef host = {})
        : PointBlock{std::make_shared<const LawType>(std::move(law)), num_points, source, host}
    {
    }

    /// Virgin points of the same law, which both blocks share, without a source. A law that reads
    /// a host context gets its neutral one at every point.
    ///
    /// \param num_points  number of points
    [[nodiscard]] PointBlock create(std::size_t num_points) const
    {
        PointBlock block{law_, num_points};
        block.fill_neutral();
        return block;
    }

    /// Virgin points of the same law for a host, with their context from a source.
    ///
    /// \param num_points  number of points
    /// \param source      source(at) gives the host context of the HostPoint at
    /// \param host        host that the source reads, during the call only
    template <HostContextSource<LawType> Source>
    [[nodiscard]] PointBlock create(std::size_t num_points, const Source& source, AnyRef host) const
    {
        return PointBlock{law_, num_points, source, host};
    }

    /// Number of points.
    [[nodiscard]] std::size_t num_points() const noexcept { return points_.size(); }

    /// Bytes that the block keeps for each point: 0 for a law without internal variables or host
    /// context.
    [[nodiscard]] static constexpr std::size_t bytes_per_point() noexcept
    {
        return keeps_nothing ? 0 : sizeof(Point);
    }

    /// The law that the points share.
    [[nodiscard]] const LawType& law() const noexcept { return *law_; }

    /// Evaluates a trial at point i.
    ///
    /// \param i        point
    /// \param k        strain, or the kinematic carrier of a continuum point
    /// \param stress   stress to write
    /// \param tangent  tangent to write, or null
    LawStatus respond(std::size_t i,
                      const LawCause<space_type>& k,
                      stress_type& stress,
                      tangent_type* tangent = nullptr)
    {
        Point& point = points_[i];
        return point.storage.respond(*law_, k, point.context(), stress, tangent);
    }

    /// Writes the tangent at k, reusing the trial of point i when the storage kept the one of k.
    ///
    /// \param i        point
    /// \param k        strain, or the kinematic carrier of a continuum point
    /// \param tangent  tangent to write
    LawStatus linearize(std::size_t i, const LawCause<space_type>& k, tangent_type& tangent)
    {
        Point& point = points_[i];
        return point.storage.linearize(*law_, k, point.context(), tangent);
    }

    /// Accepts the converged kinematics k at point i.
    ///
    /// \param i  point
    /// \param k  strain, or the kinematic carrier of a continuum point
    /// \return  LawStatus::no_solution when the law kept its last iterate
    LawStatus commit(std::size_t i, const LawCause<space_type>& k)
    {
        Point& point = points_[i];
        return point.storage.commit(*law_, k, point.context());
    }

    /// Discards the trial of every point. It does not undo a commit.
    void revert() noexcept
    {
        for (std::size_t i = 0; i < points_.size(); ++i) {
            points_[i].storage.revert();
        }
    }

    /// Stress at k from the committed α of point i. Nothing changes.
    ///
    /// \param i  point
    /// \param k  strain, or the kinematic carrier of a continuum point
    /// \throws fall_n::DomainError when the law has no solution at k
    [[nodiscard]] stress_type stress(std::size_t i, const LawCause<space_type>& k) const
    {
        stress_type stress{};
        evaluate(k, points_[i].storage.variables(), points_[i].context(), stress, nullptr);
        return stress;
    }

    /// Tangent at k from the committed α of point i. Nothing changes.
    ///
    /// \param i  point
    /// \param k  strain, or the kinematic carrier of a continuum point
    /// \throws fall_n::DomainError when the law has no solution at k
    [[nodiscard]] tangent_type tangent(std::size_t i, const LawCause<space_type>& k) const
    {
        stress_type stress{};
        tangent_type tangent = tangent_type::Zero();
        evaluate(k, points_[i].storage.variables(), points_[i].context(), stress, &tangent);
        return tangent;
    }

    /// Tangent D₀ of the virgin material at zero strain, whatever the history of the points.
    ///
    /// \throws fall_n::DomainError when the law has no solution there
    [[nodiscard]] tangent_type initial_tangent() const
    {
        stress_type stress{};
        tangent_type tangent = tangent_type::Zero();
        evaluate(strain_type{}, variables_type{}, neutral_host_context(*law_), stress, &tangent);
        return tangent;
    }

    /// Committed internal variables α of point i.
    [[nodiscard]] const variables_type& variables(std::size_t i) const noexcept
    {
        return points_[i].storage.variables();
    }

    /// Committed internal variables α of point i without their type, empty when there are none.
    [[nodiscard]] AnyRef variables_ref(std::size_t i) const noexcept
    {
        if constexpr (std::same_as<variables_type, Absent>) {
            return {};
        } else {
            return AnyRef::from(variables(i));
        }
    }

    /// Whether the points keep internal variables, so that a commit changes them.
    [[nodiscard]] static constexpr bool has_memory() noexcept
    {
        return !std::same_as<variables_type, Absent>;
    }

    /// Accepts the last trial of every point as its committed state without evaluating the
    /// law, when every point has the solved response of a respond that nothing discarded.
    ///
    /// A host calls it when it commits at the kinematics of its last evaluation of all the
    /// points, which the host identifies, for example by its displacements. It serves also a
    /// law that reads the kinematic carrier, whose trial the strain alone does not identify.
    ///
    /// \return  whether the trials were accepted; when false no point changed
    [[nodiscard]] bool promote() noexcept
    {
        if constexpr (keeps_nothing) {
            return true;
        } else if constexpr (detail::PromotingStorage<storage_type>) {
            for (std::size_t i = 0; i < points_.size(); ++i) {
                if (!points_[i].storage.evaluated()) {
                    return false;
                }
            }
            for (std::size_t i = 0; i < points_.size(); ++i) {
                points_[i].storage.promote();
            }
            return true;
        } else {
            return false;
        }
    }

    /// Whether promote() would accept the trials: every point has the solved response of a
    /// respond that nothing discarded.
    [[nodiscard]] bool can_promote() const noexcept
    {
        if constexpr (keeps_nothing) {
            return true;
        } else if constexpr (detail::PromotingStorage<storage_type>) {
            for (std::size_t i = 0; i < points_.size(); ++i) {
                if (!points_[i].storage.evaluated()) {
                    return false;
                }
            }
            return true;
        } else {
            return false;
        }
    }

    /// Section properties of the law of the points, when it is the law of a beam or shell
    /// section, such as mat::ElasticSection3D. They are the same at every point and strain.
    [[nodiscard]] SectionSnapshot section_snapshot(std::size_t, const strain_type&) const
        requires BeamSectionLaw<LawType> || ShellSectionLaw<LawType>
    {
        return detail::law_section_properties(*law_);
    }

    /// Tangent D₀ of the virgin material, the same for every point of the block.
    [[nodiscard]] tangent_type initial_tangent(std::size_t) const { return initial_tangent(); }

    /// Whether the points take internal variables: those of a law that has some do.
    [[nodiscard]] static constexpr bool takes_variables(std::size_t) noexcept
    {
        return !std::same_as<variables_type, Absent>;
    }

    /// The named record of the fields of point i, by value. See mat::named_record.
    [[nodiscard]] FieldSnapshot named_fields(std::size_t i) const
    {
        return named_record(variables(i));
    }

    /// Writes the fields that the committed α of point i exports. See mat::write_fields.
    ///
    /// \param i    point
    /// \param out  sink that receives the fields
    void fields(std::size_t i, FieldSink& out) const { write_fields(variables(i), out); }

    /// Replaces the committed α of point i and discards its trial.
    ///
    /// \param i      point
    /// \param alpha  internal variables
    void set_variables(std::size_t i, const variables_type& alpha)
    {
        points_[i].storage.set_variables(alpha);
    }

    /// The same from a reference, whose type is checked.
    ///
    /// \param i      point
    /// \param alpha  internal variables of the type of the law
    /// \throws fall_n::Error of kind usage when alpha is of another type or empty, and of kind
    ///         unsupported when the law keeps no internal variables to replace
    void set_variables([[maybe_unused]] std::size_t i, [[maybe_unused]] AnyRef alpha)
    {
        if constexpr (std::same_as<variables_type, Absent>) {
            throw Error{ErrorKind::unsupported,
                        "fall_n::mat::PointBlock::set_variables: the law keeps no internal "
                        "variables to replace. Check takes_variables() before the call."};
        } else {
            set_variables(i, alpha.as<variables_type>());
        }
    }

    /// Accepted history of the points: the committed α of each one. See mat::History.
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
        out.law = util::type_name<LawType>();
        if constexpr (std::same_as<variables_type, Absent>) {
            out.count = points_.size();
        } else {
            out.variables.resize(points_.size());
            for (std::size_t i = 0; i < points_.size(); ++i) {
                out.variables[i] = variables(i);
            }
        }
    }

    /// Whether take_history takes a history: the one of as many points.
    ///
    /// \param history  history of points whose law has the same internal variables
    [[nodiscard]] bool can_take_history(const history_type& history) const noexcept
    {
        return history.num_points() == num_points();
    }

    /// Replaces the committed α of every point by those of a history and discards the trials.
    /// The law and the host context of the points stay.
    ///
    /// \param history  history of points whose law has the same internal variables
    /// \return  false, and no point changed, when it is of another number of points
    [[nodiscard]] bool take_history(const history_type& history)
    {
        if (!can_take_history(history)) {
            return false;
        }
        if constexpr (!std::same_as<variables_type, Absent>) {
            for (std::size_t i = 0; i < points_.size(); ++i) {
                points_[i].storage.set_variables(history.variables[i]);
            }
        }
        return true;
    }

    /// State s = (K, α) of point i at the strain that its host gives, by value.
    ///
    /// \param i  point
    /// \param k  strain of the point, from the kinematics of the host
    [[nodiscard]] state_type state(std::size_t i, const strain_type& k) const
    {
        if constexpr (std::same_as<variables_type, Absent>) {
            return {.strain = k};
        } else {
            return {.strain = k, .variables = variables(i)};
        }
    }

    /// Context that the host gave to point i.
    [[nodiscard]] const host_context_type& host_context(std::size_t i) const noexcept
    {
        return points_[i].context();
    }

    /// Replaces the host context of point i. A trial made with another context is not reused.
    ///
    /// \param i        point
    /// \param context  host context
    void set_host_context(std::size_t i, const host_context_type& context)
    {
        points_[i].set_context(context);
    }

private:
    PointBlock(std::shared_ptr<const LawType> law, std::size_t num_points)
        : law_{std::move(law)}, points_(num_points)
    {
    }

    template <class Source>
    PointBlock(std::shared_ptr<const LawType> law,
               std::size_t num_points,
               const Source& source,
               AnyRef host)
        : PointBlock{std::move(law), num_points}
    {
        for (std::size_t i = 0; i < num_points; ++i) {
            points_[i].set_context(source(HostPoint{host, i}));
        }
    }

    // Gives every point the neutral host context of the law. Nothing to do for a law without one.
    void fill_neutral()
    {
        if constexpr (!std::same_as<host_context_type, Absent>) {
            const host_context_type neutral = neutral_host_context(*law_);
            for (std::size_t i = 0; i < points_.size(); ++i) {
                points_[i].set_context(neutral);
            }
        }
    }

    // The context is a base so that a point without one adds no member of the type Absent: the
    // storage has one of its own, and two of them could not share an address.
    struct Point : detail::KeptContext<host_context_type> {
        [[no_unique_address]] storage_type storage{};
    };
    static constexpr bool keeps_nothing =
        std::is_empty_v<host_context_type> && std::is_empty_v<storage_type>;

    void evaluate(const LawCause<space_type>& k,
                  const variables_type& committed,
                  const host_context_type& context,
                  stress_type& stress,
                  tangent_type* tangent) const
    {
        variables_type trial{};
        TrialDataOf<LawType> trial_data{};
        LawOutput<LawType> out{stress, trial, trial_data, tangent};
        if (law_->respond(LawInput<LawType>{k, committed, context}, out) != LawStatus::solved) {
            throw DomainError{"fall_n::mat::PointBlock: the law has no solution at this strain."};
        }
    }

    std::shared_ptr<const LawType> law_;
    detail::PointArray<Point, keeps_nothing> points_;
};

} // namespace fall_n::mat
