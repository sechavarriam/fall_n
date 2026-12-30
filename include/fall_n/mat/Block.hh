// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// mat::Block, the material points of one host with the type of their law erased, for the hosts
/// and containers that mix laws. mat::MaterialPoint is one point on its own over a set of a
/// single point, this block by default, whose verbs take no index. The erasure is external
/// polymorphism [Cleeland1997_ExternalPolymorphism] with value
/// semantics [Iglberger2023_DesignPrinciplesCpp], one object per block and not one per point.

#include <concepts>
#include <cstddef>
#include <memory>
#include <span>
#include <string_view>
#include <utility>

#include <fall_n/Error.hh>
#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/FieldSink.hh>
#include <fall_n/mat/History.hh>
#include <fall_n/mat/HostPoint.hh>
#include <fall_n/mat/PointCriterion.hh>
#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/mat/detail/point_reads.hh>

namespace fall_n::mat {

/// A set of material points of one space that a Block can hold.
///
/// PointBlock models it, and so does any composite of points with the same verbs, such as a
/// section whose fibers follow several laws.
///
/// \tparam Points  type of the set
/// \tparam Space   constitutive space of its points
template <class Points, class Space>
concept MaterialPoints = ConstitutiveSpace<Space> && std::copy_constructible<Points> &&
                         requires(Points& points,
                                  const Points& stored,
                                  std::size_t i,
                                  const LawCause<Space>& k,
                                  typename Space::stress_type& stress,
                                  SpaceTangent<Space>& tangent,
                                  AnyRef variables,
                                  FieldSink& sink) {
                             { stored.num_points() } -> std::convertible_to<std::size_t>;
                             { points.respond(i, k, stress, &tangent) } -> std::same_as<LawStatus>;
                             { points.linearize(i, k, tangent) } -> std::same_as<LawStatus>;
                             { points.commit(i, k) } -> std::same_as<LawStatus>;
                             points.revert();
                             { stored.stress(i, k) } -> std::same_as<typename Space::stress_type>;
                             { stored.tangent(i, k) } -> std::same_as<SpaceTangent<Space>>;
                             { stored.initial_tangent() } -> std::same_as<SpaceTangent<Space>>;
                             { stored.variables_ref(i) } -> std::same_as<AnyRef>;
                             points.set_variables(i, variables);
                             stored.fields(i, sink);
                         };

namespace detail {

/// The verbs of a block behind virtual functions.
template <ConstitutiveSpace Space>
class BlockInterface {
public:
    using strain_type = typename Space::strain_type;
    using stress_type = typename Space::stress_type;
    using tangent_type = SpaceTangent<Space>;

    virtual ~BlockInterface() = default;
    [[nodiscard]] virtual std::unique_ptr<BlockInterface> clone() const = 0;
    [[nodiscard]] virtual std::size_t num_points() const = 0;
    virtual LawStatus respond(std::size_t i,
                              const LawCause<Space>& k,
                              stress_type& stress,
                              tangent_type* tangent) = 0;
    virtual LawStatus linearize(std::size_t i, const LawCause<Space>& k, tangent_type& tangent) = 0;
    virtual LawStatus commit(std::size_t i, const LawCause<Space>& k) = 0;
    virtual LawStatus respond(std::size_t first,
                              std::span<const strain_type> k,
                              std::span<stress_type> stress,
                              std::span<tangent_type> tangent) = 0;
    virtual LawStatus linearize(std::size_t first,
                                std::span<const strain_type> k,
                                std::span<tangent_type> tangent) = 0;
    virtual LawStatus commit(std::size_t first, std::span<const strain_type> k) = 0;
    virtual void revert() = 0;
    [[nodiscard]] virtual stress_type stress(std::size_t i, const LawCause<Space>& k) const = 0;
    [[nodiscard]] virtual tangent_type tangent(std::size_t i, const LawCause<Space>& k) const = 0;
    [[nodiscard]] virtual tangent_type initial_tangent() const = 0;
    [[nodiscard]] virtual AnyRef variables(std::size_t i) const = 0;
    virtual void set_variables(std::size_t i, AnyRef alpha) = 0;
    virtual void history(History& out) const = 0;
    [[nodiscard]] virtual bool can_take_history(const History& history) const = 0;
    [[nodiscard]] virtual bool take_history(const History& history) = 0;
    [[nodiscard]] virtual double demand(std::size_t i) const = 0;
    [[nodiscard]] virtual std::string_view demand_name(std::size_t i) const = 0;
    virtual void fields(std::size_t i, FieldSink& out) const = 0;
    [[nodiscard]] virtual tangent_type initial_tangent(std::size_t i) const = 0;
    [[nodiscard]] virtual FieldSnapshot named_fields(std::size_t i) const = 0;
    [[nodiscard]] virtual bool takes_variables(std::size_t i) const = 0;
    [[nodiscard]] virtual bool has_memory() const = 0;
    [[nodiscard]] virtual bool promote() = 0;
    [[nodiscard]] virtual bool can_promote() const = 0;
    [[nodiscard]] virtual SectionSnapshot section_snapshot(std::size_t i,
                                                           const strain_type& k) const = 0;

protected:
    BlockInterface() = default;
    BlockInterface(const BlockInterface&) = default;
    BlockInterface& operator=(const BlockInterface&) = default;
};

/// A set of points behind BlockInterface.
template <ConstitutiveSpace Space, MaterialPoints<Space> Points>
class BlockHolder final : public BlockInterface<Space> {
    using Base = BlockInterface<Space>;

public:
    using typename Base::strain_type;
    using typename Base::stress_type;
    using typename Base::tangent_type;

    explicit BlockHolder(Points points) : points_{std::move(points)} {}

    [[nodiscard]] std::unique_ptr<Base> clone() const override
    {
        return std::make_unique<BlockHolder>(*this);
    }
    [[nodiscard]] std::size_t num_points() const override { return points_.num_points(); }
    LawStatus respond(std::size_t i,
                      const LawCause<Space>& k,
                      stress_type& stress,
                      tangent_type* tangent) override
    {
        return points_.respond(i, k, stress, tangent);
    }
    LawStatus linearize(std::size_t i, const LawCause<Space>& k, tangent_type& tangent) override
    {
        return points_.linearize(i, k, tangent);
    }
    LawStatus commit(std::size_t i, const LawCause<Space>& k) override
    {
        return points_.commit(i, k);
    }
    LawStatus respond(std::size_t first,
                      std::span<const strain_type> k,
                      std::span<stress_type> stress,
                      std::span<tangent_type> tangent) override
    {
        LawStatus status = LawStatus::solved;
        for (std::size_t j = 0; j < k.size(); ++j) {
            tangent_type* const wanted = tangent.empty() ? nullptr : &tangent[j];
            status = worst(status, points_.respond(first + j, k[j], stress[j], wanted));
        }
        return status;
    }
    LawStatus linearize(std::size_t first,
                        std::span<const strain_type> k,
                        std::span<tangent_type> tangent) override
    {
        LawStatus status = LawStatus::solved;
        for (std::size_t j = 0; j < k.size(); ++j) {
            status = worst(status, points_.linearize(first + j, k[j], tangent[j]));
        }
        return status;
    }
    LawStatus commit(std::size_t first, std::span<const strain_type> k) override
    {
        LawStatus status = LawStatus::solved;
        for (std::size_t j = 0; j < k.size(); ++j) {
            status = worst(status, points_.commit(first + j, k[j]));
        }
        return status;
    }
    void revert() override { points_.revert(); }
    [[nodiscard]] stress_type stress(std::size_t i, const LawCause<Space>& k) const override
    {
        return points_.stress(i, k);
    }
    [[nodiscard]] tangent_type tangent(std::size_t i, const LawCause<Space>& k) const override
    {
        return points_.tangent(i, k);
    }
    [[nodiscard]] tangent_type initial_tangent() const override
    {
        return points_.initial_tangent();
    }
    [[nodiscard]] AnyRef variables(std::size_t i) const override
    {
        return points_.variables_ref(i);
    }
    void set_variables(std::size_t i, AnyRef alpha) override { points_.set_variables(i, alpha); }
    void history(History& out) const override
    {
        if constexpr (HistoryKeeping<Points>) {
            auto& kept = out.template hold<HistoryOf<Points>>();
            points_.history(kept);
            if (kept) {
                return;
            }
        }
        out = History{};
    }
    [[nodiscard]] bool can_take_history([[maybe_unused]] const History& history) const override
    {
        if constexpr (HistoryKeeping<Points>) {
            const auto* const kept = history.template find<HistoryOf<Points>>();
            return kept != nullptr && points_.can_take_history(*kept);
        } else {
            return false;
        }
    }
    [[nodiscard]] bool take_history([[maybe_unused]] const History& history) override
    {
        if constexpr (HistoryKeeping<Points>) {
            const auto* const kept = history.template find<HistoryOf<Points>>();
            return kept != nullptr && points_.take_history(*kept);
        } else {
            return false;
        }
    }
    [[nodiscard]] double demand([[maybe_unused]] std::size_t i) const override
    {
        if constexpr (DemandPoints<Points>) {
            return points_.demand(i);
        } else {
            return 0.0;
        }
    }
    [[nodiscard]] std::string_view demand_name([[maybe_unused]] std::size_t i) const override
    {
        if constexpr (DemandPoints<Points>) {
            return points_.demand_name(i);
        } else {
            return {};
        }
    }
    void fields(std::size_t i, FieldSink& out) const override { points_.fields(i, out); }
    [[nodiscard]] tangent_type initial_tangent(std::size_t i) const override
    {
        return point_initial_tangent(points_, i);
    }
    [[nodiscard]] FieldSnapshot named_fields(std::size_t i) const override
    {
        return point_named_fields(points_, i);
    }
    [[nodiscard]] bool takes_variables(std::size_t i) const override
    {
        return point_takes_variables(points_, i);
    }
    [[nodiscard]] bool has_memory() const override { return points_have_memory(points_); }
    [[nodiscard]] bool promote() override { return promote_points(points_); }
    [[nodiscard]] bool can_promote() const override { return points_can_promote(points_); }
    [[nodiscard]] SectionSnapshot section_snapshot(std::size_t i,
                                                   const strain_type& k) const override
    {
        return point_section_snapshot(points_, i, k);
    }

private:
    Points points_;
};

} // namespace detail

/// The material points of one host, whatever their law.
///
/// It has the verbs of PointBlock, with one indirect call per verb. The internal variables cross
/// the boundary as an AnyRef, which checks their type. A copy is deep in the points and shares
/// the immutable law.
///
/// \tparam Space  constitutive space of the points
template <ConstitutiveSpace Space>
class Block {
public:
    /// Constitutive space of the points.
    using space_type = Space;
    /// Strain K.
    using strain_type = typename Space::strain_type;
    /// Stress T.
    using stress_type = typename Space::stress_type;
    /// Tangent D.
    using tangent_type = SpaceTangent<Space>;
    /// Accepted history of the points, as a value.
    using history_type = History;

    /// Holds a set of points, such as a PointBlock.
    ///
    /// \param points  points to hold
    template <class Points>
        requires(!std::same_as<Points, Block> && MaterialPoints<Points, Space>)
    explicit Block(Points points)
        : holder_{std::make_unique<detail::BlockHolder<Space, Points>>(std::move(points))}
    {
    }

    /// Copies the points. The copy shares the law.
    Block(const Block& other) : holder_{other.holder_->clone()} {}
    /// Takes the points of other, which is left empty.
    Block(Block&&) noexcept = default;
    /// Copies the points. The copy shares the law.
    Block& operator=(const Block& other)
    {
        Block copy{other};
        holder_ = std::move(copy.holder_);
        return *this;
    }
    /// Takes the points of other, which is left empty.
    Block& operator=(Block&&) noexcept = default;
    /// Destroys the points.
    ~Block() = default;

    /// Number of points.
    [[nodiscard]] std::size_t num_points() const { return holder_->num_points(); }

    /// Evaluates a trial at point i. See PointBlock::respond.
    LawStatus respond(std::size_t i,
                      const LawCause<Space>& k,
                      stress_type& stress,
                      tangent_type* tangent = nullptr)
    {
        return holder_->respond(i, k, stress, tangent);
    }

    /// Writes the tangent at k of point i. See PointBlock::linearize.
    LawStatus linearize(std::size_t i, const LawCause<Space>& k, tangent_type& tangent)
    {
        return holder_->linearize(i, k, tangent);
    }

    /// Accepts the converged kinematics k at point i. See PointBlock::commit.
    LawStatus commit(std::size_t i, const LawCause<Space>& k) { return holder_->commit(i, k); }

    /// Evaluates a trial at the points first, first + 1, … with one indirect call for all of them.
    ///
    /// \param first    first point
    /// \param k        strain of each point
    /// \param stress   stress of each point to write, as many as strains
    /// \param tangent  tangent of each point to write, or empty
    /// \return  LawStatus::no_solution when some point has none
    LawStatus respond(std::size_t first,
                      std::span<const strain_type> k,
                      std::span<stress_type> stress,
                      std::span<tangent_type> tangent)
    {
        return holder_->respond(first, k, stress, tangent);
    }

    /// Writes the tangent of the points first, first + 1, … with one indirect call.
    ///
    /// \param first    first point
    /// \param k        strain of each point
    /// \param tangent  tangent of each point to write, as many as strains
    LawStatus
    linearize(std::size_t first, std::span<const strain_type> k, std::span<tangent_type> tangent)
    {
        return holder_->linearize(first, k, tangent);
    }

    /// Accepts a strain at each of the points first, first + 1, … with one indirect call.
    ///
    /// \param first  first point
    /// \param k      converged strain of each point
    LawStatus commit(std::size_t first, std::span<const strain_type> k)
    {
        return holder_->commit(first, k);
    }

    /// Discards the trial of every point. It does not undo a commit.
    void revert() { holder_->revert(); }

    /// Stress at k from the committed α of point i. Nothing changes.
    ///
    /// \throws fall_n::DomainError when the law has no solution at k
    [[nodiscard]] stress_type stress(std::size_t i, const LawCause<Space>& k) const
    {
        return holder_->stress(i, k);
    }

    /// Tangent at k from the committed α of point i. Nothing changes.
    ///
    /// \throws fall_n::DomainError when the law has no solution at k
    [[nodiscard]] tangent_type tangent(std::size_t i, const LawCause<Space>& k) const
    {
        return holder_->tangent(i, k);
    }

    /// Tangent D₀ of the virgin material at zero strain.
    [[nodiscard]] tangent_type initial_tangent() const { return holder_->initial_tangent(); }

    /// Committed internal variables α of point i, empty for a law without memory.
    ///
    /// The reference is valid until the point commits or takes other variables.
    [[nodiscard]] AnyRef variables_ref(std::size_t i) const { return holder_->variables(i); }

    /// Replaces the committed α of point i and discards its trial.
    ///
    /// \throws fall_n::Error of kind usage when alpha is not of the type of the law
    void set_variables(std::size_t i, AnyRef alpha) { holder_->set_variables(i, alpha); }

    /// Accepted history of the points, as a value: their committed variables and what each
    /// criterion of the material keeps. See mat::History. It is empty when the set that the
    /// block holds gives none, as a set of another library may do.
    [[nodiscard]] History history() const
    {
        History out;
        history(out);
        return out;
    }

    /// The same into a value whose memory is used again when it came from these points or from
    /// others of the same type.
    ///
    /// \param out  receives the history
    void history(History& out) const { holder_->history(out); }

    /// Whether take_history takes a history: the one of as many points, with variables and
    /// criteria of the same types.
    ///
    /// \param history  history of these points or of others
    [[nodiscard]] bool can_take_history(const History& history) const
    {
        return holder_->can_take_history(history);
    }

    /// Replaces the committed state of every point by the one of a history and discards the
    /// trials. The law, the parameters of the criteria and the host context stay.
    ///
    /// \param history  history of these points or of others
    /// \return  false, and no point changed, when can_take_history(history) is false
    [[nodiscard]] bool take_history(const History& history)
    {
        return holder_->take_history(history);
    }

    /// Demand of the criteria of the material at the last commit of point i, 1 at the limit.
    ///
    /// It is the largest one when the material has several, and 0 when it has none.
    [[nodiscard]] double demand(std::size_t i) const { return holder_->demand(i); }

    /// Name of the criterion that gives demand(i), empty when it declares none or the material
    /// has no criterion. The text belongs to the criterion, which the points keep.
    [[nodiscard]] std::string_view demand_name(std::size_t i) const
    {
        return holder_->demand_name(i);
    }

    /// Writes the fields that point i exports, those of its committed variables.
    ///
    /// \param i    point
    /// \param out  sink that receives the fields
    void fields(std::size_t i, FieldSink& out) const { holder_->fields(i, out); }

    /// Tangent D₀ of the virgin material of point i, which differs from point to point only in
    /// a block whose points are of different materials.
    [[nodiscard]] tangent_type initial_tangent(std::size_t i) const
    {
        return holder_->initial_tangent(i);
    }

    /// The named record of the fields of point i, empty when its variables fill none. Its spans
    /// are valid until the point commits or takes other variables.
    [[nodiscard]] FieldSnapshot named_fields(std::size_t i) const
    {
        return holder_->named_fields(i);
    }

    /// Whether point i takes internal variables through set_variables.
    [[nodiscard]] bool takes_variables(std::size_t i) const { return holder_->takes_variables(i); }

    /// Whether the points keep internal variables, so that a commit changes them.
    [[nodiscard]] bool has_memory() const { return holder_->has_memory(); }

    /// Accepts the last trial of every point without evaluating a law, when the points can do
    /// it and every one has a solved trial that nothing discarded. See PointBlock::promote.
    ///
    /// \return  whether the trials were accepted; when false no point changed
    [[nodiscard]] bool promote() { return holder_->promote(); }

    /// Whether promote() would accept the trials, so that a set of several blocks accepts
    /// those of all of them or of none.
    [[nodiscard]] bool can_promote() const { return holder_->can_promote(); }

    /// Section properties and fiber samples of point i at the strain k, from its committed
    /// state. Empty when the points are not sections. Nothing changes.
    ///
    /// \param i  point
    /// \param k  generalized strain of the section
    [[nodiscard]] SectionSnapshot section_snapshot(std::size_t i, const strain_type& k) const
    {
        return holder_->section_snapshot(i, k);
    }

private:
    std::unique_ptr<detail::BlockInterface<Space>> holder_;
};

/// One material point on its own, with its state s = (K, α).
///
/// It has the verbs of a set of points without the index. A copy is a point with a history of
/// its own. The points of a host do not keep their strain, because the host gives it. A point on
/// its own has no host, so it keeps the strain of its last commit or set_strain.
///
/// The set that keeps the state is a parameter. With mat::Block, the default, the law is erased
/// and the point is what Material::point() gives. With a typed set, such as the mat::PointBlock
/// that mat::LawMaterial::point() gives, the law is evaluated without a virtual call, variables()
/// returns the internal variables by their type and law() gives the law.
///
/// \tparam Space       constitutive space of the point
/// \tparam PointsType  set of one point that keeps the internal variables, a mat::MaterialPoints
///                     of Space (default mat::Block<Space>, which erases the law)
template <ConstitutiveSpace Space, MaterialPoints<Space> PointsType = Block<Space>>
class MaterialPoint {
public:
    /// Constitutive space of the point.
    using space_type = Space;
    /// Set of one point that keeps the internal variables.
    using points_type = PointsType;
    /// Strain K.
    using strain_type = typename Space::strain_type;
    /// Stress T.
    using stress_type = typename Space::stress_type;
    /// Tangent D.
    using tangent_type = SpaceTangent<Space>;
    /// Accepted history of the point, that of its set of one point.
    using history_type = detail::HistoryOf<PointsType>;

    /// Takes a set of one point.
    ///
    /// \param points  the set
    /// \throws fall_n::Error of kind usage when it does not have exactly one point
    explicit MaterialPoint(PointsType points) : points_{std::move(points)}
    {
        if (points_.num_points() != 1) {
            throw Error{ErrorKind::usage, "fall_n::mat::MaterialPoint: needs a block of one point"};
        }
    }

    /// Evaluates a trial at k. See PointBlock::respond.
    LawStatus
    respond(const LawCause<Space>& k, stress_type& stress, tangent_type* tangent = nullptr)
    {
        return points_.respond(0, k, stress, tangent);
    }

    /// Writes the tangent at k. See PointBlock::linearize.
    LawStatus linearize(const LawCause<Space>& k, tangent_type& tangent)
    {
        return points_.linearize(0, k, tangent);
    }

    /// Accepts the converged kinematics k and keeps its strain. See PointBlock::commit.
    LawStatus commit(const LawCause<Space>& k)
    {
        const LawStatus status = points_.commit(0, k);
        strain_ = k.strain;
        return status;
    }

    /// Discards the trial. It does not undo a commit.
    void revert() { points_.revert(); }

    /// Stress at k from the committed α. Nothing changes.
    ///
    /// \throws fall_n::DomainError when the law has no solution at k
    [[nodiscard]] stress_type stress(const LawCause<Space>& k) const
    {
        return points_.stress(0, k);
    }

    /// Tangent at k from the committed α. Nothing changes.
    ///
    /// \throws fall_n::DomainError when the law has no solution at k
    [[nodiscard]] tangent_type tangent(const LawCause<Space>& k) const
    {
        return points_.tangent(0, k);
    }

    /// Strain of the last commit or set_strain.
    [[nodiscard]] const strain_type& strain() const noexcept { return strain_; }

    /// Stores the strain that strain() reports. α and the trial do not change.
    void set_strain(const strain_type& k) { strain_ = k; }

    /// Tangent D₀ of the virgin material, whatever the history of the point.
    [[nodiscard]] tangent_type initial_tangent() const
    {
        return detail::point_initial_tangent(points_, 0);
    }

    /// Committed internal variables α. A typed set gives them by their type. A set with the law
    /// erased gives a reference that carries the type, empty for a law without memory.
    ///
    /// The reference is valid until the point commits or takes other variables.
    [[nodiscard]] decltype(auto) variables() const
    {
        if constexpr (detail::ShowsVariables<PointsType>) {
            return points_.variables(0);
        } else {
            return points_.variables_ref(0);
        }
    }

    /// Committed internal variables α as a reference that carries their type, whatever the set.
    [[nodiscard]] AnyRef variables_ref() const { return points_.variables_ref(0); }

    /// Whether the point takes internal variables through set_variables: false for a law without
    /// memory and for a section, whose state is that of its fibers.
    [[nodiscard]] bool takes_variables() const { return detail::point_takes_variables(points_, 0); }

    /// Replaces the committed α and discards the trial.
    ///
    /// \param alpha  a mat::AnyRef to the variables, or the variables themselves when the set is
    ///               typed
    /// \throws fall_n::Error of kind usage when alpha is not of the type of the law
    template <class Variables>
        requires requires(PointsType& points, const Variables& alpha) {
            points.set_variables(std::size_t{0}, alpha);
        }
    void set_variables(const Variables& alpha)
    {
        points_.set_variables(0, alpha);
    }

    /// Accepted history of the point, as a value: its committed α and what each criterion of the
    /// material keeps. A set of one point of the same type takes it too. See mat::History.
    ///
    /// The strain that strain() reports is not in it.
    [[nodiscard]] history_type history() const
        requires detail::HistoryKeeping<PointsType>
    {
        history_type out;
        points_.history(out);
        return out;
    }

    /// The same into a value whose memory is used again.
    ///
    /// \param out  receives the history
    void history(history_type& out) const
        requires detail::HistoryKeeping<PointsType>
    {
        points_.history(out);
    }

    /// Whether take_history takes a history: the one of one point, with variables and criteria of
    /// the same types.
    ///
    /// \param history  history of this point or of another
    [[nodiscard]] bool can_take_history(const history_type& history) const
        requires detail::HistoryKeeping<PointsType>
    {
        return points_.can_take_history(history);
    }

    /// Replaces the committed state by the one of a history and discards the trial. The law, the
    /// parameters of the criteria and the host context stay.
    ///
    /// strain() does not change. A point that resumes a run is given its strain by set_strain, or
    /// by its next commit.
    ///
    /// \param history  history of this point or of another
    /// \return  false, and the point did not change, when can_take_history(history) is false
    [[nodiscard]] bool take_history(const history_type& history)
        requires detail::HistoryKeeping<PointsType>
    {
        return points_.take_history(history);
    }

    /// Properties of a section and samples of its fibers at the strain that the point shows,
    /// from the committed state. Empty for a point that is not a section.
    [[nodiscard]] SectionSnapshot section_snapshot() const
    {
        return detail::point_section_snapshot(points_, 0, strain_);
    }

    /// Demand of the criteria of the material at the last commit, 1 at the limit and 0 without any.
    [[nodiscard]] double demand() const
    {
        if constexpr (DemandPoints<PointsType>) {
            return points_.demand(0);
        } else {
            return 0.0;
        }
    }

    /// Name of the criterion that gives demand(), empty when it declares none.
    [[nodiscard]] std::string_view demand_name() const
    {
        if constexpr (DemandPoints<PointsType>) {
            return points_.demand_name(0);
        } else {
            return {};
        }
    }

    /// Writes the fields that the point exports, those of its committed variables.
    ///
    /// \param out  sink that receives the fields
    void fields(FieldSink& out) const { points_.fields(0, out); }

    /// The named record of the fields of the point, by value. See mat::named_record.
    [[nodiscard]] FieldSnapshot named_fields() const
    {
        return detail::point_named_fields(points_, 0);
    }

    /// The law of the point, when the set shows it.
    [[nodiscard]] decltype(auto) law() const noexcept
        requires requires(const PointsType& points) { points.law(); }
    {
        return points_.law();
    }

    /// The set of one point that keeps the internal variables.
    [[nodiscard]] const PointsType& points() const noexcept { return points_; }

private:
    PointsType points_;
    strain_type strain_{};
};

/// A point takes its space and the type of its set from the set.
template <class Points>
    requires requires { typename Points::space_type; }
MaterialPoint(Points) -> MaterialPoint<typename Points::space_type, Points>;

/// The space of a block is the one of its points.
template <class Points>
    requires requires { typename Points::space_type; }
Block(Points) -> Block<typename Points::space_type>;

} // namespace fall_n::mat
