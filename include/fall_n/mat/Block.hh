// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// mat::Block, the material points of one host with the type of their law erased. It serves the
/// containers that mix laws, and as a prototype it makes the points of each host of a model. The
/// erasure is external polymorphism [Cleeland1997_ExternalPolymorphism] with value semantics
/// [Iglberger2023_DesignPrinciplesCpp], one object per block and not one per point.

#include <concepts>
#include <cstddef>
#include <memory>
#include <type_traits>
#include <utility>

#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/HostPoint.hh>
#include <fall_n/mat/PointBlock.hh>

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
                                  const typename Space::strain_type& strain,
                                  AnyRef variables) {
                             { stored.num_points() } -> std::convertible_to<std::size_t>;
                             { points.respond(i, k, stress, &tangent) } -> std::same_as<LawStatus>;
                             { points.linearize(i, k, tangent) } -> std::same_as<LawStatus>;
                             { points.commit(i, k) } -> std::same_as<LawStatus>;
                             points.revert();
                             { stored.stress(i, k) } -> std::same_as<typename Space::stress_type>;
                             { stored.tangent(i, k) } -> std::same_as<SpaceTangent<Space>>;
                             { stored.initial_tangent() } -> std::same_as<SpaceTangent<Space>>;
                             {
                                 stored.strain(i)
                             } -> std::convertible_to<typename Space::strain_type>;
                             points.set_strain(i, strain);
                             { stored.variables_ref(i) } -> std::same_as<AnyRef>;
                             points.set_variables(i, variables);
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
    [[nodiscard]] virtual std::unique_ptr<BlockInterface> create(std::size_t num_points,
                                                                 AnyRef host) const = 0;
    [[nodiscard]] virtual std::size_t num_points() const = 0;
    virtual LawStatus respond(std::size_t i,
                              const LawCause<Space>& k,
                              stress_type& stress,
                              tangent_type* tangent) = 0;
    virtual LawStatus linearize(std::size_t i, const LawCause<Space>& k, tangent_type& tangent) = 0;
    virtual LawStatus commit(std::size_t i, const LawCause<Space>& k) = 0;
    virtual void revert() = 0;
    [[nodiscard]] virtual stress_type stress(std::size_t i, const LawCause<Space>& k) const = 0;
    [[nodiscard]] virtual tangent_type tangent(std::size_t i, const LawCause<Space>& k) const = 0;
    [[nodiscard]] virtual tangent_type initial_tangent() const = 0;
    [[nodiscard]] virtual strain_type strain(std::size_t i) const = 0;
    virtual void set_strain(std::size_t i, const strain_type& k) = 0;
    [[nodiscard]] virtual AnyRef variables(std::size_t i) const = 0;
    virtual void set_variables(std::size_t i, AnyRef alpha) = 0;

protected:
    BlockInterface() = default;
    BlockInterface(const BlockInterface&) = default;
    BlockInterface& operator=(const BlockInterface&) = default;
};

/// A set of points and the callable create(num_points, host) that makes virgin sets like it.
template <ConstitutiveSpace Space, MaterialPoints<Space> Points, class Factory>
class BlockHolder final : public BlockInterface<Space> {
    using Base = BlockInterface<Space>;

public:
    using typename Base::strain_type;
    using typename Base::stress_type;
    using typename Base::tangent_type;

    BlockHolder(Points points, Factory factory)
        : points_{std::move(points)}, factory_{std::move(factory)}
    {
    }

    [[nodiscard]] std::unique_ptr<Base> clone() const override
    {
        return std::make_unique<BlockHolder>(*this);
    }
    [[nodiscard]] std::unique_ptr<Base> create(std::size_t num_points, AnyRef host) const override
    {
        return std::make_unique<BlockHolder>(factory_(points_, num_points, host), factory_);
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
    [[nodiscard]] strain_type strain(std::size_t i) const override { return points_.strain(i); }
    void set_strain(std::size_t i, const strain_type& k) override { points_.set_strain(i, k); }
    [[nodiscard]] AnyRef variables(std::size_t i) const override
    {
        return points_.variables_ref(i);
    }
    void set_variables(std::size_t i, AnyRef alpha) override { points_.set_variables(i, alpha); }

private:
    Points points_;
    Factory factory_;
};

} // namespace detail

/// The material points of one host, whatever their law.
///
/// It has the verbs of PointBlock, with one indirect call per verb. Its internal variables cross
/// the boundary as an AnyRef, which checks their type. A copy is deep in the points and shares
/// the immutable law.
///
/// A block is also a prototype: create(n, host) makes n virgin points of the same law for another
/// host. When the law reads a host context, the source given with the law computes it for each
/// point from what the host shows of itself.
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

    /// One virgin point of a law that reads nothing from its host.
    ///
    /// \param law  the law, copied into the block and never changed afterwards
    template <class LawType>
        requires(!std::same_as<LawType, Block> && ConstitutiveLaw<LawType> &&
                 std::same_as<HostContextOf<LawType>, Absent>)
    explicit Block(LawType law) : Block{PointBlock<LawType>{std::move(law), 1}}
    {
    }

    /// One virgin point of a law, with the source of its host context.
    ///
    /// The point has the neutral context of the law, because it has no host yet. The source is
    /// asked when create makes the points of a host.
    ///
    /// \param law     the law, copied into the block and never changed afterwards
    /// \param source  source(at) gives the host context of the HostPoint at
    template <class LawType, HostContextSource<LawType> Source>
        requires(!std::same_as<LawType, Block>)
    Block(const LawType& law, Source source)
        : Block{PointBlock<LawType>{law, 1,
                                    [&law](const HostPoint&) { return neutral_host_context(law); }},
                std::move(source)}
    {
    }

    /// Typed points of a law that reads nothing from its host, for a storage chosen by hand.
    ///
    /// \param points  points to hold
    template <class LawType, template <class> class StoragePolicy>
        requires std::same_as<HostContextOf<LawType>, Absent>
    explicit Block(PointBlock<LawType, StoragePolicy> points)
        : Block{std::move(points),
                [](const auto& like, std::size_t n, AnyRef) { return like.create(n); }, 0}
    {
    }

    /// Typed points with the source of their host context.
    ///
    /// \param points  points to hold
    /// \param source  source(at) gives the host context of the HostPoint at
    template <class LawType,
              template <class> class StoragePolicy,
              HostContextSource<LawType> Source>
    Block(PointBlock<LawType, StoragePolicy> points, Source source)
        : Block{std::move(points),
                [source = std::move(source)](const auto& like, std::size_t n, AnyRef host) {
                    return like.create(n, source, host);
                },
                0}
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

    /// Virgin points of the same law for a host.
    ///
    /// \param num_points  number of points
    /// \param host        host of the points, read during the call only
    /// \throws fall_n::Error of kind usage when the source of the context expects another host
    template <class HostType>
    [[nodiscard]] Block create(std::size_t num_points, const HostType& host) const
    {
        return Block{holder_->create(num_points, AnyRef::from(host))};
    }

    /// Virgin points of the same law without a host, for a law that reads nothing from it.
    ///
    /// \param num_points  number of points
    [[nodiscard]] Block create(std::size_t num_points) const
    {
        return Block{holder_->create(num_points, AnyRef{})};
    }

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

    /// Strain of the last commit or set_strain of point i.
    [[nodiscard]] strain_type strain(std::size_t i) const { return holder_->strain(i); }

    /// Stores the strain that strain(i) reports. α and the trial do not change.
    void set_strain(std::size_t i, const strain_type& k) { holder_->set_strain(i, k); }

    /// Committed internal variables α of point i, empty for a law without memory.
    ///
    /// The reference is valid until the point commits or takes other variables.
    [[nodiscard]] AnyRef variables(std::size_t i) const { return holder_->variables(i); }

    /// Replaces the committed α of point i and discards its trial.
    ///
    /// \throws fall_n::Error of kind usage when alpha is not of the type of the law
    void set_variables(std::size_t i, AnyRef alpha) { holder_->set_variables(i, alpha); }

private:
    using Interface = detail::BlockInterface<Space>;

    /// Holds points with the callable that makes others like them. The int tells this
    /// constructor from the one that takes a source.
    template <MaterialPoints<Space> Points, class Factory>
    Block(Points points, Factory factory, int)
        : holder_{std::make_unique<detail::BlockHolder<Space, Points, Factory>>(std::move(points),
                                                                                std::move(factory))}
    {
    }

    explicit Block(std::unique_ptr<Interface> holder) : holder_{std::move(holder)} {}

    std::unique_ptr<Interface> holder_;
};

/// The space of a block is the one of its law or of its points.
template <class First, class... Rest>
    requires requires { typename First::space_type; }
Block(First, Rest...) -> Block<typename First::space_type>;

} // namespace fall_n::mat
