// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// mat::Prototype, a material: the response of a law with, when the law needs one, the source of
/// what it reads from the hosts of its points. It has no state. The points that it makes have
/// one, so two bodies made of the same prototype share the law and not the history.

#include <concepts>
#include <cstddef>
#include <memory>
#include <utility>

#include <fall_n/mat/Block.hh>
#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/HostPoint.hh>
#include <fall_n/mat/PointBlock.hh>
#include <fall_n/mat/PointCriterion.hh>

namespace fall_n::mat {

/// A material made of others, such as a fiber section.
///
/// points(n, host) makes n virgin points of its space for a host.
///
/// \tparam Composite  composite type
template <class Composite>
concept CompositeMaterial =
    requires { typename Composite::space_type; } && std::copy_constructible<Composite> &&
    requires(const Composite& composite, std::size_t n, AnyRef host) {
        { composite.points(n, host) } -> MaterialPoints<typename Composite::space_type>;
    };

namespace detail {

/// What a prototype does, behind virtual functions.
template <ConstitutiveSpace Space>
class PrototypeInterface {
public:
    virtual ~PrototypeInterface() = default;
    [[nodiscard]] virtual Block<Space> points(std::size_t num_points, AnyRef host) const = 0;
    [[nodiscard]] virtual Block<Space> point() const = 0;
    [[nodiscard]] virtual SpaceTangent<Space> initial_tangent() const = 0;
};

/// A law whose points need nothing from their host. The law is that of a block without points.
template <class LawType, template <class> class StoragePolicy>
class LawPrototype final : public PrototypeInterface<typename LawType::space_type> {
    using Space = typename LawType::space_type;

public:
    explicit LawPrototype(LawType law) : like_{std::move(law), 0} {}

    [[nodiscard]] Block<Space> points(std::size_t num_points, AnyRef) const override
    {
        return Block<Space>{like_.create(num_points)};
    }
    [[nodiscard]] Block<Space> point() const override { return Block<Space>{like_.create(1)}; }
    [[nodiscard]] SpaceTangent<Space> initial_tangent() const override
    {
        return like_.initial_tangent();
    }

private:
    PointBlock<LawType, StoragePolicy> like_;
};

/// A law with the source of its host context.
template <class LawType, template <class> class StoragePolicy, HostContextSource<LawType> Source>
class HostedPrototype final : public PrototypeInterface<typename LawType::space_type> {
    using Space = typename LawType::space_type;

public:
    HostedPrototype(LawType law, Source source)
        : like_{std::move(law), 0, source}, source_{std::move(source)}
    {
    }

    [[nodiscard]] Block<Space> points(std::size_t num_points, AnyRef host) const override
    {
        return Block<Space>{like_.create(num_points, source_, host)};
    }
    [[nodiscard]] Block<Space> point() const override
    {
        const auto neutral = [this](const HostPoint&) { return neutral_host_context(like_.law()); };
        return Block<Space>{like_.create(1, neutral, AnyRef{})};
    }
    [[nodiscard]] SpaceTangent<Space> initial_tangent() const override
    {
        return like_.initial_tangent();
    }

private:
    PointBlock<LawType, StoragePolicy> like_;
    Source source_;
};

/// A material made of others.
template <CompositeMaterial Composite>
class CompositePrototype final : public PrototypeInterface<typename Composite::space_type> {
    using Space = typename Composite::space_type;

public:
    explicit CompositePrototype(Composite composite) : composite_{std::move(composite)} {}

    [[nodiscard]] Block<Space> points(std::size_t num_points, AnyRef host) const override
    {
        return Block<Space>{composite_.points(num_points, host)};
    }
    [[nodiscard]] Block<Space> point() const override { return points(1, AnyRef{}); }
    [[nodiscard]] SpaceTangent<Space> initial_tangent() const override
    {
        return composite_.points(0, AnyRef{}).initial_tangent();
    }

private:
    Composite composite_;
};

/// Another prototype whose points carry a criterion.
template <PointCriterion Criterion>
class CriterionPrototype final : public PrototypeInterface<typename Criterion::space_type> {
    using Space = typename Criterion::space_type;
    using Interface = PrototypeInterface<Space>;

public:
    CriterionPrototype(std::shared_ptr<const Interface> material, Criterion criterion)
        : material_{std::move(material)}, criterion_{std::move(criterion)}
    {
    }

    [[nodiscard]] Block<Space> points(std::size_t num_points, AnyRef host) const override
    {
        return follow(material_->points(num_points, host));
    }
    [[nodiscard]] Block<Space> point() const override { return follow(material_->point()); }
    [[nodiscard]] SpaceTangent<Space> initial_tangent() const override
    {
        return material_->initial_tangent();
    }

private:
    [[nodiscard]] Block<Space> follow(Block<Space> points) const
    {
        return Block<Space>{CriterionPoints{std::move(points), criterion_}};
    }

    std::shared_ptr<const Interface> material_;
    Criterion criterion_;
};

} // namespace detail

/// A material: a law and, when the law reads a host context, the source that computes it.
///
/// It is immutable and has no state. A copy is the same material and costs a pointer. The state
/// belongs to the points that it makes: points(n, host) for an element or a section, and point()
/// for one on its own.
///
/// \code
/// const Prototype steel{MenegottoPinto{{.E = 200e3, .fy = 420.0, .b = 0.01}}};
/// auto point = steel.point();
/// point.commit(strain);
/// \endcode
///
/// \tparam Space  constitutive space of the law
template <ConstitutiveSpace Space>
class Prototype {
public:
    /// Constitutive space of the material.
    using space_type = Space;

    /// Material of a law that reads nothing from its host.
    ///
    /// \param law  the law, copied and never changed afterwards
    template <class LawType>
        requires(!std::same_as<LawType, Prototype> && ConstitutiveLaw<LawType> &&
                 std::same_as<HostContextOf<LawType>, Absent>)
    explicit Prototype(LawType law) : Prototype{with_storage<DefaultStorage>(std::move(law))}
    {
    }

    /// Material of a law that reads a host context.
    ///
    /// \param law     the law, copied and never changed afterwards
    /// \param source  source(at) gives the host context of the HostPoint at
    template <class LawType, HostContextSource<LawType> Source>
    Prototype(LawType law, Source source)
        : Prototype{with_storage<DefaultStorage>(std::move(law), std::move(source))}
    {
    }

    /// Material made of others, such as a fiber section.
    ///
    /// \param composite  the composite, copied and never changed afterwards
    template <class Composite>
        requires(!std::same_as<Composite, Prototype> && !ConstitutiveLaw<Composite> &&
                 CompositeMaterial<Composite>)
    explicit Prototype(Composite composite)
        : Prototype{
              std::make_shared<const detail::CompositePrototype<Composite>>(std::move(composite))}
    {
    }

    /// Material whose points keep α in a storage chosen by hand, such as OneSlot.
    ///
    /// \tparam StoragePolicy  storage of α per point
    /// \param law  a law that reads nothing from its host
    template <template <class> class StoragePolicy, ConstitutiveLaw LawType>
        requires std::same_as<HostContextOf<LawType>, Absent>
    [[nodiscard]] static Prototype with_storage(LawType law)
    {
        return Prototype{
            std::make_shared<const detail::LawPrototype<LawType, StoragePolicy>>(std::move(law))};
    }

    /// The same for a law that reads a host context.
    ///
    /// \tparam StoragePolicy  storage of α per point
    /// \param law     the law
    /// \param source  source(at) gives the host context of the HostPoint at
    template <template <class> class StoragePolicy,
              ConstitutiveLaw LawType,
              HostContextSource<LawType> Source>
    [[nodiscard]] static Prototype with_storage(LawType law, Source source)
    {
        return Prototype{
            std::make_shared<const detail::HostedPrototype<LawType, StoragePolicy, Source>>(
                std::move(law), std::move(source))};
    }

    /// The same material with a failure criterion that follows each of its points.
    ///
    /// The response does not change. The variables of the criterion belong to the points, and
    /// their demand is the demand of the points. Several criteria can be added.
    ///
    /// \param criterion  a PointCriterion of the space of the material
    template <PointCriterion Criterion>
        requires std::same_as<typename Criterion::space_type, Space>
    [[nodiscard]] Prototype with(Criterion criterion) const
    {
        return Prototype{std::make_shared<const detail::CriterionPrototype<Criterion>>(
            holder_, std::move(criterion))};
    }

    /// Virgin points of this material for a host.
    ///
    /// \param num_points  number of points
    /// \param host        host of the points, read during the call only
    /// \throws fall_n::Error of kind usage when the source of the context expects another host
    template <class HostType>
    [[nodiscard]] Block<Space> points(std::size_t num_points, const HostType& host) const
    {
        return holder_->points(num_points, AnyRef::from(host));
    }

    /// One virgin point without a host. A law that reads a host context gets its neutral one.
    [[nodiscard]] MaterialPoint<Space> point() const
    {
        return MaterialPoint<Space>{holder_->point()};
    }

    /// Tangent D₀ of the virgin material at zero strain.
    ///
    /// \throws fall_n::DomainError when the law has no solution there
    [[nodiscard]] SpaceTangent<Space> initial_tangent() const { return holder_->initial_tangent(); }

    /// Whether two materials are the same object, a copy of one another.
    [[nodiscard]] friend bool operator==(const Prototype& a, const Prototype& b) noexcept
    {
        return a.holder_ == b.holder_;
    }

private:
    explicit Prototype(std::shared_ptr<const detail::PrototypeInterface<Space>> holder)
        : holder_{std::move(holder)}
    {
    }

    std::shared_ptr<const detail::PrototypeInterface<Space>> holder_;
};

/// The space of a material is the one of its law.
template <class LawType, class... Source>
    requires requires { typename LawType::space_type; }
Prototype(LawType, Source...) -> Prototype<typename LawType::space_type>;

} // namespace fall_n::mat
