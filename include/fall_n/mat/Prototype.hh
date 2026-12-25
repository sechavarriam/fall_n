// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// mat::Prototype, a material with the type of its points erased: the response of a law with,
/// when the law needs one, the source of what it reads from the hosts of its points, or any other
/// mat::TypedMaterial. It has no state. The points that it makes have one, so two bodies made of
/// the same prototype share the law and not the history.

#include <concepts>
#include <cstddef>
#include <memory>
#include <utility>

#include <fall_n/mat/Block.hh>
#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/HostPoint.hh>
#include <fall_n/mat/LawMaterial.hh>
#include <fall_n/mat/PointBlock.hh>
#include <fall_n/mat/PointCriterion.hh>

namespace fall_n::mat {

namespace detail {

/// What a prototype does, behind virtual functions.
template <ConstitutiveSpace Space>
class PrototypeInterface {
public:
    virtual ~PrototypeInterface() = default;
    [[nodiscard]] virtual Block<Space> points(std::size_t num_points, AnyRef host) const = 0;
    [[nodiscard]] virtual Block<Space> points(std::size_t num_points) const = 0;
    [[nodiscard]] virtual SpaceTangent<Space> initial_tangent() const = 0;
};

/// A typed material behind the interface.
template <TypedMaterial MaterialType>
class TypedPrototype final : public PrototypeInterface<typename MaterialType::space_type> {
    using Space = typename MaterialType::space_type;

public:
    explicit TypedPrototype(MaterialType material) : material_{std::move(material)} {}

    [[nodiscard]] Block<Space> points(std::size_t num_points, AnyRef host) const override
    {
        return Block<Space>{material_.points(num_points, host)};
    }
    [[nodiscard]] Block<Space> points(std::size_t num_points) const override
    {
        return Block<Space>{hostless_points(material_, num_points)};
    }
    [[nodiscard]] SpaceTangent<Space> initial_tangent() const override
    {
        return virgin_tangent(material_);
    }

private:
    MaterialType material_;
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
    explicit Prototype(LawType law) : Prototype{LawMaterial<LawType>{std::move(law)}}
    {
    }

    /// Material of a law that reads a host context.
    ///
    /// \param law     the law, copied and never changed afterwards
    /// \param source  source(at) gives the host context of the HostPoint at
    template <class LawType, HostContextSource<LawType> Source>
    Prototype(LawType law, Source source)
        : Prototype{LawMaterial<LawType, Source>{std::move(law), std::move(source)}}
    {
    }

    /// Any typed material with the type of its points erased, such as a LawMaterial or a fiber
    /// section.
    ///
    /// \param material  the material, copied and never changed afterwards
    template <class MaterialType>
        requires(!std::same_as<MaterialType, Prototype> && TypedMaterial<MaterialType> &&
                 std::same_as<typename MaterialType::space_type, Space>)
    explicit Prototype(MaterialType material)
        : holder_{std::make_shared<const detail::TypedPrototype<MaterialType>>(std::move(material))}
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
        return Prototype{LawMaterial<LawType, Absent, StoragePolicy>{std::move(law)}};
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
            LawMaterial<LawType, Source, StoragePolicy>{std::move(law), std::move(source)}};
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
        return Prototype{CriterionMaterial<Prototype, Criterion>{*this, std::move(criterion)}};
    }

    /// Virgin points of this material for a host that is already a reference.
    ///
    /// \param num_points  number of points
    /// \param host        host of the points, read during the call only
    /// \throws fall_n::Error of kind usage when the source of the context expects another host
    [[nodiscard]] Block<Space> points(std::size_t num_points, AnyRef host) const
    {
        return holder_->points(num_points, host);
    }

    /// Virgin points without a host. A law that reads a host context gets its neutral one.
    ///
    /// \param num_points  number of points
    [[nodiscard]] Block<Space> points(std::size_t num_points) const
    {
        return holder_->points(num_points);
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
        return MaterialPoint<Space>{holder_->points(1)};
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
    std::shared_ptr<const detail::PrototypeInterface<Space>> holder_;
};

/// The space of a material is the one of its law.
template <class LawType, class... Source>
    requires requires { typename LawType::space_type; }
Prototype(LawType, Source...) -> Prototype<typename LawType::space_type>;

} // namespace fall_n::mat
