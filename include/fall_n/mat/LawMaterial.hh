// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Materials whose points have a type known when compiling. mat::TypedMaterial is the notion, and
/// mat::LawMaterial and mat::CriterionMaterial are the ones of a law and of a law with a failure
/// criterion. A host that names the type of its points evaluates them without an indirect call.
/// Material erases any of them.

#include <concepts>
#include <cstddef>
#include <utility>

#include <fall_n/mat/Block.hh>
#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/HostPoint.hh>
#include <fall_n/mat/PointBlock.hh>
#include <fall_n/mat/PointCriterion.hh>
#include <fall_n/mat/StateStorage.hh>

namespace fall_n::mat {

/// A material that makes points of one type.
///
/// It has no state and it is copied as a value. points(n, host) makes n virgin points of its
/// space for a host, which is read during the call only. A model may also offer points(n), points
/// without a host, and initial_tangent().
///
/// \tparam MaterialType  material type
template <class MaterialType>
concept TypedMaterial =
    requires { typename MaterialType::space_type; } && std::copy_constructible<MaterialType> &&
    requires(const MaterialType& material, std::size_t n, AnyRef host) {
        { material.points(n, host) } -> MaterialPoints<typename MaterialType::space_type>;
    };

/// Type of the points that a material makes.
///
/// \tparam MaterialType  a TypedMaterial
template <TypedMaterial MaterialType>
using PointsOf = decltype(std::declval<const MaterialType&>().points(std::size_t{}, AnyRef{}));

namespace detail {

/// A material that makes points without a host, points(n).
template <class MaterialType>
concept MakesLoosePoints =
    requires(const MaterialType& material, std::size_t num_points) { material.points(num_points); };

/// A material that gives the tangent of its virgin state itself, initial_tangent().
template <class MaterialType>
concept GivesVirginTangent = requires(const MaterialType& material) { material.initial_tangent(); };

/// Points of a material without a host. A material that does not make them takes an empty host.
template <TypedMaterial MaterialType>
[[nodiscard]] PointsOf<MaterialType> hostless_points(const MaterialType& material,
                                                     std::size_t num_points)
{
    if constexpr (MakesLoosePoints<MaterialType>) {
        return material.points(num_points);
    } else {
        return material.points(num_points, AnyRef{});
    }
}

/// Tangent D₀ of a virgin material, from the material or from its points.
template <TypedMaterial MaterialType>
[[nodiscard]] SpaceTangent<typename MaterialType::space_type>
virgin_tangent(const MaterialType& material)
{
    if constexpr (GivesVirginTangent<MaterialType>) {
        return material.initial_tangent();
    } else {
        return hostless_points(material, 0).initial_tangent();
    }
}

/// What a law takes as the source of its host context: nothing, or a source of that context. A
/// law that reads no host context takes nothing.
template <class Source, class LawType>
concept LawSource = ConstitutiveLaw<LawType> &&
                    (std::same_as<Source, Absent> || HostContextSource<Source, LawType>);

} // namespace detail

/// A material with a failure criterion that follows each of its points.
///
/// The response is that of the material. The variables of the criterion belong to the points.
///
/// \tparam Inner      material whose points the criterion follows
/// \tparam Criterion  a PointCriterion of the space of the material
template <TypedMaterial Inner, PointCriterion Criterion>
    requires std::same_as<typename Criterion::space_type, typename Inner::space_type>
class CriterionMaterial {
public:
    /// Constitutive space of the material.
    using space_type = typename Inner::space_type;
    /// Points that the material makes.
    using points_type = CriterionPoints<PointsOf<Inner>, Criterion>;

    /// A material with a criterion.
    ///
    /// \param material   the material, copied
    /// \param criterion  the criterion, copied and never changed afterwards
    CriterionMaterial(Inner material, Criterion criterion)
        : material_{std::move(material)}, criterion_{std::move(criterion)}
    {
    }

    /// Virgin points for a host.
    ///
    /// \param num_points  number of points
    /// \param host        host of the points, read during the call only
    [[nodiscard]] points_type points(std::size_t num_points, AnyRef host) const
    {
        return points_type{material_.points(num_points, host), criterion_};
    }

    /// Virgin points without a host.
    ///
    /// \param num_points  number of points
    [[nodiscard]] points_type points(std::size_t num_points) const
    {
        return points_type{detail::hostless_points(material_, num_points), criterion_};
    }

    /// One virgin point on its own, with its criterion. It keeps its strain.
    [[nodiscard]] MaterialPoint<space_type, points_type> point() const
    {
        return MaterialPoint<space_type, points_type>{points(1)};
    }

    /// Tangent D₀ of the virgin material at zero strain.
    [[nodiscard]] SpaceTangent<space_type> initial_tangent() const
    {
        return detail::virgin_tangent(material_);
    }

    /// The same material with one more criterion.
    ///
    /// \param criterion  a PointCriterion of the space of the material
    template <PointCriterion Another>
        requires std::same_as<typename Another::space_type, space_type>
    [[nodiscard]] auto with(Another criterion) const
    {
        return CriterionMaterial<CriterionMaterial, Another>{*this, std::move(criterion)};
    }

private:
    Inner material_;
    Criterion criterion_;
};

/// The material of one law, with the type of the law in its own.
///
/// It keeps the law and, when it was given one, the source that computes the host context of each
/// point. Without a source, every point of a law that reads a host context gets the neutral one,
/// neutral_host_context(law). Its points are a PointBlock of the law, so a host that holds them
/// evaluates the law in line.
///
/// \code
/// const LawMaterial steel{MenegottoPinto{{.E = 200e3, .fy = 420.0, .b = 0.01}}};
/// auto bars = steel.points(4);
/// \endcode
///
/// \tparam LawType        the law
/// \tparam Source         source of the host context, or Absent for none
/// \tparam StoragePolicy  storage of α per point
template <ConstitutiveLaw LawType,
          class Source = Absent,
          template <class> class StoragePolicy = DefaultStorage>
    requires detail::LawSource<Source, LawType>
class LawMaterial {
public:
    /// Constitutive space of the law.
    using space_type = typename LawType::space_type;
    /// The law.
    using law_type = LawType;
    /// Points that the material makes.
    using points_type = PointBlock<LawType, StoragePolicy>;

    /// Material of a law without a source. A law that reads a host context gets its neutral one at
    /// every point.
    ///
    /// \param law  the law, copied and never changed afterwards
    explicit LawMaterial(LawType law)
        requires std::same_as<Source, Absent>
        : like_{std::move(law), 0}
    {
    }

    /// Material of a law that reads a host context, with the source that computes it.
    ///
    /// \param law     the law, copied and never changed afterwards
    /// \param source  source(at) gives the host context of the HostPoint at
    LawMaterial(LawType law, Source source)
        requires(!std::same_as<Source, Absent>)
        : like_{std::move(law), 0, source}, source_{std::move(source)}
    {
    }

    /// Virgin points for a host.
    ///
    /// \param num_points  number of points
    /// \param host        host of the points, read during the call only
    /// \throws fall_n::Error of kind usage when the source of the context expects another host
    [[nodiscard]] points_type points(std::size_t num_points, AnyRef host) const
    {
        if constexpr (std::same_as<Source, Absent>) {
            return like_.create(num_points);
        } else {
            return like_.create(num_points, source_, host);
        }
    }

    /// Virgin points without a host. A law that reads a host context gets its neutral one.
    ///
    /// \param num_points  number of points
    [[nodiscard]] points_type points(std::size_t num_points) const
    {
        return like_.create(num_points);
    }

    /// One virgin point on its own, with the type of the law visible. It keeps its strain.
    [[nodiscard]] MaterialPoint<space_type, points_type> point() const
    {
        return MaterialPoint<space_type, points_type>{points(1)};
    }

    /// Tangent D₀ of the virgin material at zero strain.
    ///
    /// \throws fall_n::DomainError when the law has no solution there
    [[nodiscard]] SpaceTangent<space_type> initial_tangent() const
    {
        return like_.initial_tangent();
    }

    /// The law.
    [[nodiscard]] const LawType& law() const noexcept { return like_.law(); }

    /// The same material with a failure criterion that follows each of its points.
    ///
    /// \param criterion  a PointCriterion of the space of the law
    template <PointCriterion Criterion>
        requires std::same_as<typename Criterion::space_type, space_type>
    [[nodiscard]] auto with(Criterion criterion) const
    {
        return CriterionMaterial<LawMaterial, Criterion>{*this, std::move(criterion)};
    }

private:
    // A block without points, which holds the law that the points of the material share.
    points_type like_;
    [[no_unique_address]] Source source_{};
};

namespace detail {

/// A law whose typed material, the mat::LawMaterial of the law, builds a host of type Host at a
/// place of type Place: the host keeps points typed by the law.
///
/// \tparam LawType  the law
/// \tparam Host     host type, such as an element
/// \tparam Place    what the host is built at before its material, such as a pointer to a cell
template <class LawType, class Host, class Place>
concept PointsLaw =
    ConstitutiveLaw<LawType> && std::constructible_from<Host, Place, const LawMaterial<LawType>&>;

} // namespace detail

} // namespace fall_n::mat
