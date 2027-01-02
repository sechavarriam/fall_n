// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// fall_n::Material, a material: the response functional of a law with, when the law needs one,
/// the source of what it reads from the hosts of its points, or any other mat::TypedMaterial,
/// with the type of its points erased [Iglberger2023_DesignPrinciplesCpp]. It has no state. The
/// points that it makes have one, so two bodies made of the same material share the law and not
/// the history. mixed_points makes the points of a host from one material per point, and
/// mat::AnyRef carries the internal variables that a point gives or takes.

#include <concepts>
#include <cstddef>
#include <string_view>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include <fall_n/Error.hh>
#include <fall_n/mat/Block.hh>
#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/FieldSink.hh>
#include <fall_n/mat/FieldSnapshot.hh>
#include <fall_n/mat/HostPoint.hh>
#include <fall_n/mat/LawMaterial.hh>
#include <fall_n/mat/PointBlock.hh>
#include <fall_n/mat/PointCriterion.hh>
#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/mat/spaces.hh>

namespace fall_n {

namespace mat {

namespace detail {

/// What a material does, behind virtual functions.
template <ConstitutiveSpace Space>
class MaterialInterface {
public:
    virtual ~MaterialInterface() = default;
    [[nodiscard]] virtual Block<Space> points(std::size_t num_points, AnyRef host) const = 0;
    [[nodiscard]] virtual Block<Space> points(std::size_t num_points) const = 0;
    [[nodiscard]] virtual SpaceTangent<Space> initial_tangent() const = 0;
};

/// A typed material behind the interface.
template <TypedMaterial MaterialType>
class MaterialHolder final : public MaterialInterface<typename MaterialType::space_type> {
    using Space = typename MaterialType::space_type;

public:
    explicit MaterialHolder(MaterialType material) : material_{std::move(material)} {}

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

} // namespace mat

/// A material: a law and, when it was given one, the source of the host context of its points.
///
/// It is immutable and has no state. A copy is the same material and costs a pointer. The state
/// belongs to the points that it makes: points(n, host) for an element or a section, and point()
/// for one on its own.
///
/// \code
/// const Material steel{mat::MenegottoPinto{{.E = 200e3, .fy = 420.0, .b = 0.01}}};
/// auto point = steel.point();
/// point.commit(strain);
/// \endcode
///
/// \tparam Space  constitutive space of the law
template <mat::ConstitutiveSpace Space>
class Material {
public:
    /// Constitutive space of the material.
    using space_type = Space;

    /// Material of a law without a source. A law that reads a host context gets its neutral one,
    /// mat::neutral_host_context(law), at every point.
    ///
    /// \param law  the law, copied and never changed afterwards
    template <class LawType>
        requires(!std::same_as<LawType, Material> && mat::ConstitutiveLaw<LawType> &&
                 std::same_as<typename LawType::space_type, Space>)
    explicit Material(LawType law) : Material{mat::LawMaterial<LawType>{std::move(law)}}
    {
    }

    /// Material of a law that reads a host context, with the source that computes it.
    ///
    /// \param law     the law, copied and never changed afterwards
    /// \param source  source(at) gives the host context of the HostPoint at
    template <class LawType, mat::HostContextSource<LawType> Source>
        requires std::same_as<typename LawType::space_type, Space>
    Material(LawType law, Source source)
        : Material{mat::LawMaterial<LawType, Source>{std::move(law), std::move(source)}}
    {
    }

    /// Any typed material with the type of its points erased, such as a mat::LawMaterial or a
    /// fiber section.
    ///
    /// \param material  the material, copied and never changed afterwards
    template <class MaterialType>
        requires(!std::same_as<MaterialType, Material> && mat::TypedMaterial<MaterialType> &&
                 std::same_as<typename MaterialType::space_type, Space>)
    explicit Material(MaterialType material)
        : holder_{std::make_shared<const mat::detail::MaterialHolder<MaterialType>>(
              std::move(material))}
    {
    }

    /// Material whose points keep α in a storage chosen by hand, such as mat::OneSlot.
    ///
    /// \tparam StoragePolicy  storage of α per point
    /// \param law  the law; one that reads a host context gets its neutral one at every point
    template <template <class> class StoragePolicy, mat::ConstitutiveLaw LawType>
    [[nodiscard]] static Material with_storage(LawType law)
    {
        return Material{mat::LawMaterial<LawType, mat::Absent, StoragePolicy>{std::move(law)}};
    }

    /// The same for a law that reads a host context, with the source that computes it.
    ///
    /// \tparam StoragePolicy  storage of α per point
    /// \param law     the law
    /// \param source  source(at) gives the host context of the HostPoint at
    template <template <class> class StoragePolicy,
              mat::ConstitutiveLaw LawType,
              mat::HostContextSource<LawType> Source>
    [[nodiscard]] static Material with_storage(LawType law, Source source)
    {
        return Material{
            mat::LawMaterial<LawType, Source, StoragePolicy>{std::move(law), std::move(source)}};
    }

    /// The same material with a failure criterion that follows each of its points.
    ///
    /// The response does not change. The variables of the criterion belong to the points, and
    /// their demand is the demand of the points. Several criteria can be added.
    ///
    /// \param criterion  a mat::PointCriterion of the space of the material
    template <mat::PointCriterion Criterion>
        requires std::same_as<typename Criterion::space_type, Space>
    [[nodiscard]] Material with(Criterion criterion) const
    {
        return Material{mat::CriterionMaterial<Material, Criterion>{*this, std::move(criterion)}};
    }

    /// Virgin points of this material for a host that is already a reference.
    ///
    /// \param num_points  number of points
    /// \param host        host of the points, read during the call only
    /// \throws fall_n::Error of kind usage when the source of the context expects another host
    [[nodiscard]] mat::Block<Space> points(std::size_t num_points, mat::AnyRef host) const
    {
        return holder_->points(num_points, host);
    }

    /// Virgin points without a host. A law that reads a host context gets its neutral one.
    ///
    /// \param num_points  number of points
    [[nodiscard]] mat::Block<Space> points(std::size_t num_points) const
    {
        return holder_->points(num_points);
    }

    /// Virgin points of this material for a host.
    ///
    /// \param num_points  number of points
    /// \param host        host of the points, read during the call only
    /// \throws fall_n::Error of kind usage when the source of the context expects another host
    template <class HostType>
    [[nodiscard]] mat::Block<Space> points(std::size_t num_points, const HostType& host) const
    {
        return holder_->points(num_points, mat::AnyRef::from(host));
    }

    /// One virgin point without a host. A law that reads a host context gets its neutral one.
    [[nodiscard]] mat::MaterialPoint<Space> point() const
    {
        return mat::MaterialPoint<Space>{holder_->points(1)};
    }

    /// Tangent D₀ of the virgin material at zero strain.
    ///
    /// \throws fall_n::DomainError when the law has no solution there
    [[nodiscard]] mat::SpaceTangent<Space> initial_tangent() const
    {
        return holder_->initial_tangent();
    }

    /// Whether two materials are the same object, a copy of one another.
    [[nodiscard]] friend bool operator==(const Material& a, const Material& b) noexcept
    {
        return a.holder_ == b.holder_;
    }

private:
    std::shared_ptr<const mat::detail::MaterialInterface<Space>> holder_;
};

/// The space of a material is the one of its law.
template <class LawType, class... Source>
    requires requires { typename LawType::space_type; }
Material(LawType, Source...) -> Material<typename LawType::space_type>;

namespace mat::detail {

/// The points of a host whose points are of different materials: one material per point, each
/// behind its own block of one point. The points have no host: a law that reads a host context
/// gets its neutral one.
template <ConstitutiveSpace Space>
class MixedPoints {
public:
    using space_type = Space;
    using strain_type = typename Space::strain_type;
    using stress_type = typename Space::stress_type;
    using tangent_type = SpaceTangent<Space>;
    using history_type = BlocksHistory;

    /// \throws fall_n::Error of kind usage without any material
    explicit MixedPoints(std::span<const Material<Space>> per_point)
    {
        if (per_point.empty()) {
            throw Error{ErrorKind::usage,
                        "fall_n::mixed_points: a host needs the material of at least one point"};
        }
        points_.reserve(per_point.size());
        for (const auto& material : per_point) {
            points_.push_back(material.points(1));
        }
    }

    [[nodiscard]] std::size_t num_points() const noexcept { return points_.size(); }

    LawStatus respond(std::size_t i,
                      const LawCause<Space>& k,
                      stress_type& stress,
                      tangent_type* tangent = nullptr)
    {
        return points_[i].respond(0, k, stress, tangent);
    }

    LawStatus linearize(std::size_t i, const LawCause<Space>& k, tangent_type& tangent)
    {
        return points_[i].linearize(0, k, tangent);
    }

    LawStatus commit(std::size_t i, const LawCause<Space>& k) { return points_[i].commit(0, k); }

    void revert()
    {
        for (auto& point : points_) {
            point.revert();
        }
    }

    [[nodiscard]] stress_type stress(std::size_t i, const LawCause<Space>& k) const
    {
        return points_[i].stress(0, k);
    }

    [[nodiscard]] tangent_type tangent(std::size_t i, const LawCause<Space>& k) const
    {
        return points_[i].tangent(0, k);
    }

    [[nodiscard]] tangent_type initial_tangent() const { return points_.front().initial_tangent(); }

    [[nodiscard]] tangent_type initial_tangent(std::size_t i) const
    {
        return points_[i].initial_tangent(0);
    }

    [[nodiscard]] bool takes_variables(std::size_t i) const
    {
        return points_[i].takes_variables(0);
    }

    [[nodiscard]] FieldSnapshot named_fields(std::size_t i) const
    {
        return points_[i].named_fields(0);
    }

    [[nodiscard]] AnyRef variables_ref(std::size_t i) const { return points_[i].variables_ref(0); }

    void set_variables(std::size_t i, AnyRef alpha) { points_[i].set_variables(0, alpha); }

    void history(history_type& out) const
    {
        out.count = points_.size();
        out.blocks.resize(points_.size());
        for (std::size_t i = 0; i < points_.size(); ++i) {
            points_[i].history(out.blocks[i]);
        }
    }

    [[nodiscard]] bool can_take_history(const history_type& history) const
    {
        if (history.blocks.size() != points_.size()) {
            return false;
        }
        for (std::size_t i = 0; i < points_.size(); ++i) {
            if (!points_[i].can_take_history(history.blocks[i])) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] bool take_history(const history_type& history)
    {
        if (!can_take_history(history)) {
            return false;
        }
        for (std::size_t i = 0; i < points_.size(); ++i) {
            (void)points_[i].take_history(history.blocks[i]);
        }
        return true;
    }

    [[nodiscard]] double demand(std::size_t i) const { return points_[i].demand(0); }

    [[nodiscard]] std::string_view demand_name(std::size_t i) const
    {
        return points_[i].demand_name(0);
    }

    void fields(std::size_t i, FieldSink& out) const { points_[i].fields(0, out); }

    [[nodiscard]] SectionSnapshot section_snapshot(std::size_t i, const strain_type& k) const
    {
        return points_[i].section_snapshot(0, k);
    }

    [[nodiscard]] bool has_memory() const
    {
        for (const auto& point : points_) {
            if (point.has_memory()) {
                return true;
            }
        }
        return false;
    }

private:
    std::vector<Block<Space>> points_;
};

} // namespace mat::detail

/// The points of a host from one material per point, in the order of the list. Each point is a
/// virgin point of its material, without a host.
///
/// \param per_point  the material of each point
/// \throws fall_n::Error of kind usage when the list is empty
template <class Space>
[[nodiscard]] mat::Block<Space> mixed_points(const std::vector<Material<Space>>& per_point)
{
    return mat::Block<Space>{mat::detail::MixedPoints<Space>{per_point}};
}

} // namespace fall_n
