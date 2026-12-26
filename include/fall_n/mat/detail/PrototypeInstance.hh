// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// One point of a stateless material, mat::Prototype, with the members that the holders of
/// fall_n::Material read from an instance. A fiber section reaches a Material through it.

#include <cstddef>
#include <optional>
#include <utility>

#include <fall_n/mat/Block.hh>
#include <fall_n/mat/FieldSnapshot.hh>
#include <fall_n/mat/HostPoint.hh>
#include <fall_n/mat/Prototype.hh>
#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/mat/State.hh>

namespace fall_n::mat::detail {

/// One point of a stateless material, read as an instance.
///
/// The block of one point keeps the state. The instance keeps the strain that strain() reports,
/// because a point on its own has no host to give it, and the material, which makes the points
/// of a host.
///
/// \tparam Space  constitutive space of the material
template <ConstitutiveSpace Space>
class PrototypeInstance {
public:
    /// Constitutive space of the material.
    using space_type = Space;
    /// Strain type of the space.
    using strain_type = typename Space::strain_type;
    /// Stress type of the space.
    using stress_type = typename Space::stress_type;
    /// Tangent D = ∂σ/∂ε.
    using tangent_type = SpaceTangent<Space>;

    /// A virgin point of a material.
    ///
    /// \param material  the material, shared with the points it makes
    explicit PrototypeInstance(Prototype<Space> material)
        : material_{std::move(material)}, points_{material_.points(1)}
    {
    }

    /// The material.
    [[nodiscard]] const Prototype<Space>& material() const noexcept { return material_; }

    /// Tangent D₀ of the virgin material, whatever the committed history.
    [[nodiscard]] tangent_type initial_tangent() const { return material_.initial_tangent(); }

    /// Strain of the last commit or set_strain.
    [[nodiscard]] const strain_type& strain() const noexcept { return strain_; }

    /// Stores the strain that strain() reports. The state of the point does not change.
    ///
    /// \param k  strain to store
    void set_strain(const strain_type& k) { strain_ = k; }

    /// The block of one point. Whoever takes it may change the state of the point.
    [[nodiscard]] Block<Space>& points() noexcept
    {
        virgin_ = false;
        return points_;
    }
    /// The block of one point, read-only.
    [[nodiscard]] const Block<Space>& points() const noexcept { return points_; }

    /// Committed internal variables of the point, empty for a point that keeps them elsewhere,
    /// such as a section, whose state is in its fibers.
    [[nodiscard]] AnyRef variables_ref() const { return points_.variables_ref(0); }

    /// The named record of the fields of the point.
    [[nodiscard]] FieldSnapshot named_fields() const { return points_.named_fields(0); }

    /// Section properties and fiber samples of the point at its stored strain, empty for a
    /// material that is not a section.
    [[nodiscard]] SectionSnapshot section_snapshot() const
    {
        return points_.section_snapshot(0, strain_);
    }

    /// The points of a host made of the material, when this point is still as its material
    /// makes one. A point with history gives nothing: its holder copies it point by point.
    ///
    /// \param num_points  number of points
    /// \param host        host of the points, read during the call only
    [[nodiscard]] std::optional<Block<Space>> host_points(std::size_t num_points, AnyRef host) const
    {
        if (!virgin_) {
            return std::nullopt;
        }
        return material_.points(num_points, host);
    }

private:
    Prototype<Space> material_;
    Block<Space> points_;
    strain_type strain_{};
    bool virgin_{true};
};

} // namespace fall_n::mat::detail
