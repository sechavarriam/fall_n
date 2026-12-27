// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// solve::PointDemand, the demand criterion of an element that reads the demand of the criteria
/// that the materials of its fibers carry (mat::PointCriterion, put with Material::with). The
/// limits belong to the materials, and this criterion only gathers their demand per element.

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <fall_n/Element.hh>
#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/solve/FailureCriterion.hh>

namespace fall_n::solve {

/// Demand of an element from the criteria of its material points.
///
///     ratio = max over stations and fibers of the demand of the fiber
///
/// The demand of a fiber is the one that the criteria of its material gave at its last accepted
/// increment, 1 at the limit: mat::StrainLimit for a strain limit, mat::Envelope for the largest
/// demand ever accepted, or a criterion of the user. A fiber whose material carries no criterion
/// has demand 0. The trigger label is the name of the criterion of the governing fiber, when it
/// declares one.
///
/// \code
/// const auto bars = steel.with(mat::Envelope{mat::StrainLimit{
///     .tension = 2.1e-3, .compression = 2.1e-3, .name = "reinforcing_steel_yield"}});
/// auto [director, trigger] = solve::pause_on_damage<ModelType>(solve::PointDemand{}, 1.0);
/// \endcode
class PointDemand : public FailureCriterion {
public:
    /// "point_demand".
    [[nodiscard]] std::string name() const override { return "point_demand"; }

    /// Largest demand over the fibers of the element, with its station, its fiber and the name
    /// of its criterion. u_local gives the strains at which the sections are read.
    [[nodiscard]] ElementDemand evaluate(const elem::StructuralElement& elem,
                                         std::size_t elem_index,
                                         Vec u_local) const override
    {
        ElementDemand info{.element = elem_index};

        const auto snapshots = elem.section_snapshots(u_local);
        for (std::size_t gp = 0; gp < snapshots.size(); ++gp) {
            const auto& fibers = snapshots[gp].fibers;
            for (std::size_t fi = 0; fi < fibers.size(); ++fi) {
                if (fibers[fi].demand > info.ratio) {
                    info.ratio = fibers[fi].demand;
                    info.point_id = gp;
                    info.fiber = fi;
                    info.trigger = label(fibers[fi].criterion);
                }
            }
        }

        return info;
    }

    /// The demand of every fiber, with its position, area, role, strain and stress, and the name
    /// of its criterion as the trigger label.
    [[nodiscard]] std::vector<FiberDemand> evaluate_fibers(const elem::StructuralElement& elem,
                                                           std::size_t elem_index,
                                                           Vec u_local) const override
    {
        std::vector<FiberDemand> result;

        const auto snapshots = elem.section_snapshots(u_local);
        for (std::size_t gp = 0; gp < snapshots.size(); ++gp) {
            const auto& fibers = snapshots[gp].fibers;
            for (std::size_t fi = 0; fi < fibers.size(); ++fi) {
                const auto& f = fibers[fi];
                result.push_back({.element = elem_index,
                                  .point_id = gp,
                                  .fiber = fi,
                                  .y = f.y,
                                  .z = f.z,
                                  .area = f.area,
                                  .role = f.role,
                                  .strain_xx = f.strain_xx,
                                  .stress_xx = f.stress_xx,
                                  .ratio = f.demand,
                                  .trigger = label(f.criterion)});
            }
        }

        return result;
    }

    /// Copy of the criterion.
    [[nodiscard]] std::unique_ptr<FailureCriterion> clone() const override
    {
        return std::make_unique<PointDemand>(*this);
    }

private:
    /// Trigger label of a fiber: the name of its criterion, or "unknown" when it declares none.
    [[nodiscard]] static std::string label(std::string_view criterion)
    {
        return criterion.empty() ? std::string{"unknown"} : std::string{criterion};
    }
};

} // namespace fall_n::solve
