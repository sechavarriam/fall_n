// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// The output of an element of any type in the form that a model of several types gives: the
/// records, the snapshots of the material points and those of the sections, empty when the element
/// has none. fall_n::Element and elem::ElementRef call these functions on the element that they
/// stand for, so both report the same values.

#include <cstddef>
#include <type_traits>
#include <vector>

#include <Eigen/Core>

#include <fall_n/elem/PointRecord.hh>
#include <fall_n/elem/PointSnapshot.hh>
#include <fall_n/elem/capabilities.hh>
#include <fall_n/mat/FieldSnapshot.hh>
#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/mat/detail/point_reads.hh>
#include <fall_n/petsc/vec.hh>

namespace fall_n::elem::detail {

/// Record of every integration point of the element, from its member fields(u_local). The result
/// is empty when the element has none (elem::FieldReporting).
///
/// \param element  the element, read only
/// \param u_local  local displacement vector of the DM
template <typename E>
[[nodiscard]] std::vector<PointRecord> read_fields([[maybe_unused]] const E& element,
                                                   [[maybe_unused]] petsc::DofField u_local)
{
    if constexpr (FieldReporting<const E>)
        return element.fields(u_local);
    else
        return {};
}

/// The mat::FieldSnapshot of every material point of the element, in order; empty when it has no
/// material points. It reads the committed variables and recomputes no stress, so it needs no
/// displacement.
template <typename E>
[[nodiscard]] std::vector<mat::FieldSnapshot>
read_field_snapshots([[maybe_unused]] const E& element)
{
    if constexpr (DisplacementPointed<const E>) {
        std::vector<mat::FieldSnapshot> out;
        const auto& points = element.points();
        out.reserve(points.num_points());
        for (std::size_t i = 0; i < points.num_points(); ++i) {
            out.push_back(mat::detail::point_named_fields(points, i));
        }
        return out;
    } else if constexpr (MaterialPointed<const E>) {
        std::vector<mat::FieldSnapshot> out;
        const auto& mps = element.material_points();
        out.reserve(mps.size());
        for (const auto& mp : mps) {
            out.push_back(mp.snapshot());
        }
        return out;
    } else {
        return {};
    }
}

/// One PointSnapshot per material point of the element, in order; empty when it has no material
/// points.
///
/// The position comes from the integration points of the cell of the element when it has one
/// (elem::CellBound), one coordinate per dimension of the cell. The stress is the one that the
/// element reports through reported_stress when it has it (the updated Lagrangian continuum
/// reports σ in the current configuration, from u_local); otherwise it is the material response
/// at the strain of the point. The strain is the one of the point at u_local when the element
/// reads its points at a displacement, and the one that the point keeps otherwise. Damage and
/// crack data come from the committed variables of the material point. The stress and strain
/// components go to their entries of the three-dimensional Voigt order (see
/// PointSnapshot::stress).
///
/// \param element  the element, read only
/// \param u_local  local displacement vector of the DM; it may be null only for an element whose
///                 points keep their strain and that has no reported_stress
template <typename E>
[[nodiscard]] std::vector<PointSnapshot>
read_point_snapshots([[maybe_unused]] const E& element, [[maybe_unused]] petsc::DofField u_local)
{
    if constexpr (MaterialPointed<const E>) {
        std::vector<PointSnapshot> out;
        const auto& mps = hosted_points(element, u_local);
        out.reserve(mps.size());

        constexpr bool reports = StressReporting<const E>;
        Eigen::VectorXd u_e;
        if constexpr (reports)
            u_e = element.reported_stress_input(u_local);

        std::size_t gp_idx = 0;
        for (const auto& mp : mps) {
            PointSnapshot snap;

            // Position x(ξ_g) stored in the integration point g of the cell, one
            // coordinate per dimension of the cell.
            if constexpr (CellBound<const E>) {
                const auto& gpts = element.cell()->integration_points();
                if (gp_idx < gpts.size()) {
                    const auto& x = gpts[gp_idx].coord();
                    for (std::size_t k = 0; k < x.size() && k < 3; ++k)
                        snap.position[static_cast<Eigen::Index>(k)] = x[k];
                }
            }

            // Stress and strain of the stored material state (the updated
            // Lagrangian continuum reports σ, see reported_stress), each component
            // in its entry of the three-dimensional Voigt order: the plane order
            // [xx, yy, xy] puts its shear in entry 5.
            const auto put = [](Eigen::Vector<double, 6>& target, const auto& values) {
                if constexpr (std::is_arithmetic_v<std::remove_cvref_t<decltype(values)>>) {
                    // A uniaxial point has one component, the axial one.
                    target[0] = values;
                } else {
                    const auto n = static_cast<Eigen::Index>(values.size());
                    for (Eigen::Index i = 0; i < n && i < 6; ++i)
                        target[(n == 3 && i == 2) ? 5 : i] = values[i];
                }
            };
            const auto& state = mp.strain();
            if constexpr (reports) {
                const auto sigma = element.reported_stress(gp_idx, u_e);
                put(snap.stress, sigma.components());
            } else {
                const auto sigma = mp.stress(state);
                put(snap.stress, sigma.components());
            }
            put(snap.strain, state.components());

            // Damage and crack data from the internal fields of the material point;
            // an absent closure flag reads as closed.
            auto ifs = mp.snapshot();
            snap.damage = ifs.damage.value_or(0.0);
            snap.has_damage = ifs.has_damage();
            snap.num_cracks = ifs.num_cracks.value_or(0);
            snap.has_history = ifs.has_fracture_history();
            snap.peak_normal = ifs.peak_normal.value_or(0.0);
            snap.peak_shear = ifs.peak_shear.value_or(0.0);

            auto to_vec = [](const auto& opt) -> Eigen::Vector3d {
                if (!opt)
                    return Eigen::Vector3d::Zero();
                return Eigen::Vector3d{(*opt)[0], (*opt)[1], (*opt)[2]};
            };
            snap.crack_normals[0] = to_vec(ifs.cracks[0].normal);
            snap.crack_normals[1] = to_vec(ifs.cracks[1].normal);
            snap.crack_normals[2] = to_vec(ifs.cracks[2].normal);
            snap.crack_openings[0] = ifs.cracks[0].strain.value_or(0.0);
            snap.crack_openings[1] = ifs.cracks[1].strain.value_or(0.0);
            snap.crack_openings[2] = ifs.cracks[2].strain.value_or(0.0);
            snap.crack_opening_max[0] = ifs.cracks[0].max_strain.value_or(snap.crack_openings[0]);
            snap.crack_opening_max[1] = ifs.cracks[1].max_strain.value_or(snap.crack_openings[1]);
            snap.crack_opening_max[2] = ifs.cracks[2].max_strain.value_or(snap.crack_openings[2]);
            snap.crack_closed[0] = ifs.cracks[0].closed.value_or(1.0) > 0.5;
            snap.crack_closed[1] = ifs.cracks[1].closed.value_or(1.0) > 0.5;
            snap.crack_closed[2] = ifs.cracks[2].closed.value_or(1.0) > 0.5;

            out.push_back(snap);
            ++gp_idx;
        }
        return out;
    } else {
        return {};
    }
}

/// The mat::SectionSnapshot of every section of the element, in station order, at the displacement
/// u_local. The result is empty when the element exposes no sections. An element whose sections
/// store their strain does not read u_local.
///
/// \param element  the element, read only
/// \param u_local  local displacement vector of the DM
template <typename E>
[[nodiscard]] std::vector<mat::SectionSnapshot>
read_section_snapshots([[maybe_unused]] const E& element, [[maybe_unused]] petsc::DofField u_local)
{
    if constexpr (Sectioned<const E>) {
        const auto& secs = hosted_sections(element, u_local);
        std::vector<mat::SectionSnapshot> result;
        result.reserve(secs.size());
        for (const auto& s : secs)
            result.push_back(s.snapshot());
        return result;
    } else {
        return {};
    }
}

} // namespace fall_n::elem::detail
