// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// fe2::CrackReport, the collector of the smeared cracks of a continuum local model at one
/// state: one mat::CrackRecord per cracked material point and the summary mat::CrackReport,
/// both carried by fe2::CrackSnapshot. Smeared cracks after [RotsBlaauwendraad1989_CrackModels].

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include <petsc.h>

#include <fall_n/petsc/check.hh>
#include <fall_n/fe2/Coordinator.hh>
#include <fall_n/mat/CrackRecord.hh>
#include <fall_n/fe2/CrackSnapshot.hh>

namespace fall_n::fe2 {

/// Collector of the smeared cracks of a continuum local model.
///
/// An opening of these records is a crack strain [-], the unit of the material point snapshots,
/// not a displacement jump.
///
/// \tparam ModelType  model with dm(), prescribed(), domain() (cells(), node(id), num_cells()) and
///                    elements(), whose point_snapshots(Vec) return the material points in the
///                    order of the integration points of their cells
template <typename ModelType>
class CrackReport {
    /// Position and displacement of one integration point of a continuum cell.
    struct GaussInfo {
        /// Position of the integration point in global coordinates [L].
        Eigen::Vector3d pos{Eigen::Vector3d::Zero()};
        /// Displacement at the point, Σ_i N_i(ξ_g) u_i of the cell nodes [L].
        Eigen::Vector3d disp{Eigen::Vector3d::Zero()};
    };

public:
    /// Crack records and summary of a local model at the total displacement u_free + u_imposed.
    ///
    /// Every material point with at least one crack yields a record with its damage, fracture
    /// history and up to three cracks (normal, opening, largest opening, closure). The summary
    /// counts a point when its largest opening, the maximum over its cracks of |opening| and
    /// |largest opening|, exceeds min_crack_opening. With retain_detail every cracked point,
    /// below the threshold too, is kept in CrackSnapshot::cracks with the position and the
    /// interpolated displacement of its integration point. Positions are matched by a running
    /// index over the continuum cells, which come before the reinforcement cells
    /// (sub.rebar_range); points of reinforcement cells receive no position.
    ///
    /// \param model              local model; its elements are queried, not changed
    /// \param sub                block of the model, for the range of the reinforcement cells
    /// \param displacement       global solver vector of the free displacements [L], not owned
    /// \param min_crack_opening  visibility threshold of the summary, a crack strain [-]
    /// \param retain_detail      true to return the per-point records with positions
    /// \return the records (empty unless retain_detail) and the summary
    /// \pre the elements of the model follow the order of domain().cells() and each returns
    ///      one snapshot per integration point (not checked)
    [[nodiscard]] static fe2::CrackSnapshot collect(ModelType& model,
                                                    const LocalDomain& sub,
                                                    Vec displacement,
                                                    double min_crack_opening,
                                                    bool retain_detail)
    {
        fe2::CrackSnapshot state;

        DM dm = model.dm();
        Vec u_local;
        FALL_N_PETSC_CHECK(DMGetLocalVector(dm, &u_local));
        FALL_N_PETSC_CHECK(VecSet(u_local, 0.0));
        FALL_N_PETSC_CHECK(DMGlobalToLocal(dm, displacement, INSERT_VALUES, u_local));
        FALL_N_PETSC_CHECK(VecAXPY(u_local, 1.0, model.prescribed()));

        auto& domain = model.domain();
        const std::size_t rebar_first =
            sub.has_rebar() ? sub.rebar_range.first : domain.num_cells();

        std::vector<GaussInfo> gp_info;
        if (retain_detail) {
            const PetscScalar* u_arr;
            FALL_N_PETSC_CHECK(VecGetArrayRead(u_local, &u_arr));

            for (std::size_t ei = 0; ei < rebar_first; ++ei) {
                auto& geom = domain.cells()[ei];
                const auto nn = geom.num_nodes();
                const auto ngp = geom.num_points();

                for (std::size_t g = 0; g < ngp; ++g) {
                    const auto& ip = geom.integration_points()[g];
                    Eigen::Vector3d pos{ip.coord(0), ip.coord(1), ip.coord(2)};

                    const auto xi = geom.xi(g);
                    Eigen::Vector3d disp = Eigen::Vector3d::Zero();
                    for (std::size_t i = 0; i < nn; ++i) {
                        const double Ni = geom.shape(i, xi);
                        const auto& nd = domain.node(geom.node_id(i));
                        for (std::size_t d = 0; d < 3; ++d) {
                            disp[d] += Ni * u_arr[nd.dofs()[d]];
                        }
                    }
                    gp_info.push_back({pos, disp});
                }
            }
            FALL_N_PETSC_CHECK(VecRestoreArrayRead(u_local, &u_arr));
        }

        std::size_t flat_gp = 0;
        for (auto& elem : model.elements()) {
            auto snaps = elem.point_snapshots(u_local);
            if (snaps.empty()) {
                continue;
            }

            for (const auto& snap : snaps) {
                if (snap.num_cracks > 0) {
                    mat::CrackRecord cr;
                    cr.num_cracks = snap.num_cracks;
                    cr.damage = snap.damage;
                    cr.has_damage = snap.has_damage;
                    cr.has_history = snap.has_history;
                    cr.peak_normal = snap.peak_normal;
                    cr.peak_shear = snap.peak_shear;

                    cr.normal_1 = snap.crack_normals[0];
                    cr.opening_1 = snap.crack_openings[0];
                    cr.opening_max_1 = snap.crack_opening_max[0];
                    cr.closed_1 = snap.crack_closed[0];
                    if (cr.num_cracks >= 2) {
                        cr.normal_2 = snap.crack_normals[1];
                        cr.opening_2 = snap.crack_openings[1];
                        cr.opening_max_2 = snap.crack_opening_max[1];
                        cr.closed_2 = snap.crack_closed[1];
                    }
                    if (cr.num_cracks >= 3) {
                        cr.normal_3 = snap.crack_normals[2];
                        cr.opening_3 = snap.crack_openings[2];
                        cr.opening_max_3 = snap.crack_opening_max[2];
                        cr.closed_3 = snap.crack_closed[2];
                    }

                    // The report counts a point whose largest opening passes the threshold.
                    mat::CrackReport point;
                    mat::accumulate(point, cr);
                    if (point.max_opening > min_crack_opening) {
                        mat::accumulate(state.report, cr);
                    }

                    if (retain_detail && flat_gp < gp_info.size()) {
                        cr.position = gp_info[flat_gp].pos;
                        cr.displacement = gp_info[flat_gp].disp;
                        state.cracks.push_back(cr);
                    }
                }
                ++flat_gp;
            }
        }

        FALL_N_PETSC_CHECK(DMRestoreLocalVector(dm, &u_local));
        return state;
    }
};

} // namespace fall_n::fe2
