// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// xfem::EnrichedRebarTie, a penalty tie between the nodes of embedded truss bars and the
/// shifted-Heaviside field of their host solid, g = u_r − Σ N_I u_I − Σ N_I (H(x_r) − H(x_I)) a_I,
/// a residual term of the model of the host. It acts on plane 0 only.

#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/dof.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/xfem/DofLayout.hh>
#include <fall_n/xfem/PlaneLevelSet.hh>

#include <fall_n/rc/BondSlip.hh>
#include <fall_n/rc/reinforced_box.hh>

#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

#include <Eigen/Dense>
#include <petscdm.h>
#include <petscis.h>
#include <petscmat.h>
#include <petscsection.h>
#include <petscvec.h>

namespace fall_n::xfem {

/// Penalty tie of embedded rebar nodes to an XFEM host, with the enriched DOFs of plane 0.
///
/// Each tied rebar node r with host point ξ in the host cell has the gap
///     g = u_r − Σ_I N_I(ξ) u_I − Σ_{I enriched} N_I(ξ) [H(x_r) − H(x_I)] a_I [L],
/// the penalty energy ½ α |g|², the force α g ∂g/∂q and the tangent α ∂g/∂q ⊗ ∂g/∂q, one
/// displacement component at a time. rc::RebarTie ignores the enriched DOFs, and this class is
/// its variant for a host with a discontinuous field. It is a residual term of the model built
/// on the domain given to setup_longitudinal_bars() (elem::ResidualTerm), registered with
/// Model::add_term. The tie is linear and keeps no history: add_K_T() adds the stiffness of
/// add_K(), and commit() and revert() do nothing.
class EnrichedRebarTie {
public:
    /// Weights of one host node in the gap.
    struct HostWeight {
        /// DMPlex point of the host node.
        PetscInt plex_id{-1};
        /// N_I(ξ), weight of the standard displacement u_I [-].
        double standard{0.0};
        /// N_I(ξ) (H(x_r) − H(x_I)) for an enriched node, 0 otherwise [-].
        double enriched{0.0};
    };

    /// One rebar node tied to a host point.
    struct Link {
        /// DMPlex point of the rebar node.
        PetscInt bar_id{-1};
        /// Host nodes with |N_I(ξ)| > 10⁻¹⁴.
        std::vector<HostWeight> hosts{};
    };

private:
    /// α, penalty stiffness [F/L].
    double alpha_{1.0e6};
    /// DM of the domain given to setup_longitudinal_bars(); not owned.
    DM dm_{nullptr};
    /// Ties, one per tied rebar node.
    std::vector<Link> entries_{};

    /// Value of one DOF of a DMPlex point in the local array u, 0 when the point lacks it.
    [[nodiscard]] static double displacement_at_(PetscSection section,
                                                 const PetscScalar* u,
                                                 PetscInt plex_id,
                                                 int component) noexcept
    {
        const PetscInt local = petsc::local_dof(section, plex_id, component);
        return local >= 0 ? static_cast<double>(u[local]) : 0.0;
    }

    /// Gap g of one tie from the local array u [L].
    [[nodiscard]] static std::array<double, 3>
    gap_(const Link& entry, PetscSection section, const PetscScalar* u) noexcept
    {
        std::array<double, 3> gap{0.0, 0.0, 0.0};
        for (int d = 0; d < 3; ++d) {
            gap[static_cast<std::size_t>(d)] = displacement_at_(section, u, entry.bar_id, d);
            for (const auto& host : entry.hosts) {
                gap[static_cast<std::size_t>(d)] -=
                    host.standard * displacement_at_(section, u, host.plex_id, d);

                const int enriched_dof =
                    static_cast<int>(enriched_component<3>(static_cast<std::size_t>(d)));
                gap[static_cast<std::size_t>(d)] -=
                    host.enriched * displacement_at_(section, u, host.plex_id, enriched_dof);
            }
        }
        return gap;
    }

public:
    /// Builds the ties of the longitudinal bars of a box grid from their embeddings.
    ///
    /// Bar b has n = grid.step · grid.num_cells_z + 1 nodes, and embedding b·n + i gives the host
    /// cell (ix, iy, iz) and the natural coordinates ξ of node i. Nodes without DOFs are not
    /// tied, nor, with rc::BarEnds::free, the first and last node of each bar. H(x_r) and
    /// H(x_I) use the band |φ| ≤ cut_atol of heaviside, which must be the
    /// ContinuumOptions::cut_atol of the host elements, so that the tie and the host take the
    /// same side for a point near the plane. A host node counts as enriched when is_enriched
    /// holds for it. Earlier ties are discarded.
    ///
    /// \param domain          domain with the solid and rebar nodes
    /// \param grid            box grid of the host solid
    /// \param embeddings      one per rebar node, bar by bar
    /// \param num_bars        number of bars
    /// \param alpha           α, penalty stiffness [F/L]
    /// \param crack           level set of the plane
    /// \param ends            whether the end nodes of each bar, at z = 0 and z = length, are
    ///                        tied; rc::BarEnds::free, the default, leaves them untied
    /// \param cut_atol        half-width of the band of the plane [L], 10⁻¹² by default as in
    ///                        ContinuumOptions
    /// \throws std::out_of_range when `embeddings` has fewer entries than the bars need
    void setup_longitudinal_bars(const Domain<3>& domain,
                                 const mesh::BoxGrid& grid,
                                 const std::vector<rc::Embedding>& embeddings,
                                 std::size_t num_bars,
                                 double alpha,
                                 const PlaneLevelSet& crack,
                                 rc::BarEnds ends = rc::BarEnds::free,
                                 double cut_atol = 1.0e-12)
    {
        alpha_ = alpha;
        dm_ = domain.plex.dm;
        entries_.clear();

        const auto nodes_per_bar = static_cast<std::size_t>(grid.step * grid.num_cells_z + 1);
        entries_.reserve(num_bars * nodes_per_bar);

        for (std::size_t bar = 0; bar < num_bars; ++bar) {
            for (std::size_t iz = 0; iz < nodes_per_bar; ++iz) {
                if (ends == rc::BarEnds::free && (iz == 0 || iz + 1 == nodes_per_bar)) {
                    continue;
                }

                const auto& embedding = embeddings.at(bar * nodes_per_bar + iz);
                const auto& rebar_node = domain.node(static_cast<std::size_t>(embedding.node));
                if (rebar_node.num_dofs() == 0) {
                    continue;
                }

                const auto host_index = static_cast<std::size_t>(
                    embedding.host_elem_iz * grid.num_cells_x * grid.num_cells_y +
                    embedding.host_elem_iy * grid.num_cells_x + embedding.host_elem_ix);
                const auto& geometry = domain.cell(host_index);
                const std::array<double, 3> xi{embedding.xi, embedding.eta, embedding.zeta};
                const Eigen::Vector3d rebar_point{rebar_node.coord(0), rebar_node.coord(1),
                                                  rebar_node.coord(2)};
                const double h_rebar = heaviside(crack.signed_distance(rebar_point), cut_atol);

                Link entry{.bar_id = rebar_node.plex_id.value()};
                entry.hosts.reserve(geometry.num_nodes());

                for (std::size_t a = 0; a < geometry.num_nodes(); ++a) {
                    const double N =
                        geometry.shape(a, std::span<const double>{xi.data(), xi.size()});
                    if (std::abs(N) <= 1.0e-14) {
                        continue;
                    }

                    const auto& host_node = geometry.node(a);
                    const Eigen::Vector3d host_point{host_node.coord(0), host_node.coord(1),
                                                     host_node.coord(2)};
                    const bool enriched = is_enriched(host_node);
                    const double enriched_weight =
                        enriched
                            ? N * (h_rebar - heaviside(crack.signed_distance(host_point), cut_atol))
                            : 0.0;
                    entry.hosts.push_back(HostWeight{.plex_id = host_node.plex_id.value(),
                                                     .standard = N,
                                                     .enriched = enriched_weight});
                }

                if (!entry.hosts.empty()) {
                    entries_.push_back(std::move(entry));
                }
            }
        }
    }

    /// Adds the tie forces α g ∂g/∂q at the displacement u_local into f_local
    /// (elem::ResidualTerm).
    ///
    /// The rebar DOFs get α g, the standard host DOFs −α N_I g and the enriched host DOFs
    /// −α N_I (H(x_r) − H(x_I)) g. A DOF without local storage gets nothing. A constrained DOF
    /// has local storage and gets its force, as it does from an element: the scatter to a
    /// global vector leaves it out.
    ///
    /// \param u_local  local displacement vector of the DM of the domain given to
    ///                 setup_longitudinal_bars() [L]
    /// \param f_local  local internal-force vector of that DM [F], added to
    /// \pre u_local and f_local are different vectors (not checked)
    void add_internal_force(petsc::DofField u_local, petsc::DofField f_local) const
    {
        if (entries_.empty()) {
            return;
        }

        PetscSection section = nullptr;
        FALL_N_PETSC_CHECK(DMGetLocalSection(dm_, &section));

        const PetscScalar* u = nullptr;
        PetscScalar* f = nullptr;
        FALL_N_PETSC_CHECK(VecGetArrayRead(u_local, &u));
        FALL_N_PETSC_CHECK(VecGetArray(f_local, &f));

        for (const auto& entry : entries_) {
            const auto gap = gap_(entry, section, u);
            for (int d = 0; d < 3; ++d) {
                const double r_value = alpha_ * gap[static_cast<std::size_t>(d)];
                const PetscInt r_index = petsc::local_dof(section, entry.bar_id, d);
                if (r_index >= 0) {
                    f[r_index] += r_value;
                }

                for (const auto& host : entry.hosts) {
                    const PetscInt h_index = petsc::local_dof(section, host.plex_id, d);
                    if (h_index >= 0) {
                        f[h_index] -= host.standard * r_value;
                    }

                    const PetscInt a_index = petsc::local_dof(
                        section, host.plex_id,
                        static_cast<int>(enriched_component<3>(static_cast<std::size_t>(d))));
                    if (a_index >= 0) {
                        f[a_index] -= host.enriched * r_value;
                    }
                }
            }
        }

        FALL_N_PETSC_CHECK(VecRestoreArray(f_local, &f));
        FALL_N_PETSC_CHECK(VecRestoreArrayRead(u_local, &u));
    }

    /// Adds the linear stiffness α ∂g/∂q ⊗ ∂g/∂q of every tie and component into K
    /// (elem::ResidualTerm).
    ///
    /// Enriched host DOFs with |weight| ≤ 10⁻¹⁵ and constrained DOFs, whose global index is
    /// negative, are left out. The values enter with MatSetValues(ADD_VALUES), so the caller
    /// assembles the matrix afterward.
    ///
    /// \param K  stiffness matrix of the DM of the domain given to setup_longitudinal_bars()
    ///           [F/L], added to
    void add_K(Mat K) const
    {
        if (entries_.empty()) {
            return;
        }

        PetscSection section = nullptr;
        ISLocalToGlobalMapping ltog = nullptr;
        FALL_N_PETSC_CHECK(DMGetLocalSection(dm_, &section));
        FALL_N_PETSC_CHECK(DMGetLocalToGlobalMapping(dm_, &ltog));

        for (const auto& entry : entries_) {
            for (int d = 0; d < 3; ++d) {
                std::vector<std::pair<PetscInt, double>> participants;
                participants.reserve(1 + 2 * entry.hosts.size());

                const PetscInt r_global = petsc::global_dof(section, ltog, entry.bar_id, d);
                if (r_global >= 0) {
                    participants.emplace_back(r_global, 1.0);
                }

                for (const auto& host : entry.hosts) {
                    const PetscInt h_global = petsc::global_dof(section, ltog, host.plex_id, d);
                    if (h_global >= 0) {
                        participants.emplace_back(h_global, -host.standard);
                    }

                    const PetscInt a_global = petsc::global_dof(
                        section, ltog, host.plex_id,
                        static_cast<int>(enriched_component<3>(static_cast<std::size_t>(d))));
                    if (a_global >= 0 && std::abs(host.enriched) > 1.0e-15) {
                        participants.emplace_back(a_global, -host.enriched);
                    }
                }

                for (const auto& [row, row_coeff] : participants) {
                    for (const auto& [col, col_coeff] : participants) {
                        const PetscScalar value = alpha_ * row_coeff * col_coeff;
                        FALL_N_PETSC_CHECK(MatSetValues(K, 1, &row, 1, &col, &value, ADD_VALUES));
                    }
                }
            }
        }
    }

    /// Adds the tie tangent into K (elem::ResidualTerm). The tie is linear, so the tangent is
    /// the linear stiffness of add_K() and the displacement is not read.
    ///
    /// \param K  tangent matrix of the DM of the domain given to setup_longitudinal_bars()
    ///           [F/L], added to
    void add_K_T(petsc::DofField /*u_local*/, Mat K) const { add_K(K); }

    /// Does nothing: a tie keeps no history (elem::ResidualTerm).
    void commit(petsc::DofField /*u_local*/) const noexcept {}

    /// Does nothing: a tie keeps no history (elem::ResidualTerm).
    void revert() const noexcept {}

    /// Number of tied rebar nodes.
    [[nodiscard]] std::size_t num_ties() const noexcept { return entries_.size(); }

    /// α, penalty stiffness [F/L].
    [[nodiscard]] double alpha() const noexcept { return alpha_; }
};

} // namespace fall_n::xfem
