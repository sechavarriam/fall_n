#pragma once

/// \file
/// xfem::RebarTie, a penalty tie between the nodes of embedded truss bars and the
/// shifted-Heaviside field of their host solid, g = u_r − Σ N_I u_I − Σ N_I (H(x_r) − H(x_I)) a_I,
/// assembled in the global PETSc space. It acts on plane 0 only.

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
/// its variant for a host with a discontinuous field. Unlike rc::RebarTie::add_tangent, its
/// add_tangent takes no displacement vector. It assembles in the global PETSc space through the
/// local-to-global map of the DM, which leaves out the constrained components.
class RebarTie {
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
    /// Ties, one per tied rebar node.
    std::vector<Link> entries_{};

    /// Value of one DOF of a DMPlex point in the local array u, 0 when the point lacks it.
    [[nodiscard]] static double displacement_at_(
        PetscSection section,
        const PetscScalar* u,
        PetscInt sieve_point,
        int component) noexcept
    {
        const PetscInt local = petsc_local_dof_index(section, sieve_point, component);
        return local >= 0 ? static_cast<double>(u[local]) : 0.0;
    }

    /// Gap g of one tie from the local array u [L].
    [[nodiscard]] static std::array<double, 3> gap_(
        const Link& entry,
        PetscSection section,
        const PetscScalar* u) noexcept
    {
        std::array<double, 3> gap{0.0, 0.0, 0.0};
        for (int d = 0; d < 3; ++d) {
            gap[static_cast<std::size_t>(d)] =
                displacement_at_(section, u, entry.bar_id, d);
            for (const auto& host : entry.hosts) {
                gap[static_cast<std::size_t>(d)] -=
                    host.standard *
                    displacement_at_(section, u, host.plex_id, d);

                const int enriched_component =
                    static_cast<int>(shifted_heaviside_enriched_component<3>(
                        static_cast<std::size_t>(d)));
                gap[static_cast<std::size_t>(d)] -=
                    host.enriched *
                    displacement_at_(
                        section,
                        u,
                        host.plex_id,
                        enriched_component);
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
    /// H(x_I) use the default band 10⁻¹² of heaviside, and a host node counts as enriched when
    /// is_enriched holds for it. Earlier ties are discarded.
    ///
    /// \param domain          domain with the solid and rebar nodes
    /// \param grid            box grid of the host solid
    /// \param embeddings      one per rebar node, bar by bar
    /// \param num_bars        number of bars
    /// \param alpha           α, penalty stiffness [F/L]
    /// \param crack           level set of the plane
    /// \param ends            whether the end nodes of each bar, at z = 0 and z = length, are
    ///                        tied; rc::BarEnds::free, the default, leaves them untied
    /// \throws std::out_of_range when `embeddings` has fewer entries than the bars need
    void setup_longitudinal_bars(
        const Domain<3>& domain,
        const mesh::BoxGrid& grid,
        const std::vector<rc::Embedding>& embeddings,
        std::size_t num_bars,
        double alpha,
        const PlaneLevelSet& crack,
        rc::BarEnds ends = rc::BarEnds::free)
    {
        alpha_ = alpha;
        entries_.clear();

        const auto rebar_nodes_per_bar =
            static_cast<std::size_t>(grid.step * grid.num_cells_z + 1);
        entries_.reserve(num_bars * rebar_nodes_per_bar);

        for (std::size_t bar = 0; bar < num_bars; ++bar) {
            for (std::size_t iz = 0; iz < rebar_nodes_per_bar; ++iz) {
                if (ends == rc::BarEnds::free &&
                    (iz == 0 || iz + 1 == rebar_nodes_per_bar)) {
                    continue;
                }

                const auto& embedding =
                    embeddings.at(bar * rebar_nodes_per_bar + iz);
                const auto& rebar_node = domain.node(
                    static_cast<std::size_t>(embedding.node));
                if (rebar_node.num_dofs() == 0) {
                    continue;
                }

                const auto host_element_index = static_cast<std::size_t>(
                    embedding.host_elem_iz * grid.num_cells_x * grid.num_cells_y +
                    embedding.host_elem_iy * grid.num_cells_x +
                    embedding.host_elem_ix);
                const auto& geometry = domain.cell(host_element_index);
                const std::array<double, 3> xi{
                    embedding.xi,
                    embedding.eta,
                    embedding.zeta};
                const Eigen::Vector3d rebar_point{
                    rebar_node.coord(0),
                    rebar_node.coord(1),
                    rebar_node.coord(2)};
                const double h_rebar = heaviside(
                    crack.signed_distance(rebar_point));

                Link entry{
                    .bar_id = rebar_node.plex_id.value()};
                entry.hosts.reserve(geometry.num_nodes());

                for (std::size_t a = 0; a < geometry.num_nodes(); ++a) {
                    const double N = geometry.shape(
                        a,
                        std::span<const double>{xi.data(), xi.size()});
                    if (std::abs(N) <= 1.0e-14) {
                        continue;
                    }

                    const auto& host_node = geometry.node(a);
                    const Eigen::Vector3d host_point{
                        host_node.coord(0),
                        host_node.coord(1),
                        host_node.coord(2)};
                    const bool enriched =
                        is_enriched(host_node);
                    const double enriched_weight = enriched
                        ? N * (h_rebar - heaviside(
                                      crack.signed_distance(host_point)))
                        : 0.0;
                    entry.hosts.push_back(HostWeight{
                        .plex_id = host_node.plex_id.value(),
                        .standard = N,
                        .enriched = enriched_weight});
                }

                if (!entry.hosts.empty()) {
                    entries_.push_back(std::move(entry));
                }
            }
        }
    }

    /// Adds the tie forces α g ∂g/∂q to the global residual (ADD_VALUES).
    ///
    /// The rebar DOFs get α g, the standard host DOFs −α N_I g and the enriched host DOFs
    /// −α N_I (H(x_r) − H(x_I)) g. A DOF whose global index is negative gets nothing.
    ///
    /// \param u_local          local PETSc vector of the model DOFs, read only
    /// \param residual_global  global residual, added to
    /// \param dm               DM that owns the section and the local-to-global map
    void add_internal_force(Vec u_local, Vec residual_global, DM dm) const
    {
        if (entries_.empty()) {
            return;
        }

        PetscSection section = nullptr;
        ISLocalToGlobalMapping local_to_global = nullptr;
        DMGetLocalSection(dm, &section);
        DMGetLocalToGlobalMapping(dm, &local_to_global);

        const PetscScalar* u = nullptr;
        VecGetArrayRead(u_local, &u);

        for (const auto& entry : entries_) {
            const auto gap = gap_(entry, section, u);
            for (int d = 0; d < 3; ++d) {
                const PetscScalar r_value =
                    alpha_ * gap[static_cast<std::size_t>(d)];
                const PetscInt r_global = petsc_global_dof_index(
                    section, local_to_global, entry.bar_id, d);
                if (r_global >= 0) {
                    VecSetValues(
                        residual_global, 1, &r_global, &r_value, ADD_VALUES);
                }

                for (const auto& host : entry.hosts) {
                    const PetscScalar h_value = -host.standard * r_value;
                    const PetscInt h_global = petsc_global_dof_index(
                        section, local_to_global, host.plex_id, d);
                    if (h_global >= 0) {
                        VecSetValues(
                            residual_global,
                            1,
                            &h_global,
                            &h_value,
                            ADD_VALUES);
                    }

                    const PetscScalar a_value = -host.enriched * r_value;
                    const PetscInt a_global = petsc_global_dof_index(
                        section,
                        local_to_global,
                        host.plex_id,
                        static_cast<int>(
                            shifted_heaviside_enriched_component<3>(
                                static_cast<std::size_t>(d))));
                    if (a_global >= 0) {
                        VecSetValues(
                            residual_global,
                            1,
                            &a_global,
                            &a_value,
                            ADD_VALUES);
                    }
                }
            }
        }

        VecRestoreArrayRead(u_local, &u);
    }

    /// Adds α ∂g/∂q ⊗ ∂g/∂q of every tie and component to the global Jacobian (MatSetValues,
    /// ADD_VALUES).
    ///
    /// Enriched host DOFs with |weight| ≤ 10⁻¹⁵ and DOFs with a negative global index are left
    /// out. The tangent does not depend on u.
    ///
    /// \param jacobian  global Jacobian, added to
    /// \param dm        DM that owns the section and the local-to-global map
    void add_tangent(Mat jacobian, DM dm) const
    {
        if (entries_.empty()) {
            return;
        }

        PetscSection section = nullptr;
        ISLocalToGlobalMapping local_to_global = nullptr;
        DMGetLocalSection(dm, &section);
        DMGetLocalToGlobalMapping(dm, &local_to_global);

        for (const auto& entry : entries_) {
            for (int d = 0; d < 3; ++d) {
                std::vector<std::pair<PetscInt, double>> participants;
                participants.reserve(1 + 2 * entry.hosts.size());

                const PetscInt r_global = petsc_global_dof_index(
                    section, local_to_global, entry.bar_id, d);
                if (r_global >= 0) {
                    participants.emplace_back(r_global, 1.0);
                }

                for (const auto& host : entry.hosts) {
                    const PetscInt h_global = petsc_global_dof_index(
                        section, local_to_global, host.plex_id, d);
                    if (h_global >= 0) {
                        participants.emplace_back(h_global, -host.standard);
                    }

                    const PetscInt a_global = petsc_global_dof_index(
                        section,
                        local_to_global,
                        host.plex_id,
                        static_cast<int>(
                            shifted_heaviside_enriched_component<3>(
                                static_cast<std::size_t>(d))));
                    if (a_global >= 0 && std::abs(host.enriched) > 1.0e-15) {
                        participants.emplace_back(a_global, -host.enriched);
                    }
                }

                for (const auto& [row, row_coeff] : participants) {
                    for (const auto& [col, col_coeff] : participants) {
                        const PetscScalar value =
                            alpha_ * row_coeff * col_coeff;
                        MatSetValues(
                            jacobian,
                            1,
                            &row,
                            1,
                            &col,
                            &value,
                            ADD_VALUES);
                    }
                }
            }
        }
    }

    /// Number of tied rebar nodes.
    [[nodiscard]] std::size_t num_ties() const noexcept
    {
        return entries_.size();
    }

    /// α, penalty stiffness [F/L].
    [[nodiscard]] double alpha() const noexcept
    {
        return alpha_;
    }
};

} // namespace fall_n::xfem
