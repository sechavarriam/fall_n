// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// xfem::EnrichedRebarTie, a penalty tie between the nodes of embedded truss bars and the
/// shifted-Heaviside field of their host solid, g = u_r − Σ N_I u_I − Σ N_I (H(x_r) − H(x_I)) a_I,
/// a residual term of the model of the host. It acts on one crack plane.

#include <fall_n/Error.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/DofMap.hh>
#include <fall_n/elem/fields.hh>
#include <fall_n/xfem/EnrichedDisplacement.hh>
#include <fall_n/xfem/PlaneLevelSet.hh>

#include <fall_n/rc/BondSlip.hh>
#include <fall_n/rc/reinforced_box.hh>

#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <petscmat.h>
#include <petscvec.h>

namespace fall_n::xfem {

/// Penalty tie of embedded rebar nodes to an XFEM host, with the enriched DOFs of one plane.
///
/// Each tied rebar node r with host point ξ in the host cell has the gap
///     g = u_r − Σ_I N_I(ξ) u_I − Σ_{I enriched} N_I(ξ) [H(x_r) − H(x_I)] a_I [L],
/// the penalty energy ½ α |g|², the force α g ∂g/∂q and the tangent α ∂g/∂q ⊗ ∂g/∂q, one
/// displacement component at a time. rc::RebarTie ignores the enriched DOFs, and this class is
/// its variant for a host with a discontinuous field. It is a residual term of a model on that
/// domain (elem::ResidualTerm), registered with Model::add_term, which gives it its unknowns
/// (index_dofs()). The tie is linear and keeps no history: add_K_T() adds the stiffness of
/// add_K(), and commit() and revert() do nothing.
class EnrichedRebarTie {
public:
    /// Weights of one host node in the gap.
    struct HostWeight {
        /// Id of the host node.
        std::size_t node{0};
        /// N_I(ξ), weight of the standard displacement u_I [-].
        double standard{0.0};
        /// N_I(ξ) (H(x_r) − H(x_I)), weight of the enriched vector a_I of the node [-].
        double enriched{0.0};
        /// Local index of u_I in x; −1 before index_dofs() and for a node without displacement.
        PetscInt displacement{-1};
        /// Local index of a_I in x; −1 before index_dofs() and for a node that is not enriched.
        PetscInt enrichment{-1};
    };

    /// One rebar node tied to a host point.
    struct Link {
        /// Id of the rebar node.
        std::size_t bar{0};
        /// Local index of the displacement of the rebar node in x; −1 before index_dofs().
        PetscInt displacement{-1};
        /// Host nodes with |N_I(ξ)| > 10⁻¹⁴.
        std::vector<HostWeight> hosts{};
    };

private:
    /// α, penalty stiffness [F/L].
    double alpha_{1.0e6};
    /// Id of the crack plane whose enriched vectors enter the gap, the tag of EnrichedDisplacement.
    int plane_{1};
    /// True once index_dofs() has given the ties their unknowns.
    bool indexed_{false};
    /// Ties, one per tied rebar node.
    std::vector<Link> entries_{};

    /// Throws fall_n::Error of kind usage before index_dofs().
    void require_indexed_() const
    {
        if (!indexed_) {
            throw Error{ErrorKind::usage,
                        "fall_n::xfem::EnrichedRebarTie: the ties have no unknowns yet; register "
                        "them with Model::add_term, or call index_dofs(map) with the map of the "
                        "model after its setup()"};
        }
    }

    /// Local index of component d of a vector whose first component has the index first; −1
    /// when the node lacks the vector (first is −1).
    [[nodiscard]] static PetscInt component_(PetscInt first, int d) noexcept
    {
        return first < 0 ? PetscInt{-1} : first + d;
    }

    /// Value of one unknown in the local array u, 0 when its index is −1.
    [[nodiscard]] static double value_(const PetscScalar* u, PetscInt index) noexcept
    {
        return index >= 0 ? static_cast<double>(u[index]) : 0.0;
    }

    /// Gap g of one tie from the local array u [L].
    [[nodiscard]] static std::array<double, 3> gap_(const Link& entry,
                                                    const PetscScalar* u) noexcept
    {
        std::array<double, 3> gap{0.0, 0.0, 0.0};
        for (int d = 0; d < 3; ++d) {
            double& g = gap[static_cast<std::size_t>(d)];
            g = value_(u, component_(entry.displacement, d));
            for (const auto& host : entry.hosts) {
                g -= host.standard * value_(u, component_(host.displacement, d));
                g -= host.enriched * value_(u, component_(host.enrichment, d));
            }
        }
        return gap;
    }

    /// Local index of the first component of the field F of a node, −1 when it lacks it.
    template <mesh::Field F>
    [[nodiscard]] static PetscInt first_dof_(const DofMap& map, std::size_t node, int tag = 0)
    {
        const mesh::DofRange dofs = map.dofs<F>(node, tag);
        return dofs.empty() ? PetscInt{-1} : dofs.front();
    }

    /// Unknowns q that the component d of the gap of one tie depends on, and ∂g/∂q.
    ///
    /// Enriched host DOFs with |weight| ≤ 10⁻¹⁵ are left out.
    ///
    /// \param entry     the tie
    /// \param d         component of the gap
    /// \param dofs      local indices, overwritten
    /// \param gradient  ∂g/∂q in the order of dofs [-], overwritten
    static void differentiate_gap_(const Link& entry,
                                   int d,
                                   std::vector<PetscInt>& dofs,
                                   std::vector<double>& gradient)
    {
        dofs.assign(1, component_(entry.displacement, d));
        gradient.assign(1, 1.0);
        for (const auto& host : entry.hosts) {
            if (host.displacement >= 0) {
                dofs.push_back(component_(host.displacement, d));
                gradient.push_back(-host.standard);
            }
            if (host.enrichment >= 0 && std::abs(host.enriched) > 1.0e-15) {
                dofs.push_back(component_(host.enrichment, d));
                gradient.push_back(-host.enriched);
            }
        }
    }

public:
    /// Builds the ties of the longitudinal bars of a box grid from their embeddings.
    ///
    /// Bar b has n = grid.step · grid.num_cells_z + 1 nodes, and embedding b·n + i gives the
    /// host cell (ix, iy, iz) and the natural coordinates ξ of node i. With rc::BarEnds::free
    /// the first and last node of each bar are not tied. H(x_r) and H(x_I) use the band |φ| ≤
    /// cut_atol of heaviside, which must be the ContinuumOptions::cut_atol of the host elements,
    /// so that the tie and the host take the same side for a point near the plane. A host node
    /// counts as enriched when it carries the field EnrichedDisplacement<3> of the plane, which
    /// index_dofs() reads. Earlier ties are discarded.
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
    /// \param plane           id of the crack plane (CrackPlane::id)
    /// \throws std::out_of_range when `embeddings` has fewer entries than the bars need
    void setup_longitudinal_bars(const Domain<3>& domain,
                                 const mesh::BoxGrid& grid,
                                 const std::vector<rc::Embedding>& embeddings,
                                 std::size_t num_bars,
                                 double alpha,
                                 const PlaneLevelSet& crack,
                                 rc::BarEnds ends = rc::BarEnds::free,
                                 double cut_atol = 1.0e-12,
                                 int plane = 1)
    {
        alpha_ = alpha;
        plane_ = plane;
        indexed_ = false;
        entries_.clear();

        const auto nodes_per_bar = static_cast<std::size_t>(grid.step * grid.num_cells_z + 1);
        entries_.reserve(num_bars * nodes_per_bar);

        for (std::size_t bar = 0; bar < num_bars; ++bar) {
            for (std::size_t iz = 0; iz < nodes_per_bar; ++iz) {
                if (ends == rc::BarEnds::free && (iz == 0 || iz + 1 == nodes_per_bar)) {
                    continue;
                }

                const auto& embedding = embeddings.at(bar * nodes_per_bar + iz);
                const auto& rebar_node = domain.vertex(static_cast<std::size_t>(embedding.node));

                const auto host_index = static_cast<std::size_t>(
                    embedding.host_elem_iz * grid.num_cells_x * grid.num_cells_y +
                    embedding.host_elem_iy * grid.num_cells_x + embedding.host_elem_ix);
                const auto& geometry = domain.cell(host_index);
                const std::array<double, 3> xi{embedding.xi, embedding.eta, embedding.zeta};
                const Eigen::Vector3d rebar_point{rebar_node.coord(0), rebar_node.coord(1),
                                                  rebar_node.coord(2)};
                const double h_rebar = heaviside(crack.signed_distance(rebar_point), cut_atol);

                Link entry{.bar = rebar_node.id()};
                entry.hosts.reserve(geometry.num_nodes());

                for (std::size_t a = 0; a < geometry.num_nodes(); ++a) {
                    const double N =
                        geometry.shape(a, std::span<const double>{xi.data(), xi.size()});
                    if (std::abs(N) <= 1.0e-14) {
                        continue;
                    }

                    const auto& at = geometry.node_point(a);
                    const Eigen::Vector3d host_point{at.coord(0), at.coord(1), at.coord(2)};
                    const double h_host = heaviside(crack.signed_distance(host_point), cut_atol);
                    entry.hosts.push_back(
                        HostWeight{.node = static_cast<std::size_t>(geometry.node_id(a)),
                                   .standard = N,
                                   .enriched = N * (h_rebar - h_host)});
                }

                if (!entry.hosts.empty()) {
                    entries_.push_back(std::move(entry));
                }
            }
        }
    }

    /// Takes the unknowns of the ties from the map of the model (elem::DofIndexing), and leaves
    /// out the rebar nodes that carry no displacement. Model calls it for a registered term.
    ///
    /// \param map  map of the model, after DofMap::set_up()
    void index_dofs(const DofMap& map)
    {
        for (auto& entry : entries_) {
            entry.displacement = first_dof_<elem::Displacement<3>>(map, entry.bar);
            for (auto& host : entry.hosts) {
                host.displacement = first_dof_<elem::Displacement<3>>(map, host.node);
                host.enrichment = first_dof_<EnrichedDisplacement<3>>(map, host.node, plane_);
            }
        }
        std::erase_if(entries_, [](const Link& entry) { return entry.displacement < 0; });
        indexed_ = true;
    }

    /// Number of couplings, one per tie and displacement component (elem::DofCoupling).
    [[nodiscard]] std::size_t num_couplings() const noexcept { return 3 * entries_.size(); }

    /// Local indices of the unknowns that the component i mod 3 of the gap of the tie i / 3
    /// depends on (elem::DofCoupling).
    ///
    /// \param i  coupling, i < num_couplings() (not checked)
    /// \throws fall_n::Error of kind usage before index_dofs()
    [[nodiscard]] std::vector<PetscInt> dofs(std::size_t i) const
    {
        require_indexed_();
        std::vector<PetscInt> dofs;
        std::vector<double> gradient;
        differentiate_gap_(entries_[i / 3], static_cast<int>(i % 3), dofs, gradient);
        return dofs;
    }

    /// Adds the tie forces α g ∂g/∂q at the displacement u_local into f_local
    /// (elem::ResidualTerm).
    ///
    /// The rebar DOFs get α g, the standard host DOFs −α N_I g and the enriched host DOFs
    /// −α N_I (H(x_r) − H(x_I)) g. A DOF without local storage gets nothing. A constrained DOF
    /// has local storage and gets its force, as it does from an element: the scatter to a
    /// global vector leaves it out.
    ///
    /// \param u_local  local displacement vector of the DM of the model [L]
    /// \param f_local  local internal-force vector of that DM [F], added to
    /// \pre u_local and f_local are different vectors (not checked)
    void add_internal_force(petsc::DofField u_local, petsc::DofField f_local) const
    {
        if (entries_.empty()) {
            return;
        }
        require_indexed_();

        const PetscScalar* u = nullptr;
        PetscScalar* f = nullptr;
        FALL_N_PETSC_CHECK(VecGetArrayRead(u_local, &u));
        FALL_N_PETSC_CHECK(VecGetArray(f_local, &f));

        for (const auto& entry : entries_) {
            const auto gap = gap_(entry, u);
            for (int d = 0; d < 3; ++d) {
                const double r_value = alpha_ * gap[static_cast<std::size_t>(d)];
                f[component_(entry.displacement, d)] += r_value;

                for (const auto& host : entry.hosts) {
                    const PetscInt h_index = component_(host.displacement, d);
                    if (h_index >= 0) {
                        f[h_index] -= host.standard * r_value;
                    }

                    const PetscInt a_index = component_(host.enrichment, d);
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
    /// Enriched host DOFs with |weight| ≤ 10⁻¹⁵ are left out, and PETSc skips the constrained
    /// DOFs, whose global index is negative. The values enter with
    /// MatSetValuesLocal(ADD_VALUES), so the caller assembles the matrix afterward.
    ///
    /// \param K  stiffness matrix of the DM of the model [F/L], added to
    void add_K(Mat K) const
    {
        if (entries_.empty()) {
            return;
        }
        require_indexed_();

        std::vector<PetscInt> dofs;
        std::vector<double> gradient;
        std::vector<PetscScalar> block;
        for (const auto& entry : entries_) {
            for (int d = 0; d < 3; ++d) {
                differentiate_gap_(entry, d, dofs, gradient);

                block.clear();
                for (const double row : gradient) {
                    for (const double col : gradient) {
                        block.push_back(alpha_ * row * col);
                    }
                }
                const auto count = static_cast<PetscInt>(dofs.size());
                FALL_N_PETSC_CHECK(MatSetValuesLocal(K, count, dofs.data(), count, dofs.data(),
                                                     block.data(), ADD_VALUES));
            }
        }
    }

    /// Adds the tie tangent into K (elem::ResidualTerm). The tie is linear, so the tangent is
    /// the linear stiffness of add_K() and the displacement is not read.
    ///
    /// \param K  tangent matrix of the DM of the model [F/L], added to
    void add_K_T(petsc::DofField /*u_local*/, Mat K) const { add_K(K); }

    /// Does nothing: a tie keeps no history (elem::ResidualTerm).
    void commit(petsc::DofField /*u_local*/) const noexcept {}

    /// Does nothing: a tie keeps no history (elem::ResidualTerm).
    void revert() const noexcept {}

    /// Lists nothing: a tie keeps no history (elem::StateListing).
    template <class Visitor>
    void each_variable(Visitor&& /*visit*/) const noexcept
    {
    }

    /// Number of tied rebar nodes. Before index_dofs() it counts the nodes without
    /// displacement too.
    [[nodiscard]] std::size_t num_ties() const noexcept { return entries_.size(); }

    /// α, penalty stiffness [F/L].
    [[nodiscard]] double alpha() const noexcept { return alpha_; }
};

} // namespace fall_n::xfem
