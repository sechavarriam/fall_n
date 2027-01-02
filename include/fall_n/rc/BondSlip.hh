// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Penalty ties of reinforced-concrete models on DMPlex vectors. rc::RebarTie ties embedded bar
/// nodes to the displacement interpolated by their hexahedral host (rc::Tie), through the bond law
/// rc::BondSlip. rc::DofTie ties one displacement component of several nodes to an anchor node
/// (rc::DofPair, rc::tie_gap). Embedded bars after [ElwiHrudey1989_CurvedEmbeddedReinforcement],
/// penalty method after [Wriggers2006_ComputationalContactMechanics].

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include <petscdm.h>
#include <petscis.h>
#include <petscmat.h>
#include <petscvec.h>

#include <fall_n/DofMap.hh>
#include <fall_n/Error.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/dof.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/util/log.hh>

#include <fall_n/rc/reinforced_box.hh>

namespace fall_n::rc::detail {

// Helpers of the bar-to-host ties. The gap of a bar node b in its host cell is
//
//   g = u_b − Σ_a N_a(ξ, η, ζ) u_a,
//
// with a the host nodes and (ξ, η, ζ) the natural coordinates of b in the host. The residual and
// Jacobian helpers map every component through the local-to-global map of the DM
// (petsc::global_dof). When a node has only some components constrained, the global section
// omits those components, so the global offset of the point plus the component is not the
// global index.

/// Value of the 1D Lagrange shape function i of n nodes at the natural coordinate t.
///
/// n = 2 has nodes t = −1, +1 and N_0 = (1 − t)/2, N_1 = (1 + t)/2. Any other n is taken as 3,
/// with nodes t = −1, 0, +1 and N_0 = t (t − 1)/2, N_1 = 1 − t², N_2 = t (t + 1)/2. It repeats
/// the basis of mesh::Lagrange, so the tie needs no cell object
/// [Hughes2000_FEMlinearStaticDynamic].
///
/// \param n  number of nodes, 2 or 3 [-]
/// \param i  node index, 0-based from t = −1 [-]
/// \param t  natural coordinate ξ, η or ζ ∈ [−1, 1] [-]
/// \return N_i(t) [-]; for n = 2 every i ≠ 0 gives N_1, and for n = 3 an i outside [0, 2] gives 0
/// \pre n ∈ {2, 3} (not checked)
inline double lagrange_1d(int n, int i, double t) noexcept
{
    if (n == 2) {
        return (i == 0) ? 0.5 * (1.0 - t) : 0.5 * (1.0 + t);
    }

    switch (i) {
    case 0:
        return 0.5 * t * (t - 1.0);
    case 1:
        return (1.0 - t) * (1.0 + t);
    case 2:
        return 0.5 * t * (t + 1.0);
    default:
        return 0.0;
    }
}

/// Value of the 20-node serendipity shape function of the node at grid offset (i0, i1, i2).
///
/// The node sits at ξ_a = i0 − 1, η_a = i1 − 1, ζ_a = i2 − 1. A corner node (no offset equal
/// to 1) has
///   N_a = ⅛ (1 + ξ_a ξ)(1 + η_a η)(1 + ζ_a ζ)(ξ_a ξ + η_a η + ζ_a ζ − 2),
/// and a mid-edge node with ξ_a = 0 has N_a = ¼ (1 − ξ²)(1 + η_a η)(1 + ζ_a ζ), and likewise
/// for η_a = 0 or ζ_a = 0 [Hughes2000_FEMlinearStaticDynamic]. It repeats the basis of
/// mesh::Serendipity<3, 3, 2>.
///
/// \param offset  grid offsets (i0, i1, i2) of the node in the cell along local x, y and z, each
///                in {0, 1, 2} [-]
/// \param point   natural coordinates (ξ, η, ζ) ∈ [−1, 1]³ of the evaluation point, the
///                NaturalArray of mesh::Serendipity [-]
/// \return N_a(ξ, η, ζ) [-]
/// \pre at most one offset equals 1 (not checked); face and body offsets are not serendipity
///      nodes and give a meaningless value
[[nodiscard]] inline double hex20_shape(std::array<int, 3> offset,
                                        const std::array<double, 3>& point) noexcept
{
    const auto [i0, i1, i2] = offset;
    const auto [xi, eta, zeta] = point;
    const double xn = static_cast<double>(i0) - 1.0;
    const double yn = static_cast<double>(i1) - 1.0;
    const double zn = static_cast<double>(i2) - 1.0;
    const int n_mid = (i0 == 1) + (i1 == 1) + (i2 == 1);

    if (n_mid == 0) {
        return 0.125 * (1.0 + xn * xi) * (1.0 + yn * eta) * (1.0 + zn * zeta) *
               (xn * xi + yn * eta + zn * zeta - 2.0);
    }
    if (i0 == 1) {
        return 0.25 * (1.0 - xi * xi) * (1.0 + yn * eta) * (1.0 + zn * zeta);
    }
    if (i1 == 1) {
        return 0.25 * (1.0 + xn * xi) * (1.0 - eta * eta) * (1.0 + zn * zeta);
    }
    return 0.25 * (1.0 + xn * xi) * (1.0 + yn * eta) * (1.0 - zeta * zeta);
}

/// The DM of a tie that index_dofs() has bound to a model.
///
/// \param dm    DM of the tie, null before index_dofs()
/// \param name  class of the tie, for the message
/// \throws fall_n::Error of kind usage when dm is null
[[nodiscard]] inline DM require_bound(DM dm, std::string_view name)
{
    if (dm == nullptr) {
        throw Error{
            ErrorKind::usage,
            std::format("fall_n::rc::{}: the ties have no unknowns yet; register them with "
                        "Model::add_term, or call index_dofs(map) with the map of the model "
                        "after its setup()",
                        name)};
    }
    return dm;
}

/// Host nodes of an embedded point and the values N_a of their shape functions at it.
///
/// The host cell is (emb.host_elem_ix, emb.host_elem_iy, emb.host_elem_iz) of grid, and the
/// point has natural coordinates (emb.xi, emb.eta, emb.zeta). grid.step = 1 gives the 8
/// trilinear nodes. grid.step = 2 gives the 27 triquadratic nodes, or the 20 serendipity nodes
/// when grid.hex is hex20. Nodes with |N_a| ≤ 10⁻¹⁵ are dropped, because they would only add
/// zero entries to the residual and the Jacobian.
///
/// \param domain  domain whose nodes give the DMPlex points
/// \param grid    grid of the box mesh that holds the host cell; grid.hex selects the basis
/// \param emb     host cell and natural coordinates of the embedded point
/// \return pairs (DMPlex point of host node a, N_a [-])
inline std::vector<std::pair<PetscInt, double>>
host_weights(const Domain<3>& domain, const mesh::BoxGrid& grid, const Embedding& emb)
{
    if (!grid.hex)
        throw Error{ErrorKind::unsupported,
                    "fall_n::rc::BondSlip: bars are tied to the host cells of mesh::Hex (hex8, "
                    "hex20 or hex27), and the grid has another cell type."};
    const int step = grid.step;
    const int n_per = (step == 1) ? 2 : 3;
    const bool is_serendipity = (grid.hex == mesh::Hex::hex20);

    std::vector<std::pair<PetscInt, double>> weights;
    weights.reserve(static_cast<std::size_t>(n_per * n_per * n_per));

    for (int i2 = 0; i2 < n_per; ++i2) {
        for (int i1 = 0; i1 < n_per; ++i1) {
            for (int i0 = 0; i0 < n_per; ++i0) {
                if (is_serendipity && (i0 == 1) + (i1 == 1) + (i2 == 1) > 1) {
                    continue;
                }

                const int gix = step * emb.host_elem_ix + i0;
                const int giy = step * emb.host_elem_iy + i1;
                const int giz = step * emb.host_elem_iz + i2;
                const PetscInt node_id = grid.node_id(gix, giy, giz);
                const PetscInt plex_id = domain.vertex_plex_id(static_cast<std::size_t>(node_id));

                const double Ni = is_serendipity
                                      ? hex20_shape({i0, i1, i2}, {emb.xi, emb.eta, emb.zeta})
                                      : lagrange_1d(n_per, i0, emb.xi) *
                                            lagrange_1d(n_per, i1, emb.eta) *
                                            lagrange_1d(n_per, i2, emb.zeta);
                if (std::abs(Ni) > 1.0e-15) {
                    weights.emplace_back(plex_id, Ni);
                }
            }
        }
    }

    return weights;
}

} // namespace fall_n::rc::detail

namespace fall_n::rc {

/// Tie of one embedded bar node to its host cell: the node and the host weights.
///
/// Its gap is g = u_b − Σ_a N_a u_a in each Cartesian component (penalty_coupling_gap).
struct Tie {
    PetscInt bar_id{-1}; ///< DMPlex point of the bar node b; −1 until set
    /// Pairs (DMPlex point of host node a, N_a [-]) of the host nodes that interpolate at b.
    std::vector<std::pair<PetscInt, double>> weights;
};

/// Force and tangent of one tie component at one gap value, as BondSlip::evaluate returns them.
struct BondResponse {
    double force{0.0};   ///< tie force f(g) [F], with the sign of the gap g
    double tangent{0.0}; ///< tangent df/dg [F/L]
};

/// Effective slip scale and residual stiffness ratio of a BondSlip law at one gap value.
struct BondScales {
    double slip_scale{5.0e-4};  ///< effective reference slip s [L], in the model length unit
    double residual_ratio{0.2}; ///< effective residual stiffness ratio r ∈ [0, 1] [-]
    /// Blend weight w = x²/(1 + x²), x = |g|/s₀ [-]; 0 when the law does not adapt.
    double weight{0.0};
};

/// Bond law of a bar-to-host tie: a linear penalty, or a regularized law whose bond part saturates.
///
/// With saturating false the force is the linear penalty f = α g. With it true,
///   f(g) = α [r g + (1 − r) s tanh(g/s)],   df/dg = α [r + (1 − r) sech²(g/s)],
/// with α the penalty stiffness, s = slip_scale and r = residual_ratio. The initial stiffness is
/// α. Beyond |g| ≈ s the bond part saturates at α (1 − r) s, and the part α r g keeps the tie
/// stiff at large slip. With adaptive also true, s and r depend on the gap
/// through w = x²/(1 + x²), x = |g|/s₀:
///   s(g) = s₀ [1 + (β − 1) w],   r(g) = r₀ − (r₀ − r_f) w,
/// with β = max_slip_factor and r_f = min_residual_ratio.
/// The law regularizes the tie and is not a calibrated bond stress–slip relation such as
/// [Eligehausen1983_LocalBondStressSlip]. The default object is the linear penalty.
struct BondSlip {
    /// True selects the saturating law; false the linear penalty f = α g.
    bool saturating{false};
    /// Reference slip s₀ [L], in the length unit of the model; |s₀| is used, floored at 10⁻¹².
    double slip_scale{5.0e-4};
    /// Residual stiffness ratio r₀ [-], the part of α that stays linear; clamped to [0, 1].
    double residual_ratio{0.2};
    /// True lets s grow and r fall with |g|; it acts only when saturating is true.
    bool adaptive{false};
    /// Limit β = s(∞)/s₀ of the adaptive slip scale [-]; values below 1 are taken as 1.
    double max_slip_factor{1.0};
    /// Limit r_f = r(∞) of the adaptive residual ratio [-], clamped to [0, r₀]; a negative value
    /// selects r_f = r₀, so r does not change.
    double min_residual_ratio{-1.0};

    /// Effective slip scale and residual ratio at the gap g.
    ///
    /// Without adaptation it returns (s₀, r₀, 0); with it, (s(g), r(g), w(g)) of the class formula.
    ///
    /// \param gap  gap g of one tie component [L]
    /// \return the effective scales
    [[nodiscard]] BondScales scales(double gap) const noexcept
    {
        const double s0 = std::max(std::abs(slip_scale), 1.0e-12);
        const double r0 = std::clamp(residual_ratio, 0.0, 1.0);
        if (!adaptive) {
            return {.slip_scale = s0, .residual_ratio = r0, .weight = 0.0};
        }

        const double x = std::abs(gap) / s0;
        const double x2 = x * x;
        const double m = x2 / (1.0 + x2);
        const double max_factor = std::max(1.0, max_slip_factor);
        const double rf = std::clamp(min_residual_ratio < 0.0 ? r0 : min_residual_ratio, 0.0, r0);

        return {.slip_scale = s0 * (1.0 + (max_factor - 1.0) * m),
                .residual_ratio = r0 - (r0 - rf) * m,
                .weight = m};
    }

    /// Force and tangent of one tie component at the gap g for the penalty stiffness α.
    ///
    /// The linear penalty uses α as given. The regularized law uses max(α, 0) and clamps g/s to
    /// [−50, 50] before tanh, where tanh equals ±1 in double precision. In the adaptive law the
    /// tangent is the derivative of f(g) = α [r(g) g + (1 − r(g)) s(g) tanh(g/s(g))], with the
    /// terms in ds/dg and dr/dg, clamped below at zero. A nonnegative tangent keeps the
    /// contribution of the tie to the Jacobian positive semidefinite. Where the exact derivative
    /// is negative the returned tangent is therefore not df/dg.
    ///
    /// \param gap    gap g of one tie component [L]
    /// \param alpha  penalty stiffness α [F/L]
    /// \return force f(g) [F] and tangent [F/L]
    [[nodiscard]] BondResponse evaluate(double gap, double alpha) const noexcept
    {
        if (!saturating) {
            return {.force = alpha * gap, .tangent = alpha};
        }

        const double alpha0 = std::max(0.0, alpha);
        const auto state = scales(gap);
        const double ratio = std::clamp(state.residual_ratio, 0.0, 1.0);
        const double alpha_residual = alpha0 * ratio;
        const double alpha_bond = alpha0 - alpha_residual;
        const double s_ref = std::max(std::abs(state.slip_scale), 1.0e-12);
        const double arg = std::clamp(gap / s_ref, -50.0, 50.0);
        const double th = std::tanh(arg);
        const double sech2 = std::max(0.0, 1.0 - th * th);

        if (!adaptive || gap == 0.0) {
            return {.force = alpha_residual * gap + alpha_bond * s_ref * th,
                    .tangent = alpha_residual + alpha_bond * sech2};
        }

        const double s0 = std::max(std::abs(slip_scale), 1.0e-12);
        const double x = std::abs(gap) / s0;
        const double sign = gap >= 0.0 ? 1.0 : -1.0;
        const double denom = 1.0 + x * x;
        const double dm_dgap = (2.0 * x / (denom * denom)) * sign / s0;
        const double max_factor = std::max(1.0, max_slip_factor);
        const double ds_dgap = s0 * (max_factor - 1.0) * dm_dgap;
        const double r0 = std::clamp(residual_ratio, 0.0, 1.0);
        const double rf = std::clamp(min_residual_ratio < 0.0 ? r0 : min_residual_ratio, 0.0, r0);
        const double dr_dgap = -(r0 - rf) * dm_dgap;
        const double bond_force = s_ref * th;
        const double dbond_dgap = ds_dgap * th + sech2 * (1.0 - gap * ds_dgap / s_ref);
        const double tangent =
            alpha0 * (ratio + dr_dgap * (gap - bond_force) + (1.0 - ratio) * dbond_dgap);

        return {.force = alpha_residual * gap + alpha_bond * s_ref * th,
                .tangent = std::max(0.0, tangent)};
    }
};

/// Penalty tie of one displacement component between an anchor node and a slave node.
///
/// Its gap is g = u_slave − u_anchor in that component (tie_gap).
struct DofPair {
    PetscInt anchor_plex_id{-1}; ///< DMPlex point of the anchor node; −1 until set
    PetscInt slave_plex_id{-1};  ///< DMPlex point of the slave node; −1 until set
    int component{0};            ///< tied displacement component, 0, 1 or 2 for x, y or z [-]
};

} // namespace fall_n::rc

namespace fall_n::rc {

/// Gap g = u_b − Σ_a N_a u_a of a bar-to-host tie, one value per Cartesian component.
///
/// u_arr holds the entries of a local (ghosted) vector laid out by local_section. A component
/// without local storage (petsc::local_dof gives −1) contributes zero, at the bar node and at
/// each host node.
///
/// \param pc             the tie
/// \param local_section  local section of the DM
/// \param u_arr          entries of the local displacement vector [L], not owned
/// \return the gap components (x, y, z) [L]
inline std::array<double, 3>
penalty_coupling_gap(const Tie& pc, PetscSection local_section, const PetscScalar* u_arr) noexcept
{
    std::array<double, 3> gap{0.0, 0.0, 0.0};
    for (int d = 0; d < 3; ++d) {
        const PetscInt r_index = petsc::local_dof(local_section, pc.bar_id, d);
        gap[static_cast<std::size_t>(d)] = r_index >= 0 ? static_cast<double>(u_arr[r_index]) : 0.0;
    }

    for (const auto& [sp, Ni] : pc.weights) {
        for (int d = 0; d < 3; ++d) {
            const PetscInt h_index = petsc::local_dof(local_section, sp, d);
            if (h_index >= 0) {
                gap[static_cast<std::size_t>(d)] -= Ni * static_cast<double>(u_arr[h_index]);
            }
        }
    }
    return gap;
}

} // namespace fall_n::rc

namespace fall_n::rc::detail {

/// Adds the forces of bar-to-host ties to a local internal-force vector.
///
/// For each tie and component d it evaluates f = law.evaluate(g_d, α) and adds f at the bar
/// DOF and −N_a f at each host DOF a, the gradient of the tie energy with respect to the DOFs.
/// A component without local storage (petsc::local_dof gives −1) receives nothing. A
/// constrained component has local storage and receives its force, as it does from an element:
/// the scatter to a global vector leaves it out.
///
/// \param couplings  the ties
/// \param alpha      penalty stiffness α per tie [F/L]
/// \param law        bond law of every tie component
/// \param u_local    local displacement vector of dm [L]
/// \param f_local    local internal-force vector of dm [F], added to
/// \param dm         DM that lays out both vectors
/// \pre u_local and f_local are different vectors (not checked)
inline void add_force(const std::vector<Tie>& couplings,
                      double alpha,
                      const BondSlip& law,
                      petsc::DofField u_local,
                      petsc::DofField f_local,
                      DM dm)
{
    if (couplings.empty()) {
        return;
    }

    PetscSection local_section = nullptr;
    FALL_N_PETSC_CHECK(DMGetLocalSection(dm, &local_section));

    const PetscScalar* u_arr = nullptr;
    PetscScalar* f_arr = nullptr;
    FALL_N_PETSC_CHECK(VecGetArrayRead(u_local, &u_arr));
    FALL_N_PETSC_CHECK(VecGetArray(f_local, &f_arr));

    for (const auto& pc : couplings) {
        const auto gap = penalty_coupling_gap(pc, local_section, u_arr);

        for (int d = 0; d < 3; ++d) {
            const auto response = law.evaluate(gap[static_cast<std::size_t>(d)], alpha);
            const PetscInt r_index = petsc::local_dof(local_section, pc.bar_id, d);
            if (r_index >= 0) {
                f_arr[r_index] += response.force;
            }

            for (const auto& [sp, Ni] : pc.weights) {
                const PetscInt h_index = petsc::local_dof(local_section, sp, d);
                if (h_index < 0) {
                    continue;
                }
                f_arr[h_index] -= Ni * response.force;
            }
        }
    }

    FALL_N_PETSC_CHECK(VecRestoreArray(f_local, &f_arr));
    FALL_N_PETSC_CHECK(VecRestoreArrayRead(u_local, &u_arr));
}

/// Adds the tangent of bar-to-host ties at the displacement u_local to a global Jacobian.
///
/// With k = df/dg of law at the gap of component d, each tie adds k at (b, b), −k N_a at (b, a)
/// and (a, b), and k N_a N_c at (a, c), for host nodes a and c. This linearizes the forces of
/// add_force with the tangent of BondSlip::evaluate. Entries with a constrained row or column
/// are skipped. The values enter
/// with MatSetValues(ADD_VALUES), so the caller assembles the matrix afterward.
///
/// \param couplings  the ties
/// \param alpha      penalty stiffness α per tie [F/L]
/// \param law        bond law of every tie component
/// \param u_local    local displacement vector of dm [L]
/// \param jacobian   global Jacobian matrix of dm [F/L], modified
/// \param dm         DM that lays out the vector and the matrix
inline void add_stiffness(const std::vector<Tie>& couplings,
                          double alpha,
                          const BondSlip& law,
                          petsc::DofField u_local,
                          Mat jacobian,
                          DM dm)
{
    if (couplings.empty()) {
        return;
    }

    PetscSection local_section = nullptr;
    ISLocalToGlobalMapping ltog = nullptr;
    FALL_N_PETSC_CHECK(DMGetLocalSection(dm, &local_section));
    FALL_N_PETSC_CHECK(DMGetLocalToGlobalMapping(dm, &ltog));

    const PetscScalar* u_arr = nullptr;
    FALL_N_PETSC_CHECK(VecGetArrayRead(u_local, &u_arr));

    for (const auto& pc : couplings) {
        const auto gap = penalty_coupling_gap(pc, local_section, u_arr);
        for (int d = 0; d < 3; ++d) {
            const auto response = law.evaluate(gap[static_cast<std::size_t>(d)], alpha);
            const PetscInt r_global = petsc::global_dof(local_section, ltog, pc.bar_id, d);
            if (r_global >= 0) {
                const PetscScalar value = response.tangent;
                FALL_N_PETSC_CHECK(
                    MatSetValues(jacobian, 1, &r_global, 1, &r_global, &value, ADD_VALUES));
            }
        }

        for (const auto& [sp, Ni] : pc.weights) {
            for (int d = 0; d < 3; ++d) {
                const PetscInt r_global = petsc::global_dof(local_section, ltog, pc.bar_id, d);
                const PetscInt h_global = petsc::global_dof(local_section, ltog, sp, d);
                if (r_global < 0 || h_global < 0) {
                    continue;
                }
                const auto response = law.evaluate(gap[static_cast<std::size_t>(d)], alpha);
                const PetscScalar value = -response.tangent * Ni;
                FALL_N_PETSC_CHECK(
                    MatSetValues(jacobian, 1, &r_global, 1, &h_global, &value, ADD_VALUES));
                FALL_N_PETSC_CHECK(
                    MatSetValues(jacobian, 1, &h_global, 1, &r_global, &value, ADD_VALUES));
            }
        }

        for (const auto& [si, Ni] : pc.weights) {
            for (const auto& [sj, Nj] : pc.weights) {
                for (int d = 0; d < 3; ++d) {
                    const auto response = law.evaluate(gap[static_cast<std::size_t>(d)], alpha);
                    const PetscInt row = petsc::global_dof(local_section, ltog, si, d);
                    const PetscInt col = petsc::global_dof(local_section, ltog, sj, d);
                    if (row < 0 || col < 0) {
                        continue;
                    }
                    const PetscScalar value = response.tangent * Ni * Nj;
                    FALL_N_PETSC_CHECK(
                        MatSetValues(jacobian, 1, &row, 1, &col, &value, ADD_VALUES));
                }
            }
        }
    }

    FALL_N_PETSC_CHECK(VecRestoreArrayRead(u_local, &u_arr));
}

/// Adds the tangent of bar-to-host ties with the linear penalty to a global Jacobian.
///
/// The tangent k = α does not depend on the displacement. The entries are those of the overload
/// with a law, and the caller assembles the matrix afterward.
inline void add_stiffness(const std::vector<Tie>& couplings, double alpha, Mat jacobian, DM dm)
{
    if (couplings.empty()) {
        return;
    }

    PetscSection local_section = nullptr;
    ISLocalToGlobalMapping ltog = nullptr;
    FALL_N_PETSC_CHECK(DMGetLocalSection(dm, &local_section));
    FALL_N_PETSC_CHECK(DMGetLocalToGlobalMapping(dm, &ltog));

    for (const auto& pc : couplings) {
        for (int d = 0; d < 3; ++d) {
            const PetscInt r_global = petsc::global_dof(local_section, ltog, pc.bar_id, d);
            if (r_global >= 0) {
                const PetscScalar value = alpha;
                FALL_N_PETSC_CHECK(
                    MatSetValues(jacobian, 1, &r_global, 1, &r_global, &value, ADD_VALUES));
            }
        }

        for (const auto& [sp, Ni] : pc.weights) {
            for (int d = 0; d < 3; ++d) {
                const PetscInt r_global = petsc::global_dof(local_section, ltog, pc.bar_id, d);
                const PetscInt h_global = petsc::global_dof(local_section, ltog, sp, d);
                if (r_global < 0 || h_global < 0) {
                    continue;
                }
                const PetscScalar value = -alpha * Ni;
                FALL_N_PETSC_CHECK(
                    MatSetValues(jacobian, 1, &r_global, 1, &h_global, &value, ADD_VALUES));
                FALL_N_PETSC_CHECK(
                    MatSetValues(jacobian, 1, &h_global, 1, &r_global, &value, ADD_VALUES));
            }
        }

        for (const auto& [si, Ni] : pc.weights) {
            for (const auto& [sj, Nj] : pc.weights) {
                for (int d = 0; d < 3; ++d) {
                    const PetscInt row = petsc::global_dof(local_section, ltog, si, d);
                    const PetscInt col = petsc::global_dof(local_section, ltog, sj, d);
                    if (row < 0 || col < 0) {
                        continue;
                    }
                    const PetscScalar value = alpha * Ni * Nj;
                    FALL_N_PETSC_CHECK(
                        MatSetValues(jacobian, 1, &row, 1, &col, &value, ADD_VALUES));
                }
            }
        }
    }
}

} // namespace fall_n::rc::detail

namespace fall_n::rc {

/// Whether the ties of the longitudinal bars include the end nodes of every bar:
/// RebarTie::setup and xfem::EnrichedRebarTie::setup_longitudinal_bars read it.
enum class BarEnds {
    /// The end nodes at z = 0 and z = length stay untied. The default.
    free,
    /// The end nodes are tied like every other bar node.
    tied
};

/// Penalty ties of embedded bar nodes to the displacement interpolated by their hexahedral host.
///
/// setup() builds one Tie per bar node from the geometry of the mesh. The class is a residual
/// term of a model on that domain (elem::ResidualTerm), so Model::add_term makes the ties part
/// of the problem that every analysis solves. The model gives them their unknowns
/// (index_dofs()), which leaves out the bar nodes that no element of the model uses. Then
/// add_internal_force() adds the tie forces and add_K_T() their tangent, each component of each
/// tie through bond(), the linear penalty f = α g unless set_bond() changes it
/// [Wriggers2006_ComputationalContactMechanics]. The limit α → ∞ enforces the embedding g = 0. A
/// tie keeps no history, so commit() and revert() do nothing.
///
/// Deviation from [ElwiHrudey1989_CurvedEmbeddedReinforcement]: the bar keeps its own nodes
/// and DOFs, and a penalty at each bar node replaces the elimination of the bar DOFs by host
/// interpolation. Every bar node gets the same stiffness α, with no tributary length along the
/// bar, so α is a stiffness per node [F/L] and not per unit bar length.
class RebarTie {
public:
    /// Tie set with no ties, α = 10⁶ and the linear penalty.
    RebarTie() = default;

    /// Ties the nodes of the longitudinal bars built by make_reinforced_box.
    ///
    /// embeddings is ReinforcedBox::embeddings, bar by bar, with step · num_cells_z + 1 nodes
    /// per bar. The host shape functions are those of the cells of the grid, grid.hex. The call
    /// replaces any previous ties.
    ///
    /// \param domain          domain built by make_reinforced_box
    /// \param grid            grid of that box mesh
    /// \param embeddings      host cell and natural coordinates of every bar node
    /// \param num_bars        number of longitudinal bars [-]
    /// \param alpha           penalty stiffness α per node [F/L]
    /// \param ends            whether the end nodes of every bar, at z = 0 and z = length, are
    ///                        tied; BarEnds::free, the default, leaves them untied
    /// \pre embeddings has at least num_bars · (step · num_cells_z + 1) entries (checked)
    /// \throws std::out_of_range if embeddings is shorter
    void setup(const Domain<3>& domain,
               const mesh::BoxGrid& grid,
               const std::vector<Embedding>& embeddings,
               std::size_t num_bars,
               double alpha,
               BarEnds ends = BarEnds::free)
    {
        alpha_ = alpha;
        dm_ = nullptr;
        couplings_.clear();

        const int step = grid.step;
        const std::size_t nodes_per_bar = static_cast<std::size_t>(step * grid.num_cells_z + 1);

        for (std::size_t bar = 0; bar < num_bars; ++bar) {
            for (std::size_t iz = 0; iz < nodes_per_bar; ++iz) {
                if (ends == BarEnds::free && (iz == 0 || iz + 1 == nodes_per_bar)) {
                    continue;
                }

                const std::size_t embedding_index = bar * nodes_per_bar + iz;
                const auto& emb = embeddings.at(embedding_index);
                const auto& rebar_node = domain.vertex(static_cast<std::size_t>(emb.node));

                couplings_.push_back(Tie{
                    .bar_id = domain.vertex_plex_id(rebar_node.id()),
                    .weights = detail::host_weights(domain, grid, emb),
                });
            }
        }
    }

    /// Ties arbitrary embedded nodes, such as the nodes in ReinforcedBox::path_embeddings.
    ///
    /// One tie per entry, with the host shape functions of the cells of the grid, grid.hex. The
    /// call replaces any previous ties.
    ///
    /// \param domain      domain that holds the nodes and their host cells
    /// \param grid        grid of the box mesh of the host cells
    /// \param embeddings  node, host cell and natural coordinates of every embedded node
    /// \param alpha       penalty stiffness α per node [F/L]
    void setup(const Domain<3>& domain,
               const mesh::BoxGrid& grid,
               const std::vector<Embedding>& embeddings,
               double alpha)
    {
        alpha_ = alpha;
        dm_ = nullptr;
        couplings_.clear();
        couplings_.reserve(embeddings.size());

        for (const auto& emb : embeddings) {
            const auto& rebar_node = domain.vertex(static_cast<std::size_t>(emb.node));

            couplings_.push_back(Tie{
                .bar_id = domain.vertex_plex_id(rebar_node.id()),
                .weights = detail::host_weights(domain, grid, emb),
            });
        }
    }

    /// Takes the unknowns of the ties from the map of the model (elem::DofIndexing), and leaves
    /// out the bar nodes that carry none.
    ///
    /// Two-node bar cells on a quadratic grid leave the mid-level bar nodes outside every cell,
    /// without unknowns. Three-node bar cells give them their displacement, so they stay tied.
    /// The first call logs the number of ties and α at util::Level::info. Model calls it for a
    /// registered term.
    ///
    /// \param map  map of the model, after DofMap::set_up(); its DM must outlive the ties
    void index_dofs(const DofMap& map)
    {
        const PetscSection section = map.section();
        const bool is_first = dm_ == nullptr;
        dm_ = map.dm();
        std::erase_if(couplings_, [section](const Tie& tie) {
            return petsc::local_dof(section, tie.bar_id, 0) < 0;
        });
        if (is_first) {
            util::info("rc::RebarTie", "Penalty coupling: {} active rebar nodes, alpha = {:.1e}",
                       couplings_.size(), alpha_);
        }
    }

    /// Number of couplings, one per tie and displacement component (elem::DofCoupling).
    [[nodiscard]] std::size_t num_couplings() const noexcept { return 3 * couplings_.size(); }

    /// Local indices of the component i mod 3 of the bar node and of the host nodes of the tie
    /// i / 3 (elem::DofCoupling).
    ///
    /// \param i  coupling, i < num_couplings() (not checked)
    /// \throws fall_n::Error of kind usage before index_dofs()
    [[nodiscard]] std::vector<PetscInt> dofs(std::size_t i) const
    {
        PetscSection section = nullptr;
        FALL_N_PETSC_CHECK(DMGetLocalSection(bound_dm(), &section));
        const Tie& tie = couplings_[i / 3];
        const int component = static_cast<int>(i % 3);
        std::vector<PetscInt> dofs{petsc::local_dof(section, tie.bar_id, component)};
        dofs.reserve(1 + tie.weights.size());
        for (const auto& weight : tie.weights) {
            dofs.push_back(petsc::local_dof(section, weight.first, component));
        }
        return dofs;
    }

    /// Adds the linear stiffness of the ties, their tangent at zero gap, into K
    /// (elem::ResidualTerm).
    ///
    /// The tangent of bond() at g = 0 is α for the linear penalty and max(α, 0) for the
    /// saturating law. The values enter with MatSetValues(ADD_VALUES), so the caller assembles
    /// the matrix afterward.
    ///
    /// \param K  stiffness matrix of the DM of the model [F/L], added to
    void add_K(Mat K) const
    {
        detail::add_stiffness(couplings_, law_.evaluate(0.0, alpha_).tangent, K, bound_dm());
    }

    /// Adds the tie forces at the displacement u_local into f_local (elem::ResidualTerm).
    ///
    /// A constrained component receives its force in the local vector, as it does from an
    /// element, and the scatter to a global vector leaves it out.
    ///
    /// \param u_local  local displacement vector of the DM of the model [L]
    /// \param f_local  local internal-force vector of that DM [F], added to
    void add_internal_force(petsc::DofField u_local, petsc::DofField f_local) const
    {
        detail::add_force(couplings_, alpha_, law_, u_local, f_local, bound_dm());
    }

    /// Adds the tie tangent at the displacement u_local into K (elem::ResidualTerm).
    ///
    /// The values enter with MatSetValues(ADD_VALUES), so the caller assembles the matrix
    /// afterward.
    ///
    /// \param u_local  local displacement vector of the DM of the model [L]
    /// \param K        tangent matrix of that DM [F/L], added to
    void add_K_T(petsc::DofField u_local, Mat K) const
    {
        detail::add_stiffness(couplings_, alpha_, law_, u_local, K, bound_dm());
    }

    /// Does nothing: a tie keeps no history (elem::ResidualTerm).
    void commit(petsc::DofField /*u_local*/) const noexcept {}

    /// Does nothing: a tie keeps no history (elem::ResidualTerm).
    void revert() const noexcept {}

    /// Lists nothing: a tie keeps no history (elem::StateListing).
    template <class Visitor>
    void each_variable(Visitor&& /*visit*/) const noexcept
    {
    }

    /// Number of ties, one per tied node [-]. Before index_dofs() it counts the bar nodes
    /// without unknowns too.
    [[nodiscard]] std::size_t num_ties() const noexcept { return couplings_.size(); }

    /// Penalty stiffness α per node [F/L].
    [[nodiscard]] double alpha() const noexcept { return alpha_; }

    /// Sets the bond law of every tie.
    ///
    /// \param law  bond law, copied
    void set_bond(BondSlip law) noexcept { law_ = law; }

    /// Bond law of every tie; the linear penalty unless set_bond() changed it.
    [[nodiscard]] const BondSlip& bond() const noexcept { return law_; }

private:
    double alpha_{1.0e6};          ///< penalty stiffness α per node [F/L]
    BondSlip law_{};               ///< bond law of every tie component
    DM dm_{nullptr};               ///< DM of the model; not owned, null before index_dofs()
    std::vector<Tie> couplings_{}; ///< one tie per tied node

    /// The DM of the model.
    ///
    /// \throws fall_n::Error of kind usage before index_dofs()
    [[nodiscard]] DM bound_dm() const { return detail::require_bound(dm_, "RebarTie"); }
};

/// Gap g = u_slave − u_anchor of a DOF tie in its component [L].
///
/// A DOF without local storage (petsc::local_dof gives −1) contributes zero.
///
/// \param tie            the tie
/// \param local_section  local section of the DM
/// \param u_arr          entries of the local displacement vector [L], not owned
/// \return the gap g [L]
inline double
tie_gap(const DofPair& tie, PetscSection local_section, const PetscScalar* u_arr) noexcept
{
    const PetscInt anchor_index =
        petsc::local_dof(local_section, tie.anchor_plex_id, tie.component);
    const PetscInt slave_index = petsc::local_dof(local_section, tie.slave_plex_id, tie.component);

    const double anchor_value = anchor_index >= 0 ? static_cast<double>(u_arr[anchor_index]) : 0.0;
    const double slave_value = slave_index >= 0 ? static_cast<double>(u_arr[slave_index]) : 0.0;
    return slave_value - anchor_value;
}

} // namespace fall_n::rc

namespace fall_n::rc::detail {

/// Adds the forces of DOF ties to a local internal-force vector: α g at the slave DOF and −α g
/// at the anchor DOF.
///
/// A DOF without local storage (petsc::local_dof gives −1) receives nothing. A constrained DOF
/// has local storage and receives its force, as it does from an element: the scatter to a
/// global vector leaves it out.
///
/// \param ties     the ties
/// \param alpha    penalty stiffness α per tie [F/L]
/// \param u_local  local displacement vector of dm [L]
/// \param f_local  local internal-force vector of dm [F], added to
/// \param dm       DM that lays out both vectors
/// \pre u_local and f_local are different vectors (not checked)
inline void add_force(const std::vector<DofPair>& ties,
                      double alpha,
                      petsc::DofField u_local,
                      petsc::DofField f_local,
                      DM dm)
{
    if (ties.empty()) {
        return;
    }

    PetscSection local_section = nullptr;
    FALL_N_PETSC_CHECK(DMGetLocalSection(dm, &local_section));

    const PetscScalar* u_arr = nullptr;
    PetscScalar* f_arr = nullptr;
    FALL_N_PETSC_CHECK(VecGetArrayRead(u_local, &u_arr));
    FALL_N_PETSC_CHECK(VecGetArray(f_local, &f_arr));

    for (const auto& tie : ties) {
        const double gap = tie_gap(tie, local_section, u_arr);
        const PetscInt anchor_index =
            petsc::local_dof(local_section, tie.anchor_plex_id, tie.component);
        const PetscInt slave_index =
            petsc::local_dof(local_section, tie.slave_plex_id, tie.component);

        if (slave_index >= 0) {
            f_arr[slave_index] += alpha * gap;
        }
        if (anchor_index >= 0) {
            f_arr[anchor_index] -= alpha * gap;
        }
    }

    FALL_N_PETSC_CHECK(VecRestoreArray(f_local, &f_arr));
    FALL_N_PETSC_CHECK(VecRestoreArrayRead(u_local, &u_arr));
}

/// Adds the tangent of DOF ties to a global Jacobian: α at (slave, slave) and (anchor, anchor),
/// −α at (slave, anchor) and (anchor, slave).
///
/// A constrained DOF, whose global index is negative, has no row or column. A tie with one DOF
/// constrained therefore adds α on the diagonal of its free DOF only, the derivative of the
/// force α g that add_force adds there. The values enter with MatSetValues(ADD_VALUES), so the
/// caller assembles the matrix afterward.
///
/// \param ties      the ties
/// \param alpha     penalty stiffness α per tie [F/L]
/// \param jacobian  global Jacobian matrix of dm [F/L], modified
/// \param dm        DM that lays out the matrix
inline void add_stiffness(const std::vector<DofPair>& ties, double alpha, Mat jacobian, DM dm)
{
    if (ties.empty()) {
        return;
    }

    PetscSection local_section = nullptr;
    ISLocalToGlobalMapping ltog = nullptr;
    FALL_N_PETSC_CHECK(DMGetLocalSection(dm, &local_section));
    FALL_N_PETSC_CHECK(DMGetLocalToGlobalMapping(dm, &ltog));

    for (const auto& tie : ties) {
        const PetscInt anchor_global =
            petsc::global_dof(local_section, ltog, tie.anchor_plex_id, tie.component);
        const PetscInt slave_global =
            petsc::global_dof(local_section, ltog, tie.slave_plex_id, tie.component);

        const PetscScalar diag = alpha;
        const PetscScalar offdiag = -alpha;
        if (slave_global >= 0) {
            FALL_N_PETSC_CHECK(
                MatSetValues(jacobian, 1, &slave_global, 1, &slave_global, &diag, ADD_VALUES));
        }
        if (anchor_global >= 0) {
            FALL_N_PETSC_CHECK(
                MatSetValues(jacobian, 1, &anchor_global, 1, &anchor_global, &diag, ADD_VALUES));
        }
        if (slave_global >= 0 && anchor_global >= 0) {
            FALL_N_PETSC_CHECK(
                MatSetValues(jacobian, 1, &slave_global, 1, &anchor_global, &offdiag, ADD_VALUES));
            FALL_N_PETSC_CHECK(
                MatSetValues(jacobian, 1, &anchor_global, 1, &slave_global, &offdiag, ADD_VALUES));
        }
    }
}

} // namespace fall_n::rc::detail

namespace fall_n::rc {

/// Linear penalty ties of one displacement component of several nodes to an anchor node.
///
/// setup() pairs every node of a set with the anchor. The force α (u_slave − u_anchor) and the
/// tangent α act in the chosen component only, so the nodes follow the anchor in that
/// component, exactly in the limit α → ∞ [Wriggers2006_ComputationalContactMechanics]. The
/// class is a residual term of a model on that domain (elem::ResidualTerm), registered with
/// Model::add_term, which gives it its unknowns (index_dofs()). A tie keeps no history, so
/// commit() and revert() do nothing.
class DofTie {
public:
    /// Tie set with no ties, α = 10⁶, component 0 and anchor node 0.
    DofTie() = default;

    /// Ties one component of every node of slave_nodes to the same component of the anchor.
    ///
    /// The anchor itself is skipped. The call replaces any previous ties.
    ///
    /// \param domain          domain that holds the nodes
    /// \param slave_nodes     ids of the nodes to tie
    /// \param anchor_node_id  id of the anchor node
    /// \param component       tied component, 0, 1 or 2 for x, y or z [-]
    /// \param alpha           penalty stiffness α per tie [F/L]
    /// \pre component is below the number of DOFs of the nodes (not checked); otherwise
    ///      petsc::local_dof gives −1 and the tie adds nothing
    void setup(const Domain<3>& domain,
               std::span<const std::size_t> slave_nodes,
               std::size_t anchor_node_id,
               int component,
               double alpha)
    {
        alpha_ = alpha;
        dm_ = nullptr;
        ties_.clear();
        component_ = component;
        anchor_node_id_ = anchor_node_id;

        const auto anchor_id = domain.vertex_plex_id(anchor_node_id);
        ties_.reserve(slave_nodes.size());
        for (const auto node_id : slave_nodes) {
            if (node_id == anchor_node_id) {
                continue;
            }
            ties_.push_back(DofPair{
                .anchor_plex_id = anchor_id,
                .slave_plex_id = domain.vertex_plex_id(node_id),
                .component = component,
            });
        }
    }

    /// Takes the unknowns of the ties from the map of the model (elem::DofIndexing), and leaves
    /// out the slave nodes that carry none.
    ///
    /// The first call logs the number of ties, the anchor, the component and α at
    /// util::Level::info. Model calls it for a registered term.
    ///
    /// \param map  map of the model, after DofMap::set_up(); its DM must outlive the ties
    void index_dofs(const DofMap& map)
    {
        const PetscSection section = map.section();
        const bool is_first = dm_ == nullptr;
        dm_ = map.dm();
        std::erase_if(ties_, [section](const DofPair& tie) {
            return petsc::local_dof(section, tie.slave_plex_id, 0) < 0;
        });
        if (is_first) {
            util::info(
                "rc::DofTie",
                "Penalty DOF tie: {} slave nodes tied to anchor {} on component {}, alpha = {:.1e}",
                ties_.size(), anchor_node_id_, component_, alpha_);
        }
    }

    /// Number of couplings, one per tie (elem::DofCoupling).
    [[nodiscard]] std::size_t num_couplings() const noexcept { return ties_.size(); }

    /// Local indices of the tied component of the slave node and of the anchor of tie i
    /// (elem::DofCoupling).
    ///
    /// \param i  coupling, i < num_couplings() (not checked)
    /// \throws fall_n::Error of kind usage before index_dofs()
    [[nodiscard]] std::vector<PetscInt> dofs(std::size_t i) const
    {
        PetscSection section = nullptr;
        FALL_N_PETSC_CHECK(DMGetLocalSection(bound_dm(), &section));
        const DofPair& tie = ties_[i];
        return {petsc::local_dof(section, tie.slave_plex_id, tie.component),
                petsc::local_dof(section, tie.anchor_plex_id, tie.component)};
    }

    /// Adds the linear stiffness of the ties, α per tie, into K (elem::ResidualTerm).
    ///
    /// The values enter with MatSetValues(ADD_VALUES), so the caller assembles the matrix
    /// afterward.
    ///
    /// \param K  stiffness matrix of the DM of the model [F/L], added to
    void add_K(Mat K) const { detail::add_stiffness(ties_, alpha_, K, bound_dm()); }

    /// Adds the tie forces at the displacement u_local into f_local (elem::ResidualTerm).
    ///
    /// A constrained DOF receives its force in the local vector, as it does from an element,
    /// and the scatter to a global vector leaves it out.
    ///
    /// \param u_local  local displacement vector of the DM of the model [L]
    /// \param f_local  local internal-force vector of that DM [F], added to
    void add_internal_force(petsc::DofField u_local, petsc::DofField f_local) const
    {
        detail::add_force(ties_, alpha_, u_local, f_local, bound_dm());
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

    /// Number of ties, one per tied node [-].
    [[nodiscard]] std::size_t num_ties() const noexcept { return ties_.size(); }

    /// Penalty stiffness α per tie [F/L].
    [[nodiscard]] double alpha() const noexcept { return alpha_; }

    /// Tied displacement component, 0, 1 or 2 for x, y or z [-].
    [[nodiscard]] int component() const noexcept { return component_; }

    /// Id of the anchor node in the domain.
    [[nodiscard]] std::size_t anchor_node_id() const noexcept { return anchor_node_id_; }

private:
    double alpha_{1.0e6};           ///< penalty stiffness α per tie [F/L]
    int component_{0};              ///< tied displacement component [-]
    std::size_t anchor_node_id_{0}; ///< id of the anchor node in the domain
    DM dm_{nullptr};                ///< DM of the model; not owned, null before index_dofs()
    std::vector<DofPair> ties_{};   ///< one tie per tied node

    /// The DM of the model.
    ///
    /// \throws fall_n::Error of kind usage before index_dofs()
    [[nodiscard]] DM bound_dm() const { return detail::require_bound(dm_, "DofTie"); }
};

} // namespace fall_n::rc
