// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Consistent nodal forces of a uniform traction on boundary cells: bc::apply_traction adds them
/// into a PETSc force vector, bc::detail::integrate_traction computes them on one cell as
/// f_a = ∫_Γ N_a t̄ dA [Hughes2000_FEMlinearStaticDynamic], and mesh::surface_area sums the
/// measures of a set of cells. Model::apply_surface_traction applies a traction to a named
/// group of faces through apply_traction.

#include <array>
#include <cstddef>
#include <span>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include <fall_n/petsc/check.hh>
#include <fall_n/Error.hh>
#include <fall_n/mesh/Cell.hh>

namespace fall_n::bc::detail {

/// Consistent nodal forces of a uniform traction t̄ on one boundary cell Γ_e,
/// f_a = ∫_Γe N_a t̄ dA [Hughes2000_FEMlinearStaticDynamic].
///
/// The integral uses the integration rule of the cell,
///
///     f_a = Σ_g w_g J_e(ξ_g) N_a(ξ_g) t̄,
///
/// where J_e is the measure density of mesh::Cell::measure_density: ‖J₁ × J₂‖ on a surface in
/// 3D and ‖J₁‖ on a line. The shape functions sum to one, so the forces sum to the resultant
/// t̄ |Γ_e| whenever the rule integrates J_e exactly. A single nodal force need not point along
/// t̄: on a flat face with 8-node serendipity interpolation each corner receives −1/12 of the
/// resultant and each midside node 1/3 [Cook2002_FEAConcepts]. A resultant is therefore read
/// from the integral, not from single nodal values.
///
/// \tparam dim         dimension of the ambient space, the number of traction components
/// \param surface_geo  the boundary cell, a face of a solid or a boundary line of a plane
///                     model; only read. Its nodes must be bound (not checked).
/// \param traction     uniform traction t̄ in global components, force per unit measure of the
///                     cell: [F/L²] on a surface, [F/L] on a line
/// \return f_e of size dim · num_nodes(), node-major: entry a · dim + i is component i of
///         f_a [F]
template <std::size_t dim>
Eigen::VectorXd integrate_traction(const fall_n::mesh::Cell<dim>& surface_geo,
                                   const std::array<double, dim>& traction)
{
    const auto n_nodes = surface_geo.num_nodes();
    const auto n_gp = surface_geo.num_points();
    const auto total = dim * n_nodes;

    Eigen::VectorXd f_e = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(total));

    for (std::size_t gp = 0; gp < n_gp; ++gp) {
        auto xi = surface_geo.xi(gp);
        double w = surface_geo.weight(gp);
        double dA = surface_geo.measure_density(xi); // J_e(ξ), ‖J₁ × J₂‖ on a surface

        double wdA = w * dA;

        for (std::size_t I = 0; I < n_nodes; ++I) {
            double N_I = surface_geo.shape(I, xi);
            for (std::size_t d = 0; d < dim; ++d) {
                f_e(static_cast<Eigen::Index>(I * dim + d)) += N_I * traction[d] * wdA;
            }
        }
    }
    return f_e;
}

} // namespace fall_n::bc::detail

namespace fall_n::bc {

/// Adds the consistent nodal forces of a uniform traction on a set of boundary cells into a
/// local force vector.
///
/// For each cell it computes f_e with detail::integrate_traction and adds component i of f_a
/// at degree of freedom i of local node a (ADD_VALUES), so cells that share a node add their
/// contributions; it then assembles the vector. The traction loads the first dim degrees of
/// freedom of each node, its translations. Frame and shell nodes carry rotations after them
/// and XFEM nodes carry enriched coefficients; neither is loaded by a surface traction.
///
/// \code
/// fall_n::bc::apply_traction<3>(model.domain().faces("Load"), {0.0, 0.0, -1.0e3},
///                               model.loads());
/// // the same through the model:
/// model.apply_surface_traction("Load", 0.0, 0.0, -1.0e3);
/// \endcode
///
/// \tparam dim                dimension of the ambient space, the number of traction components
/// \param surface_elements    the boundary cells, such as Domain::faces(name); only read
/// \param traction            uniform traction t̄ in global components, [F/L²] on surfaces and
///                            [F/L] on lines
/// \param nodal_forces_local  local vector of the DM of the model, such as
///                            Model::loads(); the forces [F] are added, not owned
/// \pre the nodes of every cell carry their degree-of-freedom indices, so Model::setup has
///      run (not checked)
/// \throws fall_n::Error of kind usage if a node of a cell has fewer than dim degrees of freedom;
///         the forces of the cells before it are then already added and the vector is not
///         assembled
template <std::size_t dim>
void apply_traction(std::span<fall_n::mesh::Cell<dim>> surface_elements,
                    const std::array<double, dim>& traction,
                    Vec nodal_forces_local)
{
    for (auto& surf_geo : surface_elements) {
        Eigen::VectorXd f_e = detail::integrate_traction<dim>(surf_geo, traction);

        const auto n_nodes = surf_geo.num_nodes();

        // Gather the translational DOF indices of the surface nodes; f_e holds
        // dim components per node.
        std::vector<PetscInt> dof_indices;
        dof_indices.reserve(dim * n_nodes);
        for (std::size_t I = 0; I < n_nodes; ++I) {
            const auto node_dofs = surf_geo.node(I).dofs();
            if (node_dofs.size() < dim) {
                throw Error{ErrorKind::usage,
                            "fall_n::bc::apply_traction: a surface node has fewer DOFs "
                            "than the traction has components"};
            }
            for (std::size_t d = 0; d < dim; ++d) {
                dof_indices.push_back(static_cast<PetscInt>(node_dofs[d]));
            }
        }

        FALL_N_PETSC_CHECK(VecSetValuesLocal(nodal_forces_local,
                                             static_cast<PetscInt>(dof_indices.size()),
                                             dof_indices.data(), f_e.data(), ADD_VALUES));
    }

    FALL_N_PETSC_CHECK(VecAssemblyBegin(nodal_forces_local));
    FALL_N_PETSC_CHECK(VecAssemblyEnd(nodal_forces_local));
}

} // namespace fall_n::bc

namespace fall_n::mesh {

/// Total measure of a set of cells, Σ_e ∫_Ωe dA = Σ_e Σ_g w_g J_e(ξ_g): the area of surface
/// cells and the length of line cells.
///
/// It checks a surface integration: the faces of one side of a cube of edge L sum to L².
///
/// \tparam dim               dimension of the ambient space
/// \param surface_elements  the cells, such as Domain::faces(name); only read
/// \return the sum of the measures [L^k], with k the topological dimension of the cells
template <std::size_t dim>
double surface_area(std::span<fall_n::mesh::Cell<dim>> surface_elements)
{
    double total_area = 0.0;
    for (auto& surf_geo : surface_elements) {
        total_area += surf_geo.integrate([](auto /*xi*/) { return 1.0; });
    }
    return total_area;
}

} // namespace fall_n::mesh
