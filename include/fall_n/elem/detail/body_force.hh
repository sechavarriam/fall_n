// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// elem::detail::add_body_force, the consistent nodal forces of a uniform force per volume on
/// one cell.

#include <array>
#include <cstddef>
#include <span>
#include <vector>

#include <petsc.h>

#include <fall_n/mesh/Cell.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>

namespace fall_n::elem::detail {

/// Adds into f the consistent nodal forces of a uniform force per volume on a cell,
/// f_a = b ∫ N_a A dΩ [Hughes2000_FEMlinearStaticDynamic], with the rule of the cell.
///
/// N_a is the interpolation of the cell and A the size of the cross section that the cell does
/// not describe: the area of a bar or of a beam, the thickness of a shell, 1 for a solid. The
/// forces enter the translations, which come first among the degrees of freedom of a node, and
/// the other degrees of freedom receive nothing. The integral is taken on the reference
/// configuration.
///
/// \tparam dim     dimension of the space
/// \param cell     cell of the element
/// \param section  size A of the cross section: [L²] on a line, [L] on a surface, 1 on a solid
/// \param b        force per volume in global axes [F/L³]; its first dim components are used
/// \param dofs     degrees of freedom of the element, the same number on each node
/// \param f        field of the degrees of freedom [F]; the forces add into it, and the caller
///                 assembles the vector
template <std::size_t dim>
void add_body_force(const fall_n::mesh::Cell<dim>& cell,
                    double section,
                    const std::array<double, 3>& b,
                    std::span<const PetscInt> dofs,
                    petsc::DofField f)
{
    static_assert(dim <= 3);
    const std::size_t count = cell.num_nodes();
    const std::size_t stride = dofs.size() / count;
    std::vector<PetscScalar> forces(dofs.size(), 0.0);
    for (std::size_t gp = 0; gp < cell.num_points(); ++gp) {
        const auto xi = cell.xi(gp);
        const double volume = section * cell.weight(gp) * cell.measure_density(xi);
        for (std::size_t a = 0; a < count; ++a) {
            const double share = cell.shape(a, xi) * volume;
            for (std::size_t c = 0; c < dim; ++c) {
                forces[a * stride + c] += b[c] * share;
            }
        }
    }
    FALL_N_PETSC_CHECK(VecSetValues(f, static_cast<PetscInt>(dofs.size()), dofs.data(),
                                    forces.data(), ADD_VALUES));
}

} // namespace fall_n::elem::detail
