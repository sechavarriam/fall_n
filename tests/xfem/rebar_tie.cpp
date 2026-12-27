// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// xfem::EnrichedRebarTie on a cut host: a bar node in the band of the plane takes the side that the host
// elements give it with their ContinuumOptions::cut_atol, so a field of the host leaves no tie
// force. The tie is a residual term (elem::ResidualTerm): its force is its stiffness times the
// displacement, and a model sums it through Model::add_term.

#include <cmath>
#include <cstddef>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Model.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/rc/reinforced_box.hh>
#include <fall_n/xfem/PlaneLevelSet.hh>
#include <fall_n/xfem/EnrichedRebarTie.hh>

namespace {

using SolidModel =
    fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>>;

// Tie forces of `tie` at the local displacement u, in a local vector of dm.
fall_n::petsc::OwnedVec tie_force(const fall_n::xfem::EnrichedRebarTie& tie, Vec u, DM dm)
{
    fall_n::petsc::OwnedVec force;
    REQUIRE(DMCreateLocalVector(dm, force.ptr()) == 0);
    REQUIRE(VecSet(force.get(), 0.0) == 0);
    tie.add_internal_force(u, force.get());
    return force;
}

// Largest entry of a vector in absolute value.
double largest(Vec v)
{
    PetscReal norm = 0.0;
    REQUIRE(VecNorm(v, NORM_INFINITY, &norm) == 0);
    return static_cast<double>(norm);
}

// Largest tie force of `tie` at the local displacement u.
double largest_force(const fall_n::xfem::EnrichedRebarTie& tie, Vec u, DM dm)
{
    return largest(tie_force(tie, u, dm).get());
}

} // namespace

TEST_CASE("a bar node in the band of the plane takes the side the host gives it")
{
    // A 1 × 1 × 2 box of two Hex8 cells and one bar along z at x = 0.13, whose middle node at
    // z = 1 is tied. The plane x = 0.13 + 10⁻¹⁰ cuts both cells, and the bar lies 10⁻¹⁰ from
    // it: inside a band of 10⁻⁸, outside the default band of 10⁻¹².
    auto box = fall_n::rc::make_reinforced_box(
        fall_n::mesh::BoxSpec{.width = 1.0,
                              .height = 1.0,
                              .length = 2.0,
                              .num_cells_x = 1,
                              .num_cells_y = 1,
                              .num_cells_z = 2},
        fall_n::rc::LongitudinalBars{
            .bars = {fall_n::rc::Bar{.y = 0.13, .z = -0.21, .area = 1.0e-4, .diameter = 0.01}}});
    const int num_host_nodes = box.grid.num_nodes();
    // Every host node carries the enriched DOFs of plane 0, every bar node its translations.
    const auto layout = [num_host_nodes](fall_n::Domain<3>& domain) {
        for (auto& node : domain.nodes()) {
            node.set_num_dof(static_cast<int>(node.id()) < num_host_nodes ? 6 : 3);
        }
    };
    SolidModel model{box.domain, SolidModel::container_type{}, layout};
    model.setup();
    DM dm = model.dm();

    constexpr double cut_atol = 1.0e-8;
    const fall_n::xfem::PlaneLevelSet plane{Eigen::Vector3d{0.13 + 1.0e-10, 0.0, 0.0},
                                            Eigen::Vector3d::UnitX()};

    // Host field: u_I = 0 and a_I = c at every host node. Inside the band H(x_r) = 0, so the
    // host displacement at the bar is Σ N_I (0 − H(x_I)) c = −ξ c, with ξ = 0.26 the natural
    // coordinate of x = 0.13 in the cell (N of the face x = 0.5 minus N of the face x = −0.5).
    const Eigen::Vector3d c{1.0e-3, -2.0e-3, 5.0e-4};
    const Eigen::Vector3d bar_value = -0.26 * c;
    fall_n::petsc::OwnedVec u;
    REQUIRE(VecDuplicate(model.displacement(), u.ptr()) == 0);
    PetscScalar* values = nullptr;
    REQUIRE(VecGetArray(u.get(), &values) == 0);
    for (const auto& node : box.domain.nodes()) {
        const auto dofs = node.dofs();
        for (std::size_t d = 0; d < 3; ++d) {
            if (dofs.size() == 6) {
                values[dofs[d]] = 0.0;
                values[dofs[3 + d]] = c[static_cast<Eigen::Index>(d)];
            } else {
                values[dofs[d]] = bar_value[static_cast<Eigen::Index>(d)];
            }
        }
    }
    REQUIRE(VecRestoreArray(u.get(), &values) == 0);

    constexpr double alpha = 1.0e3;
    fall_n::xfem::EnrichedRebarTie tie;
    tie.setup_longitudinal_bars(box.domain, box.grid, box.embeddings, 1, alpha, plane,
                                fall_n::rc::BarEnds::free, cut_atol);
    REQUIRE(tie.num_ties() == 1);
    CHECK(largest_force(tie, u.get(), dm) <= 1.0e-10 * alpha * c.norm());

    // With the default band the bar is on the negative side, H(x_r) = −1, and the same field
    // pulls on it.
    fall_n::xfem::EnrichedRebarTie narrow;
    narrow.setup_longitudinal_bars(box.domain, box.grid, box.embeddings, 1, alpha, plane);
    CHECK(largest_force(narrow, u.get(), dm) > 0.1 * alpha * c.norm());

    // The tie is linear: its stiffness times the displacement is its force. No DOF of this
    // model is constrained, so the global vectors hold every entry of the local ones.
    const auto pulled = tie_force(narrow, u.get(), dm);
    fall_n::petsc::OwnedMat stiffness;
    REQUIRE(DMCreateMatrix(dm, stiffness.ptr()) == 0);
    REQUIRE(MatSetOption(stiffness.get(), MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE) == 0);
    REQUIRE(MatZeroEntries(stiffness.get()) == 0);
    narrow.add_K(stiffness.get());
    REQUIRE(MatAssemblyBegin(stiffness.get(), MAT_FINAL_ASSEMBLY) == 0);
    REQUIRE(MatAssemblyEnd(stiffness.get(), MAT_FINAL_ASSEMBLY) == 0);
    fall_n::petsc::OwnedVec u_global;
    fall_n::petsc::OwnedVec product;
    fall_n::petsc::OwnedVec f_global;
    REQUIRE(DMCreateGlobalVector(dm, u_global.ptr()) == 0);
    REQUIRE(VecDuplicate(u_global.get(), product.ptr()) == 0);
    REQUIRE(VecDuplicate(u_global.get(), f_global.ptr()) == 0);
    REQUIRE(DMLocalToGlobal(dm, u.get(), INSERT_VALUES, u_global.get()) == 0);
    REQUIRE(DMLocalToGlobal(dm, pulled.get(), INSERT_VALUES, f_global.get()) == 0);
    REQUIRE(MatMult(stiffness.get(), u_global.get(), product.get()) == 0);
    REQUIRE(VecAXPY(product.get(), -1.0, f_global.get()) == 0);
    CHECK(largest(product.get()) <= 1.0e-10 * alpha * c.norm());

    // Registered in the model, which has no elements, the tie is its whole internal force.
    model.add_term(narrow);
    fall_n::petsc::OwnedVec summed;
    REQUIRE(VecDuplicate(pulled.get(), summed.ptr()) == 0);
    REQUIRE(VecSet(summed.get(), 0.0) == 0);
    model.add_internal_force(u.get(), summed.get());
    REQUIRE(VecAXPY(summed.get(), -1.0, pulled.get()) == 0);
    CHECK(largest(summed.get()) == 0.0);
}
