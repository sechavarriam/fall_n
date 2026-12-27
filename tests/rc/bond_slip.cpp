// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the penalty coupling law (linear default, plain and adaptive bond-slip regularizations),
// the serendipity basis of the bar-to-host ties, the ties of the bars of a hex20 host, the
// tangent of the DOF ties against the derivative of their force when one DOF of a tie is
// constrained, and the two tie classes as residual terms of a model (Model::add_term).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/LinearAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/dof.hh>
#include <fall_n/rc/BondSlip.hh>
#include <fall_n/rc/reinforced_box.hh>

namespace {

bool within_tol(double a, double b, double tol)
{
    return std::abs(a - b) <= tol;
}

using SolidElement = fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>;
using SolidModel = fall_n::Model<SolidElement>;

// Global index of component c of a node, negative when it is constrained.
PetscInt global_index(DM dm, const fall_n::Node<3>& node, int c)
{
    PetscSection section = nullptr;
    ISLocalToGlobalMapping ltog = nullptr;
    REQUIRE(DMGetLocalSection(dm, &section) == 0);
    REQUIRE(DMGetLocalToGlobalMapping(dm, &ltog) == 0);
    return fall_n::petsc::global_dof(section, ltog, node.plex_id.value(), c);
}

// Tie forces of a tie term at the local displacement u, in a local vector of dm.
template <typename T>
fall_n::petsc::OwnedVec local_tie_force(const T& tie, Vec u, DM dm)
{
    fall_n::petsc::OwnedVec force;
    REQUIRE(DMCreateLocalVector(dm, force.ptr()) == 0);
    REQUIRE(VecSet(force.get(), 0.0) == 0);
    tie.add_internal_force(u, force.get());
    return force;
}

// The same forces scattered to a global vector of dm, which leaves out the constrained DOFs.
template <typename T>
fall_n::petsc::OwnedVec tie_force(const T& tie, Vec u, DM dm)
{
    const auto force = local_tie_force(tie, u, dm);
    fall_n::petsc::OwnedVec residual;
    REQUIRE(DMCreateGlobalVector(dm, residual.ptr()) == 0);
    REQUIRE(VecSet(residual.get(), 0.0) == 0);
    REQUIRE(DMLocalToGlobal(dm, force.get(), ADD_VALUES, residual.get()) == 0);
    return residual;
}

double entry(Vec v, PetscInt i)
{
    PetscScalar value = 0.0;
    REQUIRE(VecGetValues(v, 1, &i, &value) == 0);
    return static_cast<double>(value);
}

} // namespace

TEST_CASE("default penalty law is linear")
{
    fall_n::rc::BondSlip law;
    const double alpha = 280000.0;
    const double gap = 1.2e-4;
    const auto response = law.evaluate(gap, alpha);

    CHECK(within_tol(response.force, alpha * gap, 1.0e-12));
    CHECK(within_tol(response.tangent, alpha, 1.0e-12));
}

TEST_CASE("bond-slip regularization softens an odd force law")
{
    fall_n::rc::BondSlip law;
    law.saturating = true;
    law.slip_scale = 5.0e-4;
    law.residual_ratio = 0.2;

    const double alpha = 280000.0;
    const double small_gap = 1.0e-8;
    const double large_gap = 4.0e-3;

    const auto origin = law.evaluate(0.0, alpha);
    const auto positive = law.evaluate(large_gap, alpha);
    const auto negative = law.evaluate(-large_gap, alpha);
    const auto small_response = law.evaluate(small_gap, alpha);

    // Zero force at zero slip, initial tangent equal to the penalty.
    CHECK(within_tol(origin.force, 0.0, 1.0e-14));
    CHECK(within_tol(origin.tangent, alpha, 1.0e-9));
    // Tangent softens but stays positive; force is odd in the gap.
    CHECK(positive.tangent < alpha);
    CHECK(positive.tangent > 0.0);
    CHECK(within_tol(positive.force, -negative.force, 1.0e-9));
    // Small-slip secant stays close to the initial penalty.
    CHECK(std::abs(small_response.force / small_gap - alpha) < 5.0);

    const double h = 1.0e-7;
    const auto plus = law.evaluate(large_gap + h, alpha);
    const auto minus = law.evaluate(large_gap - h, alpha);
    const double fd_tangent = (plus.force - minus.force) / (2.0 * h);

    // Analytic tangent matches a central finite difference.
    CHECK(std::abs(fd_tangent - positive.tangent) < 1.0e-1);
}

TEST_CASE("adaptive bond-slip regularization grows the reference and degrades the residual")
{
    fall_n::rc::BondSlip law;
    law.saturating = true;
    law.slip_scale = 5.0e-4;
    law.residual_ratio = 0.2;
    law.adaptive = true;
    law.max_slip_factor = 4.0;
    law.min_residual_ratio = 0.05;

    const double alpha = 280000.0;
    const double small_gap = 1.0e-8;
    const double large_gap = 4.0e-3;

    const auto small_state = law.scales(small_gap);
    const auto large_state = law.scales(large_gap);
    const auto large = law.evaluate(large_gap, alpha);

    // Initial reference kept at tiny slip, enlarged at large slip.
    CHECK(within_tol(small_state.slip_scale, law.slip_scale, 1.0e-8));
    CHECK(large_state.slip_scale > law.slip_scale);
    CHECK(large_state.residual_ratio < law.residual_ratio);
    CHECK(large.tangent > 0.0);
    CHECK(large.tangent < alpha);

    const double h = 1.0e-7;
    const auto plus = law.evaluate(large_gap + h, alpha);
    const auto minus = law.evaluate(large_gap - h, alpha);
    const double fd_tangent = (plus.force - minus.force) / (2.0 * h);

    CHECK(std::abs(fd_tangent - large.tangent) < 1.0e-1);
}

TEST_CASE("the 20-node shape functions of the ties interpolate the nodes and sum to one")
{
    // serendipity nodes: grid offsets with at most one offset equal to 1
    std::vector<std::array<int, 3>> nodes;
    for (int i2 = 0; i2 < 3; ++i2) {
        for (int i1 = 0; i1 < 3; ++i1) {
            for (int i0 = 0; i0 < 3; ++i0) {
                if ((i0 == 1) + (i1 == 1) + (i2 == 1) <= 1) {
                    nodes.push_back({i0, i1, i2});
                }
            }
        }
    }
    REQUIRE(nodes.size() == 20);

    // N_a at node b is the Kronecker delta
    for (const auto& a : nodes) {
        for (const auto& b : nodes) {
            const std::array<double, 3> at{b[0] - 1.0, b[1] - 1.0, b[2] - 1.0};
            CHECK(fall_n::rc::detail::hex20_shape(a, at) == (a == b ? 1.0 : 0.0));
        }
    }

    // the functions sum to one inside the cell
    const std::array<double, 3> point{0.3, -0.7, 0.45};
    double sum = 0.0;
    for (const auto& a : nodes) {
        sum += fall_n::rc::detail::hex20_shape(a, point);
    }
    CHECK(within_tol(sum, 1.0, 1.0e-14));
}

TEST_CASE("the tangent of a DOF tie with one constrained DOF is the derivative of its force")
{
    // One Hex8 cell with its base z = 0 fixed: the base node is constrained, the top node free.
    auto [domain, grid] = fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = 1.0,
                                                                       .height = 1.0,
                                                                       .length = 1.0,
                                                                       .num_cells_x = 1,
                                                                       .num_cells_y = 1,
                                                                       .num_cells_z = 1});
    SolidModel model{domain, fall_n::mat::LinearElastic3D{200.0, 0.3}};
    model.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
    model.setup();
    DM dm = model.dm();

    const auto base = static_cast<std::size_t>(grid.node_id(0, 0, 0));
    const auto top = static_cast<std::size_t>(grid.node_id(1, 1, 1));
    REQUIRE(global_index(dm, domain.node(base), 0) < 0);
    const PetscInt free_dof = global_index(dm, domain.node(top), 0);
    REQUIRE(free_dof >= 0);
    const PetscInt free_local = domain.node(top).dofs()[0];

    constexpr double alpha = 1.0e3;
    constexpr double h = 1.0e-6;

    // The free DOF is the slave of the first tie and the anchor of the second.
    for (const auto& [anchor, slave] : {std::pair{base, top}, std::pair{top, base}}) {
        INFO("anchor " << anchor << ", slave " << slave);
        fall_n::rc::DofTie tie;
        const std::array<std::size_t, 1> slaves{slave};
        tie.setup(domain, slaves, anchor, 0, alpha);
        REQUIRE(tie.num_ties() == 1);

        fall_n::petsc::OwnedVec u;
        REQUIRE(VecDuplicate(model.displacement(), u.ptr()) == 0);
        REQUIRE(VecSet(u.get(), 0.0) == 0);
        REQUIRE(VecSetValue(u.get(), free_local, 2.0e-3, INSERT_VALUES) == 0);
        REQUIRE(VecAssemblyBegin(u.get()) == 0);
        REQUIRE(VecAssemblyEnd(u.get()) == 0);
        const auto r0 = tie_force(tie, u.get(), dm);
        REQUIRE(VecSetValue(u.get(), free_local, 2.0e-3 + h, INSERT_VALUES) == 0);
        REQUIRE(VecAssemblyBegin(u.get()) == 0);
        REQUIRE(VecAssemblyEnd(u.get()) == 0);
        const auto r1 = tie_force(tie, u.get(), dm);

        // The force acts on the free DOF, so its derivative there is α.
        CHECK(std::abs(entry(r0.get(), free_dof)) > 0.0);
        const double derivative = (entry(r1.get(), free_dof) - entry(r0.get(), free_dof)) / h;
        CHECK(derivative == doctest::Approx(alpha).epsilon(1.0e-6));

        fall_n::petsc::OwnedMat jacobian;
        REQUIRE(DMCreateMatrix(dm, jacobian.ptr()) == 0);
        REQUIRE(MatSetOption(jacobian.get(), MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE) == 0);
        REQUIRE(MatZeroEntries(jacobian.get()) == 0);
        tie.add_K_T(u.get(), jacobian.get());
        REQUIRE(MatAssemblyBegin(jacobian.get(), MAT_FINAL_ASSEMBLY) == 0);
        REQUIRE(MatAssemblyEnd(jacobian.get(), MAT_FINAL_ASSEMBLY) == 0);
        PetscScalar diagonal = 0.0;
        REQUIRE(MatGetValues(jacobian.get(), 1, &free_dof, 1, &free_dof, &diagonal) == 0);
        CHECK(static_cast<double>(diagonal) == doctest::Approx(derivative).epsilon(1.0e-6));
    }
}

TEST_CASE("the bar ties of a hex20 host interpolate with the basis of its grid")
{
    // One bar off the grid lines of a 1 × 1 × 2 hex20 box. The face- and body-centre grid
    // positions of a hex20 grid are nodes without DOFs, as a model of hex20 cells leaves them,
    // and every bar node gets three DOFs.
    auto box = fall_n::rc::make_reinforced_box(
        fall_n::mesh::BoxSpec{.width = 1.0,
                              .height = 1.0,
                              .length = 2.0,
                              .num_cells_x = 1,
                              .num_cells_y = 1,
                              .num_cells_z = 2,
                              .hex = fall_n::mesh::Hex::hex20},
        fall_n::rc::LongitudinalBars{
            .bars = {fall_n::rc::Bar{.y = 0.13, .z = -0.21, .area = 1.0e-4, .diameter = 0.01}}});
    const auto& grid = box.grid;
    const auto layout = [&grid](fall_n::Domain<3>& domain) {
        const int nx = grid.num_nodes_x();
        const int ny = grid.num_nodes_y();
        for (auto& node : domain.nodes()) {
            const auto id = static_cast<int>(node.id());
            const bool host = id < grid.num_nodes();
            const bool active = !host || grid.is_active(id % nx, (id / nx) % ny, id / (nx * ny));
            node.set_num_dof(active ? 3 : 0);
        }
    };
    SolidModel model{box.domain, SolidModel::container_type{}, layout};
    model.setup();
    DM dm = model.dm();

    constexpr double alpha = 1.0e3;
    fall_n::rc::RebarTie tie;
    tie.setup(box.domain, grid, box.embeddings, 1, alpha);
    // Five nodes along the bar, the two end nodes untied.
    REQUIRE(tie.num_ties() == 3);

    // Under a field u = c + A x, which the serendipity basis reproduces, every gap is zero, and
    // so is the tie force.
    Eigen::Matrix3d A;
    A << 1.0e-3, -2.0e-4, 5.0e-4, 3.0e-4, 2.0e-3, -1.0e-4, -6.0e-4, 4.0e-4, 1.5e-3;
    const Eigen::Vector3d c{2.0e-3, -1.0e-3, 4.0e-3};
    fall_n::petsc::OwnedVec u;
    REQUIRE(VecDuplicate(model.displacement(), u.ptr()) == 0);
    PetscScalar* values = nullptr;
    REQUIRE(VecGetArray(u.get(), &values) == 0);
    for (const auto& node : box.domain.nodes()) {
        const auto dofs = node.dofs();
        const Eigen::Vector3d x{node.coord(0), node.coord(1), node.coord(2)};
        const Eigen::Vector3d value = c + A * x;
        for (std::size_t d = 0; d < dofs.size(); ++d) {
            values[dofs[d]] = value[static_cast<Eigen::Index>(d)];
        }
    }
    REQUIRE(VecRestoreArray(u.get(), &values) == 0);

    const auto residual = tie_force(tie, u.get(), dm);
    PetscReal largest = 0.0;
    REQUIRE(VecNorm(residual.get(), NORM_INFINITY, &largest) == 0);
    CHECK(largest <= 1.0e-12 * alpha);

    // Moving the middle bar node by δ along x opens its gap by δ. The node gets α δ and its
    // host the opposite force, shared by the basis, so the forces of the tie add up to zero.
    constexpr double delta = 1.0e-3;
    const auto& moved = box.domain.node(static_cast<std::size_t>(box.embeddings.at(2).node));
    const PetscInt moved_row = moved.dofs()[0];
    PetscScalar at_rest = 0.0;
    REQUIRE(VecGetValues(u.get(), 1, &moved_row, &at_rest) == 0);
    REQUIRE(VecSetValue(u.get(), moved_row, at_rest + delta, INSERT_VALUES) == 0);
    REQUIRE(VecAssemblyBegin(u.get()) == 0);
    REQUIRE(VecAssemblyEnd(u.get()) == 0);

    const auto force = local_tie_force(tie, u.get(), dm);
    PetscScalar on_bar = 0.0;
    REQUIRE(VecGetValues(force.get(), 1, &moved_row, &on_bar) == 0);
    CHECK(static_cast<double>(on_bar) == doctest::Approx(alpha * delta).epsilon(1.0e-9));
    PetscScalar total = 0.0;
    REQUIRE(VecSum(force.get(), &total) == 0);
    CHECK(std::abs(static_cast<double>(total)) <= 1.0e-12 * alpha * delta);

    // The tie is a residual term of the model. This model has no elements, so its internal
    // force is the force of the tie, entry by entry.
    model.add_term(tie);
    REQUIRE(model.num_terms() == 1);
    fall_n::petsc::OwnedVec summed;
    REQUIRE(VecDuplicate(force.get(), summed.ptr()) == 0);
    REQUIRE(VecSet(summed.get(), 0.0) == 0);
    model.add_internal_force(u.get(), summed.get());
    REQUIRE(VecAXPY(summed.get(), -1.0, force.get()) == 0);
    PetscReal apart = 0.0;
    REQUIRE(VecNorm(summed.get(), NORM_INFINITY, &apart) == 0);
    CHECK(apart == 0.0);

    // The penalty is linear, so the tangent of the model times the displacement is the force.
    fall_n::petsc::OwnedMat tangent;
    REQUIRE(DMCreateMatrix(dm, tangent.ptr()) == 0);
    REQUIRE(MatSetOption(tangent.get(), MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE) == 0);
    REQUIRE(MatZeroEntries(tangent.get()) == 0);
    model.add_K_T(u.get(), tangent.get());
    REQUIRE(MatAssemblyBegin(tangent.get(), MAT_FINAL_ASSEMBLY) == 0);
    REQUIRE(MatAssemblyEnd(tangent.get(), MAT_FINAL_ASSEMBLY) == 0);
    fall_n::petsc::OwnedVec u_global;
    fall_n::petsc::OwnedVec product;
    REQUIRE(DMCreateGlobalVector(dm, u_global.ptr()) == 0);
    REQUIRE(VecDuplicate(u_global.get(), product.ptr()) == 0);
    REQUIRE(DMLocalToGlobal(dm, u.get(), INSERT_VALUES, u_global.get()) == 0);
    REQUIRE(MatMult(tangent.get(), u_global.get(), product.get()) == 0);
    const auto pulled = tie_force(tie, u.get(), dm);
    REQUIRE(VecAXPY(product.get(), -1.0, pulled.get()) == 0);
    REQUIRE(VecNorm(product.get(), NORM_INFINITY, &apart) == 0);
    CHECK(apart <= 1.0e-9 * alpha * delta);
}

TEST_CASE("a DOF tie registered in a model holds its nodes together in every analysis")
{
    // One Hex8 cell clamped at z = 0 and pulled along z at one top node. Alone the top face
    // tilts. With the z displacement of the top nodes tied to one of them, it moves as one.
    constexpr double alpha = 1.0e6;
    constexpr double load = 0.5;
    enum class Solver { linear, newton };

    const auto top_rise = [&](bool tied, Solver solver) {
        auto [domain, grid] = fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = 1.0,
                                                                           .height = 1.0,
                                                                           .length = 1.0,
                                                                           .num_cells_x = 1,
                                                                           .num_cells_y = 1,
                                                                           .num_cells_z = 1});
        SolidModel model{domain, fall_n::mat::LinearElastic3D{200.0, 0.3}};
        model.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
        model.setup();

        const std::array<std::size_t, 4> top{static_cast<std::size_t>(grid.node_id(0, 0, 1)),
                                             static_cast<std::size_t>(grid.node_id(1, 0, 1)),
                                             static_cast<std::size_t>(grid.node_id(0, 1, 1)),
                                             static_cast<std::size_t>(grid.node_id(1, 1, 1))};
        model.add_load(top[3], 0.0, 0.0, load);
        if (tied) {
            fall_n::rc::DofTie tie;
            tie.setup(domain, top, top[0], 2, alpha);
            REQUIRE(tie.num_ties() == 3);
            model.add_term(tie);
        }

        if (solver == Solver::linear) {
            fall_n::LinearAnalysis analysis{model};
            REQUIRE(analysis.solve());
        } else {
            fall_n::NonlinearAnalysis analysis{model};
            REQUIRE(analysis.solve());
        }

        std::array<double, 4> rise{};
        for (std::size_t i = 0; i < top.size(); ++i) {
            const PetscInt row = domain.node(top[i]).dofs()[2];
            PetscScalar value = 0.0;
            REQUIRE(VecGetValues(model.displacement(), 1, &row, &value) == 0);
            rise[i] = static_cast<double>(value);
        }
        return rise;
    };
    const auto spread = [](const std::array<double, 4>& rise) {
        const auto [low, high] = std::minmax_element(rise.begin(), rise.end());
        return *high - *low;
    };

    const auto loose = top_rise(false, Solver::linear);
    const auto held = top_rise(true, Solver::linear);
    const auto iterated = top_rise(true, Solver::newton);

    // Each tie carries at most the load, so its gap is at most load / α.
    CHECK(spread(loose) > 5.0e-4);
    CHECK(spread(held) <= 4.0 * load / alpha);
    CHECK(spread(held) < 1.0e-2 * spread(loose));
    for (std::size_t i = 0; i < held.size(); ++i) {
        CHECK(held[i] > 0.0);
        CHECK(iterated[i] == doctest::Approx(held[i]).epsilon(1.0e-8));
    }
}
