// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// The rigid motions of a model and the algebraic multigrid that uses them. The motions deform no
// solid, no plane model and no frame, and their block size is the number of unknowns of a node
// when every node has the same. With them the multigrid of a solid takes a number of iterations
// that depends neither on the mesh nor on the number of ranks; without them it reaches its limit
// of 1000 on two and on three.
//
// CTest runs the program on one rank and, when mpiexec is available, on two and on three.

#include <algorithm>
#include <array>
#include <cstddef>

#include <petsc.h>

#include "check.hh"
#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/DynamicAnalysis.hh>
#include <fall_n/LinearAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/Pattern.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mat/KoBathePlaneStress.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/Problem.hh>
#include <fall_n/solve/Profile.hh>

namespace {

namespace bc = fall_n::bc;
namespace mat = fall_n::mat;
namespace mesh = fall_n::mesh;
namespace petsc = fall_n::petsc;
namespace solve = fall_n::solve;
using Solid = fall_n::elem::Continuum<mat::Solid3D, fall_n::kin::SmallStrain>;
using SolidModel = fall_n::Model<Solid>;

constexpr double height = 4.0; // length of the box along z [L]

/// A box of n × n × 4n quadratic hexahedra over the ranks of the world.
auto box(int n)
{
    auto made = mesh::make_box({.width = 1.0,
                                .height = 1.0,
                                .length = height,
                                .num_cells_x = n,
                                .num_cells_y = n,
                                .num_cells_z = 4 * n,
                                .hex = mesh::Hex::hex27},
                               PETSC_COMM_WORLD);
    made.first.add_plane_faces("top", 2, height);
    return made;
}

fall_n::Material<mat::Solid3D> steel()
{
    return fall_n::Material<mat::Solid3D>{mat::LinearElastic3D{200.0, 0.3}};
}

/// Largest |K m|_∞ / (‖K‖_∞ |m|_∞) over the rigid motions m of a model that nothing holds.
template <typename ModelType>
double resistance(ModelType& model)
{
    model.setup();
    const auto K = model.make_matrix();
    model.assemble_K(K);
    PetscReal stiffness = 0.0;
    FALL_N_PETSC_CHECK(MatNorm(K, NORM_INFINITY, &stiffness));
    const auto force = model.make_vector();
    double worst = 0.0;
    for (const auto& motion : model.rigid_motions()) {
        PetscReal size = 0.0;
        PetscReal left = 0.0;
        FALL_N_PETSC_CHECK(VecNorm(motion, NORM_INFINITY, &size));
        FALL_N_PETSC_CHECK(MatMult(K, motion, force));
        FALL_N_PETSC_CHECK(VecNorm(force, NORM_INFINITY, &left));
        CHECK(size > 0.0);
        worst = std::max(worst, static_cast<double>(left / (stiffness * size)));
    }
    return worst;
}

PetscInt block_of(const SolidModel& model)
{
    PetscInt block = 0;
    FALL_N_PETSC_CHECK(VecGetBlockSize(model.rigid_motions().front(), &block));
    return block;
}

/// Relative difference of two vectors of one layout.
double difference(Vec a, Vec b)
{
    petsc::OwnedVec gap;
    PetscReal size = 0.0;
    PetscReal apart = 0.0;
    FALL_N_PETSC_CHECK(VecDuplicate(a, gap.ptr()));
    FALL_N_PETSC_CHECK(VecWAXPY(gap, -1.0, a, b));
    FALL_N_PETSC_CHECK(VecNorm(gap, NORM_INFINITY, &apart));
    FALL_N_PETSC_CHECK(VecNorm(b, NORM_INFINITY, &size));
    CHECK(size > 0.0);
    return static_cast<double>(apart / size);
}

} // namespace

TEST_CASE("a rigid motion deforms no element")
{
    SUBCASE("of a solid")
    {
        auto [domain, grid] = box(1);
        SolidModel model{domain, steel()};
        CHECK(resistance(model) < 1.0e-12);
        CHECK(model.rigid_motions().size() == 6);
    }
    SUBCASE("of a plane model")
    {
        fall_n::Domain<2> domain{PETSC_COMM_SELF};
        domain.add_node(0, 5.0, 1.0);
        domain.add_node(1, 7.0, 1.5);
        domain.add_node(2, 5.2, 2.0);
        domain.add_node(3, 7.0, 3.0);
        std::array<PetscInt, 4> nodes{0, 1, 2, 3};
        domain.add_cell<mesh::Lagrange<2, 2, 2>>(fall_n::gauss::Legendre<2, 2>{}, 0, nodes.data());
        domain.build();
        fall_n::Model<fall_n::elem::Continuum<mat::Plane2D>> model{
            domain, fall_n::Material<mat::Plane2D>{mat::KoBathePlaneStress{30.0}}};
        CHECK(resistance(model) < 1.0e-12);
        CHECK(model.rigid_motions().size() == 3);
    }
    SUBCASE("of a frame, whose nodes turn")
    {
        fall_n::Domain<3> domain{PETSC_COMM_SELF};
        domain.add_node(0, 0.0, 0.0, 0.0);
        domain.add_node(1, 1.0, 2.0, 3.0);
        domain.add_node(2, 4.0, 2.5, 3.0);
        for (PetscInt e = 0; e < 2; ++e) {
            std::array<PetscInt, 2> nodes{e, e + 1};
            domain.add_cell<mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<1>{},
                                                  static_cast<std::size_t>(e), nodes.data());
        }
        domain.build();
        const fall_n::Material<mat::Timoshenko3D> section{mat::ElasticSection3D{
            {.E = 200.0, .G = 80.0, .A = 0.08, .Iy = 3.0e-4, .Iz = 1.0e-3, .J = 7.0e-4}}};
        fall_n::Model<fall_n::elem::Beam<mat::Timoshenko3D, 3>> model{domain, section};
        CHECK(resistance(model) < 1.0e-12);
        CHECK(model.rigid_motions().size() == 6);
    }
}

TEST_CASE("the motions have the block of the nodes when every node has the same unknowns")
{
    auto [domain, grid] = box(1);
    SolidModel held{domain, steel()};
    held.fix(bc::OnPlane{.axis = 2, .at = 0.0});
    held.setup();
    CHECK(block_of(held) == 3);

    SolidModel sliding{domain, steel()};
    sliding.fix(bc::OnPlane{.axis = 2, .at = 0.0});
    sliding.prescribe(static_cast<std::size_t>(grid.node_id(0, 0, grid.num_nodes_z() - 1)), 0, 0.0);
    sliding.setup();
    CHECK(block_of(sliding) == 1);
}

TEST_CASE("the iterations of multigrid do not grow with the mesh nor with the ranks")
{
    for (const int n : {2, 3}) {
        CAPTURE(n);
        auto [domain, grid] = box(n);
        const auto load = [](SolidModel& model) {
            model.fix(bc::OnPlane{.axis = 2, .at = 0.0});
            model.apply_surface_traction("top", 0.004, 0.0, 0.1);
        };
        SolidModel direct{domain, steel()};
        load(direct);
        fall_n::NonlinearAnalysis reference{direct};
        REQUIRE(reference.solve_incremental({.count = 1}));

        SolidModel model{domain, steel()};
        load(model);
        fall_n::NonlinearAnalysis analysis{model};
        analysis.set_profiles({solve::Profile::newton_gmres_gamg()});
        REQUIRE(analysis.solve_incremental({.count = 1}));
        CHECK(analysis.report().last.ksp_num_iter < 80);
        CHECK(difference(model.displacement(), direct.displacement()) < 1.0e-7);
    }
}

TEST_CASE("every analysis gives the motions to a multigrid")
{
    auto [domain, grid] = box(2);
    const auto load = [](SolidModel& model) {
        model.set_density(1.0e-3);
        model.fix(bc::OnPlane{.axis = 2, .at = 0.0});
        model.apply_surface_traction("top", 0.004, 0.0, 0.1);
    };
    SolidModel direct{domain, steel()};
    load(direct);
    SolidModel model{domain, steel()};
    load(model);

    SUBCASE("the linear one, chosen by the options")
    {
        REQUIRE(fall_n::LinearAnalysis{direct}.solve());
        const std::array<std::array<const char*, 2>, 4> options{{{"-ksp_type", "fgmres"},
                                                                 {"-pc_type", "gamg"},
                                                                 {"-ksp_rtol", "1e-10"},
                                                                 {"-ksp_max_it", "80"}}};
        for (const auto& [name, value] : options) {
            FALL_N_PETSC_CHECK(PetscOptionsSetValue(nullptr, name, value));
        }
        const bool solved = fall_n::LinearAnalysis{model}.solve();
        for (const auto& [name, value] : options) {
            FALL_N_PETSC_CHECK(PetscOptionsClearValue(nullptr, name));
        }
        CHECK(solved);
    }
    SUBCASE("the dynamic one, with a step much longer than the first period")
    {
        bc::Pattern<3> pattern;
        pattern.add_load(
            {.node_id = static_cast<std::size_t>(grid.node_id(0, 0, grid.num_nodes_z() - 1)),
             .components = {bc::constant(0.01), {}, bc::constant(0.05)}});
        direct.set_pattern(pattern);
        model.set_pattern(pattern);
        fall_n::DynamicAnalysis reference{direct};
        reference.set_time_step(100.0);
        REQUIRE(reference.step());
        fall_n::DynamicAnalysis analysis{model};
        analysis.set_profiles({solve::Profile::newton_gmres_gamg()});
        analysis.set_time_step(100.0);
        REQUIRE(analysis.step());
        CHECK(analysis.report().last.ksp_num_iter < 80);
    }
    CHECK(difference(model.displacement(), direct.displacement()) < 1.0e-7);
}

TEST_CASE("a problem of erased type lists the motions of the problem that it holds")
{
    auto [domain, grid] = box(1);
    SolidModel model{domain, steel()};
    model.fix(bc::OnPlane{.axis = 2, .at = 0.0});
    model.setup();
    const solve::Problem handle{model};
    const auto own = model.rigid_motions();
    const auto listed = handle.rigid_motions();
    REQUIRE(listed.size() == own.size());
    for (std::size_t k = 0; k < own.size(); ++k) {
        CHECK(difference(listed[k], own[k]) == 0.0);
    }
}
