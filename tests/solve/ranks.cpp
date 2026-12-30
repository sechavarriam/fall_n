// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// A model and its analyses on several ranks. Every rank solves one problem twice: whole, on a
// domain of its own, and with the mesh spread over all of them. The displacements agree at every
// node. The constraints, the loads and the fields of a node that two ranks share are those of the
// whole model, and a call that only one of them makes is an error on all. A term that throws on one
// rank stops the step on every rank. A run goes on from the restart files that the ranks wrote.
//
// CTest runs the program on one rank and, when mpiexec is available, on two and on three.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <format>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <petsc.h>

#include "check.hh"
#include "doctest.h"
#include "ranks.hh"

#include <fall_n/DofMap.hh>
#include <fall_n/Domain.hh>
#include <fall_n/DynamicAnalysis.hh>
#include <fall_n/Element.hh>
#include <fall_n/Error.hh>
#include <fall_n/LinearAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/Pattern.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/Truss.hh>
#include <fall_n/elem/fields.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/Profile.hh>

namespace {

namespace bc = fall_n::bc;
namespace elem = fall_n::elem;
namespace mat = fall_n::mat;
namespace mesh = fall_n::mesh;
namespace solve = fall_n::solve;
using Solid = elem::Continuum<mat::Solid3D, fall_n::kin::SmallStrain>;
using SolidModel = fall_n::Model<Solid>;
using Handle = fall_n::Element<3>;
using fall_n::test::world_rank;
using fall_n::test::world_size;

constexpr double height = 5.0; // length of the box along z [L]

/// Largest value over the ranks.
double largest(double value)
{
    MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_DOUBLE, MPI_MAX, PETSC_COMM_WORLD);
    return value;
}

/// Sum of a count over the ranks.
long long sum(std::size_t count)
{
    auto total = static_cast<long long>(count);
    MPI_Allreduce(MPI_IN_PLACE, &total, 1, MPI_LONG_LONG, MPI_SUM, PETSC_COMM_WORLD);
    return total;
}

/// A box of 2 × 2 × 5 hexahedra, whole or spread over the ranks of a communicator.
struct Box {
    std::pair<fall_n::Domain<3>, mesh::BoxGrid> mesh;

    explicit Box(MPI_Comm comm)
        : mesh{mesh::make_box({.width = 2.0,
                               .height = 2.0,
                               .length = height,
                               .num_cells_x = 2,
                               .num_cells_y = 2,
                               .num_cells_z = 5},
                              comm)}
    {
        domain().add_plane_faces("bottom", 2, 0.0);
        domain().add_plane_faces("top", 2, height);
    }

    [[nodiscard]] fall_n::Domain<3>& domain() { return mesh.first; }
    [[nodiscard]] std::size_t node(int i, int j, int k) const
    {
        return static_cast<std::size_t>(mesh.second.node_id(i, j, k));
    }
};

/// The largest difference between the displacements of two models at the nodes of the first,
/// over the largest displacement, on every rank.
template <typename Part, typename Whole>
double difference(const Part& part, const Whole& whole)
{
    const PetscScalar* u_part = nullptr;
    const PetscScalar* u_whole = nullptr;
    FALL_N_PETSC_CHECK(VecGetArrayRead(part.displacement(), &u_part));
    FALL_N_PETSC_CHECK(VecGetArrayRead(whole.displacement(), &u_whole));
    double apart = 0.0;
    double size = 0.0;
    for (const auto& node : part.nodes()) {
        const auto here = node.dofs();
        const auto there = whole.node(node.id()).dofs();
        REQUIRE(here.size() == there.size());
        for (std::size_t d = 0; d < here.size(); ++d) {
            const auto i = static_cast<PetscInt>(d);
            apart = std::max(apart, std::abs(u_part[here[i]] - u_whole[there[i]]));
            size = std::max(size, std::abs(u_whole[there[i]]));
        }
    }
    FALL_N_PETSC_CHECK(VecRestoreArrayRead(part.displacement(), &u_part));
    FALL_N_PETSC_CHECK(VecRestoreArrayRead(whole.displacement(), &u_whole));
    CHECK(largest(size) > 1.0e-6); // the problem moves
    return largest(apart) / largest(size);
}

/// Supports and loads of every kind, the same calls for the whole model and for a part.
void load(SolidModel& model, const Box& box)
{
    model.fix(bc::OnPlane{.axis = 2, .at = 0.0});
    model.prescribe(box.node(0, 0, 3), 0, 2.0e-3);
    model.set_density(2.0e-3);
    model.add_self_weight(0.0, 0.0, -9.81);
    model.add_load(box.node(1, 1, 2), 0.02, 0.0, 0.0); // a node inside the box
    model.apply_surface_traction("top", 0.01, 0.0, -0.05);
    model.setup();
    model.add_load(box.node(2, 2, 5), 0.0, 0.03, 0.0); // after setup(), at once
}

/// A term without stiffness that throws once the displacement of a node along x passes a limit.
struct Fuse {
    std::size_t node{0};
    double limit{0.0};
    fall_n::ErrorKind kind{fall_n::ErrorKind::domain};
    PetscInt dof{0};

    void index_dofs(const fall_n::DofMap& map) { dof = map.dofs(node)[0]; }
    void add_K(Mat) {}
    void add_internal_force(fall_n::petsc::DofField u, fall_n::petsc::DofField)
    {
        PetscScalar value = 0.0;
        FALL_N_PETSC_CHECK(VecGetValues(u, 1, &dof, &value));
        if (value > limit) {
            if (kind == fall_n::ErrorKind::domain) {
                throw fall_n::DomainError{"the fuse is gone"};
            }
            throw fall_n::Error{kind, "the fuse is gone"};
        }
    }
    void add_K_T(fall_n::petsc::DofField, Mat) {}
    void commit(fall_n::petsc::DofField) {}
    void revert() {}
};

mat::J2Plasticity<mat::Solid3D> plastic()
{
    return mat::J2Plasticity<mat::Solid3D>{{.E = 200.0, .nu = 0.3, .sigma_y = 0.25, .H = 10.0}};
}

} // namespace

TEST_CASE("a linear analysis on several ranks gives the displacements of the whole model")
{
    Box whole_box{PETSC_COMM_SELF};
    SolidModel whole{whole_box.domain(), mat::LinearElastic3D{200.0, 0.3}};
    load(whole, whole_box);
    REQUIRE(fall_n::LinearAnalysis{whole}.solve());

    Box box{PETSC_COMM_WORLD};
    SolidModel part{box.domain(), mat::LinearElastic3D{200.0, 0.3}};
    load(part, box);
    REQUIRE(fall_n::LinearAnalysis{part}.solve());

    CHECK(difference(part, whole) < 1.0e-10);
}

TEST_CASE("the owner of a node counts it once, and a node of another rank takes no call")
{
    Box box{PETSC_COMM_WORLD};
    SolidModel model{box.domain(), mat::LinearElastic3D{200.0, 0.3}};
    std::size_t owned = 0;
    for (const auto& node : model.nodes()) {
        CHECK(model.has_node(node.id()));
        owned += model.owns_node(node.id()) ? 1 : 0;
    }
    CHECK(sum(owned) == 54);
    CHECK_THROWS_AS(static_cast<void>(model.has_node(9999)), fall_n::Error);

    for (std::size_t id = 0; id < 54; ++id) {
        if (!model.has_node(id)) {
            CHECK_FALSE(model.owns_node(id));
            model.fix(id);
            model.prescribe(id, 1, 0.5);
            model.add_load(id, 1.0, 1.0, 1.0);
        }
    }
    CHECK(model.num_constraints() == 0);
}

TEST_CASE("the constraints that one rank finds on its faces reach the ranks that share the nodes")
{
    Box box{PETSC_COMM_WORLD};
    SolidModel model{box.domain(), mat::LinearElastic3D{200.0, 0.3}};
    for (const auto& face : box.domain().faces("bottom")) {
        for (std::size_t a = 0; a < face.num_nodes(); ++a) {
            model.fix(static_cast<std::size_t>(face.node_id(a)));
        }
    }
    model.setup();
    for (const auto& node : model.nodes()) {
        CHECK(model.is_constrained(node.id()) == (node.coord(2) == 0.0));
    }

    // The unknowns of the whole model, 54 nodes less the 9 of the base.
    PetscInt size = 0;
    FALL_N_PETSC_CHECK(VecGetSize(model.make_vector(), &size));
    CHECK(size == 3 * (54 - 9));
}

TEST_CASE("a call that one of the ranks of a node does not make is an error on every rank")
{
    if (world_size() == 1) {
        return;
    }
    Box box{PETSC_COMM_WORLD};
    const auto& domain = box.domain();
    // A node that rank 0 shares.
    unsigned long long shared = 0;
    if (world_rank() == 0) {
        for (const auto& vertex : domain.vertices()) {
            if (domain.is_shared_vertex(vertex.id())) {
                shared = vertex.id();
                break;
            }
        }
    }
    MPI_Bcast(&shared, 1, MPI_UNSIGNED_LONG_LONG, 0, PETSC_COMM_WORLD);

    SUBCASE("a nodal load")
    {
        SolidModel model{box.domain(), mat::LinearElastic3D{200.0, 0.3}};
        if (world_rank() == 0) {
            model.add_load(shared, 1.0, 0.0, 0.0);
        }
        CHECK_THROWS_WITH_AS(model.setup(), doctest::Contains("same nodal loads"), fall_n::Error);
    }
    SUBCASE("two values of one degree of freedom")
    {
        SolidModel model{box.domain(), mat::LinearElastic3D{200.0, 0.3}};
        model.prescribe(shared, 0, 1.0 + world_rank());
        CHECK_THROWS_WITH_AS(model.setup(), doctest::Contains("two ranks prescribe"),
                             fall_n::Error);
    }
    SUBCASE("a field, which the other ranks receive")
    {
        SolidModel model{box.domain(), mat::LinearElastic3D{200.0, 0.3}};
        if (world_rank() == 0) {
            model.dof_map().declare<elem::Rotation<3>>(shared);
        }
        model.setup();
        CHECK(model.dof_map().fields().size() == 2);
        if (model.has_node(shared)) {
            CHECK(model.dof_map().num_dofs(shared) == 6);
        }
    }
}

TEST_CASE("a plastic path on several ranks follows that of the whole model")
{
    const auto run = [](SolidModel& model, const Box& box, std::vector<solve::Profile> profiles) {
        model.fix(bc::OnPlane{.axis = 2, .at = 0.0});
        model.apply_surface_traction("top", 0.004, 0.0, 0.27); // above the yield stress
        model.add_load(box.node(1, 1, 3), 0.01, 0.0, 0.0);
        fall_n::NonlinearAnalysis analysis{model};
        analysis.set_profiles(std::move(profiles));
        REQUIRE(analysis.solve_incremental({.count = 5}));
    };
    Box whole_box{PETSC_COMM_SELF};
    SolidModel whole{whole_box.domain(), plastic()};
    run(whole, whole_box, {});

    SUBCASE("with a direct solver")
    {
        Box box{PETSC_COMM_WORLD};
        SolidModel part{box.domain(), plastic()};
        run(part, box, {});
        CHECK(difference(part, whole) < 1.0e-8);
    }
    SUBCASE("with multigrid")
    {
        Box box{PETSC_COMM_WORLD};
        SolidModel part{box.domain(), plastic()};
        run(part, box, {solve::Profile::newton_gmres_gamg()});
        CHECK(difference(part, whole) < 1.0e-6);
    }
}

TEST_CASE("a run on several ranks goes on from the restart files of its ranks")
{
    const std::filesystem::path dir = fall_n::test::shared_dir("solve.ranks");
    const std::string path = (dir / "path.ckpt").string();
    const std::string own =
        world_size() == 1 ? path : (dir / std::format("path_r{}.ckpt", world_rank())).string();
    const auto apply = [](SolidModel& model) {
        model.fix(bc::OnPlane{.axis = 2, .at = 0.0});
        model.apply_surface_traction("top", 0.004, 0.0, 0.27);
    };
    Box box{PETSC_COMM_WORLD};
    // The first four steps of five, with a file at the third.
    const auto write = [&](const std::vector<solve::Profile>& profiles) {
        SolidModel model{box.domain(), plastic()};
        apply(model);
        fall_n::NonlinearAnalysis analysis{model};
        analysis.set_profiles(profiles);
        analysis.begin_incremental({.count = 5});
        analysis.set_restart({.path = path, .every = 3});
        REQUIRE(analysis.step_n(4) == solve::StepVerdict::proceed);
        CHECK(std::filesystem::exists(own));
    };
    // How far the run that goes on ends from one without the stop.
    const auto gap = [&](const std::vector<solve::Profile>& profiles) {
        SolidModel whole{box.domain(), plastic()};
        apply(whole);
        fall_n::NonlinearAnalysis straight{whole};
        straight.set_profiles(profiles);
        straight.begin_incremental({.count = 5});
        REQUIRE(straight.step_n(5) == solve::StepVerdict::proceed);

        write(profiles);
        SolidModel model{box.domain(), plastic()};
        apply(model);
        fall_n::NonlinearAnalysis analysis{model};
        analysis.set_profiles(profiles);
        analysis.resume(path);
        CHECK(analysis.num_steps() == 3);
        REQUIRE(analysis.step_n(2) == solve::StepVerdict::proceed);
        return difference(model, whole);
    };

    SUBCASE("with a factorization that every rank repeats, to the bit")
    {
        auto profile = solve::Profile::newton_backtracking("redundant_lu");
        profile.pc_type = PCREDUNDANT;
        CHECK(gap({profile}) == 0.0);
    }
    SUBCASE("with the default one, to rounding")
    {
        // MUMPS adds the parts of the ranks in the order in which they arrive, so two runs
        // without a stop differ in the last bits too.
        CHECK(gap(solve::Profile::defaults()) < 1.0e-10);
    }
    SUBCASE("without the file of the last one")
    {
        write(solve::Profile::defaults());
        SolidModel model{box.domain(), plastic()};
        apply(model);
        fall_n::NonlinearAnalysis analysis{model};
        if (world_rank() == world_size() - 1) {
            std::filesystem::remove(own);
        }
        CHECK_THROWS_AS(analysis.resume(path), fall_n::Error);
    }
    SUBCASE("with a term of one rank that has no form as bytes")
    {
        SolidModel model{box.domain(), plastic()};
        apply(model);
        fall_n::NonlinearAnalysis analysis{model};
        if (model.owns_node(box.node(2, 2, 5))) {
            model.add_term(Fuse{.node = box.node(2, 2, 5), .limit = 1.0});
        }
        CHECK_THROWS_AS(analysis.set_restart({.path = path}), fall_n::Error);
    }
}

TEST_CASE("a term that throws on one rank stops the step on every rank")
{
    const auto displace = [](SolidModel& model) {
        model.fix(bc::OnPlane{.axis = 2, .at = 0.0});
        model.apply_surface_traction("top", 0.004, 0.0, 0.0);
    };
    Box whole_box{PETSC_COMM_SELF};
    const std::size_t tip = whole_box.node(2, 2, 5);
    double full = 0.0;
    {
        SolidModel model{whole_box.domain(), mat::LinearElastic3D{200.0, 0.3}};
        displace(model);
        REQUIRE(fall_n::LinearAnalysis{model}.solve());
        const PetscInt dof = model.node(tip).dofs()[0];
        FALL_N_PETSC_CHECK(VecGetValues(model.displacement(), 1, &dof, &full));
        REQUIRE(full > 0.0);
    }
    Box box{PETSC_COMM_WORLD};
    SolidModel part{box.domain(), mat::LinearElastic3D{200.0, 0.3}};
    displace(part);

    SUBCASE("outside its domain, the step is cut and then undone")
    {
        SolidModel whole{whole_box.domain(), mat::LinearElastic3D{200.0, 0.3}};
        displace(whole);
        whole.add_term(Fuse{.node = tip, .limit = 0.6 * full});
        if (part.owns_node(tip)) {
            part.add_term(Fuse{.node = tip, .limit = 0.6 * full});
        }
        const auto reach = [](SolidModel& model) {
            fall_n::NonlinearAnalysis analysis{model};
            CHECK_FALSE(analysis.solve_incremental({.count = 4, .max_bisections = 1}));
            return analysis.time();
        };
        const double expected = reach(whole);
        CHECK(expected == 0.5);
        CHECK(reach(part) == expected);
        CHECK(difference(part, whole) < 1.0e-9);
    }
    SUBCASE("for another reason, the error leaves the analysis")
    {
        if (part.owns_node(tip)) {
            part.add_term(Fuse{.node = tip, .limit = 0.6 * full, .kind = fall_n::ErrorKind::usage});
        }
        fall_n::NonlinearAnalysis analysis{part};
        CHECK_THROWS_AS(analysis.solve_incremental({.count = 1}), fall_n::Error);
    }
}

TEST_CASE("solids and bars in one distributed model agree with the whole one")
{
    const auto describe = [](fall_n::Domain<3>& domain) {
        // A row of six cubes along x, with a bar along one edge of each.
        std::size_t id = 0;
        for (int i = 0; i <= 6; ++i) {
            for (int k = 0; k < 2; ++k) {
                for (int j = 0; j < 2; ++j) {
                    domain.add_node(id++, 1.0 * i, 1.0 * j, 1.0 * k);
                }
            }
        }
        std::size_t cell = 0;
        for (PetscInt c = 0; c < 6; ++c) {
            const PetscInt a = 4 * c;
            std::array<PetscInt, 8> nodes{a, a + 4, a + 1, a + 5, a + 2, a + 6, a + 3, a + 7};
            domain.add_cell<mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{}, cell++,
                                                        nodes.data());
            std::array<PetscInt, 2> ends{a, a + 4};
            domain.add_cell<mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<1>{}, cell++,
                                                  ends.data());
        }
        domain.build();
    };
    const auto elements_of = [](fall_n::Domain<3>& domain) {
        const fall_n::Material<mat::Uniaxial> steel{
            mat::MenegottoPinto{{.E = 2000.0, .fy = 4.0, .b = 0.01}}};
        std::vector<Handle> elements;
        for (auto& cell : domain.cells()) {
            if (cell.tdim() == 3) {
                elements.emplace_back(Solid{&cell, fall_n::Material<mat::Solid3D>{plastic()}});
            } else {
                elements.emplace_back(elem::Truss<3>{&cell, steel, 0.05});
            }
        }
        return elements;
    };
    const auto run = [](fall_n::Model<Handle>& model) {
        model.fix(bc::OnPlane{.axis = 0, .at = 0.0});
        for (std::size_t end = 24; end < 28; ++end) {
            model.prescribe(end, 0, 0.03);
        }
        fall_n::NonlinearAnalysis analysis{model};
        REQUIRE(analysis.solve_incremental({.count = 4}));
    };

    fall_n::Domain<3> whole_domain;
    describe(whole_domain);
    fall_n::Model<Handle> whole{whole_domain, elements_of(whole_domain)};
    run(whole);

    fall_n::Domain<3> domain{PETSC_COMM_WORLD};
    describe(domain);
    fall_n::Model<Handle> part{domain, elements_of(domain)};
    run(part);
    CHECK(difference(part, whole) < 1.0e-8);
}

TEST_CASE("a dynamic analysis on several ranks follows the motion of the whole model")
{
    const auto run = [](SolidModel& model, const Box& box) {
        model.fix(bc::OnPlane{.axis = 2, .at = 0.0});
        model.set_density(1.0e-3);
        bc::Pattern<3> pattern;
        pattern.add_load({.node_id = box.node(1, 1, 5),
                          .components = {bc::harmonic(0.2, 3.0), {}, bc::constant(0.05)}});
        pattern.add_excitation({.axis = 1, .acceleration = bc::harmonic(4.0, 5.0)});
        model.set_pattern(std::move(pattern));
        fall_n::DynamicAnalysis analysis{model};
        REQUIRE(analysis.solve({.end = 0.5, .dt = 0.05}));
    };
    Box whole_box{PETSC_COMM_SELF};
    SolidModel whole{whole_box.domain(), mat::LinearElastic3D{200.0, 0.3}};
    run(whole, whole_box);

    Box box{PETSC_COMM_WORLD};
    SolidModel part{box.domain(), mat::LinearElastic3D{200.0, 0.3}};
    run(part, box);
    CHECK(difference(part, whole) < 1.0e-8);
}
