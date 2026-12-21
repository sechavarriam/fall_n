// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests of the life cycle of fall_n::Model: the built domain its constructors require, the
// setup() that runs once, the constrained degrees of freedom that are final after it, the
// nodal loads and surface tractions added before it, the snapshot that needs it, the analyses
// that set a model up, the element DOF indices that follow the numbering of setup(), and the
// integration points that elem::Continuum binds its material points to; and ModelState, the
// snapshot of a model, as a value and after a linear solve of the Gmsh beam
// tests/data/beam_box.msh.

#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

#include <petsc.h>

#include "check.hh"
#include "doctest.h"
#include "paths.hh"

#include <fall_n/Domain.hh>
#include <fall_n/LinearAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/Shell.hh>
#include <fall_n/elem/TimoshenkoBeam.hh>
#include <fall_n/elem/Truss.hh>
#include <fall_n/gauss.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/mesh/msh/DomainBuilder.hh>

namespace {

using SolidElement = fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>;
using SolidModel = fall_n::Model<SolidElement>;

fall_n::Material<fall_n::mat::Solid3D> steel()
{
    return fall_n::Material<fall_n::mat::Solid3D>{fall_n::mat::LinearElastic3D{200.0, 0.3}};
}

// A built block of two Hex8 cells, 1 × 1 × 2, with its base on the plane z = 0.
std::pair<fall_n::Domain<3>, fall_n::mesh::BoxGrid> block()
{
    return fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = 1.0,
                                                        .height = 1.0,
                                                        .length = 2.0,
                                                        .num_cells_x = 1,
                                                        .num_cells_y = 1,
                                                        .num_cells_z = 2});
}

// A unit cube of one Hex8 cell, not built.
void unit_cube(fall_n::Domain<3>& domain)
{
    for (std::size_t id = 0; id < 8; ++id) {
        domain.add_node(id, static_cast<double>(id % 2), static_cast<double>((id / 2) % 2),
                        static_cast<double>(id / 4));
    }
    PetscInt nodes[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{}, 0,
                                                        nodes);
}

const fall_n::bc::OnPlane base_plane{.axis = 2, .at = 0.0};

std::size_t tip_node(const fall_n::mesh::BoxGrid& grid)
{
    return static_cast<std::size_t>(
        grid.node_id(grid.num_nodes_x() - 1, grid.num_nodes_y() - 1, grid.num_nodes_z() - 1));
}

std::size_t base_node(const fall_n::mesh::BoxGrid& grid)
{
    return static_cast<std::size_t>(grid.node_id(0, 0, 0));
}

// The local values of a vector.
std::vector<double> values(Vec v)
{
    PetscInt n = 0;
    REQUIRE(VecGetLocalSize(v, &n) == 0);
    const PetscScalar* a = nullptr;
    REQUIRE(VecGetArrayRead(v, &a) == 0);
    std::vector<double> out(a, a + n);
    REQUIRE(VecRestoreArrayRead(v, &a) == 0);
    return out;
}

std::string not_constrained(const std::string& call, std::size_t dof, std::size_t node)
{
    return "fall_n::Model::" + call + ": degree of freedom " + std::to_string(dof) + " of node " +
           std::to_string(node) +
           " is not constrained, and setup() has already laid out the degrees of freedom; "
           "fix or prescribe it before Model::setup(), and after it change only its value "
           "(set_prescribed)";
}

std::string changes_constraints(const std::string& call, std::size_t node)
{
    return "fall_n::Model::" + call + ": the call changes which degrees of freedom of node " +
           std::to_string(node) +
           " are constrained, and setup() has already laid them out; fix or prescribe them "
           "before Model::setup(), and after it change only their values (set_prescribed)";
}

// Two two-node line cells along x with one integration point each, built.
fall_n::Domain<3> two_lines()
{
    fall_n::Domain<3> domain;
    for (std::size_t i = 0; i < 3; ++i)
        domain.add_node(i, static_cast<double>(i), 0.0, 0.0);
    for (PetscInt e = 0; e < 2; ++e) {
        PetscInt conn[2] = {e, e + 1};
        domain.add_cell<fall_n::mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<1>{},
                                                      static_cast<std::size_t>(e), conn);
    }
    domain.build();
    return domain;
}

// One four-node quadrilateral on the unit square of the plane z = 0, built.
fall_n::Domain<3> one_quad()
{
    fall_n::Domain<3> domain;
    for (std::size_t i = 0; i < 4; ++i)
        domain.add_node(i, static_cast<double>(i % 2), static_cast<double>(i / 2), 0.0);
    PetscInt conn[4] = {0, 1, 2, 3};
    domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2>>(fall_n::gauss::Legendre<2, 2>{}, 0, conn);
    domain.build();
    return domain;
}

fall_n::Material<fall_n::mat::Timoshenko3D> beam_section()
{
    return fall_n::Material<fall_n::mat::Timoshenko3D>{
        fall_n::mat::TimoshenkoMaterial3D{{.E = 200.0,
                                           .G = 80.0,
                                           .A = 0.01,
                                           .Iy = 1.0e-5,
                                           .Iz = 1.0e-5,
                                           .J = 2.0e-5,
                                           .ky = 5.0 / 6.0,
                                           .kz = 5.0 / 6.0}},
        fall_n::mat::ElasticUpdate{}};
}

// Queries dofs() of every element before setup(), when the nodes carry their declared DOF
// count with indices not yet numbered, then checks after setup() that every element lists the
// indices of the nodes of its cell, element e on cell e.
template <typename ModelType>
void check_dof_numbering(ModelType& model, fall_n::Domain<3>& domain)
{
    for (auto& element : model.elements())
        static_cast<void>(element.dofs());
    model.setup();
    REQUIRE(model.num_elements() == domain.num_cells());
    for (std::size_t e = 0; e < model.num_elements(); ++e) {
        CAPTURE(e);
        std::vector<PetscInt> expected;
        const auto& cell = domain.cell(e);
        for (std::size_t i = 0; i < cell.num_nodes(); ++i)
            for (const auto idx : cell.node(i).dofs())
                expected.push_back(idx);
        const auto& dofs = model.elements()[e].dofs();
        CHECK(std::vector<PetscInt>(dofs.begin(), dofs.end()) == expected);
    }
}

std::string before_setup(const std::string& call)
{
    return "fall_n::Model::" + call +
           ": called before setup(), which creates prescribed(); "
           "give the value with prescribe before Model::setup(), or call setup() first";
}

} // namespace

TEST_CASE("the constructors of Model require a built domain")
{
    const std::string message =
        "fall_n::Model: the domain is not built; call Domain::build() after its last add_node "
        "and add_cell, before the Model is constructed";

    fall_n::Domain<3> domain;
    unit_cube(domain);
    CHECK_THROWS_WITH_KIND((SolidModel{domain, steel()}), message.c_str(),
                           fall_n::ErrorKind::usage);

    // Nodes made on first use are not a built domain: they have no plex id.
    CHECK(domain.nodes().size() == 8);
    CHECK(domain.is_built());
    CHECK_THROWS_WITH_KIND((SolidModel{domain, steel()}), message.c_str(),
                           fall_n::ErrorKind::usage);

    domain.build();
    CHECK_NOTHROW((SolidModel{domain, steel()}));
}

TEST_CASE("a continuum element needs the integration points of its cell")
{
    fall_n::Domain<3> domain;
    unit_cube(domain);
    domain.bind_points();

    CHECK_THROWS_WITH_KIND((SolidElement{&domain.cell(0), steel()}),
                           "fall_n::elem::Continuum::bind_points: the cell has 0 integration "
                           "points for 8 material points; place them first with Domain::build() "
                           "or Domain::setup_integration_points()",
                           fall_n::ErrorKind::usage);

    domain.setup_integration_points();
    SolidElement element{&domain.cell(0), steel()};
    CHECK(element.material_points().size() == 8);
}

TEST_CASE("setup runs once")
{
    auto [domain, grid] = block();
    SolidModel model{domain, steel()};
    model.fix(base_plane);
    model.add_load(tip_node(grid), 0.0, 0.0, 1.0);
    model.setup();
    model.add_load(tip_node(grid), 0.5, 0.0, 0.0);

    Vec u = model.displacement();
    Vec prescribed = model.prescribed();
    Vec loads = model.loads();
    Mat K = model.K();
    const auto load_values = values(loads);
    const auto num_constraints = model.num_constraints();

    model.setup();

    CHECK(model.displacement() == u);
    CHECK(model.prescribed() == prescribed);
    CHECK(model.loads() == loads);
    CHECK(model.K() == K);
    CHECK(values(model.loads()) == load_values);
    CHECK(model.num_constraints() == num_constraints);
}

TEST_CASE("after setup a call that constrains another degree of freedom throws")
{
    auto [domain, grid] = block();
    const auto tip = tip_node(grid);
    const auto base = base_node(grid);

    SolidModel model{domain, steel()};
    model.prescribe(tip, 0, 0.1);
    model.fix(base_plane);
    model.setup();
    const auto num_constraints = model.num_constraints();

    CHECK_THROWS_WITH_KIND(model.prescribe(tip, 1, 0.0),
                           not_constrained("prescribe", 1, tip).c_str(), fall_n::ErrorKind::usage);
    CHECK_THROWS_WITH_KIND(model.fix(tip), changes_constraints("fix", tip).c_str(),
                           fall_n::ErrorKind::usage);
    CHECK_THROWS_WITH_KIND(model.prescribe(tip, std::array{0.1, 0.0, 0.0}),
                           changes_constraints("prescribe", tip).c_str(), fall_n::ErrorKind::usage);
    CHECK_THROWS_KIND(model.fix(fall_n::bc::OnPlane{.axis = 2, .at = 2.0}),
                      fall_n::ErrorKind::usage);
    CHECK_THROWS_KIND(model.prescribe(fall_n::bc::OnPlane{.axis = 2, .at = 2.0}, 2),
                      fall_n::ErrorKind::usage);
    CHECK(model.num_constraints() == num_constraints);
    CHECK_FALSE(model.is_constrained(tip, 1));

    // The value of a constrained degree of freedom may change.
    CHECK_NOTHROW(model.prescribe(tip, 0, 0.2));
    CHECK(model.prescribed_value(tip, 0) == 0.2);
    CHECK_NOTHROW(model.set_prescribed(tip, 0, 0.3));
    CHECK(model.prescribed_value(tip, 0) == 0.3);
    CHECK(values(model.prescribed())[static_cast<std::size_t>(domain.node(tip).dofs()[0])] == 0.3);
    CHECK_NOTHROW(model.fix(base));
    CHECK_NOTHROW(model.prescribe(base, std::array{0.0, 0.0, 0.0}));
    CHECK_NOTHROW(model.fix(base_plane));
    CHECK(model.num_constraints() == num_constraints);
}

TEST_CASE("set_prescribed and queue_prescribed need setup and a constrained degree of freedom")
{
    auto [domain, grid] = block();
    const auto tip = tip_node(grid);

    SolidModel model{domain, steel()};
    model.prescribe(tip, 0, 0.0);
    model.fix(base_plane);

    CHECK_THROWS_WITH_KIND(model.set_prescribed(tip, 0, 0.1),
                           before_setup("set_prescribed").c_str(), fall_n::ErrorKind::usage);
    CHECK_THROWS_WITH_KIND(model.queue_prescribed(tip, 0, 0.1),
                           before_setup("queue_prescribed").c_str(), fall_n::ErrorKind::usage);

    model.setup();
    CHECK_THROWS_WITH_KIND(model.set_prescribed(tip, 2, 0.1),
                           not_constrained("set_prescribed", 2, tip).c_str(),
                           fall_n::ErrorKind::usage);
    CHECK_THROWS_WITH_KIND(model.queue_prescribed(tip, 2, 0.1),
                           not_constrained("queue_prescribed", 2, tip).c_str(),
                           fall_n::ErrorKind::usage);
    CHECK_NOTHROW(model.queue_prescribed(tip, 0, 0.1));
    model.flush_prescribed();
    CHECK(model.prescribed_value(tip, 0) == 0.1);
}

TEST_CASE("loads added before setup enter loads() as the same calls after setup")
{
    auto [domain_a, grid] = block();
    auto [domain_b, grid_b] = block();
    const auto tip = tip_node(grid);
    const auto other = static_cast<std::size_t>(grid.node_id(0, 1, grid.num_nodes_z() - 1));

    SolidModel before{domain_a, steel()};
    before.fix(base_plane);
    before.add_load(tip, 1.0, 2.0, 3.0);
    before.add_load(other, 4.0, 5.0, 6.0);
    before.add_load(tip, 0.25, 0.0, -1.0);
    CHECK(before.loads() == nullptr);
    CHECK_THROWS_WITH_KIND(before.add_load(tip, 1.0, 2.0),
                           "fall_n::Model::add_load: Force components size mismatch.",
                           fall_n::ErrorKind::usage);
    before.setup();
    before.add_load(tip, 0.5, 0.0, 0.0);

    SolidModel after{domain_b, steel()};
    after.fix(base_plane);
    after.setup();
    after.add_load(tip, 1.0, 2.0, 3.0);
    after.add_load(other, 4.0, 5.0, 6.0);
    after.add_load(tip, 0.25, 0.0, -1.0);
    after.add_load(tip, 0.5, 0.0, 0.0);

    CHECK(values(before.loads()) == values(after.loads()));
}

TEST_CASE("a surface traction applied before setup enters loads() as the same call after setup")
{
    auto [domain_a, grid] = block();
    auto [domain_b, grid_b] = block();
    domain_a.add_plane_faces("top", 2, 2.0);
    domain_b.add_plane_faces("top", 2, 2.0);
    const auto tip = tip_node(grid);

    SolidModel before{domain_a, steel()};
    before.fix(base_plane);
    before.add_load(tip, 1.0, 2.0, 3.0);
    before.apply_surface_traction("top", 0.0, 0.5, -1.0);
    before.add_load(tip, 0.25, 0.0, -1.0);
    CHECK(before.loads() == nullptr);
    before.setup();

    SolidModel after{domain_b, steel()};
    after.fix(base_plane);
    after.setup();
    after.add_load(tip, 1.0, 2.0, 3.0);
    after.apply_surface_traction("top", 0.0, 0.5, -1.0);
    after.add_load(tip, 0.25, 0.0, -1.0);

    const auto expected = values(after.loads());
    CHECK(values(before.loads()) == expected);
    // The nodal loads sum to 5.25 and the traction on the unit top face to 0.5 − 1.0.
    double total = 0.0;
    for (const double v : expected)
        total += v;
    CHECK(total == doctest::Approx(4.75).epsilon(1e-12));
}

TEST_CASE("snapshot needs setup")
{
    auto [domain, grid] = block();
    SolidModel model{domain, steel()};
    CHECK_THROWS_WITH_KIND((void)model.snapshot(),
                           "fall_n::Model::snapshot: called before setup(), which creates "
                           "displacement(); call setup() first",
                           fall_n::ErrorKind::usage);
    model.setup();
    const auto state = model.snapshot();
    CHECK(state.num_nodes() == domain.num_nodes());
    CHECK(state.num_elements() == model.num_elements());
}

TEST_CASE("the DOF indices of an element follow the numbering of setup")
{
    SUBCASE("continuum")
    {
        auto [domain, grid] = block();
        SolidModel model{domain, steel()};
        check_dof_numbering(model, domain);
    }
    SUBCASE("beam")
    {
        auto domain = two_lines();
        fall_n::Model<fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3>> model{domain,
                                                                              beam_section()};
        check_dof_numbering(model, domain);
    }
    SUBCASE("Timoshenko beam")
    {
        auto domain = two_lines();
        fall_n::Model<fall_n::elem::TimoshenkoBeam<2>> model{domain, beam_section()};
        check_dof_numbering(model, domain);
    }
    SUBCASE("shell")
    {
        auto domain = one_quad();
        fall_n::Model<fall_n::elem::MITC4<>> model{
            domain, fall_n::Material<fall_n::mat::Shell3D>{
                        fall_n::mat::MindlinShellMaterial{{.E = 200.0, .nu = 0.3, .t = 0.1}},
                        fall_n::mat::ElasticUpdate{}}};
        check_dof_numbering(model, domain);
    }
    SUBCASE("truss")
    {
        auto domain = two_lines();
        const fall_n::Material<fall_n::mat::Uniaxial> bar{fall_n::mat::ElasticMaterial1D{200.0},
                                                          fall_n::mat::ElasticUpdate{}};
        std::vector<fall_n::elem::Truss<3>> bars;
        for (std::size_t e = 0; e < 2; ++e)
            bars.emplace_back(&domain.cell(e), bar, 0.01);
        fall_n::Model model{domain, std::move(bars)};
        check_dof_numbering(model, domain);
    }
}

TEST_CASE("fix(node) after a partial prescribe fixes every degree of freedom at zero")
{
    auto [domain, grid] = block();
    const auto tip = tip_node(grid);

    SolidModel model{domain, steel()};
    model.prescribe(tip, 1, 0.25);
    model.fix(tip);
    model.fix(base_plane);
    model.setup();

    for (std::size_t d = 0; d < 3; ++d) {
        CHECK(model.is_constrained(tip, d));
        CHECK(model.prescribed_value(tip, d) == 0.0);
    }
    for (const double v : values(model.prescribed()))
        CHECK(v == 0.0);
}

TEST_CASE("an analysis sets up a model that its caller did not")
{
    auto [domain_a, grid] = block();
    auto [domain_b, grid_b] = block();
    const auto tip = tip_node(grid);

    SolidModel by_analysis{domain_a, steel()};
    by_analysis.fix(base_plane);
    by_analysis.add_load(tip, 0.0, 0.01, -0.01);

    SolidModel by_caller{domain_b, steel()};
    by_caller.fix(base_plane);
    by_caller.setup();
    by_caller.add_load(tip, 0.0, 0.01, -0.01);

    {
        fall_n::LinearAnalysis linear{by_analysis};
        REQUIRE(linear.solve());
        fall_n::LinearAnalysis reference{by_caller};
        REQUIRE(reference.solve());
        CHECK(values(by_analysis.displacement()) == values(by_caller.displacement()));
    }

    auto [domain_c, grid_c] = block();
    SolidModel nonlinear_model{domain_c, steel()};
    nonlinear_model.fix(base_plane);
    nonlinear_model.add_load(tip, 0.0, 0.01, -0.01);
    fall_n::NonlinearAnalysis nonlinear{nonlinear_model};
    nonlinear.set_log(fall_n::solve::Trace::off);
    REQUIRE(nonlinear.solve());
    const auto u_nl = values(nonlinear_model.displacement());
    const auto u_ref = values(by_caller.displacement());
    REQUIRE(u_nl.size() == u_ref.size());
    for (std::size_t i = 0; i < u_nl.size(); ++i) {
        CHECK(u_nl[i] == doctest::Approx(u_ref[i]).epsilon(1e-8));
    }
}

// =============================================================================
//  ModelState: the data structure and a snapshot after a linear solve
// =============================================================================

namespace {

// Gmsh mesh of a beam [0,10] × [0,0.4] × [0,0.8], 30 x 6 x 3 Hex8 (tests/data/beam_box.msh).
const std::string mesh_file = fall_n::test::data("beam_box.msh").string();

constexpr std::size_t dim = 3;

constexpr double E_mod = 200.0;
constexpr double nu = 0.3;

constexpr double x_fixed = 0.0;
constexpr double x_tip = 10.0;

using BeamModel =
    fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>>;

} // namespace

TEST_CASE("ModelState data structure")
{
    fall_n::ModelState<3> s;
    CHECK(s.empty());
    CHECK(!s.has_elements());
    CHECK(s.num_nodes() == 0);
    CHECK(s.num_elements() == 0);

    s.nodes.push_back({0, {1.0, 2.0, 3.0}});
    CHECK(!s.empty());
    CHECK(s.num_nodes() == 1);

    fall_n::ModelState<3>::PointValues gp;
    gp.stress = {100.0, 200.0, 300.0, 0.0, 0.0, 0.0};
    gp.strain = {0.001, 0.002, 0.003, 0.0, 0.0, 0.0};
    s.elements.push_back({0, {gp}});
    CHECK(s.has_elements());

    // Copies are independent values.
    auto s2 = s;
    REQUIRE(s2.num_nodes() == 1);
    CHECK(s2.nodes[0].displacement[0] == 1.0);
}

TEST_CASE("ModelState capture after a linear solve")
{
    fall_n::Domain<dim> D;
    fall_n::mesh::msh::DomainBuilder b(mesh_file, D);

    fall_n::mat::ElasticMaterial3D mat_inst{E_mod, nu};
    fall_n::Material<fall_n::mat::Solid3D> mat{mat_inst, fall_n::mat::ElasticUpdate{}};

    BeamModel M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = x_fixed});
    M.setup();

    D.add_plane_faces("Load", 0, x_tip);
    M.apply_surface_traction("Load", 0.0, 0.05, -0.05);

    fall_n::LinearAnalysis solver{M};
    solver.solve();
    M.update_strains();

    auto state = M.snapshot();

    CHECK(!state.empty());
    CHECK(state.num_nodes() == D.num_nodes());
    CHECK(state.num_elements() == M.num_elements());
    CHECK(state.has_elements());

    // Some displacement is non-zero (the beam deflects).
    bool has_nonzero_disp = false;
    for (const auto& nd : state.nodes) {
        for (double d : nd.displacement) {
            if (std::abs(d) > 1e-12) {
                has_nonzero_disp = true;
                break;
            }
        }
        if (has_nonzero_disp)
            break;
    }
    CHECK(has_nonzero_disp);

    // Some stress is non-zero.
    bool has_stress = false;
    for (const auto& ed : state.elements) {
        for (const auto& gp : ed.points) {
            for (double s : gp.stress) {
                if (std::abs(s) > 1e-12) {
                    has_stress = true;
                    break;
                }
            }
            if (has_stress)
                break;
        }
        if (has_stress)
            break;
    }
    CHECK(has_stress);

    // Node IDs are sequential and match the domain.
    bool ids_match = true;
    for (std::size_t i = 0; i < state.nodes.size(); ++i) {
        if (state.nodes[i].node != D.nodes()[i].id()) {
            ids_match = false;
            break;
        }
    }
    CHECK(ids_match);
}
