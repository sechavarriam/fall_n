// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// The body force and the self weight of a model.
//
// An element that models elem::BodyLoadable adds the consistent nodal forces of a uniform force
// per volume. The self weight takes the density of each element, so it equals the mass matrix
// times the rigid translation times gravity, for every element that has both.

#include <array>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Element.hh>
#include <fall_n/Error.hh>
#include <fall_n/LinearAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/FrameBuilder.hh>
#include <fall_n/elem/Shell.hh>
#include <fall_n/elem/TimoshenkoBeam.hh>
#include <fall_n/elem/Truss.hh>
#include <fall_n/elem/capabilities.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/io/query.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mat/ElasticShellSection.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/mesh/building.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/vec.hh>

namespace {

namespace bc = fall_n::bc;
namespace elem = fall_n::elem;
namespace petsc = fall_n::petsc;

using Solid = elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>;
using SolidModel = fall_n::Model<Solid>;
using Beam = elem::Beam<fall_n::mat::Timoshenko3D, 3>;

static_assert(elem::BodyLoadable<Solid>);
static_assert(elem::BodyLoadable<elem::Truss<3>>);
static_assert(elem::BodyLoadable<Beam>);
static_assert(elem::BodyLoadable<elem::TimoshenkoBeam<2>>);
static_assert(elem::BodyLoadable<elem::MITC4<>>);
static_assert(elem::BodyLoadable<fall_n::Element>);
static_assert(elem::BodyLoadable<elem::StructuralElement>);

constexpr double rho = 2.5;                                // mass density [M/L³]
constexpr std::array<double, 3> gravity{0.3, -1.7, -9.81}; // acceleration on no axis [L/T²]

/// A bar whose element takes no body force.
struct Weightless : elem::Truss<3> {
    using elem::Truss<3>::Truss;
    void add_body_force(const std::array<double, 3>& b, petsc::DofField f) = delete;
};
static_assert(!elem::BodyLoadable<Weightless>);

fall_n::Material<fall_n::mat::Uniaxial> make_steel()
{
    return fall_n::Material<fall_n::mat::Uniaxial>{fall_n::mat::LinearElastic1D{200.0}};
}

fall_n::Material<fall_n::mat::Timoshenko3D> make_section()
{
    return fall_n::Material{fall_n::mat::ElasticSection3D{{.E = 200.0,
                                                           .G = 80.0,
                                                           .A = 0.06,
                                                           .Iy = 4.5e-4,
                                                           .Iz = 2.0e-4,
                                                           .J = 5.0e-4,
                                                           .ky = 5.0 / 6.0,
                                                           .kz = 5.0 / 6.0}}};
}

/// Two line cells of different lengths and directions, built.
void make_line(fall_n::Domain<3>& domain)
{
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, 1.0, 0.5, 0.2);
    domain.add_node(2, 1.0, 2.5, 0.0);
    for (int e = 0; e < 2; ++e) {
        std::array<PetscInt, 2> conn{e, e + 1};
        domain.add_cell<fall_n::mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<1>{}, 0, conn.data());
    }
    domain.build();
}

/// Sum over the nodes of one component of a field of the degrees of freedom.
template <typename ModelType>
double total(const ModelType& model, petsc::DofField f, std::size_t dof)
{
    double sum = 0.0;
    for (std::size_t node = 0; node < model.domain().num_nodes(); ++node) {
        sum += fall_n::io::nodal_dof_value(model, f, node, dof);
    }
    return sum;
}

/// The self weight of a free model against its mass matrix, f = Σ_d g_d M ĝ_d, and its
/// resultant against the volume.
template <typename ModelType>
void check_weight(ModelType& model, double volume)
{
    model.setup();
    model.set_density(rho);
    model.add_self_weight(gravity[0], gravity[1], gravity[2]);
    for (std::size_t d = 0; d < 3; ++d) {
        CHECK(total(model, model.loads(), d) ==
              doctest::Approx(rho * volume * gravity[d]).epsilon(1.0e-12));
    }

    const petsc::OwnedMat M = model.make_matrix();
    model.assemble_M(M);
    const petsc::OwnedUnknowns weight = model.make_vector();
    REQUIRE(VecSet(weight, 0.0) == PETSC_SUCCESS);
    const petsc::OwnedUnknowns g = model.make_vector();
    const petsc::OwnedUnknowns share = model.make_vector();
    for (std::size_t d = 0; d < 3; ++d) {
        model.rigid_translation(d, g);
        REQUIRE(MatMult(M, g, share) == PETSC_SUCCESS);
        REQUIRE(VecAXPY(weight, gravity[d], share) == PETSC_SUCCESS);
    }
    const petsc::OwnedUnknowns f = model.make_vector();
    petsc::to_unknowns(model.dm(), model.loads(), INSERT_VALUES, f);
    PetscReal size = 0.0;
    PetscReal gap = 0.0;
    REQUIRE(VecNorm(f, NORM_INFINITY, &size) == PETSC_SUCCESS);
    REQUIRE(VecAXPY(f, -1.0, weight) == PETSC_SUCCESS);
    REQUIRE(VecNorm(f, NORM_INFINITY, &gap) == PETSC_SUCCESS);
    CHECK(size > 0.0);
    CHECK(gap <= 1.0e-12 * size);
}

} // namespace

TEST_CASE("the self weight is the mass matrix times gravity in every element")
{
    SUBCASE("solid")
    {
        auto mesh = fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = 1.0,
                                                                 .height = 0.5,
                                                                 .length = 3.0,
                                                                 .num_cells_x = 2,
                                                                 .num_cells_y = 1,
                                                                 .num_cells_z = 3});
        SolidModel model{mesh.first, fall_n::mat::LinearElastic3D{200.0, 0.3}};
        check_weight(model, 1.5);
    }
    const double length = std::sqrt(1.0 + 0.25 + 0.04) + std::sqrt(4.0 + 0.04);
    SUBCASE("bar")
    {
        fall_n::Domain<3> domain;
        make_line(domain);
        fall_n::Model<elem::Truss<3>> model{domain, make_steel(), 0.5};
        check_weight(model, 0.5 * length);
    }
    SUBCASE("beam")
    {
        fall_n::Domain<3> domain;
        make_line(domain);
        fall_n::Model<Beam> model{domain, make_section()};
        check_weight(model, 0.06 * length);
    }
    SUBCASE("beam with the shear of its stations")
    {
        fall_n::Domain<3> domain;
        make_line(domain);
        fall_n::Model<elem::TimoshenkoBeam<2>> model{domain, make_section()};
        check_weight(model, 0.06 * length);
    }
    SUBCASE("shell")
    {
        fall_n::Domain<3> domain;
        domain.add_node(0, 0.0, 0.0, 0.0);
        domain.add_node(1, 2.0, 0.0, 0.0);
        domain.add_node(2, 0.0, 0.0, 1.5);
        domain.add_node(3, 2.0, 0.0, 1.5);
        std::array<PetscInt, 4> conn{0, 1, 2, 3};
        domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2>>(fall_n::gauss::Legendre<2, 2>{}, 0,
                                                         conn.data());
        domain.build();
        const fall_n::Material<fall_n::mat::Shell3D> section{
            fall_n::mat::ElasticShellSection{{.E = 200.0, .nu = 0.2, .t = 0.1}}};
        fall_n::Model<elem::MITC4<>> model{domain, section};
        check_weight(model, 0.3);
    }
}

TEST_CASE("a column under its own weight has the closed form displacement at every level")
{
    // Without Poisson's ratio the column is a bar: u(z) = -ρ g (L z - z²/2) / E, which linear
    // cells reproduce at their nodes.
    constexpr double E = 200.0;
    constexpr double L = 4.0;
    constexpr double g = 9.81;
    auto mesh = fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = 1.0,
                                                             .height = 1.0,
                                                             .length = L,
                                                             .num_cells_x = 1,
                                                             .num_cells_y = 1,
                                                             .num_cells_z = 4});
    SolidModel model{mesh.first, fall_n::mat::LinearElastic3D{E, 0.0}};
    model.fix(bc::OnPlane{.axis = 2, .at = 0.0});
    model.set_density(rho);
    model.add_self_weight(0.0, 0.0, -g); // waits for the setup of the analysis
    fall_n::LinearAnalysis analysis{model};
    REQUIRE(analysis.solve());
    for (int k = 1; k <= 4; ++k) {
        const double z = L * k / 4;
        const auto node = static_cast<std::size_t>(mesh.second.node_id(1, 0, k));
        CHECK(fall_n::io::nodal_dof_value(model, model.displacement(), node, 2) ==
              doctest::Approx(-rho * g * (L * z - 0.5 * z * z) / E).epsilon(1.0e-10));
    }
}

TEST_CASE("each element weighs by its own density")
{
    // Two boxes of one volume, the second twice as dense, in the named case of the dead load.
    fall_n::Domain<3> domain;
    for (int k = 0; k <= 2; ++k) {
        const double z = k;
        domain.add_node(4 * k, 0.0, 0.0, z);
        domain.add_node(4 * k + 1, 1.0, 0.0, z);
        domain.add_node(4 * k + 2, 0.0, 1.0, z);
        domain.add_node(4 * k + 3, 1.0, 1.0, z);
    }
    for (int e = 0; e < 2; ++e) {
        std::array<PetscInt, 8> conn{};
        for (int a = 0; a < 8; ++a) {
            conn[static_cast<std::size_t>(a)] = 4 * e + a;
        }
        auto& cell = domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(
            fall_n::gauss::Legendre<2, 2, 2>{}, static_cast<std::size_t>(e), conn.data());
        cell.set_group(e == 0 ? "light" : "heavy");
    }
    domain.build();
    SolidModel model{domain, fall_n::mat::LinearElastic3D{200.0, 0.2}};
    model.set_density({{"light", rho}, {"heavy", 2.0 * rho}});
    const auto dead = model.load_case("dead");
    dead.add_self_weight(0.0, 0.0, -10.0);
    model.setup();

    const auto level = [&](std::size_t k) {
        double sum = 0.0;
        for (std::size_t a = 0; a < 4; ++a) {
            sum += fall_n::io::nodal_dof_value(model, dead.loads(), 4 * k + a, 2);
        }
        return sum;
    };
    CHECK(level(0) == doctest::Approx(-5.0 * rho).epsilon(1.0e-12));
    CHECK(level(1) == doctest::Approx(-15.0 * rho).epsilon(1.0e-12));
    CHECK(level(2) == doctest::Approx(-10.0 * rho).epsilon(1.0e-12));
    CHECK(total(model, model.loads(), 2) == 0.0); // the default case stays empty

    // A body force is the same on every element, and adds to what the case holds.
    dead.add_body_force(4.0, 0.0, 0.0);
    CHECK(total(model, dead.loads(), 0) == doctest::Approx(8.0).epsilon(1.0e-12));
    CHECK(total(model, dead.loads(), 2) == doctest::Approx(-30.0 * rho).epsilon(1.0e-12));
}

TEST_CASE("the weight of a frame building is the one of its member sizes")
{
    // mesh::add_self_weight computes the weights from the grid and the sizes, and the model from
    // its elements: beams, columns and slabs behind the type-erased handle.
    auto [domain, grid] = fall_n::mesh::make_building(
        {.x_axes = {0.0, 6.0}, .y_axes = {0.0, 5.0}, .num_stories = 2, .story_height = 3.0});
    const fall_n::Material<fall_n::mat::Shell3D> slab{
        fall_n::mat::ElasticShellSection{{.E = 200.0, .nu = 0.2, .t = 0.15}}};
    fall_n::FrameModel model{domain, elem::FrameBuilder<>{}
                                         .set_frame_material("Columns", make_section())
                                         .set_frame_material("Beams", make_section())
                                         .set_shell_material("Slabs", slab)
                                         .build_elements(domain)};
    model.setup();
    model.set_density(rho);
    const auto own = model.load_case("own");
    own.add_self_weight(0.0, 0.0, -9.81);
    fall_n::mesh::add_self_weight(model, grid,
                                  {.density = rho,
                                   .gravity = 9.81,
                                   .column_area = 0.06,
                                   .beam_area = 0.06,
                                   .slab_thickness = 0.15});
    const double weight = total(model, model.loads(), 2);
    CHECK(weight < 0.0);
    CHECK(total(model, own.loads(), 2) == doctest::Approx(weight).epsilon(1.0e-12));
    const petsc::OwnedDofField gap = petsc::duplicate(model.loads());
    REQUIRE(VecWAXPY(gap, -1.0, own.loads(), model.loads()) == PETSC_SUCCESS);
    PetscReal norm = 0.0;
    REQUIRE(VecNorm(gap, NORM_INFINITY, &norm) == PETSC_SUCCESS);
    CHECK(norm <= 1.0e-12 * std::abs(weight));
}

TEST_CASE("a weight that would be missing is an error")
{
    fall_n::Domain<3> domain;
    make_line(domain);

    // No element has a density.
    fall_n::Model<elem::Truss<3>> bars{domain, make_steel(), 0.5};
    bars.setup();
    CHECK_THROWS_AS(bars.add_self_weight(0.0, 0.0, -9.81), fall_n::Error);
    CHECK(total(bars, bars.loads(), 2) == 0.0);

    // One element of a mixed model takes no body force. The case stays as it was.
    fall_n::Domain<3> mixed;
    make_line(mixed);
    const auto steel = make_steel();
    std::vector<elem::StructuralElement> elements;
    elements.emplace_back(elem::Truss<3>{&mixed.cell(0), steel, 0.5});
    elements.emplace_back(Weightless{&mixed.cell(1), steel, 0.5});
    fall_n::Model<elem::StructuralElement, fall_n::mat::Solid3D, 3> model{mixed,
                                                                          std::move(elements)};
    model.setup();
    CHECK_THROWS_AS(model.add_body_force(0.0, 0.0, -1.0), fall_n::Error);
    CHECK(total(model, model.loads(), 2) == 0.0);
}
