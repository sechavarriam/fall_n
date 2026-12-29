// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// The lumped mass of an element and of a model.
//
// elem::detail::lump gives the diagonal mass of an element from its consistent mass matrix: the
// row sums where every one is positive, and the diagonal scaled to keep the mass of each
// direction otherwise. An element that lumps its mass models elem::MassLumping, and
// Model::lumped_mass sums the elements into a vector of unknowns without forming a matrix. A
// beam and a shell put the mass of a node on its displacements, and its rotary inertia on the
// rotations for an explicit analysis.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Element.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/Lumping.hh>
#include <fall_n/elem/RotaryInertia.hh>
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
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/SectionPoints.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/capabilities.hh>
#include <fall_n/util/log.hh>
#include <fall_n/xfem/Continuum.hh>

namespace {

namespace elem = fall_n::elem;
namespace petsc = fall_n::petsc;
namespace solve = fall_n::solve;

using Solid = elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>;
using SolidModel = fall_n::Model<Solid>;
using Beam = elem::Beam<fall_n::mat::Timoshenko3D, 3>;
using CutSolid = fall_n::xfem::Continuum<fall_n::mat::Solid3D>;

// A bar of a program that has the consistent mass alone.
struct ConsistentBar : elem::Truss<3> {
    using elem::Truss<3>::Truss;
    void set_lumping(elem::Lumping) = delete;
    void add_lumped_mass(petsc::DofField) = delete;
};

// Every element of the library lumps its mass, and a model of them offers the lumped mass of an
// explicit analysis. The type-erased handles forward it. A model of an element without it does
// not offer it.
static_assert(elem::MassLumping<Solid> && elem::LumpingSettable<Solid>);
static_assert(elem::MassLumping<elem::Truss<3>> && elem::LumpingSettable<elem::Truss<3>>);
static_assert(elem::MassLumping<elem::TimoshenkoBeam<2>>);
static_assert(elem::MassLumping<Beam> && elem::LumpingSettable<Beam>);
static_assert(elem::MassLumping<elem::MITC4<>> && elem::LumpingSettable<elem::MITC4<>>);
static_assert(elem::MassLumping<elem::MITC16<>> && elem::LumpingSettable<elem::MITC16<>>);
static_assert(elem::MassLumping<CutSolid> && elem::LumpingSettable<CutSolid>);
static_assert(elem::MassLumping<fall_n::Element<3>>);
static_assert(!elem::MassLumping<ConsistentBar> && !elem::LumpingSettable<ConsistentBar>);
static_assert(solve::MassLumping<SolidModel>);
static_assert(solve::MassLumping<fall_n::Model<Beam>>);
static_assert(solve::MassLumping<fall_n::Model<elem::MITC4<>>>);
static_assert(solve::MassLumping<fall_n::Model<CutSolid>>);
static_assert(solve::MassLumping<fall_n::FrameModel<3>>);
static_assert(!solve::MassLumping<fall_n::Model<ConsistentBar>>);

constexpr double rho = 2.5; // mass density [M/L³]

// Collects the texts of the warnings while it lives, and restores the default sink after.
struct WarningLog {
    std::vector<std::string> texts;

    WarningLog()
    {
        fall_n::util::set_sink([this](const fall_n::util::Message& message) {
            if (message.level == fall_n::util::Level::warning) {
                texts.emplace_back(message.text);
            }
        });
    }
    ~WarningLog() { fall_n::util::set_sink({}); }
    WarningLog(const WarningLog&) = delete;
    WarningLog& operator=(const WarningLog&) = delete;
};

// Three nodes on a line and two cells between them, for bars and beams.
void build_line(fall_n::Domain<3>& domain, const std::array<double, 3>& end)
{
    for (int i = 0; i < 3; ++i) {
        domain.add_node(static_cast<std::size_t>(i), 0.5 * i * end[0], 0.5 * i * end[1],
                        0.5 * i * end[2]);
    }
    for (int e = 0; e < 2; ++e) {
        std::array<PetscInt, 2> conn{e, e + 1};
        domain.add_cell<fall_n::mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<1>{},
                                                      static_cast<std::size_t>(e), conn.data());
    }
    domain.build();
}

// The lumped mass of a model as a field of its degrees of freedom.
template <typename ModelType>
petsc::OwnedDofField lumped_field(ModelType& model)
{
    const petsc::OwnedUnknowns m = model.make_vector();
    model.lumped_mass(m);
    petsc::OwnedDofField field = petsc::make_dof_field(model.dm());
    petsc::to_dof_field(model.dm(), m, INSERT_VALUES, field);
    return field;
}

} // namespace

TEST_CASE("the row sums are the lumped mass where every one is positive")
{
    // A two-node bar of mass 6 in two directions: the block (2 1; 1 2) in each direction.
    Eigen::MatrixXd consistent = Eigen::MatrixXd::Zero(4, 4);
    for (const Eigen::Index d : {0, 1}) {
        consistent(d, d) = 2.0;
        consistent(d, 2 + d) = 1.0;
        consistent(2 + d, d) = 1.0;
        consistent(2 + d, 2 + d) = 2.0;
    }
    const Eigen::VectorXd mass = elem::detail::lump(consistent, 2);
    REQUIRE(mass.size() == 4);
    for (Eigen::Index i = 0; i < 4; ++i) {
        CHECK(mass[i] == 3.0);
    }
}

TEST_CASE("a model warns of the elements that keep the consistent mass")
{
    fall_n::Domain<3> domain;
    build_line(domain, {1.0, 0.0, 0.0});
    const fall_n::Material steel{fall_n::mat::MenegottoPinto{{.E = 200.0, .fy = 0.4, .b = 0.01}}};
    const WarningLog log;

    // Two bars with the consistent mass alone keep it, in a list of types and in handles too.
    std::vector<ConsistentBar> bars;
    for (auto& cell : domain.cells()) {
        bars.emplace_back(&cell, steel, 0.1);
    }
    fall_n::Model<ConsistentBar> model{domain, std::move(bars)};
    model.set_lumping(elem::Lumping::consistent);
    CHECK(log.texts.empty());
    model.set_lumping(elem::Lumping::row_sum);
    REQUIRE(log.texts.size() == 1);
    CHECK(log.texts.front().find("2 of 2 elements") != std::string::npos);

    std::vector<fall_n::Element<3>> mixed;
    mixed.emplace_back(ConsistentBar{&domain.cell(0), steel, 0.1});
    mixed.emplace_back(elem::Truss<3>{&domain.cell(1), steel, 0.1});
    fall_n::FrameModel<3> frame{domain, std::move(mixed)};
    frame.set_lumping(elem::Lumping::row_sum);
    REQUIRE(log.texts.size() == 2);
    CHECK(log.texts.back().find("1 of 2 elements") != std::string::npos);
    CHECK(frame.elements()[0].lumping() == elem::Lumping::consistent);
    CHECK(frame.elements()[1].lumping() == elem::Lumping::row_sum);
}

TEST_CASE("a beam lumps its mass and the rotary inertia of its section")
{
    // Two beams on a line that no global axis follows.
    constexpr double b = 0.2;
    constexpr double h = 0.4;
    constexpr double area = b * h;
    constexpr double I_y = b * h * h * h / 12.0;
    constexpr double I_z = h * b * b * b / 12.0;
    const std::array<double, 3> end{2.0, 1.0, 2.0}; // of length 3
    fall_n::Domain<3> domain;
    build_line(domain, end);
    const fall_n::Material section{fall_n::mat::ElasticSection3D{{.E = 200.0,
                                                                  .G = 80.0,
                                                                  .A = area,
                                                                  .Iy = I_y,
                                                                  .Iz = I_z,
                                                                  .J = 1.0e-3,
                                                                  .ky = 5.0 / 6.0,
                                                                  .kz = 5.0 / 6.0}}};
    fall_n::Model<Beam> model{domain, section};
    model.setup();
    model.set_density(rho);
    const petsc::OwnedDofField field = lumped_field(model);
    const auto value = [&](std::size_t node, std::size_t dof) {
        return fall_n::io::nodal_dof_value(model, field, node, dof);
    };
    for (const std::size_t node : {0, 1, 2}) {
        const double share = (node == 1) ? 1.5 : 0.75; // length of the node
        double trace = 0.0;
        for (std::size_t d = 0; d < 3; ++d) {
            CHECK(value(node, d) == doctest::Approx(rho * area * share).epsilon(1.0e-12));
            CHECK(value(node, 3 + d) > 0.0);
            trace += value(node, 3 + d);
        }
        // The trace of the inertia tensor does not depend on the axes.
        CHECK(trace == doctest::Approx(2.0 * rho * (I_y + I_z) * share).epsilon(1.0e-12));
    }

    // The beam of the library with a reduced shear basis has the same lumped mass, in both
    // forms of the rotary inertia.
    fall_n::Model<elem::TimoshenkoBeam<2>> reduced{domain, section};
    reduced.setup();
    reduced.set_density(rho);
    for (const auto policy : {elem::RotaryInertia::physical, elem::RotaryInertia::scaled}) {
        model.set_rotary_inertia(policy);
        reduced.set_rotary_inertia(policy);
        const petsc::OwnedDofField one = lumped_field(model);
        const petsc::OwnedDofField other = lumped_field(reduced);
        for (std::size_t dof = 0; dof < 6; ++dof) {
            CHECK(
                fall_n::io::nodal_dof_value(reduced, other, 1, dof) ==
                doctest::Approx(fall_n::io::nodal_dof_value(model, one, 1, dof)).epsilon(1.0e-12));
        }
    }

    // The lumped matrix has the same displacements and no inertia on the rotations.
    model.set_lumping(elem::Lumping::row_sum);
    const petsc::OwnedMat M = model.make_matrix();
    model.assemble_M(M);
    const petsc::OwnedUnknowns diagonal = model.make_vector();
    REQUIRE(MatGetDiagonal(M, diagonal) == PETSC_SUCCESS);
    const petsc::OwnedDofField of_matrix = petsc::make_dof_field(model.dm());
    petsc::to_dof_field(model.dm(), diagonal, INSERT_VALUES, of_matrix);
    for (std::size_t dof = 0; dof < 6; ++dof) {
        const double expected = (dof < 3) ? value(1, dof) : 0.0;
        CHECK(fall_n::io::nodal_dof_value(model, of_matrix, 1, dof) ==
              doctest::Approx(expected).epsilon(1.0e-12));
    }
    PetscReal frobenius = 0.0;
    PetscReal norm = 0.0;
    REQUIRE(MatNorm(M, NORM_FROBENIUS, &frobenius) == PETSC_SUCCESS);
    REQUIRE(VecNorm(diagonal, NORM_2, &norm) == PETSC_SUCCESS);
    CHECK(frobenius == doctest::Approx(norm).epsilon(1.0e-14)); // nothing off the diagonal
}

TEST_CASE("a section of fibers gives the rotary inertia of its fibers")
{
    // Four fibers of equal area at (±0.1, ±0.2): I_y = A 0.2² and I_z = A 0.1².
    using AxialFiber = fall_n::mat::SectionFiber<fall_n::mat::AxialFibers>;
    const fall_n::Material steel{fall_n::mat::MenegottoPinto{{.E = 200.0, .fy = 0.4, .b = 0.01}}};
    std::vector<AxialFiber> fibers;
    for (const double y : {-0.1, 0.1}) {
        for (const double z : {-0.2, 0.2}) {
            fibers.push_back({.place = {.y = y, .z = z, .area = 0.02}, .material = steel});
        }
    }
    const fall_n::mat::SectionLayout<fall_n::mat::Timoshenko3D, fall_n::mat::ShearTorsion,
                                     fall_n::mat::AxialFibers>
        layout{{.G = 80.0, .ky = 1.0, .kz = 1.0, .J = 1.0e-3}, fibers};
    const fall_n::Material<fall_n::mat::Timoshenko3D> section{layout};

    // A beam along x, whose local axes are global axes.
    fall_n::Domain<3> domain;
    build_line(domain, {2.0, 0.0, 0.0});
    fall_n::Model<Beam> model{domain, section};
    model.setup();
    model.set_density(rho);
    const petsc::OwnedDofField field = lumped_field(model);
    const auto value = [&](std::size_t dof) {
        return fall_n::io::nodal_dof_value(model, field, 1, dof);
    };
    constexpr double area = 0.08;
    CHECK(value(0) == doctest::Approx(rho * area).epsilon(1.0e-12));
    CHECK(value(3) == doctest::Approx(rho * area * 0.05).epsilon(1.0e-12));
    // The local axes may point along either of the two global axes.
    const double least = std::min(value(4), value(5));
    const double largest = std::max(value(4), value(5));
    CHECK(least == doctest::Approx(rho * area * 0.01).epsilon(1.0e-12));
    CHECK(largest == doctest::Approx(rho * area * 0.04).epsilon(1.0e-12));

    // The scaled inertia raises the two bending rotations to h²/8, with h = 1, and leaves the
    // displacements and the torsion as they are.
    model.set_rotary_inertia(elem::RotaryInertia::scaled);
    const petsc::OwnedDofField scaled = lumped_field(model);
    for (std::size_t dof = 0; dof < 6; ++dof) {
        const double expected = (dof < 4) ? value(dof) : rho * area / 8.0;
        CHECK(fall_n::io::nodal_dof_value(model, scaled, 1, dof) ==
              doctest::Approx(expected).epsilon(1.0e-12));
    }
}

TEST_CASE("a shell lumps its mass and the rotary inertia of its thickness")
{
    // One rectangle of 2 x 1 out of the global planes.
    constexpr double t = 0.3;
    const double c = std::cos(0.6);
    const double s = std::sin(0.6);
    fall_n::Domain<3> domain;
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, 2.0 * c, 0.0, 2.0 * s);
    domain.add_node(2, 0.0, 1.0, 0.0);
    domain.add_node(3, 2.0 * c, 1.0, 2.0 * s);
    std::array<PetscInt, 4> conn{0, 1, 2, 3};
    domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2>>(fall_n::gauss::Legendre<2, 2>{}, 0,
                                                     conn.data());
    domain.build();
    const fall_n::Material<fall_n::mat::Shell3D> section{
        fall_n::mat::ElasticShellSection{{.E = 200.0, .nu = 0.3, .t = t}}};
    fall_n::Model<elem::MITC4<>> model{domain, section};
    model.setup();
    model.set_density(rho);
    const petsc::OwnedDofField field = lumped_field(model);
    const double share = rho * t * 2.0 / 4.0;
    for (std::size_t node = 0; node < 4; ++node) {
        for (std::size_t d = 0; d < 3; ++d) {
            CHECK(fall_n::io::nodal_dof_value(model, field, node, d) ==
                  doctest::Approx(share).epsilon(1.0e-12));
            CHECK(fall_n::io::nodal_dof_value(model, field, node, 3 + d) ==
                  doctest::Approx(share * t * t / 12.0).epsilon(1.0e-12));
        }
    }

    // The scaled inertia raises t²/12 to an eighth of the area of the cell, 2.
    model.set_rotary_inertia(elem::RotaryInertia::scaled);
    const petsc::OwnedDofField scaled = lumped_field(model);
    for (std::size_t node = 0; node < 4; ++node) {
        CHECK(fall_n::io::nodal_dof_value(model, scaled, node, 0) ==
              doctest::Approx(share).epsilon(1.0e-12));
        CHECK(fall_n::io::nodal_dof_value(model, scaled, node, 4) ==
              doctest::Approx(share * 2.0 / 8.0).epsilon(1.0e-12));
    }
}

TEST_CASE("the scaled diagonal replaces row sums that are not positive")
{
    // Three nodes in one direction, with the negative row sum of a corner node of a
    // serendipity cell: the row sums are -1, 6 and 5, and the mass of the element is 10.
    Eigen::MatrixXd consistent(3, 3);
    consistent << 4.0, -3.0, -2.0, -3.0, 8.0, 1.0, -2.0, 1.0, 6.0;
    const Eigen::VectorXd row_sums = consistent.rowwise().sum();
    REQUIRE(row_sums[0] < 0.0);

    const Eigen::VectorXd mass = elem::detail::lump(consistent, 1);
    REQUIRE(mass.size() == 3);
    CHECK(mass[0] == doctest::Approx(10.0 * 4.0 / 18.0).epsilon(1.0e-14));
    CHECK(mass[1] == doctest::Approx(10.0 * 8.0 / 18.0).epsilon(1.0e-14));
    CHECK(mass[2] == doctest::Approx(10.0 * 6.0 / 18.0).epsilon(1.0e-14));
    CHECK((mass.array() > 0.0).all());
    CHECK(mass.sum() == doctest::Approx(row_sums.sum()).epsilon(1.0e-14));

    // Two directions keep their masses apart: the second one has twice the mass.
    Eigen::MatrixXd both = Eigen::MatrixXd::Zero(6, 6);
    for (Eigen::Index a = 0; a < 3; ++a) {
        for (Eigen::Index b = 0; b < 3; ++b) {
            both(2 * a, 2 * b) = consistent(a, b);
            both(2 * a + 1, 2 * b + 1) = 2.0 * consistent(a, b);
        }
    }
    const Eigen::VectorXd split = elem::detail::lump(both, 2);
    for (Eigen::Index a = 0; a < 3; ++a) {
        CHECK(split[2 * a] == doctest::Approx(mass[a]).epsilon(1.0e-14));
        CHECK(split[2 * a + 1] == doctest::Approx(2.0 * mass[a]).epsilon(1.0e-14));
    }

    // A zero matrix has no mass.
    CHECK(elem::detail::lump(Eigen::MatrixXd::Zero(3, 3), 1).isZero(0.0));
}

TEST_CASE("a model lumps the mass of its elements without a matrix")
{
    // A free box of 2 x 1 x 1 trilinear cells, of volume 2.
    auto mesh = fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = 1.0,
                                                             .height = 1.0,
                                                             .length = 2.0,
                                                             .num_cells_x = 1,
                                                             .num_cells_y = 1,
                                                             .num_cells_z = 2});
    SolidModel model{mesh.first, fall_n::mat::LinearElastic3D{200.0, 0.3}};
    model.setup();
    model.set_density(rho);

    const petsc::OwnedUnknowns m = model.make_vector();
    model.lumped_mass(m);

    // Every unknown has a positive mass, and each direction carries the mass of the box.
    PetscReal least = 0.0;
    REQUIRE(VecMin(m, nullptr, &least) == PETSC_SUCCESS);
    CHECK(least > 0.0);
    PetscScalar total = 0.0;
    REQUIRE(VecSum(m, &total) == PETSC_SUCCESS);
    CHECK(total == doctest::Approx(3.0 * rho * 2.0).epsilon(1.0e-12));

    // On trilinear cells it is the row sum of the consistent mass matrix of the model.
    const petsc::OwnedMat M = model.make_matrix();
    model.assemble_M(M);
    const petsc::OwnedUnknowns row_sums = model.make_vector();
    REQUIRE(MatGetRowSum(M, row_sums) == PETSC_SUCCESS);
    REQUIRE(VecAXPY(row_sums, -1.0, m) == PETSC_SUCCESS);
    PetscReal gap = 0.0;
    REQUIRE(VecNorm(row_sums, NORM_INFINITY, &gap) == PETSC_SUCCESS);
    CHECK(gap <= 1.0e-13 * rho);

    // The matrix takes the same diagonal when the model is asked for a lumped form.
    model.set_lumping(elem::Lumping::row_sum);
    model.assemble_M(M);
    const petsc::OwnedUnknowns diagonal = model.make_vector();
    REQUIRE(MatGetDiagonal(M, diagonal) == PETSC_SUCCESS);
    REQUIRE(VecAXPY(diagonal, -1.0, m) == PETSC_SUCCESS);
    REQUIRE(VecNorm(diagonal, NORM_INFINITY, &gap) == PETSC_SUCCESS);
    CHECK(gap == 0.0);
    PetscReal frobenius = 0.0;
    PetscReal norm = 0.0;
    REQUIRE(MatNorm(M, NORM_FROBENIUS, &frobenius) == PETSC_SUCCESS);
    REQUIRE(VecNorm(m, NORM_2, &norm) == PETSC_SUCCESS);
    CHECK(frobenius == doctest::Approx(norm).epsilon(1.0e-14)); // nothing off the diagonal
    model.set_lumping(elem::Lumping::consistent);

    // Without a density there is no mass.
    model.set_density(0.0);
    model.lumped_mass(m);
    PetscReal largest = 0.0;
    REQUIRE(VecNorm(m, NORM_INFINITY, &largest) == PETSC_SUCCESS);
    CHECK(largest == 0.0);
}
