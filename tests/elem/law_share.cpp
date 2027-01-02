// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// The share of the law of a section in an imposed response (elem::ImposedResponse::law_share).
//
// A fiber section taken past cracking and yielding answers in part with its own law while a
// response is imposed on it. A resultant that is left to the law has the bits of the law, the
// element tangent is the derivative of the element force, and the history of the fibers does not
// see what was imposed. A share equal to the identity gives the law back.
//
// Units: m, MN, MPa.

#include <array>
#include <cstddef>

#include <petsc.h>
#include <Eigen/Dense>

#include "dofs.hh"
#include "doctest.h"

#include <fall_n/Material.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/HostedSection.hh>
#include <fall_n/elem/TimoshenkoBeam.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/geom/Vertex.hh>
#include <fall_n/kin/beam/Corotational.hh>
#include <fall_n/kin/beam/SmallRotation.hh>
#include <fall_n/mat/KentPark.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/SectionPoints.hh>
#include <fall_n/mat/moduli.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/rc/SectionProperties.hh>
#include <fall_n/rc/sections.hh>

namespace {

namespace elem = fall_n::elem;
namespace kin = fall_n::kin;
namespace mat = fall_n::mat;
namespace rc = fall_n::rc;

using Space = mat::Timoshenko3D;
using Layout = mat::SectionLayout<Space, mat::ShearTorsion, mat::AxialFibers>;
using Dofs = Eigen::Vector<double, 12>;
using Vector6 = Eigen::Vector<double, 6>;
using Matrix6 = Eigen::Matrix<double, 6, 6>;

constexpr double length = 3.0;
constexpr double side = 0.30;
constexpr std::array forces{0, 3, 4};
constexpr std::array moments{1, 2, 5};

// A square column section: unconfined cover, confined core and eight bars.
[[nodiscard]] Layout make_layout()
{
    const rc::ColumnSpec spec{
        .b = side,
        .h = side,
        .cover = 0.03,
        .bar_diameter = 0.016,
        .tie_spacing = 0.10,
        .fpc = 25.0,
        .nu = 0.2,
        .steel = {.E = 200000.0, .fy = 420.0, .b = 0.01},
        .tie_fy = 420.0,
    };
    const mat::KentParkParameters concrete{.fc = spec.fpc};
    const fall_n::Material<mat::Uniaxial> cover{mat::KentPark{concrete}};
    const fall_n::Material<mat::Uniaxial> steel{mat::MenegottoPinto{spec.steel}};
    const double G = mat::shear_modulus(rc::kent_park_modulus(spec.fpc), spec.nu);
    return Layout{{.G = G, .ky = spec.ky, .kz = spec.kz, .J = rc::torsion_constant(side, side)},
                  rc::make_fibers(spec, cover, cover, steel)};
}

// A two-node beam along z with one section.
template <class Beam>
struct Line {
    fall_n::geom::Vertex<3> n0{0, 0.0, 0.0, 0.0};
    fall_n::geom::Vertex<3> n1{1, 0.0, 0.0, length};
    fall_n::mesh::Lagrange<3, 2> line{std::array<const fall_n::geom::Vertex<3>*, 2>{&n0, &n1}};
    fall_n::gauss::Legendre<1> rule{};
    fall_n::mesh::Cell<3> cell{line, rule};
    Beam beam{&cell, fall_n::Material<Space>{make_layout()}};
    Beam plain{&cell, fall_n::Material<Space>{make_layout()}}; // never has an imposed response

    Line()
    {
        cell.set_plex_id(0);
        fall_n::test::number_dofs(fall_n::DofMap{2}, beam, plain);
    }
};

// Displacements of the element, the first node at rest: the bar shortens and bends about both
// axes.
[[nodiscard]] Dofs displacement(double s)
{
    Dofs u = Dofs::Zero();
    u.tail<6>() << 0.010, 0.004, -0.0015, 0.0020, -0.0040, 0.0010;
    return s * u;
}

[[nodiscard]] fall_n::petsc::OwnedDofField as_vector(const Dofs& u)
{
    Vec v = nullptr;
    REQUIRE(VecCreateSeq(PETSC_COMM_SELF, static_cast<PetscInt>(u.size()), &v) == PETSC_SUCCESS);
    for (Eigen::Index i = 0; i < u.size(); ++i) {
        REQUIRE(VecSetValue(v, static_cast<PetscInt>(i), u[i], INSERT_VALUES) == PETSC_SUCCESS);
    }
    REQUIRE(VecAssemblyBegin(v) == PETSC_SUCCESS);
    REQUIRE(VecAssemblyEnd(v) == PETSC_SUCCESS);
    return fall_n::petsc::OwnedDofField{v};
}

// What a local model could impose: a tangent of the moments and the forces that enter them.
struct Imposed {
    Matrix6 tangent{Matrix6::Zero()};
    Matrix6 share{Matrix6::Zero()};
    Vector6 resultants{Vector6::Zero()};
    Vector6 strain{Vector6::Zero()};

    Imposed()
    {
        for (const int i : forces) {
            share(i, i) = 1.0;
        }
        share(1, 0) = 0.05;
        share(1, 4) = -0.12;
        share(2, 0) = -0.03;
        share(2, 3) = 0.08;
        tangent(1, 1) = 6.0;
        tangent(1, 2) = 0.4;
        tangent(2, 1) = 0.7; // not symmetric, as a partial inversion leaves it
        tangent(2, 2) = 5.0;
        tangent(5, 5) = 3.0;
        resultants << -0.4, 0.05, -0.03, 0.02, 0.01, 0.002;
        strain << 1.0e-4, 2.0e-3, -1.0e-3, 5.0e-5, -2.0e-5, 3.0e-4;
    }

    template <class Beam>
    void put_on(Beam& beam) const
    {
        beam.override_tangent(0, tangent);
        beam.override_forces(0, resultants, strain);
        beam.override_law_share(0, share);
    }
};

// Takes both beams past cracking and yielding and back, without anything imposed.
template <class Beam>
void damage(Line<Beam>& line)
{
    for (const double s : {1.5, 6.0, 3.0}) {
        const auto u = as_vector(displacement(s));
        line.beam.commit(u);
        line.plain.commit(u);
    }
}

// Resultants of a section at a strain.
[[nodiscard]] Vector6 resultants_of(const auto& section, const auto& strain)
{
    const auto stress = section.stress(strain);
    return stress.components();
}

template <class Beam>
void check_section()
{
    Line<Beam> line;
    damage(line);
    const Imposed imposed;
    imposed.put_on(line.beam);
    CHECK(line.beam.has_override(0));

    const Eigen::VectorXd u = displacement(4.0);
    const auto shared = line.beam.section(0, u);
    const auto law = line.plain.section(0, u);
    const auto& strain = law.strain();
    const Vector6 s = resultants_of(shared, strain);
    const Vector6 s_law = resultants_of(law, strain);
    for (const int i : forces) {
        CHECK(s[i] == s_law[i]);
    }
    const Vector6 expected = imposed.resultants + imposed.share * (s_law - imposed.resultants) +
                             imposed.tangent * (Vector6{strain.components()} - imposed.strain);
    CHECK((s - expected).norm() <= 1.0e-13 * expected.norm());
    CHECK((s - s_law).norm() > 1.0e-3 * s_law.norm());

    const Matrix6 D = shared.tangent(strain);
    const Matrix6 D_law = law.tangent(strain);
    CHECK((D - imposed.share * D_law - imposed.tangent).norm() <= 1.0e-13 * D.norm());
    for (const int i : forces) {
        CHECK(D.row(i) == D_law.row(i));
    }
    // The tangent of the virgin section stays that of the law.
    CHECK(Matrix6{shared.tangent()} == Matrix6{law.tangent()});
}

template <class Beam>
void check_history()
{
    Line<Beam> line;
    damage(line);
    Imposed{}.put_on(line.beam);

    // The law commits its own response at the strain of the element, whatever was imposed.
    const auto u = as_vector(displacement(5.0));
    (void)line.beam.internal_force(displacement(5.0));
    line.beam.commit(u);
    line.plain.commit(u);
    line.beam.clear_overrides(0);
    CHECK_FALSE(line.beam.has_override(0));
    const Dofs next = displacement(2.0);
    CHECK(line.beam.internal_force(next) == line.plain.internal_force(next));
    CHECK(line.beam.K_T(next) == line.plain.K_T(next));

    // A share equal to the identity, with nothing else imposed, is the law.
    line.beam.override_tangent(0, Matrix6::Zero());
    line.beam.override_forces(0, Imposed{}.resultants, Imposed{}.strain);
    line.beam.override_law_share(0, Matrix6::Identity());
    const Eigen::VectorXd f = line.plain.internal_force(next);
    const Eigen::MatrixXd K = line.plain.K_T(next);
    CHECK((line.beam.internal_force(next) - f).norm() <= 1.0e-13 * f.norm());
    CHECK((line.beam.K_T(next) - K).norm() <= 1.0e-13 * K.norm());

    // A homogenized tangent takes the whole section again.
    line.beam.override_tangent(0, Matrix6::Zero());
    const auto section = line.beam.section(0, next);
    CHECK(resultants_of(section, section.strain()) == Imposed{}.resultants);
}

} // namespace

TEST_CASE("a section answers in part with its own law")
{
    check_section<elem::TimoshenkoBeam<2>>();
    check_section<elem::Beam<Space, 3, kin::beam::SmallRotation>>();
    check_section<elem::Beam<Space, 3, kin::beam::Corotational>>();
}

TEST_CASE("the history of the section does not see what was imposed")
{
    check_history<elem::TimoshenkoBeam<2>>();
    check_history<elem::Beam<Space, 3, kin::beam::SmallRotation>>();
    check_history<elem::Beam<Space, 3, kin::beam::Corotational>>();
}

TEST_CASE_TEMPLATE("the tangent of the element is the derivative of its force",
                   Beam,
                   elem::TimoshenkoBeam<2>,
                   elem::Beam<Space, 3, kin::beam::SmallRotation>,
                   elem::Beam<Space, 3, kin::beam::Corotational>)
{
    Line<Beam> line;
    damage(line);
    Imposed{}.put_on(line.beam);

    const Dofs u = displacement(4.0);
    const Eigen::MatrixXd K = line.beam.K_T(u);
    Eigen::MatrixXd differences = Eigen::MatrixXd::Zero(12, 12);
    constexpr double step = 1.0e-7;
    for (Eigen::Index j = 0; j < 12; ++j) {
        Dofs plus = u;
        Dofs minus = u;
        plus[j] += step;
        minus[j] -= step;
        const Eigen::VectorXd f_plus = line.beam.internal_force(plus);
        differences.col(j) = (f_plus - line.beam.internal_force(minus)) / (2.0 * step);
    }
    CHECK_MESSAGE((K - differences).norm() <= 1.0e-6 * K.norm(),
                  "relative difference " << (K - differences).norm() / K.norm());
    CHECK((K - K.transpose()).norm() > 1.0e-6 * K.norm());
}

TEST_CASE("a share is refused at a section that the element does not have")
{
    Line<elem::Beam<Space, 3, kin::beam::SmallRotation>> line;
    CHECK_THROWS_AS(line.beam.override_law_share(1, Matrix6::Identity()), fall_n::Error);
}
