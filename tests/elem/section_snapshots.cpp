// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests fall_n::Element::section_snapshots(): one snapshot per integration point, with
// fibers for a fiber beam, beam data for an elastic beam and shell data for an elastic shell.
// The frame that a corotational element reports is the accepted one after revert.

#include <array>
#include <cstddef>
#include <initializer_list>

#include <Eigen/Dense>
#include <petsc.h>

#include "dofs.hh"
#include "doctest.h"

#include <fall_n/Element.hh>
#include <fall_n/Material.hh>
#include <fall_n/geom/Vertex.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/Shell.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/beam/Corotational.hh>
#include <fall_n/kin/beam/SmallRotation.hh>
#include <fall_n/kin/shell/Corotational.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mat/ElasticShellSection.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/rc/ColumnSpec.hh>
#include <fall_n/rc/sections.hh>

namespace {

// Beam fixture without a Domain.
struct BeamFixture3D {
    fall_n::geom::Vertex<3> n0{0, 0.0, 0.0, 0.0};
    fall_n::geom::Vertex<3> n1{1, 0.0, 0.0, 3.0};

    fall_n::mesh::Lagrange<3, 2> element{std::array<const fall_n::geom::Vertex<3>*, 2>{&n0, &n1}};
    fall_n::gauss::Legendre<2> integrator{};
    fall_n::mesh::Cell<3> geom{element, integrator};

    BeamFixture3D() { geom.set_plex_id(0); }
};

struct ShellFixture3D {
    fall_n::geom::Vertex<3> n0{0, 0.0, 0.0, 0.0};
    fall_n::geom::Vertex<3> n1{1, 1.0, 0.0, 0.0};
    fall_n::geom::Vertex<3> n2{2, 0.0, 1.0, 0.0};
    fall_n::geom::Vertex<3> n3{3, 1.0, 1.0, 0.0};

    fall_n::mesh::Lagrange<3, 2, 2> element{
        std::array<const fall_n::geom::Vertex<3>*, 4>{&n0, &n1, &n2, &n3}};
    fall_n::gauss::Legendre<2, 2> integrator{};
    fall_n::mesh::Cell<3> geom{element, integrator};

    ShellFixture3D() { geom.set_plex_id(0); }
};

/// A zero displacement vector for an element on num_nodes loose nodes, whose degrees of freedom
/// are numbered here. An element that keeps its sections in one set reads them at a
/// displacement.
template <class ElementType>
fall_n::petsc::OwnedDofField zero_displacement(std::size_t num_nodes, ElementType& element)
{
    const auto map = fall_n::test::number_dofs(fall_n::DofMap{num_nodes}, element);
    Vec u = nullptr;
    REQUIRE(VecCreateSeq(PETSC_COMM_SELF, static_cast<PetscInt>(map.num_dofs()), &u) ==
            PETSC_SUCCESS);
    REQUIRE(VecSet(u, 0.0) == PETSC_SUCCESS);
    return fall_n::petsc::OwnedDofField{u};
}

/// Displacements of a rigid rotation by the angle a about the global x axis, u = (R − I) x and
/// θ = a e_x at every node.
template <std::size_t N>
fall_n::petsc::OwnedDofField rotated(const std::array<const fall_n::geom::Vertex<3>*, N>& nodes,
                                     double a)
{
    const Eigen::Matrix3d R = Eigen::AngleAxisd{a, Eigen::Vector3d::UnitX()}.toRotationMatrix();
    Vec u = nullptr;
    REQUIRE(VecCreateSeq(PETSC_COMM_SELF, static_cast<PetscInt>(6 * N), &u) == PETSC_SUCCESS);
    PetscScalar* values = nullptr;
    REQUIRE(VecGetArray(u, &values) == PETSC_SUCCESS);
    for (std::size_t i = 0; i < N; ++i) {
        const Eigen::Vector3d x{nodes[i]->coord(0), nodes[i]->coord(1), nodes[i]->coord(2)};
        Eigen::Map<Eigen::Vector3d>(values + 6 * i) = R * x - x;
        Eigen::Map<Eigen::Vector3d>(values + 6 * i + 3) = a * Eigen::Vector3d::UnitX();
    }
    REQUIRE(VecRestoreArray(u, &values) == PETSC_SUCCESS);
    return fall_n::petsc::OwnedDofField{u};
}

/// Checks the frame of an element through an accepted rotation and a rejected one.
template <class ElementType, std::size_t N>
void check_frame(ElementType& element, const std::array<const fall_n::geom::Vertex<3>*, N>& nodes)
{
    const auto map = fall_n::test::number_dofs(fall_n::DofMap{N}, element);
    const auto accepted = rotated(nodes, 0.2);
    const auto rejected = rotated(nodes, 0.7);
    const auto f = rotated(nodes, 0.0);

    const Eigen::Matrix3d reference = element.rotation();
    element.commit(accepted);
    const Eigen::Matrix3d R = element.rotation();
    CHECK((R - reference).norm() > 0.1);

    element.add_internal_force(rejected, f);
    CHECK((element.rotation() - R).norm() > 0.1); // the frame of the trial
    element.revert();
    CHECK(element.rotation() == R);

    // Another element takes the frame with the history.
    ElementType other = element;
    other.commit(rejected);
    REQUIRE(other.take_history(element));
    CHECK(other.rotation() == R);
}

} // namespace

TEST_CASE("the frame of a corotational element goes back with a trial that is discarded")
{
    SUBCASE("beam")
    {
        BeamFixture3D fix;
        const fall_n::Material<fall_n::mat::Timoshenko3D> section{
            fall_n::mat::ElasticSection3D{{.E = 200000.0,
                                           .G = 80000.0,
                                           .A = 0.01,
                                           .Iy = 8.33e-6,
                                           .Iz = 8.33e-6,
                                           .J = 1.41e-5,
                                           .ky = 5.0 / 6.0,
                                           .kz = 5.0 / 6.0}}};
        fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3, fall_n::kin::beam::Corotational> beam{
            &fix.geom, section};
        check_frame(beam, std::array<const fall_n::geom::Vertex<3>*, 2>{&fix.n0, &fix.n1});
    }
    SUBCASE("shell")
    {
        ShellFixture3D fix;
        const fall_n::Material<fall_n::mat::Shell3D> slab{
            fall_n::mat::ElasticShellSection{{.E = 25000.0, .nu = 0.2, .t = 0.15}}};
        fall_n::elem::MITC4<fall_n::mat::Shell3D, fall_n::kin::shell::detail::Corotational> shell{
            &fix.geom, slab};
        check_frame(shell, std::array<const fall_n::geom::Vertex<3>*, 4>{&fix.n0, &fix.n1, &fix.n2,
                                                                         &fix.n3});
    }
}

TEST_CASE("section_snapshots of a fiber beam carry fibers")
{
    BeamFixture3D fix;

    auto col_section = fall_n::rc::make_section(fall_n::rc::ColumnSpec{
        .b = 0.30,
        .h = 0.30,
        .cover = 0.03,
        .bar_diameter = 0.016,
        .tie_spacing = 0.10,
        .fpc = 25.0,
        .nu = 0.2,
        .steel = {.E = 200000.0, .fy = 420.0, .b = 0.01},
        .tie_fy = 420.0,
    });

    fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3, fall_n::kin::beam::Corotational> beam{
        &fix.geom, col_section};
    fall_n::Element<3> se{beam};

    const auto u = zero_displacement(2, se);
    auto snapshots = se.section_snapshots(u);
    CHECK(!snapshots.empty());
    auto ngp = fix.geom.num_points();
    // One snapshot per Gauss point.
    CHECK(snapshots.size() == ngp);

    if (!snapshots.empty()) {
        CHECK(snapshots[0].has_fibers());
        if (snapshots[0].has_fibers()) {
            CHECK(snapshots[0].fibers.size() > 0);
        }
    }
}

TEST_CASE("section_snapshots of an elastic beam carry beam data and no fibers")
{
    BeamFixture3D fix;

    fall_n::mat::ElasticSection3D mat_inst{{.E = 200000.0,
                                            .G = 80000.0,
                                            .A = 0.01,
                                            .Iy = 8.33e-6,
                                            .Iz = 8.33e-6,
                                            .J = 1.41e-5,
                                            .ky = 5.0 / 6.0,
                                            .kz = 5.0 / 6.0}};
    fall_n::Material<fall_n::mat::Timoshenko3D> material{mat_inst};

    fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3, fall_n::kin::beam::SmallRotation> beam{
        &fix.geom, material};
    fall_n::Element<3> se{beam};

    const auto u = zero_displacement(2, se);
    auto snapshots = se.section_snapshots(u);
    CHECK(!snapshots.empty());
    if (!snapshots.empty()) {
        CHECK(snapshots[0].has_beam());
        CHECK(!snapshots[0].has_fibers());
    }
}

TEST_CASE("section_snapshots of an elastic shell carry shell data and no fibers")
{
    ShellFixture3D fix;

    fall_n::mat::ElasticShellSection slab{{.E = 25000.0, .nu = 0.2, .t = 0.15}};
    auto slab_material = fall_n::Material<fall_n::mat::Shell3D>{slab};
    fall_n::elem::MITC4<fall_n::mat::Shell3D, fall_n::kin::shell::detail::Corotational> shell{
        &fix.geom, slab_material};

    fall_n::Element<3> se{shell};

    const auto u = zero_displacement(4, se);
    auto snapshots = se.section_snapshots(u);
    CHECK(!snapshots.empty());
    if (!snapshots.empty()) {
        CHECK(snapshots[0].has_shell());
        CHECK(!snapshots[0].has_fibers());
    }
}
