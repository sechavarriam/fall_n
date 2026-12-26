// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests elem::StructuralElement::section_snapshots(): one snapshot per integration point, with
// fibers for a fiber beam, beam data for an elastic beam and shell data for an elastic shell.

#include <array>
#include <cstddef>
#include <initializer_list>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Element.hh>
#include <fall_n/Material.hh>
#include <fall_n/Node.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/Shell.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/beam/Corotational.hh>
#include <fall_n/kin/beam/SmallRotation.hh>
#include <fall_n/kin/shell/Corotational.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/rc/ColumnSpec.hh>
#include <fall_n/rc/sections.hh>

namespace {

// Beam fixture without a Domain.
struct BeamFixture3D {
    fall_n::Node<3> n0{0, 0.0, 0.0, 0.0};
    fall_n::Node<3> n1{1, 0.0, 0.0, 3.0};

    fall_n::mesh::Lagrange<3, 2> element{std::array<fall_n::Node<3>*, 2>{&n0, &n1}};
    fall_n::gauss::Legendre<2> integrator{};
    fall_n::mesh::Cell<3> geom{element, integrator};

    BeamFixture3D() { geom.set_plex_id(0); }
};

struct ShellFixture3D {
    fall_n::Node<3> n0{0, 0.0, 0.0, 0.0};
    fall_n::Node<3> n1{1, 1.0, 0.0, 0.0};
    fall_n::Node<3> n2{2, 1.0, 1.0, 0.0};
    fall_n::Node<3> n3{3, 0.0, 1.0, 0.0};

    fall_n::mesh::Lagrange<3, 2, 2> element{std::array<fall_n::Node<3>*, 4>{&n0, &n1, &n2, &n3}};
    fall_n::gauss::Legendre<2, 2> integrator{};
    fall_n::mesh::Cell<3> geom{element, integrator};

    ShellFixture3D() { geom.set_plex_id(0); }
};

/// A zero displacement vector for some nodes, whose six DOFs each are numbered here in order.
/// An element that keeps its sections in one set reads them at a displacement.
fall_n::petsc::OwnedVec zero_displacement(std::initializer_list<fall_n::Node<3>*> nodes)
{
    PetscInt next = 0;
    for (auto* node : nodes) {
        node->set_num_dof(6);
        for (std::size_t i = 0; i < 6; ++i) {
            node->set_dof_index(i, next++);
        }
    }
    Vec u = nullptr;
    REQUIRE(VecCreateSeq(PETSC_COMM_SELF, next, &u) == PETSC_SUCCESS);
    REQUIRE(VecSet(u, 0.0) == PETSC_SUCCESS);
    return fall_n::petsc::OwnedVec{u};
}

} // namespace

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
    fall_n::elem::StructuralElement se{beam};

    const auto u = zero_displacement({&fix.n0, &fix.n1});
    auto snapshots = se.section_snapshots(u.get());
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

    fall_n::mat::TimoshenkoMaterial3D mat_inst{{.E = 200000.0,
                                                .G = 80000.0,
                                                .A = 0.01,
                                                .Iy = 8.33e-6,
                                                .Iz = 8.33e-6,
                                                .J = 1.41e-5,
                                                .ky = 5.0 / 6.0,
                                                .kz = 5.0 / 6.0}};
    fall_n::Material<fall_n::mat::Timoshenko3D> material{mat_inst, fall_n::mat::ElasticUpdate{}};

    fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3, fall_n::kin::beam::SmallRotation> beam{
        &fix.geom, material};
    fall_n::elem::StructuralElement se{beam};

    const auto u = zero_displacement({&fix.n0, &fix.n1});
    auto snapshots = se.section_snapshots(u.get());
    CHECK(!snapshots.empty());
    if (!snapshots.empty()) {
        CHECK(snapshots[0].has_beam());
        CHECK(!snapshots[0].has_fibers());
    }
}

TEST_CASE("section_snapshots of an elastic shell carry shell data and no fibers")
{
    ShellFixture3D fix;

    fall_n::mat::MindlinShellMaterial slab{{.E = 25000.0, .nu = 0.2, .t = 0.15}};
    auto slab_material = fall_n::Material<fall_n::mat::Shell3D>{slab, fall_n::mat::ElasticUpdate{}};
    fall_n::elem::MITC4<fall_n::mat::Shell3D, fall_n::kin::shell::detail::Corotational> shell{
        &fix.geom, slab_material};

    fall_n::elem::StructuralElement se{shell};

    const auto u = zero_displacement({&fix.n0, &fix.n1, &fix.n2, &fix.n3});
    auto snapshots = se.section_snapshots(u.get());
    CHECK(!snapshots.empty());
    if (!snapshots.empty()) {
        CHECK(snapshots[0].has_shell());
        CHECK(!snapshots[0].has_fibers());
    }
}
