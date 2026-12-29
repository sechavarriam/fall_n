// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the damage criteria of solve: solve::PointDemand on a fiber beam whose materials carry
// no criterion, and a user criterion wrapped by solve::make_damage_criterion, with its clone.

#include <array>
#include <cmath>
#include <cstddef>
#include <initializer_list>

#include <petsc.h>

#include "dofs.hh"
#include "doctest.h"

#include <fall_n/Element.hh>
#include <fall_n/Material.hh>
#include <fall_n/geom/Vertex.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/beam/Corotational.hh>
#include <fall_n/kin/beam/SmallRotation.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/rc/ColumnSpec.hh>
#include <fall_n/rc/sections.hh>
#include <fall_n/solve/FailureCriterion.hh>
#include <fall_n/solve/PointDemand.hh>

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

} // namespace

TEST_CASE("PointDemand reports no demand for a section whose materials carry no criterion")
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

    const fall_n::solve::PointDemand criterion;

    CHECK(criterion.name() == "point_demand");

    const auto u = zero_displacement(2, se);
    auto info = criterion.evaluate(se, 0, u);
    CHECK(info.ratio == 0.0);
    CHECK(info.trigger == "unknown");

    // Every fiber is listed, each with no demand.
    auto fibers = criterion.evaluate_fibers(se, 0, u);
    CHECK(!fibers.empty());
    for (const auto& fiber : fibers) {
        CHECK(fiber.ratio == 0.0);
    }

    // A clone evaluates the same criterion.
    CHECK(criterion.clone()->name() == "point_demand");
}

TEST_CASE("CallableDamageCriterion injects a user criterion")
{
    auto custom = fall_n::solve::make_damage_criterion(
        "AlwaysHalf", [](const fall_n::elem::StructuralElement& /*elem*/, std::size_t idx,
                         fall_n::petsc::DofField /*u*/) {
            return fall_n::solve::ElementDemand{.element = idx, .ratio = 0.5};
        });

    CHECK(custom.name() == "AlwaysHalf");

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
    fall_n::elem::StructuralElement se{beam};

    auto info = custom.evaluate(se, 42, {});
    CHECK(std::abs(info.ratio - 0.5) < 1e-10);
    CHECK(info.element == 42);

    // A clone evaluates the same criterion.
    auto cloned = custom.clone();
    auto info2 = cloned->evaluate(se, 7, {});
    CHECK(std::abs(info2.ratio - 0.5) < 1e-10);
}
