// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// fe2::BeamBridge::set_span: the part of a beam element that a local block takes. extract_ends
// samples the two faces at the stations of the span, the ends of the element by default.
//
// The macro model is a two-element beam along the global x axis whose displacement vector is
// filled with a fixed pattern; no analysis runs.
//
// Units: m, MN, MPa.

#include <fall_n/Domain.hh>
#include <fall_n/Element.hh>
#include <fall_n/Error.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/fe2/BeamBridge.hh>
#include <fall_n/fe2/Coordinator.hh>
#include <fall_n/fe2/SectionKinematics.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/beam/SmallRotation.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>

#include <array>
#include <cmath>
#include <cstddef>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"

using namespace fall_n;

namespace {

constexpr int beam_elements = 2;
constexpr double beam_length = 1.2;

using BeamModel = Model<elem::StructuralElement, mat::Timoshenko3D, 6>;
using BeamElement = elem::Beam<mat::Timoshenko3D, 3, kin::beam::SmallRotation>;
using Bridge = fe2::BeamBridge<BeamModel, BeamElement>;

void build_mesh(Domain<3>& domain)
{
    for (int i = 0; i <= beam_elements; ++i) {
        domain.add_node(i, beam_length * static_cast<double>(i) / beam_elements, 0.0, 0.0);
    }
    for (int e = 0; e < beam_elements; ++e) {
        PetscInt conn[2] = {e, e + 1};
        static_cast<void>(domain.add_cell<mesh::Lagrange<3, 2>>(gauss::Legendre<1>{},
                                                                static_cast<std::size_t>(e), conn));
    }
    domain.build();
}

[[nodiscard]] BeamModel::container_type beam_elements_of(Domain<3>& domain)
{
    mat::TimoshenkoMaterial3D section_law{{.E = 30000.0,
                                           .G = 12500.0,
                                           .A = 0.06,
                                           .Iy = 2.0e-4,
                                           .Iz = 4.5e-4,
                                           .J = 4.7e-4,
                                           .ky = 5.0 / 6.0,
                                           .kz = 5.0 / 6.0}};
    Material<mat::Timoshenko3D> material{section_law, mat::ElasticUpdate{}};

    BeamModel::container_type elements;
    elements.reserve(domain.num_cells());
    for (auto& geometry : domain.cells()) {
        elements.emplace_back(BeamElement{&geometry, material});
    }
    return elements;
}

// Fills the displacement vector of the model with distinct values, so that every station of an
// element has its own section state.
void fill_displacement(BeamModel& model)
{
    PetscInt size = 0;
    VecGetLocalSize(model.displacement(), &size);
    PetscScalar* values = nullptr;
    VecGetArray(model.displacement(), &values);
    for (PetscInt i = 0; i < size; ++i) {
        values[i] = 1.0e-3 * std::sin(0.7 * static_cast<double>(i) + 0.3);
    }
    VecRestoreArray(model.displacement(), &values);
}

// The fields of a section state that the bridge samples, compared exactly.
void check_same(const fe2::SectionKinematics& a, const fe2::SectionKinematics& b)
{
    CHECK((a.centroid - b.centroid).norm() == 0.0);
    CHECK((a.u_local - b.u_local).norm() == 0.0);
    CHECK((a.theta_local - b.theta_local).norm() == 0.0);
    CHECK((a.R - b.R).norm() == 0.0);
    CHECK(a.eps_0 == b.eps_0);
    CHECK(a.kappa_y == b.kappa_y);
    CHECK(a.kappa_z == b.kappa_z);
    CHECK(a.gamma_y == b.gamma_y);
    CHECK(a.gamma_z == b.gamma_z);
    CHECK(a.twist == b.twist);
    CHECK(a.E == b.E);
    CHECK(a.G == b.G);
}

struct Fixture {
    Domain<3> domain{};
    Fixture() { build_mesh(domain); }
};

} // namespace

TEST_CASE_FIXTURE(Fixture, "the block takes the whole element by default")
{
    BeamModel model{domain, beam_elements_of(domain)};
    model.fix(bc::OnPlane{.axis = 0, .at = 0.0});
    model.setup();
    fill_displacement(model);

    Bridge bridge{model};
    CHECK(bridge.span() == fe2::BlockSpan{});
    CHECK(bridge.span().xi_a == -1.0);
    CHECK(bridge.span().xi_b == 1.0);

    const std::size_t element_id = 1;
    auto& beam = *model.elements()[element_id].as<BeamElement>();
    const auto u_loc = beam.local_dofs(model.displacement());
    const auto ends = bridge.extract_ends(element_id);

    check_same(ends.face_a, fe2::sample_section(beam, u_loc, -1.0));
    check_same(ends.face_b, fe2::sample_section(beam, u_loc, +1.0));
    CHECK(ends.point_a == beam.geometry().position(std::array{-1.0}));
    CHECK(ends.point_b == beam.geometry().position(std::array{+1.0}));
    CHECK(ends.point_a[0] == doctest::Approx(0.5 * beam_length));
    CHECK(ends.point_b[0] == doctest::Approx(beam_length));
}

TEST_CASE_FIXTURE(Fixture, "a span places the faces at its stations")
{
    BeamModel model{domain, beam_elements_of(domain)};
    model.fix(bc::OnPlane{.axis = 0, .at = 0.0});
    model.setup();
    fill_displacement(model);

    Bridge bridge{model};
    const fe2::BlockSpan span{.xi_a = -1.0, .xi_b = -0.75};
    bridge.set_span(span);
    CHECK(bridge.span() == span);

    for (const std::size_t element_id : {std::size_t{0}, std::size_t{1}}) {
        auto& beam = *model.elements()[element_id].as<BeamElement>();
        const auto u_loc = beam.local_dofs(model.displacement());
        const auto ends = bridge.extract_ends(element_id);

        check_same(ends.face_a, fe2::sample_section(beam, u_loc, span.xi_a));
        check_same(ends.face_b, fe2::sample_section(beam, u_loc, span.xi_b));
        CHECK(ends.point_a == beam.geometry().position(std::array{span.xi_a}));
        CHECK(ends.point_b == beam.geometry().position(std::array{span.xi_b}));
        // An eighth of the element, from its first end.
        const double element_length = beam_length / beam_elements;
        CHECK(ends.point_b[0] - ends.point_a[0] ==
              doctest::Approx(0.125 * element_length).epsilon(1.0e-12));

        // The face at the station differs from the end of the element.
        const auto whole = fe2::sample_section(beam, u_loc, +1.0);
        CHECK((ends.face_b.u_local - whole.u_local).norm() > 0.0);
        CHECK((ends.face_b.centroid - whole.centroid).norm() > 0.0);
    }

    // A span inside the element moves both faces.
    bridge.set_span({.xi_a = -0.25, .xi_b = 0.5});
    auto& beam = *model.elements()[0].as<BeamElement>();
    const auto u_loc = beam.local_dofs(model.displacement());
    const auto ends = bridge.extract_ends(0);
    check_same(ends.face_a, fe2::sample_section(beam, u_loc, -0.25));
    check_same(ends.face_b, fe2::sample_section(beam, u_loc, 0.5));
}

TEST_CASE_FIXTURE(Fixture, "a span outside the element is refused")
{
    BeamModel model{domain, beam_elements_of(domain)};
    model.setup();
    Bridge bridge{model};

    const auto refused = [&](fe2::BlockSpan span) {
        try {
            bridge.set_span(span);
        } catch (const Error& error) {
            return error.kind() == ErrorKind::input;
        }
        return false;
    };
    CHECK(refused({.xi_a = -1.5, .xi_b = 0.0}));
    CHECK(refused({.xi_a = -1.0, .xi_b = 1.5}));
    CHECK(refused({.xi_a = 0.5, .xi_b = 0.5}));
    CHECK(refused({.xi_a = 0.5, .xi_b = -0.5}));
    CHECK(refused({.xi_a = std::nan(""), .xi_b = 1.0}));
    CHECK(bridge.span() == fe2::BlockSpan{});
}
