// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// A local model under a corotational beam. The local displacements of the beam come without the
// rigid rotation of its element, and the block keeps the axes with which it was built, so the
// block takes the deformation of the beam along its own axes: a rigid rotation of the element
// leaves the section forces as they are, and a face can be released at any rotation.
//
// The macro model is one elastic beam element along the global x axis whose two nodes are placed
// by hand, first with a small deformation and then with the same deformation carried by a rigid
// rotation about the first node. The local model is an elastic block over the whole element.
//
// Units: m, MN, MPa.

#include <fall_n/Domain.hh>
#include <fall_n/Element.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/fe2/BeamBridge.hh>
#include <fall_n/fe2/ContinuumLocal.hh>
#include <fall_n/fe2/ContinuumLocalOptions.hh>
#include <fall_n/fe2/Coordinator.hh>
#include <fall_n/fe2/SectionKinematics.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/beam/Corotational.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mesh/box.hh>

#include <array>
#include <cstddef>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"

using namespace fall_n;

namespace {

using Vector6 = Eigen::Vector<double, 6>;
using BeamModel = Model<Element<3>>;
using BeamElement = elem::Beam<mat::Timoshenko3D, 3, kin::beam::Corotational>;
using Bridge = fe2::BeamBridge<BeamModel, BeamElement>;

constexpr double young = 30000.0;
constexpr double poisson = 0.25;
constexpr double length = 0.10;
constexpr double shortening = 1.0e-3; // axial strain, compressive

// Silences the monitors of the local solvers, which read the options with the prefix local_;
// PETSc options are global.
struct QuietSolvers {
    QuietSolvers()
    {
        PetscOptionsSetValue(nullptr, "-local_snes_monitor_cancel", "");
        PetscOptionsSetValue(nullptr, "-local_ksp_monitor_cancel", "");
    }
};

[[nodiscard]] Eigen::Matrix3d turn_of(const Eigen::Vector3d& theta)
{
    const double angle = theta.norm();
    if (angle == 0.0) {
        return Eigen::Matrix3d::Identity();
    }
    return Eigen::AngleAxisd{angle, theta / angle}.toRotationMatrix();
}

// Displacements and rotations of the two nodes: a shortening with bending in the two planes, then
// the rigid rotation `turn` about the first node.
[[nodiscard]] std::array<Vector6, 2> moved_nodes(const Eigen::Matrix3d& turn)
{
    const Eigen::Vector3d end{length, 0.0, 0.0};
    const Eigen::Vector3d shortened{length * (1.0 - shortening), 0.0, 0.0};
    const std::array<Eigen::Vector3d, 2> bent{Eigen::Vector3d{0.0, 2.0e-4, -1.0e-4},
                                              Eigen::Vector3d{0.0, -3.0e-4, 1.5e-4}};
    std::array<Vector6, 2> moved{};
    moved[0].head<3>().setZero();
    moved[1].head<3>() = turn * shortened - end;
    for (std::size_t n = 0; n < 2; ++n) {
        const Eigen::AngleAxisd total{Eigen::Matrix3d{turn * turn_of(bent[n])}};
        moved[n].tail<3>() = total.angle() * total.axis();
    }
    return moved;
}

// What the block of the element returns when the beam moves by `turn`.
struct Response {
    bool converged{false};
    fe2::BeamEnds ends{};
    Vector6 forces{Vector6::Zero()};
};

[[nodiscard]] Response respond(const Eigen::Vector3d& theta, fe2::FaceRestraint restraint)
{
    Domain<3> domain;
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, length, 0.0, 0.0);
    PetscInt conn[2] = {0, 1};
    auto& cell = domain.add_cell<mesh::Lagrange<3, 2>>(gauss::Legendre<1>{}, 0, conn);
    domain.build();

    const mat::ElasticSection3D law{{.E = young,
                                     .G = 12000.0,
                                     .A = 0.06,
                                     .Iy = 2.0e-4,
                                     .Iz = 4.5e-4,
                                     .J = 4.7e-4,
                                     .ky = 5.0 / 6.0,
                                     .kz = 5.0 / 6.0}};
    BeamModel::container_type elements;
    elements.emplace_back(BeamElement{&cell, Material<mat::Timoshenko3D>{law}});
    BeamModel model{domain, std::move(elements)};
    model.setup();
    Bridge bridge{model};

    fe2::Coordinator coordinator;
    coordinator.add(bridge.extract_ends(0));
    coordinator.build(fe2::LocalSpec{
        .width = 0.20, .height = 0.30, .nx = 2, .ny = 2, .nz = 2, .hex_order = mesh::Hex::hex27});
    const mat::LinearElastic3D concrete{young, poisson};
    fe2::ContinuumLocal<> block{coordinator.domains()[0],
                                fe2::Materials{.concrete = Material<mat::Solid3D>{concrete}},
                                {.restraint = restraint,
                                 .newton = {.max_iter = 20, .atol = 1.0e-12, .rtol = 1.0e-12},
                                 .first = {.count = 1, .max_bisections = 0},
                                 .vtk = {.interval = 0}}};
    REQUIRE(block.solve_step(0.0).converged);

    // The model has no restraint, so the unknowns are its twelve degrees of freedom.
    const auto u = model.make_vector();
    const auto moved = moved_nodes(turn_of(theta));
    for (std::size_t n = 0; n < 2; ++n) {
        const auto dofs = model.node(n).dofs();
        for (std::size_t c = 0; c < 6; ++c) {
            REQUIRE(VecSetValue(u, dofs[c], moved[n][static_cast<Eigen::Index>(c)],
                                INSERT_VALUES) == PETSC_SUCCESS);
        }
    }
    REQUIRE(VecAssemblyBegin(u) == PETSC_SUCCESS);
    REQUIRE(VecAssemblyEnd(u) == PETSC_SUCCESS);
    model.commit(u);

    Response out;
    out.ends = bridge.extract_ends(0);
    block.drive(out.ends.face_a, out.ends.face_b);
    out.converged = block.solve_step(1.0).converged;
    out.forces = block.resultants(0.20, 0.30);
    return out;
}

} // namespace

TEST_CASE_FIXTURE(QuietSolvers, "a rigid rotation of the beam leaves the local response as it is")
{
    const auto straight = respond(Eigen::Vector3d::Zero(), fe2::FaceRestraint::rigid);
    REQUIRE(straight.converged);
    REQUIRE(straight.forces[0] < -1.0);

    for (const Eigen::Vector3d& theta :
         {Eigen::Vector3d{0.0, 0.02, 0.0}, Eigen::Vector3d{0.0, 0.0, 0.02},
          Eigen::Vector3d{0.0, 0.15, -0.10}}) {
        const auto turned = respond(theta, fe2::FaceRestraint::rigid);
        REQUIRE(turned.converged);
        CHECK_MESSAGE((turned.forces - straight.forces).norm() <= 1.0e-8 * straight.forces.norm(),
                      "section forces " << turned.forces.transpose() << " against "
                                        << straight.forces.transpose());
        CHECK((turned.ends.face_b.R - straight.ends.face_b.R).norm() == 0.0);
        CHECK(turned.ends.up == straight.ends.up);
    }
}

TEST_CASE_FIXTURE(QuietSolvers, "the faces of a block under a turned beam can be released")
{
    for (const auto restraint :
         {fe2::FaceRestraint::plane, fe2::FaceRestraint::rigid_y, fe2::FaceRestraint::rigid_z}) {
        const auto straight = respond(Eigen::Vector3d::Zero(), restraint);
        const auto turned = respond(Eigen::Vector3d{0.0, 0.05, 0.03}, restraint);
        REQUIRE(straight.converged);
        REQUIRE(turned.converged);
        CHECK((turned.forces - straight.forces).norm() <= 1.0e-8 * straight.forces.norm());
    }
}
