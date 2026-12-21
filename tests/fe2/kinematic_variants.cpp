// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests that each Ko-Bathe continuum kinematic variant builds a local model with its own label and checkpoint.

#include <string>
#include <string_view>
#include <type_traits>
#include <variant>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"

#include <fall_n/fe2/Coordinator.hh>
#include <fall_n/fe2/LocalModel.hh>
#include <fall_n/fe2/LocalVariant.hh>

using namespace fall_n;

namespace {

[[nodiscard]] fe2::BeamEnds make_kinematics()
{
    fe2::BeamEnds ek;
    ek.element_id = 6;
    ek.point_a = {0.0, 0.0, 0.0};
    ek.point_b = {3.2, 0.0, 0.0};
    ek.up = {0.0, 1.0, 0.0};

    const Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    ek.face_a.centroid = Eigen::Vector3d{0.0, 0.0, 0.0};
    ek.face_a.R = R;
    ek.face_a.u_local = Eigen::Vector3d::Zero();
    ek.face_a.theta_local = Eigen::Vector3d::Zero();
    ek.face_a.E = 25000.0;
    ek.face_a.G = 10000.0;
    ek.face_a.nu = 0.2;

    ek.face_b.centroid = Eigen::Vector3d{3.2, 0.0, 0.0};
    ek.face_b.R = R;
    ek.face_b.u_local = Eigen::Vector3d{1.0e-5, 2.0e-4, -1.0e-4};
    ek.face_b.theta_local = Eigen::Vector3d{0.0, 1.0e-4, 2.0e-4};
    ek.face_b.E = 25000.0;
    ek.face_b.G = 10000.0;
    ek.face_b.nu = 0.2;
    return ek;
}

[[nodiscard]] fe2::Coordinator make_coordinator()
{
    fe2::Coordinator coordinator;
    coordinator.add(make_kinematics());
    coordinator.build(fe2::LocalSpec{
        .width = 0.50,
        .height = 0.50,
        .nx = 1,
        .ny = 1,
        .nz = 2,
        .hex_order = mesh::Hex::hex27,
    });
    return coordinator;
}

// The variant keeps the continuum family, records its kinematics and stores a typed checkpoint.
template <typename Local, fe2::CellKinematics ExpectedKinematics>
void check_variant(std::string_view label)
{
    static_assert(fe2::LocalModel<Local>);

    INFO(label);
    auto coordinator = make_coordinator();
    Local local_model{coordinator.domains()[0], 30.0, ".",
                      fe2::ContinuumLocalOptions{.vtk = {.interval = 9999}}};
    fe2::LocalVariant local{std::move(local_model), fe2::LocalFamily::continuum_hex27};

    CHECK(local.family() == fe2::LocalFamily::continuum_hex27);
    CHECK(local.kinematics() == ExpectedKinematics);

    const auto checkpoint = local.checkpoint();
    CHECK(std::holds_alternative<typename Local::checkpoint_type>(checkpoint.local));

    // a continuum model has no patch and no sub-step plan
    CHECK(local.patch().length_m == fe2::PatchSpec{}.length_m);
    CHECK(local.last_transition().reason == fe2::Transition{}.reason);
}

// The variant keeps no patch or sub-step plan of its own for the continuum models, so its
// checkpoint carries none.
template <typename Checkpoint>
concept HasPatchState = requires(const Checkpoint& checkpoint) { checkpoint.patch; } ||
                        requires(const Checkpoint& checkpoint) { checkpoint.transition; };
static_assert(!HasPatchState<fe2::LocalVariant::checkpoint_type>);

} // namespace

TEST_CASE("continuum kinematics command-line labels")
{
    CHECK(to_string(fe2::CellKinematics::small_strain) == "small");
    CHECK(to_string(fe2::CellKinematics::total_lagrangian) == "tl");
    CHECK(to_string(fe2::CellKinematics::updated) == "ul");
    CHECK(to_string(fe2::CellKinematics::corotational) == "corotational");
}

TEST_CASE("small-strain variant")
{
    check_variant<fe2::ContinuumLocal<>, fe2::CellKinematics::small_strain>("SmallStrain");
}

TEST_CASE("total Lagrangian variant")
{
    check_variant<fe2::ContinuumLocal<fall_n::kin::TotalLagrangian>,
                  fe2::CellKinematics::total_lagrangian>("TotalLagrangian");
}

TEST_CASE("updated Lagrangian variant")
{
    check_variant<fe2::ContinuumLocal<fall_n::kin::UpdatedLagrangian>,
                  fe2::CellKinematics::updated>("UpdatedLagrangian");
}

TEST_CASE("corotational variant")
{
    check_variant<fe2::ContinuumLocal<fall_n::kin::detail::Corotational>,
                  fe2::CellKinematics::corotational>("Corotational");
}
