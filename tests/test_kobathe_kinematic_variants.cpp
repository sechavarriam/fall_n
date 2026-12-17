// Tests that each Ko-Bathe continuum kinematic variant builds a local model with its own label and checkpoint.

#include <string>
#include <string_view>
#include <type_traits>
#include <variant>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"

#include "src/analysis/MultiscaleCoordinator.hh"
#include "src/reconstruction/LocalModelAdapter.hh"
#include "src/validation/SeismicFE2LocalModelVariant.hh"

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

[[nodiscard]] fe2::Coordinator make_single_site_coordinator()
{
    fe2::Coordinator coordinator;
    coordinator.add(make_kinematics());
    coordinator.build(fe2::SubModelSpec{
        .section_width = 0.50,
        .section_height = 0.50,
        .nx = 1,
        .ny = 1,
        .nz = 2,
        .hex_order = mesh::Hex::hex27,
    });
    return coordinator;
}

// The variant keeps the continuum family, records its kinematics and stores a typed checkpoint.
template <typename EvolverT,
          SeismicFE2ContinuumKinematics ExpectedKinematics>
void check_variant(std::string_view label)
{
    static_assert(fe2::LocalModelAdapter<EvolverT>);

    INFO(label);
    auto coordinator = make_single_site_coordinator();
    EvolverT evolver{
        coordinator.domains()[0],
        30.0,
        ".",
        9999};
    fe2::SeismicFE2LocalModel local{
        std::move(evolver),
        SeismicFE2LocalFamily::continuum_kobathe_hex27};

    CHECK(local.family() == SeismicFE2LocalFamily::continuum_kobathe_hex27);
    CHECK(local.continuum_kinematics() == ExpectedKinematics);

    const auto checkpoint = local.capture_checkpoint();
    CHECK(std::holds_alternative<typename EvolverT::checkpoint_type>(
              checkpoint.local));
}

} // namespace

TEST_CASE("continuum kinematics command-line labels") {
    CHECK(to_string(SeismicFE2ContinuumKinematics::small_strain) == "small");
    CHECK(to_string(SeismicFE2ContinuumKinematics::total_lagrangian) == "tl");
    CHECK(to_string(SeismicFE2ContinuumKinematics::updated_lagrangian) == "ul");
    CHECK(to_string(SeismicFE2ContinuumKinematics::corotational) ==
              "corotational");
}

TEST_CASE("small-strain variant") {
    check_variant<fe2::NonlinearSubModelEvolver,
                  SeismicFE2ContinuumKinematics::small_strain>(
        "SmallStrain");
}

TEST_CASE("total Lagrangian variant") {
    check_variant<fe2::TotalLagrangianNonlinearSubModelEvolver,
                  SeismicFE2ContinuumKinematics::total_lagrangian>(
        "TotalLagrangian");
}

TEST_CASE("updated Lagrangian variant") {
    check_variant<fe2::UpdatedLagrangianNonlinearSubModelEvolver,
                  SeismicFE2ContinuumKinematics::updated_lagrangian>(
        "UpdatedLagrangian");
}

TEST_CASE("corotational variant") {
    check_variant<fe2::CorotationalNonlinearSubModelEvolver,
                  SeismicFE2ContinuumKinematics::corotational>(
        "Corotational");
}
