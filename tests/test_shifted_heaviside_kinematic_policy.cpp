// Unit tests for the shifted-Heaviside kinematic policies and the cohesive surface kinematics.

#include "../src/xfem/ShiftedHeavisideKinematicPolicy.hh"
#include "../src/xfem/ShiftedHeavisideCohesiveKinematics.hh"

#include <Eigen/Dense>

#include "doctest.h"

#include <cmath>
#include <span>
#include <vector>

namespace {

bool approx(double a, double b, double tol = 1.0e-12)
{
    return std::abs(a - b) <= tol;
}

std::vector<fall_n::xfem::ShiftedHeavisideKinematicSlot>
standard_tetra_slots()
{
    std::vector<fall_n::xfem::ShiftedHeavisideKinematicSlot> slots;
    slots.reserve(12);
    for (std::size_t node = 0; node < 4; ++node) {
        for (std::size_t c = 0; c < 3; ++c) {
            slots.push_back({
                .node = node,
                .component = c,
                .enrichment_scale = 1.0});
        }
    }
    return slots;
}

Eigen::Matrix<double, Eigen::Dynamic, 3> affine_tetra_gradients()
{
    Eigen::Matrix<double, Eigen::Dynamic, 3> grad(4, 3);
    grad << -1.0, -1.0, -1.0,
             1.0,  0.0,  0.0,
             0.0,  1.0,  0.0,
             0.0,  0.0,  1.0;
    return grad;
}

Eigen::VectorXd rigid_rotation_displacement()
{
    const double angle = 0.62;
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    R(0, 0) = std::cos(angle);
    R(0, 1) = -std::sin(angle);
    R(1, 0) = std::sin(angle);
    R(1, 1) = std::cos(angle);

    const std::array<Eigen::Vector3d, 4> X{
        Eigen::Vector3d{0.0, 0.0, 0.0},
        Eigen::Vector3d{1.0, 0.0, 0.0},
        Eigen::Vector3d{0.0, 1.0, 0.0},
        Eigen::Vector3d{0.0, 0.0, 1.0}};

    Eigen::VectorXd u(12);
    for (std::size_t node = 0; node < X.size(); ++node) {
        const Eigen::Vector3d ui = R * X[node] - X[node];
        for (std::size_t c = 0; c < 3; ++c) {
            u[static_cast<Eigen::Index>(3 * node + c)] =
                ui[static_cast<Eigen::Index>(c)];
        }
    }
    return u;
}

Eigen::VectorXd axial_stretch_displacement(double lambda)
{
    const std::array<Eigen::Vector3d, 4> X{
        Eigen::Vector3d{0.0, 0.0, 0.0},
        Eigen::Vector3d{1.0, 0.0, 0.0},
        Eigen::Vector3d{0.0, 1.0, 0.0},
        Eigen::Vector3d{0.0, 0.0, 1.0}};

    Eigen::VectorXd u(12);
    for (std::size_t node = 0; node < X.size(); ++node) {
        const Eigen::Vector3d ui{(lambda - 1.0) * X[node].x(), 0.0, 0.0};
        for (std::size_t c = 0; c < 3; ++c) {
            u[static_cast<Eigen::Index>(3 * node + c)] =
                ui[static_cast<Eigen::Index>(c)];
        }
    }
    return u;
}

fall_n::kin::Evaluation<3> gp_from_F(const Eigen::Matrix3d& F)
{
    fall_n::kin::Evaluation<3> gp;
    gp.F = fall_n::math::Tensor2<3>{F};
    gp.detF = F.determinant();
    gp.rotation = fall_n::math::Tensor2<3>{F};
    return gp;
}

const auto slots = standard_tetra_slots();

// Shifted-Heaviside kinematics of the affine tetrahedron under displacement u.
template <typename Kinematics>
auto evaluate(const Eigen::VectorXd& u)
{
    const std::span<const fall_n::xfem::ShiftedHeavisideKinematicSlot> slot_span{
        slots.data(),
        slots.size()};
    return fall_n::xfem::evaluate_shifted_heaviside_kinematics_from_gradients<
        Kinematics,
        3>(affine_tetra_gradients(), slot_span, u);
}

constexpr double lambda = 1.17;

// Cohesive surface kinematics of the reference normal under deformation gradient F.
template <typename Kinematics>
auto surface(const Eigen::Vector3d& normal, const Eigen::Matrix3d& F)
{
    return fall_n::xfem::
        evaluate_shifted_heaviside_cohesive_surface_kinematics<Kinematics>(
            normal,
            gp_from_F(F));
}

Eigen::Matrix3d diagonal_stretch()
{
    Eigen::Matrix3d stretch = Eigen::Matrix3d::Identity();
    stretch(0, 0) = 1.20;
    stretch(1, 1) = 0.85;
    stretch(2, 2) = 1.10;
    return stretch;
}

} // namespace

TEST_CASE("small-strain path sees a finite rigid-rotation strain") {
    const auto small = evaluate<fall_n::kin::SmallStrain>(rigid_rotation_displacement());
    CHECK(small.strain.norm() > 1.0e-3);
}

TEST_CASE("corotational path filters a rigid rotation") {
    const auto coro = evaluate<fall_n::kin::detail::Corotational>(rigid_rotation_displacement());
    CHECK(coro.strain.norm() < 1.0e-12);
    // The deformation gradient stays proper.
    CHECK(approx(coro.detF, 1.0, 1.0e-12));
    // B keeps the slot layout.
    CHECK(coro.B.cols() == static_cast<Eigen::Index>(slots.size()));
    CHECK(coro.B.rows() == 6);
}

// With R held fixed the corotational nodal forces are R σ̂ ∂N_I/∂X: B of the corotational path
// applied to the rotated stress R σ̂ Rᵀ gives the forces of the unrotated element turned by R.
TEST_CASE("corotational path turns the forces of the unrotated element by R") {
    const Eigen::Matrix3d U = (Eigen::Vector3d{1.02, 0.99, 1.01}).asDiagonal();
    const Eigen::Matrix3d Q =
        Eigen::AngleAxisd(0.9, Eigen::Vector3d(2.0, -1.0, 2.0).normalized()).toRotationMatrix();
    const Eigen::Matrix3d F = Q * U;
    Eigen::VectorXd u = Eigen::VectorXd::Zero(12);
    u.segment<3>(3) = F.col(0) - Eigen::Vector3d::UnitX();
    u.segment<3>(6) = F.col(1) - Eigen::Vector3d::UnitY();
    u.segment<3>(9) = F.col(2) - Eigen::Vector3d::UnitZ();

    using Corot = fall_n::kin::detail::Corotational;
    const auto coro = evaluate<Corot>(u);
    const auto reference = evaluate<fall_n::kin::SmallStrain>(Eigen::VectorXd::Zero(12));
    REQUIRE((coro.rotation.matrix() - Q).norm() < 1e-10);

    const Eigen::Vector<double, 6> sigma_hat{3.0, -1.0, 2.0, 0.5, -0.25, 0.75};
    const Eigen::VectorXd f =
        coro.B.transpose() * fall_n::kin::assembly_stress_voigt<Corot, 3>(sigma_hat, coro);
    Eigen::MatrixXd T = Eigen::MatrixXd::Zero(12, 12);
    for (int I = 0; I < 4; ++I) T.block<3, 3>(3 * I, 3 * I) = Q;
    const Eigen::VectorXd f_expected = T * (reference.B.transpose() * sigma_hat);
    CHECK((f - f_expected).norm() <= 1e-12 * f_expected.norm());
}

TEST_CASE("total-Lagrangian path filters a rigid rotation") {
    const auto tl_rotation =
        evaluate<fall_n::kin::TotalLagrangian>(rigid_rotation_displacement());
    CHECK(tl_rotation.strain.norm() < 1.0e-12);
    CHECK(approx(tl_rotation.detF, 1.0, 1.0e-12));
}

TEST_CASE("updated-Lagrangian path filters a rigid rotation") {
    const auto ul_rotation =
        evaluate<fall_n::kin::UpdatedLagrangian>(rigid_rotation_displacement());
    CHECK(ul_rotation.strain.norm() < 1.0e-12);
    CHECK(approx(ul_rotation.detF, 1.0, 1.0e-12));
}

TEST_CASE("finite-strain paths measure an axial stretch") {
    const auto stretch_u = axial_stretch_displacement(lambda);
    const auto tl_stretch = evaluate<fall_n::kin::TotalLagrangian>(stretch_u);
    const auto ul_stretch = evaluate<fall_n::kin::UpdatedLagrangian>(stretch_u);

    SUBCASE("total-Lagrangian uses the Green-Lagrange strain") {
        CHECK(approx(tl_stretch.strain[0], 0.5 * (lambda * lambda - 1.0)));
        CHECK(approx(tl_stretch.detF, lambda));
    }
    SUBCASE("updated-Lagrangian uses the Almansi strain") {
        CHECK(approx(
            ul_stretch.strain[0],
            0.5 * (1.0 - 1.0 / (lambda * lambda))));
        CHECK(approx(ul_stretch.detF, lambda));
    }
    SUBCASE("B operators keep the slot layout") {
        CHECK(tl_stretch.B.cols() == static_cast<Eigen::Index>(slots.size()));
        CHECK(tl_stretch.B.rows() == 6);
        CHECK(ul_stretch.B.cols() == static_cast<Eigen::Index>(slots.size()));
        CHECK(ul_stretch.B.rows() == 6);
    }
}

TEST_CASE("small-strain cohesive surface keeps the reference normal and area") {
    const auto small_surface = surface<fall_n::kin::SmallStrain>(
        Eigen::Vector3d::UnitZ(), Eigen::Matrix3d::Identity());
    CHECK(small_surface.normal.isApprox(Eigen::Vector3d::UnitZ()));
    CHECK(approx(small_surface.area_scale, 1.0));
    CHECK(small_surface.measure_kind ==
          fall_n::xfem::
              ShiftedHeavisideCohesiveSurfaceMeasureKind::
                  reference_area_reference_normal);
}

TEST_CASE("corotational cohesive surface rotates the crack normal without area stretch") {
    const double angle = 0.37;
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    R(0, 0) = std::cos(angle);
    R(0, 1) = -std::sin(angle);
    R(1, 0) = std::sin(angle);
    R(1, 1) = std::cos(angle);
    const auto corot_surface =
        surface<fall_n::kin::detail::Corotational>(Eigen::Vector3d::UnitX(), R);
    CHECK(corot_surface.normal.isApprox(R * Eigen::Vector3d::UnitX()));
    CHECK(approx(corot_surface.area_scale, 1.0));
    CHECK(!corot_surface.geometric_tangent_is_complete);
}

TEST_CASE("finite-strain cohesive surfaces use Nanson area scaling") {
    const auto tl_surface = surface<fall_n::kin::TotalLagrangian>(
        Eigen::Vector3d::UnitZ(), diagonal_stretch());
    const auto ul_surface = surface<fall_n::kin::UpdatedLagrangian>(
        Eigen::Vector3d::UnitZ(), diagonal_stretch());
    CHECK(tl_surface.normal.isApprox(Eigen::Vector3d::UnitZ()));
    CHECK(ul_surface.normal.isApprox(Eigen::Vector3d::UnitZ()));
    CHECK(approx(tl_surface.area_scale, 1.20 * 0.85));
    CHECK(approx(ul_surface.area_scale, 1.20 * 0.85));
    CHECK(tl_surface.finite_measure_guard_required);
    CHECK(ul_surface.finite_measure_guard_required);
}

TEST_CASE("cohesive traction measure distinguishes nominal and spatial work carriers") {
    const auto tl_surface = surface<fall_n::kin::TotalLagrangian>(
        Eigen::Vector3d::UnitZ(), diagonal_stretch());
    const auto nominal_measure =
        fall_n::xfem::select_shifted_heaviside_cohesive_traction_measure(
            fall_n::xfem::ShiftedHeavisideCohesiveTractionMeasureKind::
                reference_nominal,
            tl_surface);
    const auto spatial_measure =
        fall_n::xfem::select_shifted_heaviside_cohesive_traction_measure(
            fall_n::xfem::ShiftedHeavisideCohesiveTractionMeasureKind::
                current_spatial,
            tl_surface);
    const auto dual_measure =
        fall_n::xfem::select_shifted_heaviside_cohesive_traction_measure(
            fall_n::xfem::ShiftedHeavisideCohesiveTractionMeasureKind::
                audit_dual,
            tl_surface);
    CHECK(nominal_measure.uses_reference_surface);
    CHECK(approx(nominal_measure.area_scale, 1.0));
    CHECK(!spatial_measure.uses_reference_surface);
    CHECK(approx(spatial_measure.area_scale, tl_surface.area_scale));
    CHECK(dual_measure.audits_dual_work);
}

TEST_CASE("cohesive dual work audit closes equivalent nominal and spatial tractions") {
    const auto tl_surface = surface<fall_n::kin::TotalLagrangian>(
        Eigen::Vector3d::UnitZ(), diagonal_stretch());
    const Eigen::Vector3d nominal_traction{0.0, 0.0, 2.0};
    const Eigen::Vector3d spatial_traction =
        nominal_traction / tl_surface.area_scale;
    const auto work_audit =
        fall_n::xfem::
            evaluate_shifted_heaviside_cohesive_surface_work_audit(
                nominal_traction,
                spatial_traction,
                Eigen::Vector3d{0.0, 0.0, 0.003},
                tl_surface.area_scale);
    CHECK(approx(work_audit.relative_gap, 0.0, 1.0e-12));
}

TEST_CASE("Nanson cohesive surface differential matches finite differences") {
    const Eigen::Matrix3d stretch = diagonal_stretch();
    Eigen::Matrix3d dF = Eigen::Matrix3d::Zero();
    dF(0, 0) = 0.20;
    dF(2, 0) = 0.05;
    const auto nanson_diff =
        fall_n::xfem::evaluate_nanson_cohesive_surface_differential(
            Eigen::Vector3d::UnitZ(),
            gp_from_F(stretch),
            dF);
    constexpr double h = 1.0e-7;
    const auto plus_surface = surface<fall_n::kin::TotalLagrangian>(
        Eigen::Vector3d::UnitZ(), stretch + h * dF);
    const auto minus_surface = surface<fall_n::kin::TotalLagrangian>(
        Eigen::Vector3d::UnitZ(), stretch - h * dF);
    const Eigen::Vector3d fd_normal =
        (plus_surface.normal - minus_surface.normal) / (2.0 * h);
    const double fd_area =
        (plus_surface.area_scale - minus_surface.area_scale) /
        (2.0 * h);
    CHECK(nanson_diff.normal_directional_derivative.isApprox(
        fd_normal,
        1.0e-7));
    CHECK(approx(
        nanson_diff.area_scale_directional_derivative,
        fd_area,
        1.0e-7));
}
