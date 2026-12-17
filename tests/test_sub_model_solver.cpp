// Tests for SubModelSolver and the homogenized section resultants of a prismatic sub-model.

#include <cmath>
#include <cstring>
#include <memory>
#include <vector>
#include <array>

#include <petsc.h>
#include <Eigen/Dense>

#include "doctest.h"

#include "header_files.hh"

static constexpr double tol_tight = 1e-6;
static constexpr double tol       = 1e-4;

namespace {

class ElasticConcreteFactory final : public fall_n::ConcreteMaterialFactory {
    double E_;
    double nu_;
public:
    ElasticConcreteFactory(double E, double nu) : E_{E}, nu_{nu} {}

    fall_n::Material<fall_n::mat::Solid3D> create() const override
    {
        fall_n::mat::ContinuumIsotropicElasticMaterial mat_site{E_, nu_};
        return fall_n::Material<fall_n::mat::Solid3D>{
            mat_site, fall_n::mat::ElasticUpdate{}};
    }

    std::unique_ptr<fall_n::ConcreteMaterialFactory> clone() const override
    {
        return std::make_unique<ElasticConcreteFactory>(*this);
    }
};

} // namespace


// ── Helper: build a simple ElementKinematics for an axis-aligned beam ─────────

static fall_n::fe2::ElementKinematics make_axial_ek(
    std::size_t id,
    double u_axial_A, double u_axial_B)
{
    fall_n::fe2::ElementKinematics ek;
    ek.element_id = id;
    ek.endpoint_A = {0.0, 0.0, 0.0};
    ek.endpoint_B = {1.0, 0.0, 0.0};   // length = 1
    ek.up_direction = {0.0, 1.0, 0.0};

    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();

    ek.kin_A.centroid     = Eigen::Vector3d{0.0, 0.0, 0.0};
    ek.kin_A.R            = R;
    ek.kin_A.u_local      = Eigen::Vector3d{u_axial_A, 0.0, 0.0};
    ek.kin_A.theta_local  = Eigen::Vector3d::Zero();
    ek.kin_A.E = 200.0;  ek.kin_A.G = 80.0;  ek.kin_A.nu = 0.25;

    ek.kin_B.centroid     = Eigen::Vector3d{1.0, 0.0, 0.0};
    ek.kin_B.R            = R;
    ek.kin_B.u_local      = Eigen::Vector3d{u_axial_B, 0.0, 0.0};
    ek.kin_B.theta_local  = Eigen::Vector3d::Zero();
    ek.kin_B.E = 200.0;  ek.kin_B.G = 80.0;  ek.kin_B.nu = 0.25;

    return ek;
}


// ── Helper: build a MultiscaleCoordinator with one sub-model ─────────────────
//
//  Uses the smallest mesh that still demonstrates correctness: 2×2×4 elements.
//  The caller must keep the returned coordinator alive for the duration of
//  any solve, because SubModelSolver::solve() holds a non-owning pointer to
//  the domain.

static fall_n::fe2::MultiscaleCoordinator build_coordinator(
    const fall_n::fe2::ElementKinematics& ek,
    double width = 0.2, double height = 0.2)
{
    fall_n::fe2::MultiscaleCoordinator coord;
    fall_n::fe2::ElementKinematics ek_copy = ek;
    coord.add_critical_element(std::move(ek_copy));

    fall_n::fe2::SubModelSpec spec{width, height, 2, 2, 4};
    coord.build_sub_models(spec);

    return coord;
}


// =============================================================================
//  Pure C++ / Eigen tests (no PETSc mesh needed)
// =============================================================================

// For a beam aligned with the global x-axis R = I₃ and the transformation is a
// no-op: σ_local ≡ σ_global.
TEST_CASE("to_beam_local_stress with the identity leaves the stress unchanged") {
    Eigen::Vector<double, 6> sig_in;
    sig_in << 10.0, 2.0, 3.0, 0.5, -0.5, 1.0;   // arbitrary Voigt stress

    const auto sig_out =
        fall_n::fe2::detail::to_beam_local_stress(sig_in, Eigen::Matrix3d::Identity());

    CHECK((sig_in - sig_out).norm() < tol_tight);
}


//  A 90° CCW rotation about the global z-axis maps: x→-y, y→x, z→z.
//
//    R = [ 0 -1  0 ]
//        [ 1  0  0 ]
//        [ 0  0  1 ]
//
//  and  σ_xx_local = σ_yy_global,  σ_yy_local = σ_xx_global,
//       τ_xy_local = -τ_xy_global  (sign from Voigt convention).
TEST_CASE("to_beam_local_stress with a 90 degree rotation swaps the normal stresses") {
    // Input: σ_xx=10, σ_yy=3, all off-diagonal = 0
    Eigen::Vector<double, 6> sig_in = Eigen::Vector<double, 6>::Zero();
    sig_in[0] = 10.0;   // σ_xx
    sig_in[1] =  3.0;   // σ_yy

    // 90° CCW rotation about z
    Eigen::Matrix3d R;
    R << 0.0, -1.0, 0.0,
         1.0,  0.0, 0.0,
         0.0,  0.0, 1.0;

    const auto sig_out = fall_n::fe2::detail::to_beam_local_stress(sig_in, R);

    // Local x = global y → σ_xx_local = σ_yy_global = 3
    // local y = -global x → σ_yy_local = σ_xx_global = 10
    CHECK(std::abs(sig_out[0] -  3.0) < tol_tight);
    CHECK(std::abs(sig_out[1] - 10.0) < tol_tight);
    // σ_zz stays zero, and so do the shear components.
    CHECK(std::abs(sig_out[2])         < tol_tight);
    CHECK((sig_out.tail<3>()).norm()    < tol_tight);
}


//  A SubModelSolverResult with only shear stresses: Vy = A·τ_xy, Vz = A·τ_xz, N = 0.
TEST_CASE("homogenize computes Vy and Vz from the shear stresses") {
    const double W  = 0.25;
    const double H  = 0.30;
    const double A  = W * H;
    const double tau_xy = 5.0;   // artificial shear stress τ_xy (Voigt [5])
    const double tau_xz = 2.0;   // artificial shear stress τ_xz (Voigt [4])

    // A fake result with only shear components non-zero
    fall_n::fe2::SubModelSolverResult fake;
    fake.converged = true;
    fake.avg_stress = Eigen::Vector<double, 6>::Zero();
    fake.avg_stress[4] = tau_xz;   // τ_xz (Voigt index 4)
    fake.avg_stress[5] = tau_xy;   // τ_xy (Voigt index 5)
    fake.avg_strain = Eigen::Vector<double, 6>::Zero();
    fake.E_eff = 0.0;
    fake.G_eff = 0.0;
    fake.num_gp = 1;

    // A sub-model with Identity R (beam aligned with global x)
    fall_n::fe2::MultiscaleSubModel sub;
    sub.kin_A.R = Eigen::Matrix3d::Identity();

    const auto hs = fall_n::fe2::detail::homogenize(fake, sub, W, H);

    CHECK(std::abs(hs.Vy - A * tau_xy) < tol_tight);
    CHECK(std::abs(hs.Vz - A * tau_xz) < tol_tight);
    CHECK(std::abs(hs.N)  < tol_tight);
}


// =============================================================================
//  Tests that require a full prismatic PETSc domain
// =============================================================================

//  When both end faces of the prismatic sub-model are prescribed zero
//  displacement (clamped, unloaded), the only valid solution is zero everywhere.
TEST_CASE("zero-displacement boundary conditions give the trivial solution") {
    auto ek   = make_axial_ek(0, 0.0, 0.0);
    auto coord = build_coordinator(ek);
    auto& sub  = coord.sub_models()[0];

    fall_n::fe2::SubModelSolver solver(30.0);
    const auto res = solver.solve(sub);

    CHECK(res.converged);
    // Displacement, stress, strain and von Mises stress all vanish.
    CHECK(res.max_displacement < tol_tight);
    CHECK(res.avg_stress.norm() < tol_tight);
    CHECK(res.avg_strain.norm() < tol_tight);
    CHECK(res.max_stress_vm < tol_tight);
    // Gauss points were visited.
    CHECK(res.num_gp > 0);
}


//  The A face is fixed and the B face moves axially by ε₀·L. The beam axis is the
//  global x-axis, so the continuum sees uniaxial tension with ε_xx = ε₀ and
//  avg σ_xx ≈ E_eff · ε₀.
TEST_CASE("uniform axial extension gives sigma_xx = E_eff * eps0") {
    // Ko-Bathe concrete with fc=30 MPa.
    // Elastic moduli: Ke≈11096, Ge≈13304 → Ee≈28513 MPa
    const double fc  = 30.0;
    const double L   = 1.0;
    const double eps = 1e-4;           // ε₀ (small for elastic range)

    // Beam from X=0 to X=L;  u_x: 0 → ε·L
    auto ek   = make_axial_ek(0, 0.0, eps * L);
    auto coord = build_coordinator(ek);
    auto& sub  = coord.sub_models()[0];

    fall_n::fe2::SubModelSolver solver(fc);
    const auto res = solver.solve(sub);

    CHECK(res.converged);

    // E_eff lies in the elastic concrete range [20k, 40k] MPa
    CHECK(res.E_eff > 20000.0);
    CHECK(res.E_eff < 40000.0);

    // σ_xx = E_eff · ε₀ within 2 % (self-consistency)
    const double sigma_xx = res.avg_stress[0];
    CHECK(std::abs(sigma_xx - res.E_eff * eps) / (res.E_eff * eps) < 0.02);
}


//  The uniform-stress resultant N = A · σ_xx holds for an axial case.
TEST_CASE("homogenized axial force equals area times sigma_xx") {
    const double fc  = 30.0;
    const double eps = 1e-4;
    const double W   = 0.3;
    const double H   = 0.4;
    const double A   = W * H;

    auto ek    = make_axial_ek(0, 0.0, eps);
    auto coord = build_coordinator(ek, W, H);
    auto& sub  = coord.sub_models()[0];

    fall_n::fe2::SubModelSolver solver(fc);
    const auto res = solver.solve(sub);

    CHECK(res.converged);

    // The beam rotation R is Identity for an x-aligned element
    Eigen::Vector<double, 6> sig_local =
        fall_n::fe2::detail::to_beam_local_stress(res.avg_stress,
                                     Eigen::Matrix3d::Identity());

    const double N_expected = A * sig_local[0];

    auto hs = fall_n::fe2::detail::homogenize(res, sub, W, H);

    CHECK(std::abs(hs.N - N_expected) < tol);
    // The section area is width × height.
    CHECK(std::abs(hs.area() - A) < tol_tight);
}


//  Two sub-models for identical elements have the same boundary node counts and
//  grid size. Without OpenMP the sequential fallback runs the same code paths.
TEST_CASE("two-phase build of sub-models for identical elements") {
    fall_n::fe2::MultiscaleCoordinator coord;

    // Add two identical elements
    coord.add_critical_element(make_axial_ek(0, 0.0, 0.001));
    coord.add_critical_element(make_axial_ek(1, 0.0, 0.001));

    fall_n::fe2::SubModelSpec spec{0.2, 0.2, 2, 2, 4};
    coord.build_sub_models(spec);

    CHECK(coord.is_built());
    REQUIRE(coord.sub_models().size() == 2);

    const auto& s0 = coord.sub_models()[0];
    const auto& s1 = coord.sub_models()[1];

    // Identical elements → identical sub-models
    CHECK(s0.bc_min_z.size() == s1.bc_min_z.size());
    CHECK(s0.bc_max_z.size() == s1.bc_max_z.size());
    CHECK(!s0.bc_min_z.empty());
    CHECK(!s0.bc_max_z.empty());

    // Both sub-models have the same grid dimensions
    CHECK(s0.grid.num_nodes() == s1.grid.num_nodes());
}


//  The solver depends on the material-factory contract rather than on a fixed
//  Ko-Bathe material: an injected elastic factory sets the effective modulus.
TEST_CASE("SubModelSolver honors an injected concrete factory") {
    const double E = 1500.0;
    const double nu = 0.0;
    const double eps = 2.0e-4;

    auto ek = make_axial_ek(0, 0.0, eps);
    auto coord = build_coordinator(ek);
    auto& sub = coord.sub_models()[0];

    fall_n::fe2::SubModelSolver solver(
        30.0,
        std::make_unique<ElasticConcreteFactory>(E, nu));
    const auto res = solver.solve(sub);

    CHECK(res.converged);
    CHECK(std::abs(res.E_eff - E) / E < 5.0e-2);
}
