// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the DynamicAnalysis pipeline on a single hex8 element (unit cube [0,1]³, 8 nodes,
// 24 DOFs): free vibration, Rayleigh damping, damping factories, seismic ground motion,
// forced vibration, J2 plasticity under dynamic loading and the generalized-alpha radius.
//
// With the face x = 0 held and ν = 0, an equal x displacement of the four nodes of x = 1 is
// a mode of the discrete model (the reflections y -> 1-y and z -> 1-z and the swap of y and z
// leave it unchanged, and ν = 0 uncouples it from the transverse motion). Its frequency w_h
// comes from the assembled K and M; the free-vibration cases check the period and the energy
// against it.
//
// Time histories are written as CSV files under test_output/solve.dynamic_response/.

#include <cmath>
#include <numbers>
#include <cstring>
#include <iomanip>
#include <fstream>
#include <vector>
#include <array>
#include <numeric>
#include <algorithm>
#include <filesystem>
#include <cstddef>
#include <ios>
#include <string>
#include <tuple>
#include <utility>

#include <petsc.h>

#include "doctest.h"
#include "paths.hh"

#include <fall_n/io/query.hh>
#include <fall_n/Domain.hh>
#include <fall_n/DynamicAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/Pattern.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/Damping.hh>

// =============================================================================
//  Constants
// =============================================================================

static constexpr std::size_t dim = 3;

static constexpr double E_mod = 1000.0; // Young's modulus
static constexpr double nu = 0.0;       // Poisson ratio (1-D like axial)
static constexpr double rho = 1.0;      // Mass density

// Analytical first axial natural frequency for uniform bar:
//   ω₁ = (π / 2L) √(E / ρ)
static const double omega_analytical = std::numbers::pi / 2.0 * std::sqrt(E_mod / rho);
static const double T_analytical = 2.0 * std::numbers::pi / omega_analytical;

// =============================================================================
//  Helpers
// =============================================================================

static std::filesystem::path output_dir()
{
    return fall_n::test::out_dir("solve.dynamic_response");
}

static void write_csv(const std::string& filename,
                      const std::vector<std::string>& headers,
                      const std::vector<std::vector<double>>& columns)
{
    auto path = output_dir() / filename;
    std::ofstream ofs(path);
    for (std::size_t i = 0; i < headers.size(); ++i) {
        if (i > 0)
            ofs << ",";
        ofs << headers[i];
    }
    ofs << "\n";
    std::size_t nrows = columns.empty() ? 0 : columns[0].size();
    for (std::size_t r = 0; r < nrows; ++r) {
        for (std::size_t c = 0; c < columns.size(); ++c) {
            if (c > 0)
                ofs << ",";
            ofs << std::scientific << std::setprecision(10) << columns[c][r];
        }
        ofs << "\n";
    }
}

/// Create a unit cube [0,1]³ with 1 hex8 element, 8 nodes.
static void create_unit_cube(fall_n::Domain<dim>& D)
{
    D.reserve_nodes(8);
    D.add_node(0, 0.0, 0.0, 0.0);
    D.add_node(1, 1.0, 0.0, 0.0);
    D.add_node(2, 0.0, 1.0, 0.0);
    D.add_node(3, 1.0, 1.0, 0.0);
    D.add_node(4, 0.0, 0.0, 1.0);
    D.add_node(5, 1.0, 0.0, 1.0);
    D.add_node(6, 0.0, 1.0, 1.0);
    D.add_node(7, 1.0, 1.0, 1.0);

    std::array<PetscInt, 8> conn{0, 1, 2, 3, 4, 5, 6, 7};
    D.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{}, 0,
                                                   conn.data());
    D.build();
}

// x=1 face node IDs in unit cube
static const std::vector<std::size_t> X1_NODES = {1, 3, 5, 7};

// Assembled stiffness and mass of a model, and the frequency of a displacement shape.
struct Operators {
    fall_n::petsc::OwnedMat K;
    fall_n::petsc::OwnedMat M;
};

template <class ModelType>
static Operators assemble_operators(ModelType& model)
{
    Operators ops;
    FALL_N_PETSC_CHECK(DMCreateMatrix(model.dm(), ops.K.ptr()));
    FALL_N_PETSC_CHECK(MatSetOption(ops.K, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));
    FALL_N_PETSC_CHECK(MatZeroEntries(ops.K));
    model.assemble_K(ops.K);
    FALL_N_PETSC_CHECK(DMCreateMatrix(model.dm(), ops.M.ptr()));
    FALL_N_PETSC_CHECK(MatSetOption(ops.M, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));
    model.assemble_M(ops.M);
    return ops;
}

// u'Au for a global vector u.
static double quadratic_form(Mat A, Vec u)
{
    fall_n::petsc::OwnedVec Au;
    FALL_N_PETSC_CHECK(VecDuplicate(u, Au.ptr()));
    FALL_N_PETSC_CHECK(MatMult(A, u, Au));
    PetscScalar value = 0.0;
    FALL_N_PETSC_CHECK(VecDot(u, Au, &value));
    return static_cast<double>(value);
}

// Rayleigh quotient w^2 = u'Ku / u'Mu of a shape u, and |K u - w^2 M u| / |K u|, which is zero
// when u is a mode.
struct ModalFrequency {
    double omega{0.0};
    double residual{0.0};
};

static ModalFrequency modal_frequency(const Operators& ops, Vec u)
{
    const double w2 = quadratic_form(ops.K, u) / quadratic_form(ops.M, u);
    fall_n::petsc::OwnedVec Ku;
    fall_n::petsc::OwnedVec Mu;
    FALL_N_PETSC_CHECK(VecDuplicate(u, Ku.ptr()));
    FALL_N_PETSC_CHECK(VecDuplicate(u, Mu.ptr()));
    FALL_N_PETSC_CHECK(MatMult(ops.K, u, Ku));
    FALL_N_PETSC_CHECK(MatMult(ops.M, u, Mu));
    PetscReal norm_Ku = 0.0;
    FALL_N_PETSC_CHECK(VecNorm(Ku, NORM_2, &norm_Ku));
    FALL_N_PETSC_CHECK(VecAXPY(Ku, -w2, Mu));
    PetscReal norm_r = 0.0;
    FALL_N_PETSC_CHECK(VecNorm(Ku, NORM_2, &norm_r));
    return {std::sqrt(w2), static_cast<double>(norm_r / norm_Ku)};
}

// =============================================================================
//  Free vibration — period via zero crossings + CSV
// =============================================================================
//
//  x=0 clamped, x=1 face gets IC u_x = u0, which is the mode of frequency w_h.
//  The zero crossings of u_x(t) at node 1 give the period.
//
//  The trapezoidal rule (TSALPHA2 with spectral radius 1) rotates the modal state by
//  theta = 2 atan(w_h dt / 2) per step, so the discrete period is 2 pi dt / theta, longer
//  than 2 pi / w_h by (w_h dt)^2 / 12 = 4.0e-4 here. The measured period is within 1 % of
//  2 pi / w_h, and within 1e-5 of the discrete period, the error of locating each crossing by
//  linear interpolation between steps (largest measured 1.1e-6).

namespace {

/// The degrees of freedom of one node in the accepted displacement of a model, prescribed
/// values included.
template <typename ModelType>
std::vector<double> nodal_displacement(const ModelType& model, std::size_t node_id)
{
    const std::size_t count = model.domain().node(node_id).num_dofs();
    std::vector<double> values(count);
    for (std::size_t dof = 0; dof < count; ++dof) {
        values[dof] = fall_n::io::nodal_dof_value(model, model.displacement(), node_id, dof);
    }
    return values;
}

} // namespace

TEST_CASE("free vibration oscillates with the period of its discrete mode")
{
    using Space = fall_n::mat::Solid3D;

    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::LinearElastic3D mat_site{E_mod, nu};
    fall_n::Material<Space> mat{mat_site};

    fall_n::Model<fall_n::elem::Continuum<Space>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();
    M.set_density(rho);
    const Operators ops = assemble_operators(M);

    fall_n::DynamicAnalysis dyn(M);

    fall_n::bc::Pattern<dim> bcs;
    for (auto nid : X1_NODES)
        bcs.add_initial_condition({nid, {0.001, 0.0, 0.0}, {0.0, 0.0, 0.0}});
    dyn.model().set_pattern(bcs);
    // The analysis takes the initial state of the model in its setup.
    dyn.setup();

    const ModalFrequency mode = modal_frequency(ops, dyn.solution());
    INFO("w_h = " << mode.omega << " rad/s, modal residual " << mode.residual);
    REQUIRE(mode.residual <= 1e-12);
    const double T_h = 2.0 * std::numbers::pi / mode.omega;

    // Track displacement via monitor
    std::vector<double> times, ux_history;

    dyn.set_monitor([&](PetscInt /*step*/, double t, fall_n::petsc::Unknowns /*U*/,
                        fall_n::petsc::Unknowns /*V*/) {
        auto u = nodal_displacement(dyn.model(), 1);
        times.push_back(t);
        ux_history.push_back(u[0]);
    });

    const double dt = T_analytical / 100.0;
    const double t_final = 1.5 * T_analytical;

    REQUIRE(dyn.solve({.end = t_final, .dt = dt}));

    // Zero crossings, located by linear interpolation between steps
    std::vector<double> crossings;
    for (std::size_t i = 1; i < ux_history.size(); ++i) {
        if (ux_history[i - 1] * ux_history[i] < 0.0) {
            double t_cross = times[i - 1] + (0.0 - ux_history[i - 1]) /
                                                (ux_history[i] - ux_history[i - 1]) *
                                                (times[i] - times[i - 1]);
            crossings.push_back(t_cross);
        }
    }

    // t_final = 1.65 T_h: crossings at T_h/4, 3T_h/4 and 5T_h/4
    REQUIRE(crossings.size() >= 3);
    const double T_obs = crossings[2] - crossings[0];
    const double theta = 2.0 * std::atan(0.5 * mode.omega * dt);
    const double T_disc = 2.0 * std::numbers::pi * dt / theta;
    MESSAGE("T_measured = " << T_obs << " s, 2 pi / w_h = " << T_h << " s, discrete period "
                            << T_disc << " s, 1D bar estimate " << T_analytical
                            << " s; relative gaps " << T_obs / T_h - 1.0 << " and "
                            << T_obs / T_disc - 1.0);
    CHECK(std::abs(T_obs / T_h - 1.0) <= 1.0e-2);
    CHECK(std::abs(T_obs / T_disc - 1.0) <= 1.0e-5);

    // CSV output
    write_csv("free_vibration_history.csv", {"time", "ux"}, {times, ux_history});
    CHECK(std::filesystem::exists(output_dir() / "free_vibration_history.csv"));
}

// =============================================================================
//  Undamped amplitude and energy conservation
// =============================================================================
//
//  Ten periods of the mode. The trapezoidal rule conserves the energy
//  E = (v'Mv + u'Ku) / 2 of a linear undamped system step by step, so E/E0 - 1 is round-off
//  of about 900 steps (largest measured 6.2e-14); the bound is 1e-11.
//  The sampled peaks of u_x stay within u0 cos(theta / 2) and u0, theta = w_h dt being the
//  phase step between samples.

TEST_CASE("undamped free vibration conserves the amplitude and the energy")
{
    using Space = fall_n::mat::Solid3D;

    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::LinearElastic3D mat_site{E_mod, nu};
    fall_n::Material<Space> mat{mat_site};

    fall_n::Model<fall_n::elem::Continuum<Space>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();
    M.set_density(rho);
    const Operators ops = assemble_operators(M);

    fall_n::DynamicAnalysis dyn(M);

    constexpr double u0 = 0.001;
    fall_n::bc::Pattern<dim> bcs;
    for (auto nid : X1_NODES)
        bcs.add_initial_condition({nid, {u0, 0.0, 0.0}, {0.0, 0.0, 0.0}});
    dyn.model().set_pattern(bcs);
    // The analysis takes the initial state of the model in its setup.
    dyn.setup();

    const ModalFrequency mode = modal_frequency(ops, dyn.solution());
    REQUIRE(mode.residual <= 1e-12);
    const double T_h = 2.0 * std::numbers::pi / mode.omega;
    const double E0 = 0.5 * quadratic_form(ops.K, dyn.solution());
    REQUIRE(E0 > 0.0);

    double max_ux = 0.0, min_ux = 0.0, drift = 0.0;
    dyn.set_monitor(
        [&](PetscInt /*step*/, double /*t*/, fall_n::petsc::Unknowns U, fall_n::petsc::Unknowns V) {
            auto u = nodal_displacement(dyn.model(), 1);
            max_ux = std::max(max_ux, u[0]);
            min_ux = std::min(min_ux, u[0]);
            const double energy = 0.5 * (quadratic_form(ops.M, V) + quadratic_form(ops.K, U));
            drift = std::max(drift, std::abs(energy / E0 - 1.0));
        });

    const double dt = T_analytical / 100.0;
    REQUIRE(dyn.solve({.end = 10.0 * T_h, .dt = dt}));

    const double sampling_floor = std::cos(0.5 * mode.omega * dt);
    MESSAGE("u_x range [" << min_ux << ", " << max_ux << "], u0 = " << u0
                          << "; max |E/E0 - 1| over ten periods " << drift);

    // Both peaks are reached and neither grows nor decays.
    CHECK(max_ux <= u0 * (1.0 + 1e-12));
    CHECK(max_ux >= u0 * sampling_floor);
    CHECK(-min_ux <= u0 * (1.0 + 1e-12));
    CHECK(-min_ux >= u0 * sampling_floor);
    CHECK(drift <= 1.0e-11);
}

// =============================================================================
//  Rayleigh damping amplitude decay
// =============================================================================

TEST_CASE("Rayleigh damping makes the amplitude decay")
{
    using Space = fall_n::mat::Solid3D;

    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::LinearElastic3D mat_site{E_mod, nu};
    fall_n::Material<Space> mat{mat_site};

    fall_n::Model<fall_n::elem::Continuum<Space>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();
    M.set_density(rho);

    fall_n::DynamicAnalysis dyn(M);

    constexpr double u0 = 0.001;
    fall_n::bc::Pattern<dim> bcs;
    for (auto nid : X1_NODES)
        bcs.add_initial_condition({nid, {u0, 0.0, 0.0}, {0.0, 0.0, 0.0}});
    dyn.model().set_pattern(bcs);

    // Strong Rayleigh damping
    dyn.model().set_damping(fall_n::solve::Rayleigh{.alpha_M = 10.0, .beta_K = 0.002});

    std::vector<double> times, ux_history;

    dyn.set_monitor([&](PetscInt /*step*/, double t, fall_n::petsc::Unknowns /*U*/,
                        fall_n::petsc::Unknowns /*V*/) {
        auto u = nodal_displacement(dyn.model(), 1);
        times.push_back(t);
        ux_history.push_back(u[0]);
    });

    double dt = T_analytical / 100.0;
    bool ok = dyn.solve({.end = 3.0 * T_analytical, .dt = dt});
    CHECK(ok);

    // Compare max|ux| in first quarter vs last quarter
    std::size_t n = ux_history.size();
    std::size_t q1_end = n / 4;
    std::size_t q4_start = 3 * n / 4;

    double max_early = 0.0, max_late = 0.0;
    for (std::size_t i = 0; i < q1_end; ++i)
        max_early = std::max(max_early, std::abs(ux_history[i]));
    for (std::size_t i = q4_start; i < n; ++i)
        max_late = std::max(max_late, std::abs(ux_history[i]));

    INFO("early max|u_x| = " << max_early << ", late max|u_x| = " << max_late);

    CHECK(max_early > 1e-8);
    CHECK(max_late < max_early);

    write_csv("rayleigh_damping_decay.csv", {"time", "ux"}, {times, ux_history});
    CHECK(std::filesystem::exists(output_dir() / "rayleigh_damping_decay.csv"));
}

// =============================================================================
//  Damping factory completeness
// =============================================================================

TEST_CASE("damping factories return a damping model except none")
{
    double alpha = 1.0, beta = 0.001;
    double omega1 = 10.0, omega2 = 50.0, xi = 0.05;

    fall_n::solve::Damping d1 = fall_n::solve::Rayleigh{.alpha_M = alpha, .beta_K = beta};
    CHECK(static_cast<bool>(d1));

    fall_n::solve::Damping d2 = fall_n::solve::Rayleigh::modal(
        {.omega1 = omega1, .omega2 = omega2, .ratio = xi, .ratio2 = xi});
    CHECK(static_cast<bool>(d2));

    fall_n::solve::Damping d3 =
        fall_n::solve::Rayleigh::modal({.omega1 = omega1, .omega2 = omega2, .ratio = xi});
    CHECK(static_cast<bool>(d3));

    auto d4 = fall_n::solve::mass_proportional(alpha);
    CHECK(static_cast<bool>(d4));

    auto d5 = fall_n::solve::stiffness_proportional(beta);
    CHECK(static_cast<bool>(d5));

    auto d6 = fall_n::solve::none();
    CHECK(!static_cast<bool>(d6));
}

// =============================================================================
//  Ground motion seismic input
// =============================================================================

TEST_CASE("ground motion pulse gives a seismic response")
{
    using Space = fall_n::mat::Solid3D;

    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::LinearElastic3D mat_site{E_mod, nu};
    fall_n::Material<Space> mat{mat_site};

    fall_n::Model<fall_n::elem::Continuum<Space>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();
    M.set_density(rho);

    fall_n::DynamicAnalysis dyn(M);

    // Sinusoidal ground acceleration pulse in x-direction
    double A0 = 0.5;
    double omega_g = 30.0;
    double t_pulse = 0.2;

    fall_n::bc::Pattern<dim> bcs;
    fall_n::bc::UniformExcitation gm;
    gm.axis = 0; // x-direction
    gm.acceleration = [=](double t) -> double {
        return (t <= t_pulse) ? A0 * std::sin(omega_g * t) : 0.0;
    };
    bcs.add_excitation(std::move(gm));
    dyn.model().set_pattern(bcs);

    dyn.model().set_damping(fall_n::solve::Rayleigh{.alpha_M = 0.5, .beta_K = 0.0001});

    std::vector<double> times, ux_hist;

    dyn.set_monitor([&](PetscInt /*step*/, double t, fall_n::petsc::Unknowns /*U*/,
                        fall_n::petsc::Unknowns /*V*/) {
        auto u = nodal_displacement(dyn.model(), 1);
        times.push_back(t);
        ux_hist.push_back(u[0]);
    });

    double dt = T_analytical / 80.0;
    double t_final = t_pulse + 0.5 * T_analytical;

    bool ok = dyn.solve({.end = t_final, .dt = dt});
    CHECK(ok);

    double max_response = 0.0;
    for (double v : ux_hist)
        max_response = std::max(max_response, std::abs(v));

    CHECK(max_response > 1e-8);
    CHECK(ux_hist.size() > 10);

    write_csv("ground_motion_response.csv", {"time", "ux_relative"}, {times, ux_hist});
    CHECK(std::filesystem::exists(output_dir() / "ground_motion_response.csv"));
}

// =============================================================================
//  Multi-directional ground motion (x + z)
// =============================================================================

TEST_CASE("simultaneous x and z ground motion excites both directions")
{
    using Space = fall_n::mat::Solid3D;

    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::LinearElastic3D mat_site{E_mod, nu};
    fall_n::Material<Space> mat{mat_site};

    fall_n::Model<fall_n::elem::Continuum<Space>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();
    M.set_density(rho);

    fall_n::DynamicAnalysis dyn(M);

    double A_x = 0.3, A_z = 0.5;
    double omega_x = 20.0, omega_z = 35.0;
    double t_pulse = 0.15;

    fall_n::bc::Pattern<dim> bcs;

    fall_n::bc::UniformExcitation gm_x;
    gm_x.axis = 0;
    gm_x.acceleration = [=](double t) -> double {
        return (t <= t_pulse) ? A_x * std::sin(omega_x * t) : 0.0;
    };
    bcs.add_excitation(std::move(gm_x));

    fall_n::bc::UniformExcitation gm_z;
    gm_z.axis = 2;
    gm_z.acceleration = [=](double t) -> double {
        return (t <= t_pulse) ? A_z * std::sin(omega_z * t) : 0.0;
    };
    bcs.add_excitation(std::move(gm_z));

    dyn.model().set_pattern(bcs);
    dyn.model().set_damping(fall_n::solve::Rayleigh{.alpha_M = 0.5, .beta_K = 0.0001});

    double max_ux = 0.0, max_uz = 0.0;

    dyn.set_monitor([&](PetscInt /*step*/, double /*t*/, fall_n::petsc::Unknowns /*U*/,
                        fall_n::petsc::Unknowns /*V*/) {
        auto u = nodal_displacement(dyn.model(), 1);
        max_ux = std::max(max_ux, std::abs(u[0]));
        max_uz = std::max(max_uz, std::abs(u[2]));
    });

    double dt = T_analytical / 80.0;
    bool ok = dyn.solve({.end = t_pulse + 0.5 * T_analytical, .dt = dt});
    CHECK(ok);

    CHECK(max_ux > 1e-10);
    CHECK(max_uz > 1e-10);
}

// =============================================================================
//  Forced vibration with CSV time-history
// =============================================================================

TEST_CASE("harmonic nodal forces drive a forced vibration")
{
    using Space = fall_n::mat::Solid3D;

    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::LinearElastic3D mat_site{E_mod, nu};
    fall_n::Material<Space> mat{mat_site};

    fall_n::Model<fall_n::elem::Continuum<Space>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();
    M.set_density(rho);

    fall_n::DynamicAnalysis dyn(M);

    double F0 = 0.01;
    double omega_f = 0.5 * omega_analytical;

    double force_per_node = F0 / static_cast<double>(X1_NODES.size());

    fall_n::bc::Pattern<dim> bcs;
    for (auto nid : X1_NODES) {
        fall_n::bc::NodalLoad<dim> fbc;
        fbc.node_id = nid;
        fbc.components[0] = fall_n::bc::harmonic(force_per_node, omega_f);
        bcs.add_load(std::move(fbc));
    }
    dyn.model().set_pattern(bcs);
    dyn.model().set_damping(fall_n::solve::Rayleigh{.alpha_M = 0.5, .beta_K = 0.0001});

    std::vector<double> t_vec, ux_vec;

    dyn.set_monitor([&](PetscInt /*step*/, double t, fall_n::petsc::Unknowns /*U*/,
                        fall_n::petsc::Unknowns /*V*/) {
        auto u = nodal_displacement(dyn.model(), 1);
        t_vec.push_back(t);
        ux_vec.push_back(u[0]);
    });

    double T_f = 2.0 * std::numbers::pi / omega_f;
    double dt = T_f / 40.0;
    bool ok = dyn.solve({.end = 3.0 * T_f, .dt = dt});
    CHECK(ok);

    CHECK(t_vec.size() > 20);

    double max_ux = 0.0;
    for (double v : ux_vec)
        max_ux = std::max(max_ux, std::abs(v));
    CHECK(max_ux > 1e-10);

    write_csv("forced_vibration_history.csv", {"time", "ux"}, {t_vec, ux_vec});
    CHECK(std::filesystem::exists(output_dir() / "forced_vibration_history.csv"));
}

// =============================================================================
//  J₂ plasticity under dynamic loading
// =============================================================================

TEST_CASE("J2 plasticity under dynamic loading stays bounded")
{
    using Space = fall_n::mat::Solid3D;

    fall_n::Domain<dim> D;
    create_unit_cube(D);

    double E_soft = 200.0;
    double nu_soft = 0.3;
    double sy = 0.05;
    double H = 5.0;

    fall_n::mat::J2Plasticity<fall_n::mat::Solid3D> j2_site{
        {.E = E_soft, .nu = nu_soft, .sigma_y = sy, .H = H}};
    fall_n::Material<Space> mat{j2_site};

    fall_n::Model<fall_n::elem::Continuum<Space>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();
    M.set_density(rho);

    fall_n::DynamicAnalysis dyn(M);

    constexpr double u0_large = 0.01;
    fall_n::bc::Pattern<dim> bcs;
    for (auto nid : X1_NODES)
        bcs.add_initial_condition({nid, {u0_large, 0.0, 0.0}, {0.0, 0.0, 0.0}});
    dyn.model().set_pattern(bcs);

    dyn.model().set_damping(fall_n::solve::Rayleigh{.alpha_M = 1.0, .beta_K = 0.0005});

    int monitor_calls = 0;
    dyn.set_monitor([&](PetscInt /*step*/, double /*t*/, fall_n::petsc::Unknowns /*U*/,
                        fall_n::petsc::Unknowns /*V*/) { ++monitor_calls; });

    double omega_est = (std::numbers::pi / 2.0) * std::sqrt(E_soft / rho);
    double T_est = 2.0 * std::numbers::pi / omega_est;
    double dt = T_est / 60.0;
    bool ok = dyn.solve({.end = 1.0 * T_est, .dt = dt});
    CHECK(ok);
    // The monitor runs, so the state is committed.
    CHECK(monitor_calls > 0);

    auto u_tip = nodal_displacement(dyn.model(), 1);
    CHECK(std::abs(u_tip[0]) < 10.0 * u0_large);
}

// =============================================================================
//  Spectral radius comparison (ρ∞=1 vs ρ∞=0)
// =============================================================================

TEST_CASE("generalized-alpha runs with spectral radius 1 and 0")
{
    using Space = fall_n::mat::Solid3D;

    auto run_with_radius = [](double rho_inf) {
        fall_n::Domain<dim> D;
        create_unit_cube(D);

        fall_n::mat::LinearElastic3D mat_site{E_mod, nu};
        fall_n::Material<Space> mat{mat_site};

        fall_n::Model<fall_n::elem::Continuum<Space>> M{D, mat};
        M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
        M.setup();
        M.set_density(rho);

        fall_n::DynamicAnalysis dyn(M);
        TSAlpha2SetRadius(dyn.ts(), rho_inf);

        constexpr double u0 = 0.001;
        fall_n::bc::Pattern<dim> bcs;
        for (auto nid : X1_NODES)
            bcs.add_initial_condition({nid, {u0, 0.0, 0.0}, {0.0, 0.0, 0.0}});
        dyn.model().set_pattern(bcs);

        double max_amp = 0.0;

        dyn.set_monitor([&](PetscInt /*step*/, double /*t*/, fall_n::petsc::Unknowns /*U*/,
                            fall_n::petsc::Unknowns /*V*/) {
            auto u = nodal_displacement(dyn.model(), 1);
            max_amp = std::max(max_amp, std::abs(u[0]));
        });

        double dt = T_analytical / 100.0;
        bool ok = dyn.solve({.end = 1.5 * T_analytical, .dt = dt});

        auto u_final = nodal_displacement(dyn.model(), 1);
        return std::make_tuple(ok, u_final[0], max_amp);
    };

    auto [ok1, ux1, amp1] = run_with_radius(1.0);
    auto [ok0, ux0, amp0] = run_with_radius(0.0);

    INFO("rho_inf = 1: max|ux| = " << amp1 << ", final ux = " << ux1 << "; rho_inf = 0: max|ux| = "
                                   << amp0 << ", final ux = " << ux0);

    CHECK(ok1);
    CHECK(ok0);
    CHECK(amp1 > 1e-8);
    CHECK(amp0 > 1e-8);
}
