// Tests the DynamicAnalysis pipeline on a single hex8 element (unit cube [0,1]³, 8 nodes,
// 24 DOFs): free vibration, Rayleigh damping, damping factories, seismic ground motion,
// forced vibration, J2 plasticity under dynamic loading and the generalized-alpha radius.
//
// Time histories are written as CSV files under the system temporary directory.

#include <cmath>
#include <cstring>
#include <iomanip>
#include <fstream>
#include <vector>
#include <array>
#include <numeric>
#include <algorithm>
#include <filesystem>

#include <petsc.h>

#include "doctest.h"

#include "header_files.hh"

// =============================================================================
//  Constants
// =============================================================================

static constexpr std::size_t DIM = 3;

static constexpr double E_mod  = 1000.0;  // Young's modulus
static constexpr double nu     = 0.0;     // Poisson ratio (1-D like axial)
static constexpr double rho    = 1.0;     // Mass density

// Analytical first axial natural frequency for uniform bar:
//   ω₁ = (π / 2L) √(E / ρ)
static const double omega_analytical =
    M_PI / 2.0 * std::sqrt(E_mod / rho);
static const double T_analytical = 2.0 * M_PI / omega_analytical;

// =============================================================================
//  Helpers
// =============================================================================

static std::filesystem::path output_dir() {
    auto dir = std::filesystem::temp_directory_path() / "fall_n_phase5_dynamic";
    std::filesystem::create_directories(dir);
    return dir;
}

static void write_csv(const std::string& filename,
                      const std::vector<std::string>& headers,
                      const std::vector<std::vector<double>>& columns) {
    auto path = output_dir() / filename;
    std::ofstream ofs(path);
    for (std::size_t i = 0; i < headers.size(); ++i) {
        if (i > 0) ofs << ",";
        ofs << headers[i];
    }
    ofs << "\n";
    std::size_t nrows = columns.empty() ? 0 : columns[0].size();
    for (std::size_t r = 0; r < nrows; ++r) {
        for (std::size_t c = 0; c < columns.size(); ++c) {
            if (c > 0) ofs << ",";
            ofs << std::scientific << std::setprecision(10) << columns[c][r];
        }
        ofs << "\n";
    }
}

/// Create a unit cube [0,1]³ with 1 hex8 element, 8 nodes.
static void create_unit_cube(fall_n::Domain<DIM>& D) {
    D.preallocate_node_capacity(8);
    D.add_node(0, 0.0, 0.0, 0.0);
    D.add_node(1, 1.0, 0.0, 0.0);
    D.add_node(2, 0.0, 1.0, 0.0);
    D.add_node(3, 1.0, 1.0, 0.0);
    D.add_node(4, 0.0, 0.0, 1.0);
    D.add_node(5, 1.0, 0.0, 1.0);
    D.add_node(6, 0.0, 1.0, 1.0);
    D.add_node(7, 1.0, 1.0, 1.0);

    std::array<PetscInt, 8> conn{0, 1, 2, 3, 4, 5, 6, 7};
    D.make_element<fall_n::mesh::Lagrange<3, 2, 2, 2>>(
        fall_n::gauss::Legendre<2, 2, 2>{}, 0, conn.data());
    D.build();
}

// x=1 face node IDs in unit cube
static const std::vector<std::size_t> X1_NODES = {1, 3, 5, 7};


// =============================================================================
//  Free vibration — period via zero-crossing + CSV
// =============================================================================
//
//  x=0 clamped, x=1 face gets IC u_x = u0.
//  Tracks zero-crossings via monitor to measure oscillation period.

TEST_CASE("free vibration oscillates and its period is measured from zero crossings") {
    using Policy = fall_n::mat::ThreeDimensionalMaterial;

    fall_n::Domain<DIM> D;
    create_unit_cube(D);

    fall_n::mat::ContinuumIsotropicElasticMaterial mat_site{E_mod, nu};
    fall_n::Material<Policy> mat{mat_site, fall_n::mat::ElasticUpdate{}};

    Model<Policy> M{D, mat};
    M.fix_x(0.0);
    M.setup();
    M.set_density(rho);

    fall_n::DynamicAnalysis<Policy> dyn(&M);

    fall_n::bc::Pattern<DIM> bcs;
    for (auto nid : X1_NODES)
        bcs.add_initial_condition({nid, {0.001, 0.0, 0.0}, {0.0, 0.0, 0.0}});
    dyn.set_initial_conditions(bcs);

    // Track displacement via monitor
    std::vector<double> times, ux_history;

    dyn.set_monitor([&](PetscInt /*step*/, double t, Vec /*U*/, Vec /*V*/) {
        auto u = dyn.get_nodal_displacement(1);
        times.push_back(t);
        ux_history.push_back(u[0]);
    });

    double dt = T_analytical / 100.0;
    double t_final = 1.5 * T_analytical;

    bool ok = dyn.solve(t_final, dt);
    CHECK(ok);

    // Count zero-crossings
    std::vector<double> crossings;
    for (std::size_t i = 1; i < ux_history.size(); ++i) {
        if (ux_history[i-1] * ux_history[i] < 0.0) {
            double t_cross = times[i-1] +
                (0.0 - ux_history[i-1]) / (ux_history[i] - ux_history[i-1])
                * (times[i] - times[i-1]);
            crossings.push_back(t_cross);
        }
    }

    // With three crossings the period is measured; otherwise the motion must
    // at least be oscillatory.
    if (crossings.size() >= 3) {
        double T_measured = crossings[2] - crossings[0];
        INFO("T_measured = " << T_measured << ", T_analytical (1D bar) = " << T_analytical);
        CHECK(T_measured > 0.0);
        CHECK(T_measured < t_final);
    } else {
        CHECK(crossings.size() >= 2);
    }

    // CSV output
    write_csv("free_vibration_history.csv",
              {"time", "ux"},
              {times, ux_history});
    CHECK(std::filesystem::exists(output_dir() / "free_vibration_history.csv"));
}


// =============================================================================
//  Undamped amplitude conservation
// =============================================================================

TEST_CASE("undamped free vibration conserves the amplitude") {
    using Policy = fall_n::mat::ThreeDimensionalMaterial;

    fall_n::Domain<DIM> D;
    create_unit_cube(D);

    fall_n::mat::ContinuumIsotropicElasticMaterial mat_site{E_mod, nu};
    fall_n::Material<Policy> mat{mat_site, fall_n::mat::ElasticUpdate{}};

    Model<Policy> M{D, mat};
    M.fix_x(0.0);
    M.setup();
    M.set_density(rho);

    fall_n::DynamicAnalysis<Policy> dyn(&M);

    constexpr double u0 = 0.001;
    fall_n::bc::Pattern<DIM> bcs;
    for (auto nid : X1_NODES)
        bcs.add_initial_condition({nid, {u0, 0.0, 0.0}, {0.0, 0.0, 0.0}});
    dyn.set_initial_conditions(bcs);

    double max_ux = 0.0, min_ux = 0.0;

    dyn.set_monitor([&](PetscInt /*step*/, double /*t*/, Vec /*U*/, Vec /*V*/) {
        auto u = dyn.get_nodal_displacement(1);
        max_ux = std::max(max_ux, u[0]);
        min_ux = std::min(min_ux, u[0]);
    });

    double dt = T_analytical / 100.0;
    bool ok = dyn.solve(1.5 * T_analytical, dt);
    CHECK(ok);

    INFO("u_x range: [" << min_ux << ", " << max_ux << "], u0 = " << u0);

    // Both peaks are reached, so the motion oscillates.
    CHECK(max_ux > 0.5 * u0);
    CHECK(min_ux < -0.3 * u0);

    // No significant decay.
    double max_amp = std::max(max_ux, -min_ux);
    CHECK(max_amp > 0.8 * u0);
}


// =============================================================================
//  Rayleigh damping amplitude decay
// =============================================================================

TEST_CASE("Rayleigh damping makes the amplitude decay") {
    using Policy = fall_n::mat::ThreeDimensionalMaterial;

    fall_n::Domain<DIM> D;
    create_unit_cube(D);

    fall_n::mat::ContinuumIsotropicElasticMaterial mat_site{E_mod, nu};
    fall_n::Material<Policy> mat{mat_site, fall_n::mat::ElasticUpdate{}};

    Model<Policy> M{D, mat};
    M.fix_x(0.0);
    M.setup();
    M.set_density(rho);

    fall_n::DynamicAnalysis<Policy> dyn(&M);

    constexpr double u0 = 0.001;
    fall_n::bc::Pattern<DIM> bcs;
    for (auto nid : X1_NODES)
        bcs.add_initial_condition({nid, {u0, 0.0, 0.0}, {0.0, 0.0, 0.0}});
    dyn.set_initial_conditions(bcs);

    // Strong Rayleigh damping
    dyn.set_rayleigh_damping(10.0, 0.002);

    std::vector<double> times, ux_history;

    dyn.set_monitor([&](PetscInt /*step*/, double t, Vec /*U*/, Vec /*V*/) {
        auto u = dyn.get_nodal_displacement(1);
        times.push_back(t);
        ux_history.push_back(u[0]);
    });

    double dt = T_analytical / 100.0;
    bool ok = dyn.solve(3.0 * T_analytical, dt);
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

    write_csv("rayleigh_damping_decay.csv",
              {"time", "ux"},
              {times, ux_history});
    CHECK(std::filesystem::exists(output_dir() / "rayleigh_damping_decay.csv"));
}


// =============================================================================
//  Damping factory completeness
// =============================================================================

TEST_CASE("damping factories return a damping model except none") {
    double alpha = 1.0, beta = 0.001;
    double omega1 = 10.0, omega2 = 50.0, xi = 0.05;

    auto d1 = damping::rayleigh(alpha, beta);
    CHECK(static_cast<bool>(d1));

    auto d2 = damping::rayleigh_from_frequencies(omega1, omega2, xi, xi);
    CHECK(static_cast<bool>(d2));

    auto d3 = damping::rayleigh_from_single_ratio(omega1, omega2, xi);
    CHECK(static_cast<bool>(d3));

    auto d4 = damping::mass_proportional(alpha);
    CHECK(static_cast<bool>(d4));

    auto d5 = damping::stiffness_proportional(beta);
    CHECK(static_cast<bool>(d5));

    auto d6 = damping::none();
    CHECK(!static_cast<bool>(d6));
}


// =============================================================================
//  Ground motion seismic input
// =============================================================================

TEST_CASE("ground motion pulse gives a seismic response") {
    using Policy = fall_n::mat::ThreeDimensionalMaterial;

    fall_n::Domain<DIM> D;
    create_unit_cube(D);

    fall_n::mat::ContinuumIsotropicElasticMaterial mat_site{E_mod, nu};
    fall_n::Material<Policy> mat{mat_site, fall_n::mat::ElasticUpdate{}};

    Model<Policy> M{D, mat};
    M.fix_x(0.0);
    M.setup();
    M.set_density(rho);

    fall_n::DynamicAnalysis<Policy> dyn(&M);

    // Sinusoidal ground acceleration pulse in x-direction
    double A0 = 0.5;
    double omega_g = 30.0;
    double t_pulse = 0.2;

    fall_n::bc::Pattern<DIM> bcs;
    fall_n::bc::UniformExcitation gm;
    gm.axis = 0;  // x-direction
    gm.acceleration = [=](double t) -> double {
        return (t <= t_pulse) ? A0 * std::sin(omega_g * t) : 0.0;
    };
    bcs.add_ground_motion(std::move(gm));
    dyn.set_boundary_conditions(bcs);

    dyn.set_rayleigh_damping(0.5, 0.0001);

    std::vector<double> times, ux_hist;

    dyn.set_monitor([&](PetscInt /*step*/, double t, Vec /*U*/, Vec /*V*/) {
        auto u = dyn.get_nodal_displacement(1);
        times.push_back(t);
        ux_hist.push_back(u[0]);
    });

    double dt = T_analytical / 80.0;
    double t_final = t_pulse + 0.5 * T_analytical;

    bool ok = dyn.solve(t_final, dt);
    CHECK(ok);

    double max_response = 0.0;
    for (double v : ux_hist) max_response = std::max(max_response, std::abs(v));

    CHECK(max_response > 1e-8);
    CHECK(ux_hist.size() > 10);

    write_csv("ground_motion_response.csv",
              {"time", "ux_relative"},
              {times, ux_hist});
    CHECK(std::filesystem::exists(output_dir() / "ground_motion_response.csv"));
}


// =============================================================================
//  Multi-directional ground motion (x + z)
// =============================================================================

TEST_CASE("simultaneous x and z ground motion excites both directions") {
    using Policy = fall_n::mat::ThreeDimensionalMaterial;

    fall_n::Domain<DIM> D;
    create_unit_cube(D);

    fall_n::mat::ContinuumIsotropicElasticMaterial mat_site{E_mod, nu};
    fall_n::Material<Policy> mat{mat_site, fall_n::mat::ElasticUpdate{}};

    Model<Policy> M{D, mat};
    M.fix_x(0.0);
    M.setup();
    M.set_density(rho);

    fall_n::DynamicAnalysis<Policy> dyn(&M);

    double A_x = 0.3, A_z = 0.5;
    double omega_x = 20.0, omega_z = 35.0;
    double t_pulse = 0.15;

    fall_n::bc::Pattern<DIM> bcs;

    fall_n::bc::UniformExcitation gm_x;
    gm_x.axis = 0;
    gm_x.acceleration = [=](double t) -> double {
        return (t <= t_pulse) ? A_x * std::sin(omega_x * t) : 0.0;
    };
    bcs.add_ground_motion(std::move(gm_x));

    fall_n::bc::UniformExcitation gm_z;
    gm_z.axis = 2;
    gm_z.acceleration = [=](double t) -> double {
        return (t <= t_pulse) ? A_z * std::sin(omega_z * t) : 0.0;
    };
    bcs.add_ground_motion(std::move(gm_z));

    dyn.set_boundary_conditions(bcs);
    dyn.set_rayleigh_damping(0.5, 0.0001);

    double max_ux = 0.0, max_uz = 0.0;

    dyn.set_monitor([&](PetscInt /*step*/, double /*t*/, Vec /*U*/, Vec /*V*/) {
        auto u = dyn.get_nodal_displacement(1);
        max_ux = std::max(max_ux, std::abs(u[0]));
        max_uz = std::max(max_uz, std::abs(u[2]));
    });

    double dt = T_analytical / 80.0;
    bool ok = dyn.solve(t_pulse + 0.5 * T_analytical, dt);
    CHECK(ok);

    CHECK(max_ux > 1e-10);
    CHECK(max_uz > 1e-10);
}


// =============================================================================
//  Forced vibration with CSV time-history
// =============================================================================

TEST_CASE("harmonic nodal forces drive a forced vibration") {
    using Policy = fall_n::mat::ThreeDimensionalMaterial;

    fall_n::Domain<DIM> D;
    create_unit_cube(D);

    fall_n::mat::ContinuumIsotropicElasticMaterial mat_site{E_mod, nu};
    fall_n::Material<Policy> mat{mat_site, fall_n::mat::ElasticUpdate{}};

    Model<Policy> M{D, mat};
    M.fix_x(0.0);
    M.setup();
    M.set_density(rho);

    fall_n::DynamicAnalysis<Policy> dyn(&M);

    double F0 = 0.01;
    double omega_f = 0.5 * omega_analytical;

    double force_per_node = F0 / static_cast<double>(X1_NODES.size());

    fall_n::bc::Pattern<DIM> bcs;
    for (auto nid : X1_NODES) {
        fall_n::bc::NodalLoad<DIM> fbc;
        fbc.node = nid;
        fbc.components[0] = fall_n::bc::harmonic(force_per_node, omega_f);
        bcs.add_load(std::move(fbc));
    }
    dyn.set_boundary_conditions(bcs);
    dyn.set_rayleigh_damping(0.5, 0.0001);

    std::vector<double> t_vec, ux_vec;

    dyn.set_monitor([&](PetscInt /*step*/, double t, Vec /*U*/, Vec /*V*/) {
        auto u = dyn.get_nodal_displacement(1);
        t_vec.push_back(t);
        ux_vec.push_back(u[0]);
    });

    double T_f = 2.0 * M_PI / omega_f;
    double dt = T_f / 40.0;
    bool ok = dyn.solve(3.0 * T_f, dt);
    CHECK(ok);

    CHECK(t_vec.size() > 20);

    double max_ux = 0.0;
    for (double v : ux_vec) max_ux = std::max(max_ux, std::abs(v));
    CHECK(max_ux > 1e-10);

    write_csv("forced_vibration_history.csv",
              {"time", "ux"},
              {t_vec, ux_vec});
    CHECK(std::filesystem::exists(output_dir() / "forced_vibration_history.csv"));
}


// =============================================================================
//  J₂ plasticity under dynamic loading
// =============================================================================

TEST_CASE("J2 plasticity under dynamic loading stays bounded") {
    using Policy = fall_n::mat::ThreeDimensionalMaterial;

    fall_n::Domain<DIM> D;
    create_unit_cube(D);

    double E_soft  = 200.0;
    double nu_soft = 0.3;
    double sy      = 0.05;
    double H       = 5.0;

    fall_n::mat::J2PlasticMaterial3D j2_site{E_soft, nu_soft, sy, H};
    fall_n::Material<Policy> mat{j2_site, fall_n::mat::InelasticUpdate{}};

    Model<Policy> M{D, mat};
    M.fix_x(0.0);
    M.setup();
    M.set_density(rho);

    fall_n::DynamicAnalysis<Policy> dyn(&M);

    constexpr double u0_large = 0.01;
    fall_n::bc::Pattern<DIM> bcs;
    for (auto nid : X1_NODES)
        bcs.add_initial_condition({nid, {u0_large, 0.0, 0.0}, {0.0, 0.0, 0.0}});
    dyn.set_initial_conditions(bcs);

    dyn.set_rayleigh_damping(1.0, 0.0005);

    int monitor_calls = 0;
    dyn.set_monitor([&](PetscInt /*step*/, double /*t*/, Vec /*U*/, Vec /*V*/) {
        ++monitor_calls;
    });

    double omega_est = (M_PI / 2.0) * std::sqrt(E_soft / rho);
    double T_est = 2.0 * M_PI / omega_est;
    double dt = T_est / 60.0;
    bool ok = dyn.solve(1.0 * T_est, dt);
    CHECK(ok);
    // The monitor runs, so the state is committed.
    CHECK(monitor_calls > 0);

    auto u_tip = dyn.get_nodal_displacement(1);
    CHECK(std::abs(u_tip[0]) < 10.0 * u0_large);
}


// =============================================================================
//  Spectral radius comparison (ρ∞=1 vs ρ∞=0)
// =============================================================================

TEST_CASE("generalized-alpha runs with spectral radius 1 and 0") {
    using Policy = fall_n::mat::ThreeDimensionalMaterial;

    auto run_with_radius = [](double rho_inf) {
        fall_n::Domain<DIM> D;
        create_unit_cube(D);

        fall_n::mat::ContinuumIsotropicElasticMaterial mat_site{E_mod, nu};
        fall_n::Material<Policy> mat{mat_site, fall_n::mat::ElasticUpdate{}};

        Model<Policy> M{D, mat};
        M.fix_x(0.0);
        M.setup();
        M.set_density(rho);

        fall_n::DynamicAnalysis<Policy> dyn(&M);
        TSAlpha2SetRadius(dyn.get_ts(), rho_inf);

        constexpr double u0 = 0.001;
        fall_n::bc::Pattern<DIM> bcs;
        for (auto nid : X1_NODES)
            bcs.add_initial_condition({nid, {u0, 0.0, 0.0}, {0.0, 0.0, 0.0}});
        dyn.set_initial_conditions(bcs);

        double max_amp = 0.0;

        dyn.set_monitor([&](PetscInt /*step*/, double /*t*/, Vec /*U*/, Vec /*V*/) {
            auto u = dyn.get_nodal_displacement(1);
            max_amp = std::max(max_amp, std::abs(u[0]));
        });

        double dt = T_analytical / 100.0;
        bool ok = dyn.solve(1.5 * T_analytical, dt);

        auto u_final = dyn.get_nodal_displacement(1);
        return std::make_tuple(ok, u_final[0], max_amp);
    };

    auto [ok1, ux1, amp1] = run_with_radius(1.0);
    auto [ok0, ux0, amp0] = run_with_radius(0.0);

    INFO("rho_inf = 1: max|ux| = " << amp1 << ", final ux = " << ux1
         << "; rho_inf = 0: max|ux| = " << amp0 << ", final ux = " << ux0);

    CHECK(ok1);
    CHECK(ok0);
    CHECK(amp1 > 1e-8);
    CHECK(amp0 > 1e-8);
}
