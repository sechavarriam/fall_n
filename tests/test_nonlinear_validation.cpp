// Validation of the nonlinear analysis pipeline on a small hex27 cube: kinematics, hyperelasticity, J2 plasticity and bisection.
//
// Catches errors in:
//   - material tangent consistency (SVK, Neo-Hookean)
//   - kinematic formulations (TotalLagrangian, UpdatedLagrangian)
//   - Newton-Raphson convergence (solve, solve_incremental)
//   - automatic bisection in solve_incremental
//   - plasticity integration (J2 von Mises, isotropic hardening)
//
// MESH:
//   tests/validation_cube.msh — 2×2×2 = 8 hex27 Lagrangian elements,
//   125 nodes, unit cube [0,1]³. Physical groups:
//     "domain" (tag 13) — 8 hex27 volume elements
//     "Fixed"  (tag 14) — 4 quad9 faces at z=0
//     "Loaded" (tag 15) — 4 quad9 faces at z=1
//
// BOUNDARY CONDITIONS:
//   - z = 0 face: clamped (all DOFs fixed)
//   - z = 1 face: uniaxial traction in z
//
// For a unit cube with face area A = 1 and height L = 1 the 1D bar gives
//   σ_z = t_z,  ε_z = σ_z / E,  δ_z = t_z / E.
// The clamped face constrains the Poisson expansion, so the 1D formula
// only serves as a sanity check.
//
// The test cases run in file order and share results: the reference
// solution of the first case and the large-load displacements used by the
// final cross-check. Each case sets the direct LU solver options first.

#include <cmath>
#include <vector>
#include <array>
#include <string>

#include <petsc.h>

#include "doctest.h"

// ── Project headers ──────────────────────────────────────────────────────────

#include "header_files.hh"                        // Domain, Model, etc.
#include "src/continuum/HyperelasticRelation.hh"  // SVKRelation, NeoHookeanRelation

// =============================================================================
//  Constants
// =============================================================================

static constexpr std::size_t DIM  = 3;
static constexpr std::size_t NDOF = DIM;  // 3 translational DOFs per node

// Material properties (steel-like)
static constexpr double E_mod      = 200.0;   // Young's modulus
static constexpr double nu         = 0.3;     // Poisson's ratio
static constexpr double sigma_y    = 0.250;   // Initial yield stress (J2)
static constexpr double H_hard     = 10.0;    // Isotropic hardening modulus

#ifdef FALL_N_SOURCE_DIR
static const std::string MESH_FILE =
    std::string(FALL_N_SOURCE_DIR) + "/tests/validation_cube.msh";
#else
static const std::string MESH_FILE = "./tests/validation_cube.msh";
#endif

// Cube dimensions
static constexpr double L_cube = 1.0;   // cube side length
static constexpr double A_face = L_cube * L_cube;  // loaded face area

// Load levels
//   small_load: linearization comparisons. The strain ε < 0.5% keeps the
//               O(ε) linearization error between TL and SmallStrain below ~1%.
//   large_load: finite-deformation cases.
static constexpr double small_load = 0.5;
static constexpr double large_load = 50.0;

// =============================================================================
//  Helpers
// =============================================================================

/// Direct LU solver and SNES settings used by every case.
///   -ksp_type preonly           → skip iterative KSP, use direct factorisation
///   -pc_type lu                 → LU factorisation
///   -snes_rtol 1e-8             → relative residual tolerance for SNES
///   -snes_atol 1e-10            → absolute residual tolerance
///   -snes_max_it 50             → max Newton iterations per solve
///   -snes_converged_reason      → print convergence reason
///   -snes_linesearch_type basic → full Newton step (no line search scaling)
static void set_direct_solver_options() {
    PetscOptionsSetValue(nullptr, "-ksp_type",          "preonly");
    PetscOptionsSetValue(nullptr, "-pc_type",           "lu");
    PetscOptionsSetValue(nullptr, "-snes_rtol",         "1e-8");
    PetscOptionsSetValue(nullptr, "-snes_atol",         "1e-10");
    PetscOptionsSetValue(nullptr, "-snes_max_it",       "50");
    PetscOptionsSetValue(nullptr, "-snes_converged_reason", nullptr);
    PetscOptionsSetValue(nullptr, "-snes_linesearch_type",  "basic");
}

/// Extract the full solution vector from a model into a std::vector.
static std::vector<double> extract_solution(auto& M) {
    const PetscScalar* arr;
    PetscInt n;
    VecGetLocalSize(M.state_vector(), &n);
    VecGetArrayRead(M.state_vector(), &arr);
    std::vector<double> sol(arr, arr + n);
    VecRestoreArrayRead(M.state_vector(), &arr);
    return sol;
}

/// Maximum z-displacement (every 3rd DOF starting at index 2).
static double max_z_displacement(auto& M) {
    const PetscScalar* arr;
    PetscInt n;
    VecGetLocalSize(M.state_vector(), &n);
    VecGetArrayRead(M.state_vector(), &arr);
    double max_uz = 0.0;
    for (PetscInt i = 2; i < n; i += static_cast<PetscInt>(DIM))
        max_uz = std::max(max_uz, std::abs(arr[i]));
    VecRestoreArrayRead(M.state_vector(), &arr);
    return max_uz;
}

/// L∞ relative error between two solution vectors:
///   err = max_i |a[i] - b[i]| / max_i |b[i]|
/// If the reference b is zero everywhere, returns the absolute error.
static double linf_relative_error(const std::vector<double>& a,
                                  const std::vector<double>& b) {
    REQUIRE(a.size() == b.size());
    double max_diff = 0.0;
    double max_ref  = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(a[i] - b[i]));
        max_ref  = std::max(max_ref,  std::abs(b[i]));
    }
    return (max_ref > 1e-30) ? (max_diff / max_ref) : max_diff;
}

/// Apply a uniform z-traction tz = total_force / A_face on the z=1 face.
/// create_boundary_from_plane finds the nodes on z=L_cube and the traction is
/// distributed by consistent surface integration (quad9). The guard avoids
/// creating the boundary twice on the same Domain.
template <typename ModelT>
static void apply_z_traction(ModelT& M, double total_force) {
    double tz = total_force / A_face;  // uniform traction
    auto& D = M.get_domain();
    if (!D.has_faces("Load_z1")) {
        D.create_boundary_from_plane("Load_z1", 2, L_cube);  // axis=2 (z), coord=L
    }
    M.apply_surface_traction("Load_z1", 0.0, 0.0, tz);
}


// =============================================================================
//  SmallStrain + linear elastic reference
// =============================================================================
//
// A unit cube clamped at z=0 with uniaxial tension at z=1. Every nonlinear
// formulation must recover this solution under infinitesimal load. Newton
// converges in one iteration on this linear problem. The FE solution includes
// Poisson coupling at the clamped face, so the displacement is not exactly
// FL/(EA); only convergence, the mesh size and a positive finite displacement
// are checked. The solution vector is the reference for the next cases.
// -----------------------------------------------------------------------------

static std::vector<double> ref_solution;  // SmallStrain reference

TEST_CASE("small-strain linear elastic reference") {
    set_direct_solver_options();

    fall_n::Domain<DIM> D;
    fall_n::mesh::msh::GmshDomainBuilder builder(MESH_FILE, D);

    fall_n::mat::ContinuumIsotropicElasticMaterial mat_inst{E_mod, nu};
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{mat_inst, fall_n::mat::ElasticUpdate{}};

    Model<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::SmallStrain, NDOF> M{D, mat};
    M.fix_z(0.0);   // clamp z=0 face
    M.setup();
    apply_z_traction(M, small_load);   // small load: well within linear regime

    // SNES rather than LinearAnalysis validates the nonlinear pipeline on a
    // linear problem.
    fall_n::NonlinearAnalysis<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::SmallStrain> nl{&M};
    bool converged = nl.solve();

    REQUIRE(converged);
    // At most 2 iterations on a linear problem
    CHECK(nl.num_iterations() <= 2);

    // 8 hex27 elements and 125 nodes loaded from Gmsh
    CHECK(D.num_cells() == 8);
    CHECK(D.num_nodes()   == 125);

    double max_uz = max_z_displacement(M);
    INFO("max |uz| = " << max_uz << ", 1D bar estimate = "
         << small_load * L_cube / (E_mod * A_face));

    // Positive (tension) and finite
    CHECK(max_uz > 0.0);
    CHECK(std::isfinite(max_uz));

    ref_solution = extract_solution(M);
}


// =============================================================================
//  Strain and stress at the Gauss points of the reference case
// =============================================================================
//
// For uniaxial z tension every Gauss point should have approximately
//   ε₃₃ ≈ σ₃₃/E = small_load / E_mod      (axial)
//   ε₁₁ ≈ ε₂₂ ≈ -ν · ε₃₃                  (Poisson)
//   γ₂₃ ≈ γ₁₃ ≈ γ₁₂ ≈ 0                    (no shear)
//   σ₃₃ ≈ small_load (traction = stress for uniform loading)
// The clamped face at z=0 causes deviations, so the averages over all Gauss
// points are checked (the interior points dominate).
// -----------------------------------------------------------------------------

TEST_CASE("Gauss point strains and stresses of the reference case") {
    set_direct_solver_options();

    fall_n::Domain<DIM> D;
    fall_n::mesh::msh::GmshDomainBuilder builder(MESH_FILE, D);
    fall_n::mat::ContinuumIsotropicElasticMaterial mat_inst{E_mod, nu};
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{mat_inst, fall_n::mat::ElasticUpdate{}};
    Model<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::SmallStrain, NDOF> M{D, mat};
    M.fix_z(0.0);
    M.setup();
    apply_z_traction(M, small_load);

    fall_n::NonlinearAnalysis<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::SmallStrain> nl{&M};
    nl.solve();

    // update_elements_state is called inside solve; call again for safety
    M.update_elements_state();

    // Expected values for uniaxial tension (away from clamped face)
    double eps_zz_expect = small_load / E_mod;
    double sig_zz_expect = small_load;

    // Collect strains from all Gauss points
    double sum_e33 = 0;
    double sum_g23 = 0, sum_g13 = 0, sum_g12 = 0;
    double sum_s33 = 0;
    int n_gp = 0;

    for (const auto& elem : M.elements()) {
        for (const auto& mp : elem.material_points()) {
            const auto& state = mp.current_state();
            sum_e33 += state[2];
            sum_g23 += state[3];
            sum_g13 += state[4];
            sum_g12 += state[5];

            auto stress = mp.compute_response(state);
            sum_s33 += stress[2];
            ++n_gp;
        }
    }

    double avg_e33 = sum_e33 / n_gp;
    double avg_g23 = sum_g23 / n_gp;
    double avg_g13 = sum_g13 / n_gp;
    double avg_g12 = sum_g12 / n_gp;
    double avg_s33 = sum_s33 / n_gp;

    // Average ε₃₃ within 10% of the analytical value
    double e33_rel = std::abs(avg_e33 - eps_zz_expect) / std::abs(eps_zz_expect);
    CHECK(e33_rel < 0.10);

    // Shear strains negligible against the axial strain
    double max_shear = std::max({std::abs(avg_g23), std::abs(avg_g13), std::abs(avg_g12)});
    CHECK(max_shear < 0.1 * std::abs(avg_e33));

    // Average σ₃₃ within 10% of the applied traction
    double s33_rel = std::abs(avg_s33 - sig_zz_expect) / std::abs(sig_zz_expect);
    CHECK(s33_rel < 0.10);
}


// =============================================================================
//  TL + SVK (small load) ≈ SmallStrain
// =============================================================================
//
// For infinitesimal deformation the Green-Lagrange strain reduces to the
// infinitesimal strain and the SVK law S = λ·tr(E)·I + 2μ·E reduces to the
// linear elastic law, so TL+SVK must match the SmallStrain solution for a
// small enough load.
// -----------------------------------------------------------------------------

TEST_CASE("total-Lagrangian SVK matches small strain for a small load") {
    set_direct_solver_options();

    fall_n::Domain<DIM> D;
    fall_n::mesh::msh::GmshDomainBuilder builder(MESH_FILE, D);

    auto svk = fall_n::mat::SaintVenantKirchhoff<3>::from_E_nu(E_mod, nu);
    fall_n::mat::MaterialInstance<fall_n::mat::SVKRelation<3>> inst{svk};
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{inst, fall_n::mat::ElasticUpdate{}};

    Model<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::TotalLagrangian, NDOF> M{D, mat};
    M.fix_z(0.0);
    M.setup();
    apply_z_traction(M, small_load);  // same load as the reference

    fall_n::NonlinearAnalysis<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::TotalLagrangian> nl{&M};
    bool converged = nl.solve();

    REQUIRE(converged);

    auto sol = extract_solution(M);
    double rel_err = linf_relative_error(sol, ref_solution);
    // At ε ≈ small_load/E = 0.25%, the O(ε) linearization error is ~0.3%.
    CHECK(rel_err < 1e-2);
}


// =============================================================================
//  TL + Neo-Hookean (small load) ≈ SmallStrain
// =============================================================================
//
// Same linearization argument. The Neo-Hookean stored energy
//   W(C) = μ/2·(tr C − 3) − μ·ln J + λ/2·(ln J)²
// has the linearized tangent of the isotropic elastic law. This checks the
// basic linearization of the Neo-Hookean stress S and tangent C.
// -----------------------------------------------------------------------------

TEST_CASE("total-Lagrangian Neo-Hookean matches small strain for a small load") {
    set_direct_solver_options();

    fall_n::Domain<DIM> D;
    fall_n::mesh::msh::GmshDomainBuilder builder(MESH_FILE, D);

    auto nh = fall_n::mat::CompressibleNeoHookean<3>::from_E_nu(E_mod, nu);
    fall_n::mat::MaterialInstance<fall_n::mat::NeoHookeanRelation<3>> inst{nh};
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{inst, fall_n::mat::ElasticUpdate{}};

    Model<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::TotalLagrangian, NDOF> M{D, mat};
    M.fix_z(0.0);
    M.setup();
    apply_z_traction(M, small_load);

    fall_n::NonlinearAnalysis<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::TotalLagrangian> nl{&M};
    bool converged = nl.solve();

    REQUIRE(converged);

    auto sol = extract_solution(M);
    double rel_err = linf_relative_error(sol, ref_solution);
    // At ε ≈ small_load/E = 0.25%, the O(ε) linearization error is ~0.2%.
    CHECK(rel_err < 1e-2);
}


// =============================================================================
//  UL + SVK = TL + SVK
// =============================================================================
//
// The updated- and total-Lagrangian formulations are equivalent for any
// hyperelastic material: for the same motion they assemble the same internal
// force and tangent, the updated form from sigma with spatial gradients and the
// total form from S with material gradients, so the solutions agree to machine
// precision.
// -----------------------------------------------------------------------------

TEST_CASE("updated-Lagrangian SVK equals total-Lagrangian SVK") {
    set_direct_solver_options();

    // TL reference
    std::vector<double> tl_sol;
    {
        fall_n::Domain<DIM> D;
        fall_n::mesh::msh::GmshDomainBuilder builder(MESH_FILE, D);

        auto svk = fall_n::mat::SaintVenantKirchhoff<3>::from_E_nu(E_mod, nu);
        fall_n::mat::MaterialInstance<fall_n::mat::SVKRelation<3>> inst{svk};
        fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{inst, fall_n::mat::ElasticUpdate{}};

        Model<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::TotalLagrangian, NDOF> M{D, mat};
        M.fix_z(0.0);
        M.setup();
        apply_z_traction(M, small_load);

        fall_n::NonlinearAnalysis<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::TotalLagrangian> nl{&M};
        nl.solve();
        tl_sol = extract_solution(M);
    }

    // UL solution
    std::vector<double> ul_sol;
    {
        fall_n::Domain<DIM> D;
        fall_n::mesh::msh::GmshDomainBuilder builder(MESH_FILE, D);

        auto svk = fall_n::mat::SaintVenantKirchhoff<3>::from_E_nu(E_mod, nu);
        fall_n::mat::MaterialInstance<fall_n::mat::SVKRelation<3>> inst{svk};
        fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{inst, fall_n::mat::ElasticUpdate{}};

        Model<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::UpdatedLagrangian, NDOF> M{D, mat};
        M.fix_z(0.0);
        M.setup();
        apply_z_traction(M, small_load);

        fall_n::NonlinearAnalysis<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::UpdatedLagrangian> nl{&M};
        nl.solve();

        REQUIRE(nl.converged_reason() > 0);
        ul_sol = extract_solution(M);
    }

    double rel_err = linf_relative_error(ul_sol, tl_sol);
    CHECK(rel_err < 1e-8);
}


// =============================================================================
//  UL + NH = TL + NH
// =============================================================================
//
// Same as the SVK case for Neo-Hookean. A bug confined to the Neo-Hookean
// pathway (e.g. a wrong C→C⁻¹ conversion) is caught here and not there.
// -----------------------------------------------------------------------------

TEST_CASE("updated-Lagrangian Neo-Hookean equals total-Lagrangian Neo-Hookean") {
    set_direct_solver_options();

    // TL reference
    std::vector<double> tl_sol;
    {
        fall_n::Domain<DIM> D;
        fall_n::mesh::msh::GmshDomainBuilder builder(MESH_FILE, D);

        auto nh = fall_n::mat::CompressibleNeoHookean<3>::from_E_nu(E_mod, nu);
        fall_n::mat::MaterialInstance<fall_n::mat::NeoHookeanRelation<3>> inst{nh};
        fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{inst, fall_n::mat::ElasticUpdate{}};

        Model<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::TotalLagrangian, NDOF> M{D, mat};
        M.fix_z(0.0);
        M.setup();
        apply_z_traction(M, small_load);

        fall_n::NonlinearAnalysis<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::TotalLagrangian> nl{&M};
        nl.solve();
        tl_sol = extract_solution(M);
    }

    // UL solution
    std::vector<double> ul_sol;
    {
        fall_n::Domain<DIM> D;
        fall_n::mesh::msh::GmshDomainBuilder builder(MESH_FILE, D);

        auto nh = fall_n::mat::CompressibleNeoHookean<3>::from_E_nu(E_mod, nu);
        fall_n::mat::MaterialInstance<fall_n::mat::NeoHookeanRelation<3>> inst{nh};
        fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{inst, fall_n::mat::ElasticUpdate{}};

        Model<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::UpdatedLagrangian, NDOF> M{D, mat};
        M.fix_z(0.0);
        M.setup();
        apply_z_traction(M, small_load);

        fall_n::NonlinearAnalysis<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::UpdatedLagrangian> nl{&M};
        nl.solve();

        REQUIRE(nl.converged_reason() > 0);
        ul_sol = extract_solution(M);
    }

    double rel_err = linf_relative_error(ul_sol, tl_sol);
    CHECK(rel_err < 1e-8);
}


// =============================================================================
//  TL + SVK incremental, large load
// =============================================================================
//
// A large load in 5 increments. The Green-Lagrange strain is O(1), so
// geometric nonlinearity is significant. All steps must converge (possibly
// with bisection) and the displacement must be positive and finite.
// -----------------------------------------------------------------------------

static double svk_large_uz = 0.0;   // used by the cross-check case

TEST_CASE("total-Lagrangian SVK converges incrementally under a large load") {
    set_direct_solver_options();

    fall_n::Domain<DIM> D;
    fall_n::mesh::msh::GmshDomainBuilder builder(MESH_FILE, D);

    auto svk = fall_n::mat::SaintVenantKirchhoff<3>::from_E_nu(E_mod, nu);
    fall_n::mat::MaterialInstance<fall_n::mat::SVKRelation<3>> inst{svk};
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{inst, fall_n::mat::ElasticUpdate{}};

    Model<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::TotalLagrangian, NDOF> M{D, mat};
    M.fix_z(0.0);
    M.setup();
    apply_z_traction(M, large_load);  // large load for finite deformation

    fall_n::NonlinearAnalysis<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::TotalLagrangian> nl{&M};
    bool ok = nl.solve_incremental(5);  // 5 steps, auto-bisection

    REQUIRE(ok);

    svk_large_uz = max_z_displacement(M);
    CHECK(svk_large_uz > 0.0);
    CHECK(std::isfinite(svk_large_uz));
}


// =============================================================================
//  TL + Neo-Hookean incremental, large load
// =============================================================================
//
// Neo-Hookean divergence is a common failure mode. On this small mesh, with
// moderate load and enough load steps, it converges. Ten load steps (twice
// as many as SVK) because the NH tangent varies more rapidly at large
// strain; automatic bisection is the safety net. NH enforces J > 0 through
// the ln(J) term and is softer than SVK in tension at large strain.
// -----------------------------------------------------------------------------

static double nh_large_uz = 0.0;   // used by the cross-check case

TEST_CASE("total-Lagrangian Neo-Hookean converges incrementally under a large load") {
    set_direct_solver_options();

    fall_n::Domain<DIM> D;
    fall_n::mesh::msh::GmshDomainBuilder builder(MESH_FILE, D);

    auto nh = fall_n::mat::CompressibleNeoHookean<3>::from_E_nu(E_mod, nu);
    fall_n::mat::MaterialInstance<fall_n::mat::NeoHookeanRelation<3>> inst{nh};
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{inst, fall_n::mat::ElasticUpdate{}};

    Model<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::TotalLagrangian, NDOF> M{D, mat};
    M.fix_z(0.0);
    M.setup();
    apply_z_traction(M, large_load);

    fall_n::NonlinearAnalysis<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::TotalLagrangian> nl{&M};
    bool ok = nl.solve_incremental(10, 4);  // 10 steps, 4 bisection levels

    REQUIRE(ok);

    nh_large_uz = max_z_displacement(M);
    CHECK(nh_large_uz > 0.0);
    CHECK(std::isfinite(nh_large_uz));
}


// =============================================================================
//  J2 plasticity, incremental, beyond yield
// =============================================================================
//
// SmallStrain + J2 von Mises plasticity with isotropic hardening:
//   σ_yield = 0.250 on A = 1  → F_yield = 0.25
//   Applied: F = 5.0  → ~20× yield → deep plastic regime
// The triaxial constraint at the clamped face lowers the effective von Mises
// stress there, but away from it the stress is well above yield. The plastic
// displacement must exceed the elastic one at the same load (plasticity
// reduces the effective tangent modulus).
// -----------------------------------------------------------------------------

static double j2_uz = 0.0;

TEST_CASE("J2 plasticity deforms more than the elastic solution") {
    set_direct_solver_options();

    double load = 5.0;

    // Plastic solution (20 increments)
    {
        fall_n::Domain<DIM> D;
        fall_n::mesh::msh::GmshDomainBuilder builder(MESH_FILE, D);

        fall_n::mat::J2PlasticMaterial3D j2_inst{E_mod, nu, sigma_y, H_hard};
        fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{j2_inst, fall_n::mat::InelasticUpdate{}};

        Model<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::SmallStrain, NDOF> M{D, mat};
        M.fix_z(0.0);
        M.setup();
        apply_z_traction(M, load);

        fall_n::NonlinearAnalysis<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::SmallStrain> nl{&M};
        bool ok = nl.solve_incremental(20, 4);

        REQUIRE(ok);

        j2_uz = max_z_displacement(M);
        CHECK(std::isfinite(j2_uz));
    }

    // Elastic reference at the same load
    double elastic_uz;
    {
        fall_n::Domain<DIM> D;
        fall_n::mesh::msh::GmshDomainBuilder builder(MESH_FILE, D);

        fall_n::mat::ContinuumIsotropicElasticMaterial mat_inst{E_mod, nu};
        fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{mat_inst, fall_n::mat::ElasticUpdate{}};

        Model<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::SmallStrain, NDOF> M{D, mat};
        M.fix_z(0.0);
        M.setup();
        apply_z_traction(M, load);

        fall_n::NonlinearAnalysis<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::SmallStrain> nl{&M};
        nl.solve();

        elastic_uz = max_z_displacement(M);
    }

    INFO("plastic |uz| = " << j2_uz << ", elastic |uz| = " << elastic_uz);

    // The material softens beyond yield.
    CHECK(j2_uz > elastic_uz);
}


// =============================================================================
//  Bisection recovers a diverging step
// =============================================================================
//
// A very large load in just 2 steps (λ₁ = 0.5, λ₂ = 1.0). If a step
// diverges, bisection splits it into sub-steps until convergence, here with
// up to 5 bisection levels.
// -----------------------------------------------------------------------------

TEST_CASE("bisection recovers a large total-Lagrangian SVK step") {
    set_direct_solver_options();

    fall_n::Domain<DIM> D;
    fall_n::mesh::msh::GmshDomainBuilder builder(MESH_FILE, D);

    auto svk = fall_n::mat::SaintVenantKirchhoff<3>::from_E_nu(E_mod, nu);
    fall_n::mat::MaterialInstance<fall_n::mat::SVKRelation<3>> inst{svk};
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{inst, fall_n::mat::ElasticUpdate{}};

    Model<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::TotalLagrangian, NDOF> M{D, mat};
    M.fix_z(0.0);
    M.setup();
    apply_z_traction(M, 100.0);  // very large load

    fall_n::NonlinearAnalysis<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::TotalLagrangian> nl{&M};
    // Only 2 steps → Δλ = 0.5 each → likely needs bisection
    bool ok = nl.solve_incremental(2, 5);  // 5 bisection levels

    REQUIRE(ok);

    double max_uz = max_z_displacement(M);
    CHECK(max_uz > 0.0);
    CHECK(std::isfinite(max_uz));
}


// =============================================================================
//  Physical consistency across material models
// =============================================================================
//
// Under the same large tensile load SVK and NH have different stored-energy
// functions and must give different displacements; identical results would
// point to both falling through to the linear pathway. Both displacements
// must be positive and finite. Uses the values stored by the incremental
// SVK and NH cases.
// -----------------------------------------------------------------------------

TEST_CASE("SVK and Neo-Hookean differ at large strain") {
    double rel_diff = std::abs(svk_large_uz - nh_large_uz)
                    / std::max(svk_large_uz, nh_large_uz);
    INFO("SVK |uz| = " << svk_large_uz << ", NH |uz| = " << nh_large_uz
         << ", |SVK - NH| / max = " << rel_diff);
    CHECK(rel_diff > 1e-4);

    // Both positive and finite
    CHECK(svk_large_uz > 0.0);
    CHECK(std::isfinite(svk_large_uz));
    CHECK(nh_large_uz > 0.0);
    CHECK(std::isfinite(nh_large_uz));
}
