// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// End-to-end test of a 3D patch with J2 plasticity: Newton solve, step records, commit/revert and RAII.
//
// The mesh is read from tests/validation_cube.msh in the source tree.

#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>
#include <array>
#include <algorithm>
#include <cstddef>
#include <ios>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/msh/DomainBuilder.hh>

// ── Constants ────────────────────────────────────────────────────────────────

static constexpr std::size_t dim = 3;

static constexpr double E_mod = 200.0;
static constexpr double nu = 0.3;
static constexpr double sigma_y = 0.250;
static constexpr double H_hard = 10.0;

static const std::string mesh_file =
#ifdef FALL_N_SOURCE_DIR
    std::string(FALL_N_SOURCE_DIR) + "/tests/validation_cube.msh";
#else
    "tests/validation_cube.msh";
#endif

static constexpr double L_cube = 1.0;
static constexpr double A_face = L_cube * L_cube;

// ── Load-displacement record ─────────────────────────────────────────────────

struct LoadPoint {
    int step;
    double lambda;
    double max_uz;
};

template <typename ModelType>
static double max_z_displacement(const ModelType& M)
{
    const PetscScalar* arr;
    PetscInt n;
    VecGetLocalSize(M.displacement(), &n);
    VecGetArrayRead(M.displacement(), &arr);
    double max_uz = 0.0;
    for (PetscInt i = 2; i < n; i += static_cast<PetscInt>(dim))
        max_uz = std::max(max_uz, std::abs(arr[i]));
    VecRestoreArrayRead(M.displacement(), &arr);
    return max_uz;
}

template <typename ModelType>
static void apply_z_traction(ModelType& M, double total_force)
{
    double tz = total_force / A_face;
    auto& D = M.domain();
    if (!D.has_faces("Load_z1")) {
        D.add_plane_faces("Load_z1", 2, L_cube);
    }
    M.apply_surface_traction("Load_z1", 0.0, 0.0, tz);
}

// ── Incremental runs shared by several test cases ────────────────────────────

struct CurveRun {
    bool ok = false;
    double final_uz = 0.0;
    std::vector<LoadPoint> curve;
};

// Elastic reference: 20 load steps up to a total load of 1.
static CurveRun run_elastic_reference()
{
    using Space = fall_n::mat::Solid3D;

    fall_n::Domain<dim> D;
    fall_n::mesh::msh::DomainBuilder builder(mesh_file, D);

    fall_n::mat::ElasticMaterial3D elastic_site{E_mod, nu};
    fall_n::Material<Space> mat{elastic_site, fall_n::mat::ElasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<Space, fall_n::kin::SmallStrain>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
    M.setup();

    double total_load = 1.0;
    apply_z_traction(M, total_load);

    fall_n::NonlinearAnalysis nl{M};

    CurveRun run;
    nl.set_step_callback([&](int step, double lambda, const auto& model) {
        double uz = max_z_displacement(model);
        run.curve.push_back({step, lambda, uz});
    });

    run.ok = nl.solve_incremental({.count = 20});
    run.final_uz = max_z_displacement(M);
    return run;
}

// J2 plasticity: 20 load steps with up to 4 bisection levels, same load.
static CurveRun run_j2_incremental()
{
    using Space = fall_n::mat::Solid3D;

    fall_n::Domain<dim> D;
    fall_n::mesh::msh::DomainBuilder builder(mesh_file, D);

    fall_n::mat::J2Material3D j2_site{{.E = E_mod, .nu = nu, .sigma_y = sigma_y, .H = H_hard}};
    fall_n::Material<Space> mat{j2_site, fall_n::mat::InelasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<Space, fall_n::kin::SmallStrain>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
    M.setup();

    double total_load = 1.0;
    apply_z_traction(M, total_load);

    fall_n::NonlinearAnalysis nl{M};

    CurveRun run;
    nl.set_step_callback([&](int step, double lambda, const auto& model) {
        double uz = max_z_displacement(model);
        run.curve.push_back({step, lambda, uz});
    });

    run.ok = nl.solve_incremental({.count = 20, .max_bisections = 4});
    run.final_uz = max_z_displacement(M);
    return run;
}

static const CurveRun& elastic_run()
{
    static const CurveRun run = run_elastic_reference();
    return run;
}

static const CurveRun& plastic_run()
{
    static const CurveRun run = run_j2_incremental();
    return run;
}

// =============================================================================
//  Elastic reference, linear load-displacement
// =============================================================================

TEST_CASE("elastic reference response is linear")
{
    const auto& elastic = elastic_run();
    const auto& elastic_curve = elastic.curve;

    CHECK(elastic.ok);
    CHECK(elastic.final_uz > 0.0);
    // 20 step records captured
    CHECK(elastic_curve.size() == 20);

    // Linearity: u/λ stays constant
    if (elastic_curve.size() >= 2) {
        double ratio_first = elastic_curve[0].max_uz / elastic_curve[0].lambda;
        double ratio_last = elastic_curve.back().max_uz / elastic_curve.back().lambda;
        double rel_diff = std::abs(ratio_last - ratio_first) / ratio_first;
        CHECK(rel_diff < 0.01);
    }
}

// =============================================================================
//  J₂ plasticity, incremental solve with per-step recording
// =============================================================================

TEST_CASE("J2 plasticity incremental solve softens the response")
{
    const auto& plastic = plastic_run();
    const double elastic_final_uz = elastic_run().final_uz;

    CHECK(plastic.ok);
    CHECK(plastic.final_uz > 0.0);
    // Per-step records captured
    CHECK(plastic.curve.size() >= 20);

    // At the same total load the plastic displacement exceeds the elastic one
    CHECK(plastic.final_uz > elastic_final_uz);

    double ratio = plastic.final_uz / elastic_final_uz;
    INFO("plastic_final_uz = " << plastic.final_uz << ", ratio = " << ratio);
    CHECK(ratio > 1.5);
}

// =============================================================================
//  Yield onset from the load-displacement curves
// =============================================================================

TEST_CASE("yield onset in the load-displacement curves")
{
    // The plastic curve agrees with the elastic one at first and then deviates
    // (softer slope after yield).
    const auto& elastic_curve = elastic_run().curve;
    const auto& plastic_curve = plastic_run().curve;

    CHECK((!elastic_curve.empty() && !plastic_curve.empty()));

    if (elastic_curve.empty() || plastic_curve.empty())
        return;

    // Step 1 (low load, pre-yield): plastic displacement within 10 % of elastic
    double e1 = elastic_curve[0].max_uz;
    double p1 = plastic_curve[0].max_uz;
    double early_ratio = (e1 > 1e-15) ? p1 / e1 : 1.0;
    INFO("early_ratio = " << early_ratio);
    CHECK(std::abs(early_ratio - 1.0) < 0.10);

    // Last step (high load, post-yield): plastic displacement > 1.1 × elastic
    double e_last = elastic_curve.back().max_uz;
    double p_last = plastic_curve.back().max_uz;
    INFO("final_ratio = " << p_last / e_last);
    CHECK(p_last > e_last * 1.1);
}

// =============================================================================
//  Load-displacement table
// =============================================================================

TEST_CASE("load-displacement table")
{
    const auto& elastic_curve = elastic_run().curve;
    const auto& plastic_curve = plastic_run().curve;

    std::ostringstream table;
    table << std::fixed << std::setprecision(6);
    table << "  step  lambda     elastic_uz     plastic_uz\n";

    std::size_t n = std::max(elastic_curve.size(), plastic_curve.size());
    for (std::size_t i = 0; i < n; ++i) {
        double lam = 0.0, e_uz = 0.0, p_uz = 0.0;
        int step = static_cast<int>(i + 1);

        if (i < elastic_curve.size()) {
            lam = elastic_curve[i].lambda;
            e_uz = elastic_curve[i].max_uz;
        }
        if (i < plastic_curve.size()) {
            lam = plastic_curve[i].lambda;
            p_uz = plastic_curve[i].max_uz;
        }

        table << "  " << std::setw(4) << step << "  " << std::setw(9) << lam << "  "
              << std::setw(13) << e_uz << "  " << std::setw(13) << p_uz << "\n";
    }

    // The table is built; it is shown only if this check fails.
    INFO(table.str());
    CHECK(true);
}

// =============================================================================
//  mat::FieldSnapshot, accumulated plastic strain
// =============================================================================

TEST_CASE("internal field snapshot exposes the plastic strain")
{
    using Space = fall_n::mat::Solid3D;

    fall_n::Domain<dim> D;
    fall_n::mesh::msh::DomainBuilder builder(mesh_file, D);

    fall_n::mat::J2Material3D j2_site{{.E = E_mod, .nu = nu, .sigma_y = sigma_y, .H = H_hard}};
    fall_n::Material<Space> mat{j2_site, fall_n::mat::InelasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<Space, fall_n::kin::SmallStrain>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
    M.setup();

    apply_z_traction(M, 5.0);

    fall_n::NonlinearAnalysis nl{M};
    bool ok = nl.solve_incremental({.count = 10, .max_bisections = 4});
    CHECK(ok);

    // Snapshot from the first element, first GP
    auto& elements = M.elements();
    CHECK(!elements.empty());

    if (!elements.empty()) {
        auto& elem = elements[0];
        auto& mp = elem.material_point(0);
        auto snap = mp.snapshot();

        CHECK(snap.has_eps_bar_p());

        if (snap.has_eps_bar_p()) {
            // Yielding occurred
            double eps_bar_p = *snap.eps_bar_p;
            CHECK(eps_bar_p > 0.0);
        }

        CHECK(snap.has_plastic_strain());
        if (snap.has_plastic_strain()) {
            auto eps_p = *snap.plastic_strain;
            double norm = 0.0;
            for (auto v : eps_p)
                norm += v * v;
            norm = std::sqrt(norm);
            CHECK(norm > 0.0);
        }
    }
}

// =============================================================================
//  Explicit revert at solver level
// =============================================================================

TEST_CASE("explicit revert after commit preserves the committed state")
{
    using Space = fall_n::mat::Solid3D;

    fall_n::Domain<dim> D;
    fall_n::mesh::msh::DomainBuilder builder(mesh_file, D);

    fall_n::mat::J2Material3D j2_site{{.E = E_mod, .nu = nu, .sigma_y = sigma_y, .H = H_hard}};
    fall_n::Material<Space> mat{j2_site, fall_n::mat::InelasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<Space, fall_n::kin::SmallStrain>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
    M.setup();

    apply_z_traction(M, 2.0);

    fall_n::NonlinearAnalysis nl{M};

    // ── Solve 5 increments and commit ──
    bool ok = nl.solve_incremental({.count = 5, .max_bisections = 4});
    CHECK(ok);

    double uz_after_load = max_z_displacement(M);
    CHECK(uz_after_load > 0.0);

    // ── Internal state before revert ──
    auto& elem0 = M.elements()[0];
    auto snap_before = elem0.material_point(0).snapshot();
    double eps_p_before = snap_before.has_eps_bar_p() ? *snap_before.eps_bar_p : 0.0;

    // ── Explicit revert of every element ──
    M.revert();

    // Revert restores the committed state, which the solver has already
    // committed, so nothing changes (idempotent).
    auto snap_after = elem0.material_point(0).snapshot();
    double eps_p_after = snap_after.has_eps_bar_p() ? *snap_after.eps_bar_p : 0.0;

    INFO("eps_p_before = " << eps_p_before << ", eps_p_after = " << eps_p_after);
    CHECK(std::abs(eps_p_after - eps_p_before) < 1e-12);
}

// =============================================================================
//  Loading accumulates plastic strain
// =============================================================================

TEST_CASE("loading leaves accumulated plastic strain")
{
    using Space = fall_n::mat::Solid3D;

    fall_n::Domain<dim> D;
    fall_n::mesh::msh::DomainBuilder builder(mesh_file, D);

    fall_n::mat::J2Material3D j2_site{{.E = E_mod, .nu = nu, .sigma_y = sigma_y, .H = H_hard}};
    fall_n::Material<Space> mat{j2_site, fall_n::mat::InelasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<Space, fall_n::kin::SmallStrain>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
    M.setup();

    // ── Loading to full load ──
    apply_z_traction(M, 3.0);

    fall_n::NonlinearAnalysis nl{M};
    bool ok_load = nl.solve_incremental({.count = 10, .max_bisections = 4});
    CHECK(ok_load);

    // The model is not unloaded. Material state lives in the elements and is
    // committed after solve_incremental, so the internal snapshot shows the
    // plastic strain that would remain as residual deformation.
    auto snap = M.elements()[0].material_point(0).snapshot();
    double eps_bar_p = snap.has_eps_bar_p() ? *snap.eps_bar_p : 0.0;
    INFO("eps_bar_p = " << eps_bar_p);
    CHECK(eps_bar_p > 0.0);
}

// =============================================================================
//  RAII (OwnedSNES, OwnedVec, OwnedMat)
// =============================================================================

TEST_CASE("PETSc RAII wrappers are destroyed without abort")
{
    using Space = fall_n::mat::Solid3D;

    // All PETSc objects are created and destroyed within this scope.
    {
        fall_n::Domain<dim> D;
        fall_n::mesh::msh::DomainBuilder builder(mesh_file, D);

        fall_n::mat::ElasticMaterial3D elastic_site{E_mod, nu};
        fall_n::Material<Space> mat{elastic_site, fall_n::mat::ElasticUpdate{}};

        fall_n::Model<fall_n::elem::Continuum<Space, fall_n::kin::SmallStrain>> M{D, mat};
        M.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
        M.setup();
        apply_z_traction(M, 1.0);

        fall_n::NonlinearAnalysis nl{M};
        nl.solve();
    }
    // Reaching this point without abort means RAII destruction succeeded.
    CHECK(true);
}
