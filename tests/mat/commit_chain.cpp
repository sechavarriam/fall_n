// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the constitutive state protocol: trial/committed storage, elastic and plastic
// commits, type-erased Material<> commits, and commits driven by SNES solves.

#include <cmath>
#include <vector>
#include <array>
#include <cstddef>
#include <utility>

#include <petsc.h>
#include <Eigen/Dense>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mat/StrainStorage.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mat/Hyperelastic.hh>

// ── Constants ─────────────────────────────────────────────────────────────────

static constexpr std::size_t dim = 3;

// =============================================================================
//  mat::TrialStrain storage semantics
// =============================================================================

TEST_CASE("trial committed state semantics")
{
    fall_n::mat::TrialStrain<double> state;

    // Initial: no trial, committed = 0, current = committed
    CHECK(!state.has_trial());
    CHECK(state.committed() == 0.0);
    CHECK(state.current() == 0.0);

    // Update sets the trial; committed is unchanged and current = trial
    state.push(42.0);
    CHECK(state.has_trial());
    CHECK(state.trial() == 42.0);
    CHECK(state.committed() == 0.0);
    CHECK(state.current() == 42.0);

    // Commit trial
    state.commit();
    CHECK(!state.has_trial());
    CHECK(state.committed() == 42.0);
    CHECK(state.current() == 42.0);

    // Update again, then revert
    state.push(99.0);
    CHECK(state.trial() == 99.0);
    CHECK(state.committed() == 42.0);

    state.revert();
    CHECK(!state.has_trial());
    CHECK(state.committed() == 42.0);
    CHECK(state.current() == 42.0);
}

// =============================================================================
//  Elastic material: commit is a no-op, tangent is constant
// =============================================================================

TEST_CASE("elastic material commit with the pass-through integrator")
{
    using Space = fall_n::mat::Solid3D;
    using strain_type = typename Space::strain_type;
    using SquareMatrix =
        Eigen::Matrix<double, strain_type::num_components, strain_type::num_components>;

    fall_n::mat::ElasticMaterial3D elastic_site{200.0, 0.3};
    fall_n::Material<Space> mat{elastic_site, fall_n::mat::ElasticUpdate{}};

    // Compute tangent at zero strain
    strain_type zero_strain{};
    SquareMatrix C0 = mat.tangent(zero_strain);

    // Compute tangent at nonzero strain
    strain_type strain1{};
    strain1[0] = 0.001; // uniaxial e_xx
    SquareMatrix C1 = mat.tangent(strain1);

    // Tangent should be identical (path-independent)
    CHECK((C0 - C1).norm() < 1e-12);

    // Commit and verify tangent unchanged
    mat.commit(strain1);
    SquareMatrix C2 = mat.tangent(zero_strain);
    CHECK((C0 - C2).norm() < 1e-12);

    // Positive strain gives positive stress
    auto sigma = mat.stress(strain1);
    double sigma_xx = sigma[0];
    CHECK(sigma_xx > 0.0);
}

// =============================================================================
//  Plasticity: commit changes internal state
// =============================================================================

TEST_CASE("J2 plasticity commit chain")
{
    using Space = fall_n::mat::Solid3D;
    using strain_type = typename Space::strain_type;

    double E = 200.0, nu = 0.3, sigma_y = 0.250, H = 10.0;

    fall_n::mat::J2Plasticity<Space> plasticity{{.E = E, .nu = nu, .sigma_y = sigma_y, .H = H}};

    // ── Step 1: apply elastic strain (below yield) ──
    strain_type strain_elastic{};
    strain_elastic[0] = 0.0005; // small uniaxial strain

    auto sigma_e = plasticity.stress(strain_elastic);
    CHECK(sigma_e[0] > 0.0);

    // ── Step 2: update internal variables at elastic strain ──
    plasticity.commit(strain_elastic);
    auto alpha_before = plasticity.state();
    double eps_p_before = alpha_before.eps_bar_p();
    CHECK(std::abs(eps_p_before) < 1e-14);

    // ── Step 3: apply large strain (beyond yield) ──
    strain_type strain_plastic{};
    strain_plastic[0] = 0.01; // large uniaxial strain -> yielding

    (void)plasticity.stress(strain_plastic);
    plasticity.commit(strain_plastic);
    auto alpha_after = plasticity.state();
    double eps_p_after = alpha_after.eps_bar_p();
    CHECK(eps_p_after > 1e-6);

    // ── Step 4: verify plastic strain increased ──
    CHECK(eps_p_after > eps_p_before);
}

// =============================================================================
//  Type-erased Material<> with plasticity
// =============================================================================

TEST_CASE("type-erased material with plasticity commit")
{
    using Space = fall_n::mat::Solid3D;
    using strain_type = typename Space::strain_type;

    double E = 200.0, nu = 0.3, sigma_y = 0.250, H = 10.0;

    fall_n::mat::J2Material3D site{{.E = E, .nu = nu, .sigma_y = sigma_y, .H = H}};

    // Type-erase through Material<>
    fall_n::Material<Space> mat(std::move(site), fall_n::mat::InelasticUpdate{});

    // ── Evaluate at elastic strain ──
    strain_type strain_e{};
    strain_e[0] = 0.0005;
    auto sigma_e = mat.stress(strain_e);
    CHECK(sigma_e[0] > 0.0);

    // ── Evaluate at plastic strain (side-effect free) ──
    strain_type strain_p{};
    strain_p[0] = 0.01;
    (void)mat.stress(strain_p);

    // ── Commit the plastic strain ──
    mat.commit(strain_p);

    // After commit, unloading to the elastic strain should give a different
    // stress because the committed eps_p is nonzero.
    auto sigma_after = mat.stress(strain_e);
    double stress_diff = std::abs(sigma_after[0] - sigma_e[0]);
    CHECK(stress_diff > 1e-6);
}

// =============================================================================
//  Helper: create unit cube domain
// =============================================================================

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

// =============================================================================
//  SNES single-step solve: commit only on convergence
// =============================================================================

TEST_CASE("SNES single-step solve with commit")
{
    using Space = fall_n::mat::Solid3D;

    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::ElasticMaterial3D elastic_site{200.0, 0.3};
    fall_n::Material<Space> mat{elastic_site, fall_n::mat::ElasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<Space, fall_n::kin::SmallStrain>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();

    // Apply moderate uniaxial tension on x=1 face
    const double f_per_node = 0.02 / 4.0;
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul})
        M.add_load(id, f_per_node, 0.0, 0.0);

    // Verify initial state is zero
    PetscReal init_norm;
    VecNorm(M.displacement(), NORM_2, &init_norm);
    CHECK(init_norm < 1e-12);

    // Solve
    fall_n::NonlinearAnalysis nl{M};
    bool converged = nl.solve();

    REQUIRE(converged);

    // the state is updated after convergence
    PetscReal final_norm;
    VecNorm(M.displacement(), NORM_2, &final_norm);
    CHECK(final_norm > 1e-12);

    // a linear problem converges in at most 2 iterations
    CHECK(nl.num_iter() <= 2);
}

// =============================================================================
//  Incremental solve: commit chain across multiple steps
// =============================================================================

TEST_CASE("incremental solve commit chain over three steps")
{
    using Space = fall_n::mat::Solid3D;

    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::ElasticMaterial3D elastic_site{200.0, 0.3};
    fall_n::Material<Space> mat{elastic_site, fall_n::mat::ElasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<Space, fall_n::kin::SmallStrain>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();

    // Moderate uniaxial tension
    const double f_per_node = 1.0 / 4.0;
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul})
        M.add_load(id, f_per_node, 0.0, 0.0);

    fall_n::NonlinearAnalysis nl{M};
    bool all_ok = nl.solve_incremental({.count = 3});
    CHECK(all_ok);

    // Verify solution is non-trivial
    PetscReal norm;
    VecNorm(M.displacement(), NORM_2, &norm);
    CHECK(norm > 1e-12);
}
