// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the mass of elem::Continuum: the consistent mass matrix and the lumped mass vector of a
// unit hexahedron, and the mass matrix that the model assembles from them.
//
// Mesh: single hex8 element, unit cube [0,1]³, 2×2×2 Gauss points, x=0 face clamped.

#include <array>
#include <cmath>
#include <cstddef>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>

// ── Constants ─────────────────────────────────────────────────────────────────

static constexpr std::size_t dim = 3;

static constexpr double E_modulus = 1000.0; // Young's modulus
static constexpr double nu_poisson = 0.0;   // Poisson's ratio (1D-like)
static constexpr double rho_density = 1.0;  // Mass density

// ── Helpers ───────────────────────────────────────────────────────────────────

/// Create a unit cube [0,1]³ domain with 1 hex8 element.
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
//  Consistent mass matrix for hex8 unit cube
// =============================================================================
//
//  For a unit cube [0,1]³ with ρ=1 and 8-node hex element:
//  - Total mass = ρ·V = 1·1 = 1
//  - The consistent mass matrix M_e has the property:
//    Σ_i Σ_j M_ij = ρ·V (for each DOF direction)
//  - For ρ=1: Σ_i M_ii = 1 (diagonal sum per direction = total mass)

TEST_CASE("consistent mass matrix of a unit hex8")
{
    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::ElasticMaterial3D linear_mat{E_modulus, nu_poisson};
    fall_n::Material<fall_n::mat::Solid3D> mat{linear_mat, fall_n::mat::ElasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();

    // Set density
    M.set_density(rho_density); // ρ = 1.0

    // Get first element, compute mass matrix
    auto& elem = M.elements()[0];
    CHECK(std::abs(elem.density() - 1.0) < 1e-15);

    auto M_e = elem.consistent_mass();
    const auto n = static_cast<Eigen::Index>(3 * 8); // 24 DOFs
    CHECK((M_e.rows() == n && M_e.cols() == n));

    // Total mass check: for each direction d, the sum of entries in
    // rows/cols corresponding to direction d should equal ρ·V = 1
    // Sum ALL entries: this should equal dim * ρ * V = 3
    double total_sum = M_e.sum();
    CHECK(std::abs(total_sum - 3.0) < 1e-10);

    // Mass matrix should be symmetric
    CHECK((M_e - M_e.transpose()).norm() < 1e-12);

    // Mass matrix should be positive semi-definite (all eigenvalues ≥ 0)
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(M_e);
    CHECK(es.eigenvalues().minCoeff() >= -1e-12);
}

// =============================================================================
//  Lumped mass vector (row-sum)
// =============================================================================

TEST_CASE("lumped mass vector")
{
    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::ElasticMaterial3D linear_mat{E_modulus, nu_poisson};
    fall_n::Material<fall_n::mat::Solid3D> mat{linear_mat, fall_n::mat::ElasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();
    M.set_density(rho_density);

    auto& elem = M.elements()[0];
    auto m_lumped = elem.lumped_mass();

    CHECK(m_lumped.size() == 24);

    // Total lumped mass = sum of diagonal = ρ·V per direction × dim
    double total_lumped = m_lumped.sum();
    CHECK(std::abs(total_lumped - 3.0) < 1e-10);

    // All entries should be positive (for standard elements)
    CHECK(m_lumped.minCoeff() > 0.0);
}

// =============================================================================
//  Mass matrix assembly in Model
// =============================================================================

TEST_CASE("mass matrix assembly in the model")
{
    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::ElasticMaterial3D linear_mat{E_modulus, nu_poisson};
    fall_n::Material<fall_n::mat::Solid3D> mat{linear_mat, fall_n::mat::ElasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();
    M.set_density(rho_density);

    // Assemble mass matrix via Model
    Mat M_global;
    DMCreateMatrix(M.dm(), &M_global);
    M.assemble_mass(M_global);

    // Check that matrix is assembled and has non-zero entries
    PetscInt m, n;
    MatGetSize(M_global, &m, &n);
    CHECK((m > 0 && n > 0));
    CHECK(m == n);

    MatInfo info;
    MatGetInfo(M_global, MAT_LOCAL, &info);
    CHECK(info.nz_used > 0);

    MatDestroy(&M_global);
}
