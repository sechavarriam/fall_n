// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests on one MPI rank that the PETSc objects live on PETSC_COMM_WORLD and that assembly uses the local-to-global mapping.
//
// Every check is backed by a live PETSc or MPI query on a single hex8 unit cube. Not
// covered here: the KSP communicator, OpenMP thread safety of element loops, PETSc
// logging stages, DMPlexDistribute, ghost or overlap cells, multi-rank runs, and element
// families other than hex8.

#include <algorithm>
#include <cmath>
#include <numbers>
#include <vector>
#include <array>
#include <cstddef>

#include <petsc.h>
#include <mpi.h>

#include "doctest.h"

#include <fall_n/io/query.hh>
#include <fall_n/Domain.hh>
#include <fall_n/DynamicAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/Pattern.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>

namespace {

constexpr std::size_t dim = 3;

constexpr double E_mod = 1000.0;
constexpr double nu = 0.0;
constexpr double rho = 1.0;

/// Create unit cube [0,1]³ with 1 hex8, 8 nodes.
void create_unit_cube(fall_n::Domain<dim>& D)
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

} // namespace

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

TEST_CASE("MPI communicator properties")
{
    int rank, size;
    MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
    MPI_Comm_size(PETSC_COMM_WORLD, &size);

    CHECK(size >= 1);
    CHECK(rank >= 0);
    CHECK(rank < size);

    PetscBool initialized;
    PetscInitialized(&initialized);
    CHECK(initialized == PETSC_TRUE);
}

TEST_CASE("DMPlex lives on PETSC_COMM_WORLD")
{
    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::LinearElastic3D mat_site{E_mod, nu};
    fall_n::Material<fall_n::mat::Solid3D> mat{mat_site};

    fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();

    DM dm = M.dm();
    REQUIRE(dm != nullptr);

    MPI_Comm dm_comm;
    PetscObjectGetComm(reinterpret_cast<PetscObject>(dm), &dm_comm);

    int result;
    MPI_Comm_compare(dm_comm, PETSC_COMM_WORLD, &result);
    CHECK((result == MPI_IDENT || result == MPI_CONGRUENT));

    PetscInt plex_dim;
    DMGetDimension(dm, &plex_dim);
    CHECK(plex_dim == 3);
}

TEST_CASE("local and global vector scatter")
{
    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::LinearElastic3D mat_site{E_mod, nu};
    fall_n::Material<fall_n::mat::Solid3D> mat{mat_site};

    fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();

    DM dm = M.dm();

    Vec g_vec, l_vec;
    DMCreateGlobalVector(dm, &g_vec);
    DMCreateLocalVector(dm, &l_vec);

    PetscInt g_size, l_size;
    VecGetSize(g_vec, &g_size);
    VecGetSize(l_vec, &l_size);

    // On a single rank the local vector also holds the constrained DOFs.
    CHECK(g_size > 0);
    CHECK(l_size > 0);
    CHECK(l_size >= g_size);

    // Global set to 1, scattered to local.
    VecSet(g_vec, 1.0);
    VecSet(l_vec, 0.0);
    DMGlobalToLocal(dm, g_vec, INSERT_VALUES, l_vec);

    PetscReal l_norm;
    VecNorm(l_vec, NORM_INFINITY, &l_norm);
    CHECK(l_norm > 0.5);

    // Local set to 2, scattered to global.
    VecSet(l_vec, 2.0);
    VecSet(g_vec, 0.0);
    DMLocalToGlobal(dm, l_vec, INSERT_VALUES, g_vec);

    PetscReal g_norm;
    VecNorm(g_vec, NORM_INFINITY, &g_norm);
    CHECK(g_norm > 1.5);

    VecDestroy(&g_vec);
    VecDestroy(&l_vec);
}

TEST_CASE("stiffness is assembled through the local-to-global mapping")
{
    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::LinearElastic3D mat_site{E_mod, nu};
    fall_n::Material<fall_n::mat::Solid3D> mat{mat_site};

    fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();

    DM dm = M.dm();
    Mat K;
    DMCreateMatrix(dm, &K);

    // Assemble stiffness via the model's element injection
    MatZeroEntries(K);
    for (auto& elem : M.elements())
        elem.add_K(K);
    MatAssemblyBegin(K, MAT_FINAL_ASSEMBLY);
    MatAssemblyEnd(K, MAT_FINAL_ASSEMBLY);

    MatInfo info;
    MatGetInfo(K, MAT_GLOBAL_SUM, &info);
    CHECK(info.nz_used > 0);

    // fix(OnPlane{x = 0}) constrains every DOF of the four nodes on that plane, so the local
    // numbering (24 DOFs) is wider than the global one (12). The element DOF indices are
    // local: their range exceeds the global size, and only a call that applies the
    // matrix's local-to-global mapping can place them in a 12 x 12 matrix.
    PetscInt g_rows, g_cols;
    MatGetSize(K, &g_rows, &g_cols);
    Vec l_vector;
    DMCreateLocalVector(dm, &l_vector);
    PetscInt l_size;
    VecGetSize(l_vector, &l_size);
    VecDestroy(&l_vector);
    CHECK(g_rows == g_cols);
    CHECK(l_size > g_rows);

    ISLocalToGlobalMapping l2g = nullptr;
    MatGetLocalToGlobalMapping(K, &l2g, nullptr);
    CHECK(l2g != nullptr);

    std::vector<PetscInt> local_idx;
    for (auto& elem : M.elements()) {
        const auto& idx = elem.dofs();
        local_idx.insert(local_idx.end(), idx.begin(), idx.end());
    }
    const PetscInt max_local_index =
        local_idx.empty() ? -1 : *std::max_element(local_idx.begin(), local_idx.end());
    CHECK(local_idx.size() == 24);
    CHECK(max_local_index >= g_rows);

    // Applying the mapping must drop exactly the constrained DOFs (negative global index)
    // and keep every other index in range.
    std::vector<PetscInt> global_idx(local_idx.size(), 0);
    if (l2g) {
        ISLocalToGlobalMappingApply(l2g, static_cast<PetscInt>(local_idx.size()), local_idx.data(),
                                    global_idx.data());
    }
    PetscInt n_constrained = 0, n_in_range = 0;
    for (PetscInt g : global_idx) {
        if (g < 0)
            ++n_constrained;
        else if (g < g_rows)
            ++n_in_range;
    }
    INFO("local DOFs = " << l_size << ", global rows = " << g_rows << ", mapped: " << n_constrained
                         << " constrained, " << n_in_range << " in range");
    CHECK(n_constrained == l_size - g_rows);
    CHECK(n_constrained + n_in_range == static_cast<PetscInt>(local_idx.size()));

    // The elastic stiffness is symmetric.
    PetscReal norm_diff;
    Mat KT;
    MatTranspose(K, MAT_INITIAL_MATRIX, &KT);
    MatAXPY(KT, -1.0, K, SAME_NONZERO_PATTERN);
    MatNorm(KT, NORM_FROBENIUS, &norm_diff);
    CHECK(norm_diff < 1e-10);

    MatDestroy(&KT);
    MatDestroy(&K);
}

TEST_CASE("SNES solve on PETSC_COMM_WORLD")
{
    using Space = fall_n::mat::Solid3D;

    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::LinearElastic3D mat_site{E_mod, nu};
    fall_n::Material<Space> mat{mat_site};

    fall_n::Model<fall_n::elem::Continuum<Space>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();

    fall_n::NonlinearAnalysis nla(M);

    // Force on the x = 1 face (fx, fy, fz per node)
    M.add_load(1, 0.1, 0.0, 0.0);
    M.add_load(3, 0.1, 0.0, 0.0);
    M.add_load(5, 0.1, 0.0, 0.0);
    M.add_load(7, 0.1, 0.0, 0.0);

    bool ok = nla.solve();
    CHECK(ok);

    INFO("SNES reason = " << static_cast<int>(nla.converged_reason())
                          << ", iterations = " << static_cast<int>(nla.num_iter()));
    CHECK(nla.converged_reason() > 0);
    CHECK(nla.num_iter() > 0);

    // The live SNES handle is on PETSC_COMM_WORLD (or congruent), as the DM is.
    SNES snes = nla.snes();
    REQUIRE(snes != nullptr);
    MPI_Comm snes_comm;
    PetscObjectGetComm(reinterpret_cast<PetscObject>(snes), &snes_comm);
    int snes_cmp;
    MPI_Comm_compare(snes_comm, PETSC_COMM_WORLD, &snes_cmp);
    CHECK((snes_cmp == MPI_IDENT || snes_cmp == MPI_CONGRUENT));
}

TEST_CASE("TS solve on PETSC_COMM_WORLD")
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

    fall_n::bc::Pattern<dim> bcs;
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul})
        bcs.add_initial_condition({id, {0.001, 0.0, 0.0}, {0.0, 0.0, 0.0}});
    dyn.model().set_pattern(bcs);

    double omega_est = (std::numbers::pi / 2.0) * std::sqrt(E_mod / rho);
    double T_est = 2.0 * std::numbers::pi / omega_est;
    double dt = T_est / 50.0;

    bool ok = dyn.solve({.end = 0.5 * T_est, .dt = dt});
    REQUIRE(ok);

    auto u = nodal_displacement(dyn.model(), 1);
    INFO("u_x(node 1, t = T/2) = " << u[0]);
    CHECK(std::abs(u[0]) > 1e-10);

    TS ts = dyn.ts();
    MPI_Comm ts_comm;
    PetscObjectGetComm(reinterpret_cast<PetscObject>(ts), &ts_comm);

    int result;
    MPI_Comm_compare(ts_comm, PETSC_COMM_WORLD, &result);
    CHECK((result == MPI_IDENT || result == MPI_CONGRUENT));
}

TEST_CASE("consistent mass is assembled through the local-to-global mapping")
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

    DM dm = M.dm();
    Mat mass;
    DMCreateMatrix(dm, &mass);

    M.assemble_M(mass);

    MatInfo info;
    MatGetInfo(mass, MAT_GLOBAL_SUM, &info);
    CHECK(info.nz_used > 0);

    // The mass matrix is symmetric.
    PetscReal norm_diff;
    Mat MT;
    MatTranspose(mass, MAT_INITIAL_MATRIX, &MT);
    MatAXPY(MT, -1.0, mass, SAME_NONZERO_PATTERN);
    MatNorm(MT, NORM_FROBENIUS, &norm_diff);
    CHECK(norm_diff < 1e-10);

    Vec ones, Mones;
    DMCreateGlobalVector(dm, &ones);
    DMCreateGlobalVector(dm, &Mones);
    VecSet(ones, 1.0);
    MatMult(mass, ones, Mones);
    PetscReal total_mass;
    VecSum(Mones, &total_mass);

    // Analytic value for the consistent hex8 mass on the unit cube with rho = 1: the full
    // directional block sums to rho V = 1. fix(OnPlane{x = 0}) constrains every DOF of the
    // four nodes on that plane, so each of the three directional blocks keeps only the
    // 4 x 4 sub-block of the x = 1 face, whose entries (8 diagonal, 4 edge, 2
    // face-diagonal, over 216) sum to (4*8 + 8*4 + 4*2) / 216 = 1/3. Hence
    // sum(M·1) = 3 * 1/3 = 1. The value is reached only when add_mass goes through the
    // local-to-global mapping: the element indices are local (24) and the assembled matrix
    // is global (12 x 12).
    PetscInt m_rows, m_cols;
    MatGetSize(mass, &m_rows, &m_cols);
    const double expected_sum = 1.0;
    INFO("mass matrix " << m_rows << " x " << m_cols << ", sum(M·1) = " << total_mass);
    CHECK(m_rows == 12);
    CHECK(m_cols == 12);
    CHECK(std::abs(total_mass - expected_sum) < 1e-10);

    VecDestroy(&ones);
    VecDestroy(&Mones);
    MatDestroy(&MT);
    MatDestroy(&mass);
}
