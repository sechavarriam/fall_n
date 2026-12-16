// Tests the element contract (commit and revert of material state) and heterogeneous element containers.

#include <cmath>
#include <vector>

#include <petsc.h>

#include "doctest.h"

#include "header_files.hh"

// ── Helper: create unit cube domain ──────────────────────────────────────────

static constexpr std::size_t DIM  = 3;
static constexpr std::size_t NDOF = DIM;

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
    D.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(
        fall_n::gauss::Legendre<2, 2, 2>{}, 0, conn.data());
    D.build();
}

// =============================================================================
//  FiniteElement concept includes revert_material_state
// =============================================================================

struct MockElement {
    void set_num_dof_in_nodes()                {}
    void inject_K(Mat)                         {}
    void compute_internal_forces(Vec, Vec)     {}
    void inject_tangent_stiffness(Vec, Mat)    {}
    void commit_material_state(Vec)            {}
    void revert_material_state()               {}

    std::size_t num_nodes()              const { return 4; }
    std::size_t num_integration_points() const { return 4; }
    PetscInt    sieve_id()               const { return 0; }
};

struct IncompleteElement {
    void set_num_dof_in_nodes()                {}
    void inject_K(Mat)                         {}
    void compute_internal_forces(Vec, Vec)     {}
    void inject_tangent_stiffness(Vec, Mat)    {}
    void commit_material_state(Vec)            {}
    // Missing: revert_material_state()

    std::size_t num_nodes()              const { return 4; }
    std::size_t num_integration_points() const { return 4; }
    PetscInt    sieve_id()               const { return 0; }
};

TEST_CASE("FiniteElement concept requires revert_material_state") {
    static_assert(fall_n::FiniteElement<MockElement>,
        "MockElement with revert must satisfy FiniteElement");
    CHECK(fall_n::FiniteElement<MockElement>);

    static_assert(!fall_n::FiniteElement<IncompleteElement>,
        "Element without revert must NOT satisfy FiniteElement");
    CHECK(!fall_n::FiniteElement<IncompleteElement>);

    // Concrete elements
    static_assert(fall_n::FiniteElement<fall_n::elem::FEM_Element>,
        "FEM_Element must satisfy FiniteElement");
    CHECK(fall_n::FiniteElement<fall_n::elem::FEM_Element>);

    static_assert(fall_n::FiniteElement<fall_n::elem::StructuralElement>,
        "StructuralElement must satisfy FiniteElement");
    CHECK(fall_n::FiniteElement<fall_n::elem::StructuralElement>);
}

// =============================================================================
//  FEM_Element wraps and forwards revert_material_state
// =============================================================================

struct TrackingElement {
    bool committed = false;
    bool reverted  = false;

    void set_num_dof_in_nodes()                {}
    void inject_K(Mat)                         {}
    void compute_internal_forces(Vec, Vec)     {}
    void inject_tangent_stiffness(Vec, Mat)    {}
    void commit_material_state(Vec)            { committed = true; }
    void revert_material_state()               { reverted  = true; }

    std::size_t num_nodes()              const { return 2; }
    std::size_t num_integration_points() const { return 1; }
    PetscInt    sieve_id()               const { return 0; }
};

struct LinearizationElement {
    std::vector<PetscInt> dofs{0, 1};

    void set_num_dof_in_nodes()                {}
    void inject_K(Mat)                         {}
    void compute_internal_forces(Vec, Vec)     {}
    void inject_tangent_stiffness(Vec, Mat)    {}
    void commit_material_state(Vec)            {}
    void revert_material_state()               {}

    std::size_t num_nodes()              const { return 2; }
    std::size_t num_integration_points() const { return 1; }
    PetscInt    sieve_id()               const { return 1; }

    Eigen::VectorXd extract_element_dofs(Vec) {
        Eigen::VectorXd u(2);
        u << 1.0, 2.0;
        return u;
    }
    Eigen::VectorXd compute_internal_force_vector(const Eigen::VectorXd& u_e) {
        return 2.0 * u_e;
    }
    Eigen::MatrixXd compute_tangent_stiffness_matrix(const Eigen::VectorXd&) {
        return Eigen::Matrix2d::Identity();
    }
    const std::vector<PetscInt>& get_dof_indices() {
        return dofs;
    }
};

TEST_CASE("wrappers forward revert_material_state") {
    TrackingElement tracker;
    fall_n::elem::FEM_Element fe(tracker);

    // FEM_Element deep-copies, so only the call itself is checked.
    CHECK_NOTHROW(fe.commit_material_state(nullptr));
    CHECK_NOTHROW(fe.revert_material_state());

    // Same for StructuralElement
    fall_n::elem::StructuralElement se(TrackingElement{});
    CHECK_NOTHROW(se.commit_material_state(nullptr));
    CHECK_NOTHROW(se.revert_material_state());
}

TEST_CASE("FEM_Element forwards the local linearization API") {
    fall_n::elem::FEM_Element fe(LinearizationElement{});

    const auto u_e = fe.extract_element_dofs(nullptr);
    const auto f_e = fe.compute_internal_force_vector(u_e);
    const auto K_e = fe.compute_tangent_stiffness_matrix(u_e);
    const auto& dofs = fe.get_dof_indices();

    // extract_element_dofs()
    REQUIRE(u_e.size() == 2);
    CHECK(std::abs(u_e[0] - 1.0) < 1.0e-14);
    // compute_internal_force_vector()
    REQUIRE(f_e.size() == 2);
    CHECK(std::abs(f_e[1] - 4.0) < 1.0e-14);
    // compute_tangent_stiffness_matrix()
    REQUIRE(K_e.rows() == 2);
    REQUIRE(K_e.cols() == 2);
    CHECK(std::abs(K_e(0, 0) - 1.0) < 1.0e-14);
    // get_dof_indices()
    REQUIRE(dofs.size() == 2);
    CHECK(dofs[1] == 1);
}

// =============================================================================
//  MultiElementPolicy heterogeneous container
// =============================================================================

TEST_CASE("MultiElementPolicy holds and iterates heterogeneous elements") {
    static_assert(ElementPolicyLike<MultiElementPolicy>,
        "MultiElementPolicy must satisfy ElementPolicyLike");
    CHECK(ElementPolicyLike<MultiElementPolicy>);

    static_assert(!MultiElementPolicy::is_homogeneous,
        "MultiElementPolicy must be heterogeneous");
    CHECK(!MultiElementPolicy::is_homogeneous);

    // Different element types in the same vector
    std::vector<fall_n::elem::FEM_Element> heterogeneous;

    MockElement m1;
    m1 = MockElement{};
    heterogeneous.emplace_back(m1);

    TrackingElement t1;
    heterogeneous.emplace_back(t1);

    CHECK(heterogeneous.size() == 2);

    // Both are iterated uniformly.
    CHECK_NOTHROW([&] {
        for (auto& elem : heterogeneous) {
            elem.commit_material_state(nullptr);
            elem.revert_material_state();
        }
    }());
}

// =============================================================================
//  Material<> revert through type erasure
// =============================================================================

TEST_CASE("Material revert through type erasure") {
    using Policy = fall_n::mat::Solid3D;
    using StateT = typename Policy::StateVariableT;

    // Elastic material: revert fully restores the state.
    fall_n::mat::ContinuumIsotropicElasticMaterial elastic_site{200.0, 0.3};
    fall_n::Material<Policy> mat{elastic_site, fall_n::mat::ElasticUpdate{}};

    StateT zero_strain{};
    auto C_initial = mat.tangent(zero_strain);

    StateT strain{};
    strain[0] = 0.001;

    mat.commit(strain);
    mat.revert();

    auto C_after = mat.tangent(zero_strain);
    double diff = (C_initial - C_after).norm();
    CHECK(diff < 1e-14);

    // J2 plasticity: revert() reverts the constitutive state carrier
    // (TrialCommittedState) even where the relation's internal hardening
    // histories are not revertible; the call must not fail.
    double E = 200.0, nu = 0.3, sigma_y = 0.5, H = 10.0;
    fall_n::mat::J2PlasticMaterial3D plastic_site{E, nu, sigma_y, H};
    fall_n::Material<Policy> mat_p{plastic_site, fall_n::mat::InelasticUpdate{}};

    (void)mat_p.stress(strain);
    mat_p.commit(strain);
    CHECK_NOTHROW(mat_p.revert());
}

// =============================================================================
//  Elastic material revert is a safe no-op
// =============================================================================

TEST_CASE("elastic material revert is a no-op") {
    using Policy = fall_n::mat::Solid3D;
    using StateT = typename Policy::StateVariableT;

    fall_n::mat::ContinuumIsotropicElasticMaterial elastic_site{200.0, 0.3};
    fall_n::Material<Policy> mat{elastic_site, fall_n::mat::ElasticUpdate{}};

    StateT zero{};
    auto C_before = mat.tangent(zero);

    StateT strain{};
    strain[0] = 0.001;
    mat.commit(strain);
    mat.revert();

    auto C_after = mat.tangent(zero);
    double diff = (C_before - C_after).norm();
    CHECK(diff < 1e-14);
}

// =============================================================================
//  Commit and revert chain on ContinuumElement
// =============================================================================

TEST_CASE("ContinuumElement commit and revert chain") {
    using Policy = fall_n::mat::Solid3D;

    fall_n::Domain<DIM> D;
    create_unit_cube(D);

    fall_n::mat::ContinuumIsotropicElasticMaterial elastic_site{200.0, 0.3};
    fall_n::Material<Policy> mat{elastic_site, fall_n::mat::ElasticUpdate{}};

    fall_n::Model<Policy, fall_n::kin::SmallStrain, NDOF> M{D, mat};
    M.fix_x(0.0);
    M.setup();

    Vec u_local;
    DMGetLocalVector(M.get_plex(), &u_local);
    VecSet(u_local, 0.0);

    CHECK_NOTHROW([&] {
        for (auto& elem : M.elements()) {
            elem.commit_material_state(u_local);
        }
    }());

    CHECK_NOTHROW([&] {
        for (auto& elem : M.elements()) {
            elem.revert_material_state();
        }
    }());

    DMRestoreLocalVector(M.get_plex(), &u_local);
}

// =============================================================================
//  SNES solve keeps the commit and revert contract
// =============================================================================

TEST_CASE("revert after a converged SNES solve") {
    using Policy = fall_n::mat::Solid3D;

    fall_n::Domain<DIM> D;
    create_unit_cube(D);

    fall_n::mat::ContinuumIsotropicElasticMaterial elastic_site{200.0, 0.3};
    fall_n::Material<Policy> mat{elastic_site, fall_n::mat::ElasticUpdate{}};

    fall_n::Model<Policy, fall_n::kin::SmallStrain, NDOF> M{D, mat};
    M.fix_x(0.0);
    M.setup();

    // Moderate load
    const double f_per_node = 0.5 / 4.0;
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul})
        M.apply_node_force(id, f_per_node, 0.0, 0.0);

    fall_n::NonlinearAnalysis<Policy, fall_n::kin::SmallStrain> nl{&M};
    bool ok = nl.solve_incremental(2);
    REQUIRE(ok);

    // A non-trivial solution exists after the solve.
    PetscReal norm;
    VecNorm(M.state_vector(), NORM_2, &norm);
    CHECK(norm > 1e-14);

    // Reverting all elements after convergence is safe.
    CHECK_NOTHROW([&] {
        for (auto& elem : M.elements()) {
            elem.revert_material_state();
        }
    }());
}

// =============================================================================
//  ElementPolicy type traits
// =============================================================================

TEST_CASE("ElementPolicy type traits") {
    using HomoPolicy = SingleElementPolicy<
        fall_n::elem::ContinuumElement<fall_n::mat::Solid3D, NDOF, fall_n::kin::SmallStrain>>;

    static_assert(ElementPolicyLike<HomoPolicy>,
        "SingleElementPolicy must satisfy ElementPolicyLike");
    CHECK(ElementPolicyLike<HomoPolicy>);

    static_assert(HomoPolicy::is_homogeneous,
        "SingleElementPolicy must be homogeneous");
    CHECK(HomoPolicy::is_homogeneous);

    static_assert(ElementPolicyLike<SingleElementPolicy<fall_n::elem::StructuralElement>>,
        "SingleElementPolicy<StructuralElement> satisfies ElementPolicyLike");
    CHECK(ElementPolicyLike<SingleElementPolicy<fall_n::elem::StructuralElement>>);

    // Recursive erasure
    static_assert(ElementPolicyLike<SingleElementPolicy<fall_n::elem::FEM_Element>>,
        "SingleElementPolicy<FEM_Element> satisfies ElementPolicyLike");
    CHECK(ElementPolicyLike<SingleElementPolicy<fall_n::elem::FEM_Element>>);
}
