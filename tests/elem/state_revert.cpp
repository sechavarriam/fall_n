// Tests the element contract (commit and revert of material state) and heterogeneous element containers.

#include <cmath>
#include <vector>

#include <petsc.h>

#include "doctest.h"

#include "tests/support/library.hh"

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
    void declare_dofs()                {}
    void add_K(Mat)                         {}
    void add_internal_force(Vec, Vec)     {}
    void add_K_T(Vec, Mat)    {}
    void commit(Vec)            {}
    void revert()               {}

    std::size_t num_nodes()              const { return 4; }
    std::size_t num_points() const { return 4; }
    PetscInt    plex_id()               const { return 0; }
};

struct IncompleteElement {
    void declare_dofs()                {}
    void add_K(Mat)                         {}
    void add_internal_force(Vec, Vec)     {}
    void add_K_T(Vec, Mat)    {}
    void commit(Vec)            {}
    // Missing: revert_material_state()

    std::size_t num_nodes()              const { return 4; }
    std::size_t num_points() const { return 4; }
    PetscInt    plex_id()               const { return 0; }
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

    void declare_dofs()                {}
    void add_K(Mat)                         {}
    void add_internal_force(Vec, Vec)     {}
    void add_K_T(Vec, Mat)    {}
    void commit(Vec)            { committed = true; }
    void revert()               { reverted  = true; }

    std::size_t num_nodes()              const { return 2; }
    std::size_t num_points() const { return 1; }
    PetscInt    plex_id()               const { return 0; }
};

struct LinearizationElement {
    std::vector<PetscInt> dofs_{0, 1};

    void declare_dofs()                {}
    void add_K(Mat)                         {}
    void add_internal_force(Vec, Vec)     {}
    void add_K_T(Vec, Mat)    {}
    void commit(Vec)            {}
    void revert()               {}

    std::size_t num_nodes()              const { return 2; }
    std::size_t num_points() const { return 1; }
    PetscInt    plex_id()               const { return 1; }

    Eigen::VectorXd gather(Vec) {
        Eigen::VectorXd u(2);
        u << 1.0, 2.0;
        return u;
    }
    Eigen::VectorXd internal_force(const Eigen::VectorXd& u_e) {
        return 2.0 * u_e;
    }
    Eigen::MatrixXd K_T(const Eigen::VectorXd&) {
        return Eigen::Matrix2d::Identity();
    }
    const std::vector<PetscInt>& dofs() {
        return dofs_;
    }
};

TEST_CASE("wrappers forward revert_material_state") {
    TrackingElement tracker;
    fall_n::elem::FEM_Element fe(tracker);

    // FEM_Element deep-copies, so only the call itself is checked.
    CHECK_NOTHROW(fe.commit(nullptr));
    CHECK_NOTHROW(fe.revert());

    // Same for StructuralElement
    fall_n::elem::StructuralElement se(TrackingElement{});
    CHECK_NOTHROW(se.commit(nullptr));
    CHECK_NOTHROW(se.revert());
}

TEST_CASE("FEM_Element forwards the local linearization API") {
    fall_n::elem::FEM_Element fe(LinearizationElement{});

    const auto u_e = fe.gather(nullptr);
    const auto f_e = fe.internal_force(u_e);
    const auto K_e = fe.K_T(u_e);
    const auto& dofs = fe.dofs();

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
//  Heterogeneous container of a model of FEM_Element
// =============================================================================

TEST_CASE("a model of FEM_Element holds and iterates heterogeneous elements") {
    using MixedModel = fall_n::Model<fall_n::elem::FEM_Element, fall_n::mat::Solid3D, NDOF>;
    static_assert(std::same_as<MixedModel::container_type,
                               std::vector<fall_n::elem::FEM_Element>>,
        "a model of FEM_Element stores the type-erased handles");

    // Different element types in the same vector
    MixedModel::container_type heterogeneous;

    MockElement m1;
    m1 = MockElement{};
    heterogeneous.emplace_back(m1);

    TrackingElement t1;
    heterogeneous.emplace_back(t1);

    CHECK(heterogeneous.size() == 2);

    // Both are iterated uniformly.
    CHECK_NOTHROW([&] {
        for (auto& elem : heterogeneous) {
            elem.commit(nullptr);
            elem.revert();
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
    fall_n::mat::J2PlasticMaterial3D plastic_site{{.E = E, .nu = nu, .sigma_y = sigma_y, .H = H}};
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

    fall_n::Model<fall_n::elem::Continuum<Policy, fall_n::kin::SmallStrain>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();

    Vec u_local;
    DMGetLocalVector(M.dm(), &u_local);
    VecSet(u_local, 0.0);

    CHECK_NOTHROW([&] {
        for (auto& elem : M.elements()) {
            elem.commit(u_local);
        }
    }());

    CHECK_NOTHROW([&] {
        for (auto& elem : M.elements()) {
            elem.revert();
        }
    }());

    DMRestoreLocalVector(M.dm(), &u_local);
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

    fall_n::Model<fall_n::elem::Continuum<Policy, fall_n::kin::SmallStrain>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();

    // Moderate load
    const double f_per_node = 0.5 / 4.0;
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul})
        M.add_load(id, f_per_node, 0.0, 0.0);

    fall_n::NonlinearAnalysis nl{M};
    bool ok = nl.solve_incremental({.count = 2});
    REQUIRE(ok);

    // A non-trivial solution exists after the solve.
    PetscReal norm;
    VecNorm(M.displacement(), NORM_2, &norm);
    CHECK(norm > 1e-14);

    // Reverting all elements after convergence is safe.
    CHECK_NOTHROW([&] {
        for (auto& elem : M.elements()) {
            elem.revert();
        }
    }());
}

// =============================================================================
//  Element type, space and DOF count of a Model
// =============================================================================

TEST_CASE("Model takes its element type, space and DOF count from the element") {
    using SolidElement = fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>;
    using SolidModel   = fall_n::Model<SolidElement>;

    static_assert(std::same_as<SolidModel::element_type, SolidElement>);
    static_assert(std::same_as<SolidModel::container_type, std::vector<SolidElement>>);
    static_assert(std::same_as<SolidModel::space_type, fall_n::mat::Solid3D>);
    static_assert(SolidModel::ndof == NDOF);
    CHECK(SolidModel::dim == DIM);

    // The type-erased handles declare no space and no DOF count, so their models name them.
    static_assert(std::same_as<fall_n::FrameModel::element_type,
                               fall_n::elem::StructuralElement>);
    static_assert(fall_n::FrameModel::ndof == 6);
    using MixedModel = fall_n::Model<fall_n::elem::FEM_Element, fall_n::mat::Solid3D, NDOF>;
    static_assert(std::same_as<MixedModel::element_type, fall_n::elem::FEM_Element>);
    CHECK(MixedModel::dim == DIM);
}
