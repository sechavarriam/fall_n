// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the element contract (commit and revert of material state) and heterogeneous element containers.

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <utility>
#include <vector>

#include <petsc.h>
#include <Eigen/Dense>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Element.hh>
#include <fall_n/FiniteElement.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/KoBathe3D.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>

#include <fall_n/LinearAnalysis.hh>
#include <fall_n/petsc/vec.hh>

// ── Helper: create unit cube domain ──────────────────────────────────────────

static constexpr std::size_t dim = 3;
static constexpr std::size_t ndof = dim;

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
//  FiniteElement concept includes revert
// =============================================================================

struct MockElement {
    void declare_dofs(fall_n::DofMap&) {}
    void index_dofs(const fall_n::DofMap&) {}
    void add_K(Mat) {}
    void add_internal_force(fall_n::petsc::DofField, fall_n::petsc::DofField) {}
    void add_K_T(fall_n::petsc::DofField, Mat) {}
    void commit(fall_n::petsc::DofField) {}
    void revert() {}

    std::size_t num_nodes() const { return 4; }
    std::size_t num_points() const { return 4; }
    PetscInt plex_id() const { return 0; }
};

struct IncompleteElement {
    void declare_dofs(fall_n::DofMap&) {}
    void index_dofs(const fall_n::DofMap&) {}
    void add_K(Mat) {}
    void add_internal_force(fall_n::petsc::DofField, fall_n::petsc::DofField) {}
    void add_K_T(fall_n::petsc::DofField, Mat) {}
    void commit(fall_n::petsc::DofField) {}
    // Missing: revert()

    std::size_t num_nodes() const { return 4; }
    std::size_t num_points() const { return 4; }
    PetscInt plex_id() const { return 0; }
};

TEST_CASE("FiniteElement concept requires revert")
{
    static_assert(fall_n::FiniteElement<MockElement>,
                  "MockElement with revert must satisfy FiniteElement");
    CHECK(fall_n::FiniteElement<MockElement>);

    static_assert(!fall_n::FiniteElement<IncompleteElement>,
                  "Element without revert must NOT satisfy FiniteElement");
    CHECK(!fall_n::FiniteElement<IncompleteElement>);

    // Concrete elements
    static_assert(fall_n::FiniteElement<fall_n::Element>, "FEM_Element must satisfy FiniteElement");
    CHECK(fall_n::FiniteElement<fall_n::Element>);

    static_assert(fall_n::FiniteElement<fall_n::elem::StructuralElement>,
                  "StructuralElement must satisfy FiniteElement");
    CHECK(fall_n::FiniteElement<fall_n::elem::StructuralElement>);
}

// =============================================================================
//  Element wraps and forwards revert
// =============================================================================

struct TrackingElement {
    bool committed = false;
    bool reverted = false;

    void declare_dofs(fall_n::DofMap&) {}
    void index_dofs(const fall_n::DofMap&) {}
    void add_K(Mat) {}
    void add_internal_force(fall_n::petsc::DofField, fall_n::petsc::DofField) {}
    void add_K_T(fall_n::petsc::DofField, Mat) {}
    void commit(fall_n::petsc::DofField) { committed = true; }
    void revert() { reverted = true; }

    std::size_t num_nodes() const { return 2; }
    std::size_t num_points() const { return 1; }
    PetscInt plex_id() const { return 0; }
};

struct LinearizationElement {
private:
    std::vector<PetscInt> dofs_{0, 1};

public:
    void declare_dofs(fall_n::DofMap&) {}
    void index_dofs(const fall_n::DofMap&) {}
    void add_K(Mat) {}
    void add_internal_force(fall_n::petsc::DofField, fall_n::petsc::DofField) {}
    void add_K_T(fall_n::petsc::DofField, Mat) {}
    void commit(fall_n::petsc::DofField) {}
    void revert() {}

    std::size_t num_nodes() const { return 2; }
    std::size_t num_points() const { return 1; }
    PetscInt plex_id() const { return 1; }

    Eigen::VectorXd gather(fall_n::petsc::DofField)
    {
        Eigen::VectorXd u(2);
        u << 1.0, 2.0;
        return u;
    }
    Eigen::VectorXd internal_force(const Eigen::VectorXd& u_e) { return 2.0 * u_e; }
    Eigen::MatrixXd K_T(const Eigen::VectorXd&) { return Eigen::Matrix2d::Identity(); }
    const std::vector<PetscInt>& dofs() const { return dofs_; }
};

TEST_CASE("wrappers forward revert")
{
    TrackingElement tracker;
    fall_n::Element fe(tracker);

    // Element deep-copies, so only the call itself is checked.
    CHECK_NOTHROW(fe.commit({}));
    CHECK_NOTHROW(fe.revert());

    // Same for StructuralElement
    fall_n::elem::StructuralElement se(TrackingElement{});
    CHECK_NOTHROW(se.commit({}));
    CHECK_NOTHROW(se.revert());
}

TEST_CASE("Element forwards the local linearization API")
{
    fall_n::Element fe(LinearizationElement{});

    const auto u_e = fe.gather({});
    const auto f_e = fe.internal_force(u_e);
    const auto K_e = fe.K_T(u_e);
    const auto& dofs = fe.dofs();

    // gather()
    REQUIRE(u_e.size() == 2);
    CHECK(std::abs(u_e[0] - 1.0) < 1.0e-14);
    // internal_force()
    REQUIRE(f_e.size() == 2);
    CHECK(std::abs(f_e[1] - 4.0) < 1.0e-14);
    // K_T()
    REQUIRE(K_e.rows() == 2);
    REQUIRE(K_e.cols() == 2);
    CHECK(std::abs(K_e(0, 0) - 1.0) < 1.0e-14);
    // dofs()
    REQUIRE(dofs.size() == 2);
    CHECK(dofs[1] == 1);
}

// =============================================================================
//  Heterogeneous container of a model of Element
// =============================================================================

TEST_CASE("a model of Element holds and iterates heterogeneous elements")
{
    using MixedModel = fall_n::Model<fall_n::Element, fall_n::mat::Solid3D, ndof>;
    static_assert(std::same_as<MixedModel::container_type, std::vector<fall_n::Element>>,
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
            elem.commit({});
            elem.revert();
        }
    }());
}

// =============================================================================
//  Strains and snapshot through the handle
// =============================================================================

TEST_CASE("a model of handles updates the strains and takes the snapshot of the elements")
{
    using SolidElement = fall_n::elem::Continuum<fall_n::mat::Solid3D>;
    const fall_n::Material<fall_n::mat::Solid3D> steel{fall_n::mat::LinearElastic3D{200.0, 0.3}};

    fall_n::Domain<dim> typed_domain;
    create_unit_cube(typed_domain);
    fall_n::Model<SolidElement> typed{typed_domain, steel};

    fall_n::Domain<dim> erased_domain;
    create_unit_cube(erased_domain);
    std::vector<fall_n::Element> handles;
    handles.emplace_back(SolidElement{&erased_domain.cell(0), steel});
    fall_n::Model<fall_n::Element, fall_n::mat::Solid3D, ndof> erased{erased_domain,
                                                                      std::move(handles)};

    // Base z = 0 fixed and one load at the corner (1, 1, 1); the solve recomputes the strains.
    const auto solve = [](auto& model) {
        model.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
        model.setup();
        model.add_load(7, 0.0, 0.01, -0.02);
        fall_n::LinearAnalysis analysis{model};
        REQUIRE(analysis.solve());
    };
    solve(typed);
    solve(erased);

    const auto expected = typed.snapshot();
    const auto state = erased.snapshot();
    REQUIRE(expected.num_elements() == 1);
    REQUIRE(state.num_elements() == 1);
    const auto& want = expected.elements[0].points;
    const auto& got = state.elements[0].points;
    REQUIRE(got.size() == want.size());
    double strain_scale = 0.0;
    for (std::size_t g = 0; g < want.size(); ++g) {
        for (std::size_t v = 0; v < 6; ++v) {
            CAPTURE(g);
            CAPTURE(v);
            strain_scale = std::max(strain_scale, std::abs(want[g].strain[v]));
            CHECK(got[g].strain[v] == doctest::Approx(want[g].strain[v]).epsilon(1e-12));
            CHECK(got[g].stress[v] == doctest::Approx(want[g].stress[v]).epsilon(1e-12));
        }
    }
    CHECK(strain_scale > 0.0);
}

// =============================================================================
//  State injection of a continuum element
// =============================================================================

TEST_CASE("a continuum element accepts set_variables only when every material point does")
{
    fall_n::Domain<dim> D;
    create_unit_cube(D);
    using SolidElement = fall_n::elem::Continuum<fall_n::mat::Solid3D>;

    const fall_n::Material<fall_n::mat::Solid3D> injectable{fall_n::mat::KoBathe3D{30.0}};
    const fall_n::Material<fall_n::mat::Solid3D> elastic{fall_n::mat::LinearElastic3D{200.0, 0.3}};
    REQUIRE(injectable.point().takes_variables());
    REQUIRE_FALSE(elastic.point().takes_variables());

    const SolidElement uniform{&D.cell(0), injectable};
    CHECK(uniform.takes_variables());

    // The first point accepts the state and the last one does not.
    const std::size_t n = D.cell(0).num_points();
    std::vector<fall_n::Material<fall_n::mat::Solid3D>> per_point;
    for (std::size_t g = 0; g < n; ++g)
        per_point.push_back(g + 1 < n ? injectable : elastic);
    const SolidElement mixed{&D.cell(0), std::move(per_point)};
    CHECK(mixed.points().takes_variables(0));
    CHECK_FALSE(mixed.points().takes_variables(n - 1));
    CHECK_FALSE(mixed.takes_variables());

    // The points read their committed state as the reference that set_variables takes; the elastic
    // point keeps none.
    CHECK(mixed.points().variables_ref(0));
    CHECK_FALSE(mixed.points().variables_ref(n - 1));

    // One material per integration point, no more and no fewer.
    CHECK_THROWS_AS((SolidElement{&D.cell(0), std::vector{injectable}}), fall_n::Error);
}

// =============================================================================
//  Revert of a material point through type erasure
// =============================================================================

TEST_CASE("a material point reverts through type erasure")
{
    using Space = fall_n::mat::Solid3D;
    using strain_type = typename Space::strain_type;

    // Elastic material: revert fully restores the state.
    fall_n::mat::LinearElastic3D elastic_site{200.0, 0.3};
    auto mat = fall_n::Material{elastic_site}.point();

    strain_type zero_strain{};
    auto C_0 = mat.tangent(zero_strain);

    strain_type strain{};
    strain[0] = 0.001;

    mat.commit(strain);
    mat.revert();

    auto C_after = mat.tangent(zero_strain);
    double diff = (C_0 - C_after).norm();
    CHECK(diff < 1e-14);

    // J2 plasticity: revert() after a commit has no trial to discard; the call must not fail.
    double E = 200.0, nu = 0.3, sigma_y = 0.5, H = 10.0;
    fall_n::mat::J2Plasticity<fall_n::mat::Solid3D> plastic_site{
        {.E = E, .nu = nu, .sigma_y = sigma_y, .H = H}};
    auto mat_p = fall_n::Material{plastic_site}.point();

    (void)mat_p.stress(strain);
    mat_p.commit(strain);
    CHECK_NOTHROW(mat_p.revert());
}

// =============================================================================
//  Elastic material revert is a safe no-op
// =============================================================================

TEST_CASE("elastic material revert is a no-op")
{
    using Space = fall_n::mat::Solid3D;
    using strain_type = typename Space::strain_type;

    fall_n::mat::LinearElastic3D elastic_site{200.0, 0.3};
    auto mat = fall_n::Material{elastic_site}.point();

    strain_type zero{};
    auto C_before = mat.tangent(zero);

    strain_type strain{};
    strain[0] = 0.001;
    mat.commit(strain);
    mat.revert();

    auto C_after = mat.tangent(zero);
    double diff = (C_before - C_after).norm();
    CHECK(diff < 1e-14);
}

// =============================================================================
//  Commit and revert chain on elem::Continuum
// =============================================================================

TEST_CASE("elem::Continuum commit and revert chain")
{
    using Space = fall_n::mat::Solid3D;

    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::LinearElastic3D elastic_site{200.0, 0.3};
    fall_n::Material<Space> mat{elastic_site};

    fall_n::Model<fall_n::elem::Continuum<Space, fall_n::kin::SmallStrain>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();

    Vec u_local;
    DMGetLocalVector(M.dm(), &u_local);
    VecSet(u_local, 0.0);

    CHECK_NOTHROW([&] {
        for (auto& elem : M.elements()) {
            elem.commit(fall_n::petsc::DofField{u_local});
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

TEST_CASE("revert after a converged SNES solve")
{
    using Space = fall_n::mat::Solid3D;

    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::LinearElastic3D elastic_site{200.0, 0.3};
    fall_n::Material<Space> mat{elastic_site};

    fall_n::Model<fall_n::elem::Continuum<Space, fall_n::kin::SmallStrain>> M{D, mat};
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

    // Reverting every element of the model after convergence is safe.
    CHECK_NOTHROW(M.revert());
}

// =============================================================================
//  Element type, space and DOF count of a Model
// =============================================================================

TEST_CASE("Model takes its element type, space and DOF count from the element")
{
    using SolidElement = fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>;
    using SolidModel = fall_n::Model<SolidElement>;

    static_assert(std::same_as<SolidModel::element_type, SolidElement>);
    static_assert(std::same_as<SolidModel::container_type, std::vector<SolidElement>>);
    static_assert(std::same_as<SolidModel::space_type, fall_n::mat::Solid3D>);
    static_assert(SolidModel::ndof == ndof);
    CHECK(SolidModel::dim == dim);

    // The type-erased handles declare no space and no DOF count, so their models name them.
    static_assert(std::same_as<fall_n::FrameModel::element_type, fall_n::elem::StructuralElement>);
    static_assert(fall_n::FrameModel::ndof == 6);
    using MixedModel = fall_n::Model<fall_n::Element, fall_n::mat::Solid3D, ndof>;
    static_assert(std::same_as<MixedModel::element_type, fall_n::Element>);
    CHECK(MixedModel::dim == dim);
}
