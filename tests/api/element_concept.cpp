// Tests for the FiniteElement concept, the FEM_Element and StructuralElement wrappers, the space
// and DOF count that every element declares and the element storage of Model.

#include <concepts>
#include <vector>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/FiniteElement.hh>
#include <fall_n/Element.hh>
#include <fall_n/Model.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/Shell.hh>
#include <fall_n/elem/TimoshenkoBeam.hh>
#include <fall_n/elem/Truss.hh>
#include <fall_n/mat/ConstitutiveSpace.hh>
#include <fall_n/xfem/Continuum.hh>

// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
//  Mock elements (minimal FiniteElement implementations)
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

struct MockContinuum {
    int nodes_  = 4;
    int gps_    = 4;
    PetscInt id_ = 10;

    void declare_dofs()                {}
    void add_K(Mat)                         {}
    void add_internal_force(Vec, Vec)     {}
    void add_K_T(Vec, Mat)    {}
    void commit(Vec)            {}
    void revert()               {}

    std::size_t num_nodes()              const { return static_cast<std::size_t>(nodes_); }
    std::size_t num_points() const { return static_cast<std::size_t>(gps_); }
    PetscInt    plex_id()               const { return id_; }
};

struct MockBeam {
    void declare_dofs()                {}
    void add_K(Mat)                         {}
    void add_internal_force(Vec, Vec)     {}
    void add_K_T(Vec, Mat)    {}
    void commit(Vec)            {}
    void revert()               {}

    std::size_t num_nodes()              const { return 2; }
    std::size_t num_points() const { return 3; }
    PetscInt    plex_id()               const { return 99; }
};

// A type that does NOT satisfy FiniteElement
struct NotAnElement {
    int x = 0;
};


// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
//  Compile-time checks
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

// 1. Mocks satisfy FiniteElement
static_assert( fall_n::FiniteElement<MockContinuum>);
static_assert( fall_n::FiniteElement<MockBeam>);
static_assert(!fall_n::FiniteElement<NotAnElement>);
static_assert(!fall_n::FiniteElement<int>);

// 2. FEM_Element (type-erased wrapper) satisfies FiniteElement
//    (also asserted inside FEM_Element.hh itself)
static_assert( fall_n::FiniteElement<fall_n::elem::FEM_Element>);

// 3. ContinuumElement satisfies FiniteElement for all solid policies
static_assert( fall_n::FiniteElement<fall_n::elem::Continuum<fall_n::mat::Solid3D>>);
static_assert( fall_n::FiniteElement<fall_n::elem::Continuum<fall_n::mat::Plane2D>>);

// 4. Every element declares its constitutive space and its DOFs per node.
template <typename E, typename Space, std::size_t ndof>
constexpr bool declares = std::same_as<typename E::space_type, Space> && E::ndof == ndof;

static_assert(declares<fall_n::elem::Continuum<fall_n::mat::Solid3D>, fall_n::mat::Solid3D, 3>);
static_assert(declares<fall_n::elem::Continuum<fall_n::mat::Plane2D>, fall_n::mat::Plane2D, 2>);
static_assert(declares<fall_n::elem::Truss<3>, fall_n::mat::Uniaxial, 3>);
static_assert(declares<fall_n::elem::Truss<2, 3>, fall_n::mat::Uniaxial, 2>);
static_assert(declares<fall_n::elem::Beam<fall_n::mat::Timoshenko3D>, fall_n::mat::Timoshenko3D, 6>);
static_assert(declares<fall_n::elem::Beam<fall_n::mat::Timoshenko2D>, fall_n::mat::Timoshenko2D, 3>);
static_assert(declares<fall_n::elem::TimoshenkoBeam<3>, fall_n::mat::Timoshenko3D, 6>);
static_assert(declares<fall_n::elem::MITC4<>, fall_n::mat::Shell3D, 6>);
static_assert(declares<fall_n::elem::MITC9<>, fall_n::mat::Shell3D, 6>);
static_assert(declares<fall_n::xfem::Continuum<fall_n::mat::Solid3D>, fall_n::mat::Solid3D, 3>);

// 5. Model takes its space and DOF count from the element, and its dimension from the space or
//    from the element when the element declares it (the truss, whose law is uniaxial). A model
//    of type-erased handles names the space and the DOF count.
using SolidModel = fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D>>;
static_assert(std::same_as<SolidModel,
    fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D>, fall_n::mat::Solid3D, 3>>);
static_assert(SolidModel::dim == 3 && SolidModel::ndof == 3);
static_assert(fall_n::Model<fall_n::elem::Truss<3>>::dim == 3);
static_assert(fall_n::Model<fall_n::elem::Beam<fall_n::mat::Timoshenko2D>>::dim == 2);
static_assert(fall_n::FrameModel::dim == 3 && fall_n::FrameModel::ndof == 6);
static_assert(std::same_as<fall_n::FrameModel::space_type, fall_n::mat::Timoshenko3D>);

// 6. Model stores its element type by value: a concrete element, or a type-erased handle for a
//    model that mixes element types.
static_assert(std::same_as<fall_n::Model<MockContinuum, fall_n::mat::Solid3D, 3>::container_type,
                           std::vector<MockContinuum>>);
static_assert(std::same_as<
    fall_n::Model<fall_n::elem::FEM_Element, fall_n::mat::Solid3D, 3>::container_type,
    std::vector<fall_n::elem::FEM_Element>>);
static_assert(std::same_as<fall_n::FrameModel::container_type,
                           std::vector<fall_n::elem::StructuralElement>>);
static_assert(std::same_as<fall_n::FrameModel::element_type, fall_n::elem::StructuralElement>);

// 7. StructuralElement satisfies FiniteElement
static_assert( fall_n::FiniteElement<fall_n::elem::StructuralElement>);


// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
//  Runtime tests
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

TEST_CASE("FEM_Element wraps an element and answers topology queries") {
    fall_n::elem::FEM_Element fe(MockContinuum{.nodes_ = 8, .gps_ = 27, .id_ = 42});

    CHECK(fe.num_nodes()              == 8);
    CHECK(fe.num_points() == 27);
    CHECK(fe.plex_id()               == 42);
}

TEST_CASE("FEM_Element forwards the assembly methods") {
    fall_n::elem::FEM_Element fe(MockContinuum{});

    // The mock ignores the PETSc arguments.
    CHECK_NOTHROW(fe.declare_dofs());
    CHECK_NOTHROW(fe.add_K(nullptr));
    CHECK_NOTHROW(fe.add_internal_force(nullptr, nullptr));
    CHECK_NOTHROW(fe.add_K_T(nullptr, nullptr));
    CHECK_NOTHROW(fe.commit(nullptr));
}

TEST_CASE("FEM_Element copy keeps the values") {
    fall_n::elem::FEM_Element original(MockContinuum{.nodes_ = 5, .gps_ = 10, .id_ = 55});
    fall_n::elem::FEM_Element copied(original);

    CHECK(copied.num_nodes()              == 5);
    CHECK(copied.num_points() == 10);
    CHECK(copied.plex_id()               == 55);

    // The original is unaffected.
    CHECK(original.num_nodes() == 5);
}

TEST_CASE("FEM_Element copy assignment") {
    fall_n::elem::FEM_Element a(MockContinuum{.nodes_ = 3, .gps_ = 1, .id_ = 33});
    fall_n::elem::FEM_Element b(MockBeam{});                     // different type inside

    b = a;

    CHECK(b.num_nodes() == 3);
    CHECK(b.plex_id()  == 33);
}

TEST_CASE("FEM_Element move construction") {
    fall_n::elem::FEM_Element original(MockContinuum{.nodes_ = 7, .gps_ = 14, .id_ = 77});
    fall_n::elem::FEM_Element moved(std::move(original));

    CHECK(moved.num_nodes() == 7);
    CHECK(moved.plex_id()  == 77);
}

TEST_CASE("FEM_Element move assignment") {
    fall_n::elem::FEM_Element a(MockContinuum{.nodes_ = 9, .gps_ = 3, .id_ = 91});
    fall_n::elem::FEM_Element b(MockBeam{});

    b = std::move(a);

    CHECK(b.num_nodes() == 9);
    CHECK(b.plex_id()  == 91);
}

TEST_CASE("FEM_Element built from an FEM_Element moves instead of wrapping twice") {
    fall_n::elem::FEM_Element inner(MockContinuum{.nodes_ = 6, .gps_ = 12, .id_ = 66});
    fall_n::elem::FEM_Element outer(std::move(inner));

    CHECK(outer.num_nodes() == 6);
    CHECK(outer.plex_id()  == 66);
}

TEST_CASE("the container of a model of FEM_Element holds heterogeneous elements") {
    fall_n::Model<fall_n::elem::FEM_Element, fall_n::mat::Solid3D, 3>::container_type elements;

    elements.emplace_back(MockContinuum{.nodes_ = 4, .gps_ = 4, .id_ = 1});
    elements.emplace_back(MockBeam{});          // 2 nodes, 3 gps, id=99
    elements.emplace_back(MockContinuum{.nodes_ = 8, .gps_ = 8, .id_ = 2});

    REQUIRE(elements.size() == 3);
    CHECK(elements[0].num_nodes() == 4);
    CHECK(elements[0].plex_id()  == 1);
    CHECK(elements[1].num_nodes() == 2);
    CHECK(elements[1].plex_id()  == 99);
    CHECK(elements[2].num_nodes() == 8);
    CHECK(elements[2].plex_id()  == 2);

    // The assembly loop a model or analysis runs
    for (auto& e : elements) {
        e.declare_dofs();
        e.add_K(nullptr);
        e.add_internal_force(nullptr, nullptr);
        e.add_K_T(nullptr, nullptr);
        e.commit(nullptr);
    }
}

TEST_CASE("the container of a model of one element type holds that type") {
    fall_n::Model<MockContinuum, fall_n::mat::Solid3D, 3>::container_type elements;

    elements.emplace_back(MockContinuum{.nodes_ = 4, .gps_ = 4, .id_ = 10});
    elements.emplace_back(MockContinuum{.nodes_ = 4, .gps_ = 4, .id_ = 11});
    elements.emplace_back(MockContinuum{.nodes_ = 4, .gps_ = 4, .id_ = 12});

    REQUIRE(elements.size() == 3);
    CHECK(elements[0].plex_id() == 10);
    CHECK(elements[2].plex_id() == 12);

    for (auto& e : elements) {
        e.add_K(nullptr);
        e.add_internal_force(nullptr, nullptr);
    }
}

// A function constrained by FiniteElement accepts any conforming type.
template <fall_n::FiniteElement E>
bool generic_assembly_check(E& element) {
    element.declare_dofs();
    element.add_K(nullptr);
    return element.num_nodes() > 0;
}

TEST_CASE("generic function constrained by the concept") {
    MockContinuum mc{.nodes_ = 4, .gps_ = 4, .id_ = 1};
    MockBeam      mb;
    fall_n::elem::FEM_Element   fe(MockContinuum{.nodes_ = 8, .gps_ = 8, .id_ = 2});

    CHECK(generic_assembly_check(mc));
    CHECK(generic_assembly_check(mb));
    CHECK(generic_assembly_check(fe));
}

TEST_CASE("StructuralElement wraps a structural element") {
    fall_n::elem::StructuralElement se(MockBeam{});

    CHECK(se.num_nodes()              == 2);
    CHECK(se.num_points() == 3);
    CHECK(se.plex_id()               == 99);

    // The assembly loop works through type erasure.
    se.declare_dofs();
    se.add_K(nullptr);
    se.add_internal_force(nullptr, nullptr);
    se.add_K_T(nullptr, nullptr);
    se.commit(nullptr);
}

TEST_CASE("StructuralElement copy and move") {
    fall_n::elem::StructuralElement se1(MockBeam{});
    fall_n::elem::StructuralElement se2 = se1;  // copy

    CHECK(se2.num_nodes()  == 2);
    CHECK(se2.plex_id()   == 99);

    fall_n::elem::StructuralElement se3 = std::move(se1);
    CHECK(se3.plex_id() == 99);
}

TEST_CASE("the container of a FrameModel holds mixed element kinds") {
    fall_n::FrameModel::container_type elements;

    elements.emplace_back(MockBeam{});
    elements.emplace_back(MockContinuum{.nodes_ = 8, .gps_ = 8, .id_ = 55});

    REQUIRE(elements.size() == 2);
    CHECK(elements[0].num_nodes() == 2);
    CHECK(elements[1].num_nodes() == 8);
    CHECK(elements[1].plex_id()  == 55);

    for (auto& e : elements) {
        e.add_K(nullptr);
        e.add_internal_force(nullptr, nullptr);
    }
}
