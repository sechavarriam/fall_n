// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests of a model of several element types, Model<Solid, Bar>, and of its container
// elem::ElementBlocks. A row of plastic cubes with hysteretic bars along its edges is built twice,
// with the elements in blocks and in the type-erased handle, and in the same order. Every
// operator of the two models has the same bits, and so has the path of a nonlinear analysis with
// an unloading. The assembly by type agrees with them to rounding. The history passes between the
// two forms and from a model of solids alone. The container gives its elements in the order in
// which they came and by type.

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <iterator>
#include <ranges>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <petsc.h>

#include "check.hh"
#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Element.hh>
#include <fall_n/ExplicitAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/ElementBlocks.hh>
#include <fall_n/elem/ElementRef.hh>
#include <fall_n/elem/Truss.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/io/DamageTracker.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/Envelope.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mat/PointCriterion.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/PointDemand.hh>
#include <fall_n/solve/Trigger.hh>
#include <fall_n/transfer_state.hh>

namespace {

namespace elem = fall_n::elem;
namespace mat = fall_n::mat;
namespace petsc = fall_n::petsc;
namespace solve = fall_n::solve;
using Solid = elem::Continuum<mat::Solid3D, fall_n::kin::SmallStrain>;
using Bar = elem::Truss<3>;
using Blocks = elem::ElementBlocks<Solid, Bar>;
using Handle = fall_n::Element<3>;
using BlockModel = fall_n::Model<Solid, Bar>;

constexpr std::size_t num_cubes = 3;

// A row of unit cubes along x with four nodes per level, and after each cube one bar along two
// of its edges, so that cubes and bars alternate in the order of the cells.
void build_row(fall_n::Domain<3>& domain)
{
    PetscInt id = 0;
    for (std::size_t i = 0; i <= num_cubes; ++i) {
        for (int k = 0; k < 2; ++k) {
            for (int j = 0; j < 2; ++j) {
                domain.add_node(id++, static_cast<double>(i), static_cast<double>(j),
                                static_cast<double>(k));
            }
        }
    }
    std::size_t cell = 0;
    for (std::size_t c = 0; c < num_cubes; ++c) {
        const auto first = static_cast<PetscInt>(4 * c);
        std::array<PetscInt, 8> nodes{first,     first + 4, first + 1, first + 5,
                                      first + 2, first + 6, first + 3, first + 7};
        domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{},
                                                            cell++, nodes.data());
        for (const PetscInt edge : {0, 3}) {
            std::array<PetscInt, 2> ends{first + edge, first + edge + 4};
            domain.add_cell<fall_n::mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<1>{}, cell++,
                                                          ends.data());
        }
    }
    domain.build();
}

// Demand of a point of a solid: its strain along x against a limit.
struct StretchLimit {
    using space_type = mat::Solid3D;
    double limit{1.0e-3};

    void advance(const mat::CriterionInput<StretchLimit>& in,
                 mat::CriterionOutput<StretchLimit>& out) const
    {
        out.demand = std::abs(in.strain.components()[0]) / limit;
    }
};

Solid cube(fall_n::Domain<3>& domain, std::size_t cell)
{
    const fall_n::Material<mat::Solid3D> plastic{
        mat::J2Plasticity<mat::Solid3D>{{.E = 200.0, .nu = 0.3, .sigma_y = 0.25, .H = 10.0}}};
    return Solid{&domain.cell(cell), plastic.with(mat::Envelope{StretchLimit{}})};
}

Bar edge(fall_n::Domain<3>& domain, std::size_t cell)
{
    const fall_n::Material<mat::Uniaxial> hysteretic{
        mat::MenegottoPinto{{.E = 2000.0, .fy = 4.0, .b = 0.01}}};
    return Bar{&domain.cell(cell), hysteretic, 0.05};
}

Blocks in_blocks(fall_n::Domain<3>& domain)
{
    Blocks elements;
    for (std::size_t c = 0; c < domain.num_cells(); ++c) {
        if (c % 3 == 0) {
            elements.push_back(cube(domain, c));
        } else {
            elements.push_back(edge(domain, c));
        }
    }
    return elements;
}

std::vector<Handle> in_handles(fall_n::Domain<3>& domain)
{
    std::vector<Handle> elements;
    for (std::size_t c = 0; c < domain.num_cells(); ++c) {
        if (c % 3 == 0) {
            elements.emplace_back(cube(domain, c));
        } else {
            elements.emplace_back(edge(domain, c));
        }
    }
    return elements;
}

// The row clamped at x = 0, whose last level is moved along x.
template <class ModelType>
struct Row {
    fall_n::Domain<3> domain;
    ModelType model;

    template <class Make>
    explicit Row(Make make) : model{(build_row(domain), domain), make(domain)}
    {
        model.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
        for (std::size_t n = 4 * num_cubes; n < 4 * (num_cubes + 1); ++n) {
            model.prescribe(n, 0, 0.0);
        }
        model.set_density(2.0e-3);
        model.setup();
    }

    // Moves the end to x and solves.
    bool move_end(double x)
    {
        for (std::size_t n = 4 * num_cubes; n < 4 * (num_cubes + 1); ++n) {
            model.queue_prescribed(n, 0, x);
        }
        model.flush_prescribed();
        fall_n::NonlinearAnalysis analysis{model};
        return analysis.solve();
    }
};

std::vector<double> values_of(Vec v)
{
    PetscInt size = 0;
    const PetscScalar* data = nullptr;
    FALL_N_PETSC_CHECK(VecGetLocalSize(v, &size));
    FALL_N_PETSC_CHECK(VecGetArrayRead(v, &data));
    std::vector<double> out(data, data + size);
    FALL_N_PETSC_CHECK(VecRestoreArrayRead(v, &data));
    return out;
}

template <class ModelType>
std::vector<double> internal_force(ModelType& model)
{
    const petsc::OwnedDofField f = petsc::duplicate(model.displacement());
    FALL_N_PETSC_CHECK(VecSet(f, 0.0));
    model.add_internal_force(petsc::DofField{model.displacement()}, f);
    return values_of(f);
}

bool are_equal(Mat a, Mat b)
{
    PetscBool equal = PETSC_FALSE;
    REQUIRE(MatEqual(a, b, &equal) == PETSC_SUCCESS);
    return equal == PETSC_TRUE;
}

// An element that adds no mass and takes no body force.
struct Massless {
    static constexpr std::size_t dim = 3;

    void declare_dofs(fall_n::DofMap&) {}
    void index_dofs(const fall_n::DofMap&) {}
    void add_K(Mat) {}
    void add_internal_force(petsc::DofField, petsc::DofField) {}
    void add_K_T(petsc::DofField, Mat) {}
    void commit(petsc::DofField) {}
    void revert() {}
    [[nodiscard]] std::size_t num_nodes() const { return 0; }
    [[nodiscard]] std::size_t num_points() const { return 0; }
    [[nodiscard]] PetscInt plex_id() const { return 0; }
};

// The range: random access over references, in both forms.
static_assert(std::ranges::random_access_range<Blocks>);
static_assert(std::ranges::sized_range<const Blocks>);
static_assert(std::same_as<std::ranges::range_reference_t<Blocks>, elem::ElementRef<Solid, Bar>>);
static_assert(std::same_as<std::ranges::range_reference_t<const Blocks>,
                           elem::ElementRef<const Solid, const Bar>>);
static_assert(std::same_as<BlockModel::container_type, Blocks>);
static_assert(std::same_as<fall_n::Model<Solid>::container_type, std::vector<Solid>>);
static_assert(BlockModel::dim == 3);

// A reference is an element for a model, and a read-only one changes nothing.
static_assert(fall_n::FiniteElement<elem::ElementRef<Solid, Bar>>);
static_assert(elem::KernelEvaluating<elem::ElementRef<Solid, Bar>>);
static_assert(!elem::ResidualTerm<elem::ElementRef<const Solid, const Bar>>);
static_assert(
    std::convertible_to<elem::ElementRef<Solid, Bar>, elem::ElementRef<const Solid, const Bar>>);
static_assert(
    !std::convertible_to<elem::ElementRef<const Solid, const Bar>, elem::ElementRef<Solid, Bar>>);

// What one type lacks, the model of the list lacks, and the compiler says so. A model of handles
// answers at run time.
static_assert(solve::MassAssembling<BlockModel> && solve::MassLumping<BlockModel>);
static_assert(!solve::MassAssembling<fall_n::Model<Solid, Massless>>);
static_assert(!solve::MassLumping<fall_n::Model<Solid, Massless>>);
static_assert(solve::MassAssembling<fall_n::FrameModel<3>>);

} // namespace

TEST_CASE("the blocks give their elements in the order in which they came and by type")
{
    fall_n::Domain<3> domain;
    build_row(domain);
    Blocks elements = in_blocks(domain);

    REQUIRE(elements.size() == 9);
    CHECK(elements.block<Solid>().size() == 3);
    CHECK(elements.block<Bar>().size() == 6);
    CHECK(std::ranges::equal(elements.positions<Solid>(), std::array<std::size_t, 3>{0, 3, 6}));
    for (std::size_t e = 0; e < elements.size(); ++e) {
        const bool is_solid = e % 3 == 0;
        CHECK((elements[e].as<Solid>() != nullptr) == is_solid);
        CHECK((elements[e].as<Bar>() != nullptr) == !is_solid);
        CHECK(elements[e].as<Handle>() == nullptr);
        CHECK(elements[e].num_nodes() == (is_solid ? 8 : 2));
        CHECK(elements[e].plex_id() == static_cast<PetscInt>(e));
    }
    CHECK(elements[3].as<Solid>() == &elements.block<Solid>()[1]);
    CHECK(std::ranges::count_if(std::as_const(elements),
                                [](const auto& element) { return element.num_nodes() == 2; }) == 6);

    // A copy has elements of its own.
    const Blocks copy = elements;
    CHECK(copy[0].as<Solid>() != std::as_const(elements)[0].as<Solid>());
    CHECK(Blocks{}.empty());
}

TEST_CASE("a model of blocks assembles the same bits as one of handles")
{
    Row<BlockModel> blocks{in_blocks};
    Row<fall_n::FrameModel<3>> handles{in_handles};

    // A path that yields both materials, unloads and goes on.
    for (const double x : {0.004, 0.012, 0.002, 0.016}) {
        REQUIRE(blocks.move_end(x));
        REQUIRE(handles.move_end(x));
        CHECK(values_of(blocks.model.displacement()) == values_of(handles.model.displacement()));
        CHECK(internal_force(blocks.model) == internal_force(handles.model));
    }

    const auto check = [&](auto assemble) {
        const petsc::OwnedMat a = blocks.model.make_matrix();
        const petsc::OwnedMat b = handles.model.make_matrix();
        assemble(blocks.model, a);
        assemble(handles.model, b);
        CHECK(are_equal(a, b));
    };
    check([](auto& model, Mat A) { model.assemble_K(A); });
    check([](auto& model, Mat A) { model.assemble_M(A); });
    check([](auto& model, Mat A) {
        const petsc::OwnedUnknowns u = model.make_vector();
        model.unknowns(u);
        model.assemble_K_T(u, A);
        model.assemble_K_sigma(u, A);
    });
    const petsc::OwnedUnknowns m = blocks.model.make_vector();
    const petsc::OwnedUnknowns n = handles.model.make_vector();
    blocks.model.lumped_mass(m);
    handles.model.lumped_mass(n);
    CHECK(values_of(m) == values_of(n));
}

TEST_CASE("the assembly by type agrees with the order of arrival to rounding")
{
    Row<BlockModel> arrival{in_blocks};
    Row<BlockModel> by_type{in_blocks};
    CHECK(by_type.model.assembly_order() == elem::AssemblyOrder::arrival);
    by_type.model.set_assembly_order(elem::AssemblyOrder::by_type);
    CHECK(by_type.model.assembly_order() == elem::AssemblyOrder::by_type);

    // The largest difference between two lists, relative to the largest value of the second.
    const auto gap = [](const std::vector<double>& a, const std::vector<double>& b) {
        REQUIRE(a.size() == b.size());
        double difference = 0.0;
        double largest = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            difference = std::max(difference, std::abs(a[i] - b[i]));
            largest = std::max(largest, std::abs(b[i]));
        }
        return difference / largest;
    };
    // A yielding path: the tolerance of Newton is far above the rounding of a sum.
    for (const double x : {0.004, 0.012, 0.002}) {
        REQUIRE(arrival.move_end(x));
        REQUIRE(by_type.move_end(x));
    }
    CHECK(gap(values_of(by_type.model.displacement()), values_of(arrival.model.displacement())) <
          1e-9);

    // The operators at one state, that of the first model.
    fall_n::transfer_state(arrival.model, by_type.model);
    CHECK(gap(internal_force(by_type.model), internal_force(arrival.model)) < 1e-14);
    const auto check = [&](auto assemble) {
        const petsc::OwnedMat a = by_type.model.make_matrix();
        const petsc::OwnedMat b = arrival.model.make_matrix();
        assemble(by_type.model, a);
        assemble(arrival.model, b);
        PetscReal size = 0.0;
        PetscReal difference = 0.0;
        FALL_N_PETSC_CHECK(MatNorm(b, NORM_FROBENIUS, &size));
        FALL_N_PETSC_CHECK(MatAXPY(a, -1.0, b, SAME_NONZERO_PATTERN));
        FALL_N_PETSC_CHECK(MatNorm(a, NORM_FROBENIUS, &difference));
        CHECK(difference < 1e-14 * size);
    };
    check([](auto& model, Mat A) { model.assemble_K(A); });
    check([](auto& model, Mat A) { model.assemble_M(A); });
    check([](auto& model, Mat A) {
        const petsc::OwnedUnknowns u = model.make_vector();
        model.unknowns(u);
        model.assemble_K_T(u, A);
    });
    const petsc::OwnedUnknowns m = by_type.model.make_vector();
    const petsc::OwnedUnknowns n = arrival.model.make_vector();
    by_type.model.lumped_mass(m);
    arrival.model.lumped_mass(n);
    CHECK(gap(values_of(m), values_of(n)) < 1e-14);
}

TEST_CASE("a checkpoint of a model of blocks returns to its state")
{
    Row<BlockModel> row{in_blocks};
    REQUIRE(row.move_end(0.012));
    const auto kept = row.model.checkpoint();
    const std::vector<double> force = internal_force(row.model);

    REQUIRE(row.move_end(-0.01));
    CHECK(internal_force(row.model) != force);
    row.model.restore(kept);
    CHECK(internal_force(row.model) == force);
}

TEST_CASE("the history passes between blocks, handles and a model of one type")
{
    Row<BlockModel> blocks{in_blocks};
    REQUIRE(blocks.move_end(0.012));
    REQUIRE(blocks.move_end(0.004));

    Row<fall_n::FrameModel<3>> handles{in_handles};
    CHECK(fall_n::transfer_state(blocks.model, handles.model).num_elements == 9);
    CHECK(internal_force(handles.model) == internal_force(blocks.model));

    Row<BlockModel> again{in_blocks};
    CHECK(fall_n::transfer_state(handles.model, again.model).num_elements == 9);
    CHECK(internal_force(again.model) == internal_force(blocks.model));
}

TEST_CASE("the readers of a model read a model of blocks")
{
    Row<BlockModel> blocks{in_blocks};
    Row<fall_n::FrameModel<3>> handles{in_handles};
    REQUIRE(blocks.move_end(0.012));
    REQUIRE(handles.move_end(0.012));

    // The snapshots of the points, through a const model.
    const BlockModel& model = blocks.model;
    for (std::size_t e = 0; e < model.elements().size(); ++e) {
        const auto points = model.elements()[e].point_snapshots(model.displacement());
        const auto others =
            handles.model.elements()[e].point_snapshots(handles.model.displacement());
        REQUIRE(points.size() == others.size());
        for (std::size_t p = 0; p < points.size(); ++p) {
            CHECK(points[p].stress == others[p].stress);
            CHECK(points[p].position == others[p].position);
        }
    }
    CHECK(model.snapshot().elements.size() == 9);

    // The demand of the points, by a criterion that reads any element.
    fall_n::io::DamageTracker<BlockModel> tracker{solve::PointDemand{}};
    fall_n::io::DamageTracker<fall_n::FrameModel<3>> other{solve::PointDemand{}};
    tracker.on_step(solve::StepEvent{}, model);
    other.on_step(solve::StepEvent{}, handles.model);
    REQUIRE(tracker.ranking().size() == 3);
    REQUIRE(other.ranking().size() == 3);
    CHECK(tracker.ranking()[0].ratio == other.ranking()[0].ratio);
    CHECK(tracker.ranking()[0].element == other.ranking()[0].element);

    auto [director, trigger] = solve::pause_on_damage<BlockModel>(solve::PointDemand{}, 1.0);
    CHECK(director(solve::StepEvent{}, model) == solve::StepVerdict::pause);
    CHECK(trigger->element == tracker.ranking()[0].element);
}
