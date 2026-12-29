// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests of fall_n::transfer_state, which passes the accepted state of one model to another. A
// plastic bar moved in the middle of its load path to a model on a domain of its own ends the
// path with the bits of the bar that stayed. A second stage with one more cell starts with the
// state of the first in the common cells and virgin in the new one. Fields pair by name and tag,
// load factors by name, and frames of erased elements, with fibers and bars, pass theirs. An
// element that cannot take a history, or that stands on another cell, is counted. The demand of a
// failure criterion passes with the history of its point.

#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <petsc.h>

#include "check.hh"
#include "doctest.h"

#include <fall_n/DofMap.hh>
#include <fall_n/Domain.hh>
#include <fall_n/Error.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/Truss.hh>
#include <fall_n/elem/fields.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/Envelope.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mat/PointCriterion.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/transfer_state.hh>
#include <fall_n/util/log.hh>

namespace {

namespace elem = fall_n::elem;
namespace mat = fall_n::mat;
namespace petsc = fall_n::petsc;
using fall_n::ErrorKind;
using fall_n::TransferReport;
using Solid = elem::Continuum<mat::Solid3D, fall_n::kin::SmallStrain>;
using SolidModel = fall_n::Model<Solid>;
using Bar = elem::Truss<3>;

constexpr double pull = 0.01; // end displacement of a bar of three cells

// A row of cubes along x, four nodes per level; node ids grow with x, so the levels that two
// rows share have the same ids. The ids of the cells start at 10. The length is that of a cell.
void build_row(fall_n::Domain<3>& domain, std::size_t num_cells, double length = 1.0)
{
    PetscInt id = 0;
    for (std::size_t i = 0; i <= num_cells; ++i) {
        for (int k = 0; k < 2; ++k) {
            for (int j = 0; j < 2; ++j) {
                domain.add_node(id++, length * static_cast<double>(i), static_cast<double>(j),
                                static_cast<double>(k));
            }
        }
    }
    for (std::size_t c = 0; c < num_cells; ++c) {
        const auto first = static_cast<PetscInt>(4 * c);
        std::array<PetscInt, 8> nodes{first,     first + 4, first + 1, first + 5,
                                      first + 2, first + 6, first + 3, first + 7};
        domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{},
                                                            10 + c, nodes.data());
    }
    domain.build();
}

mat::J2Plasticity<mat::Solid3D> steel()
{
    return mat::J2Plasticity<mat::Solid3D>{{.E = 200.0, .nu = 0.3, .sigma_y = 0.25, .H = 10.0}};
}

// A row clamped at x = 0 whose last level is pulled along x.
struct Row {
    fall_n::Domain<3> domain;
    SolidModel model;
    std::size_t num_cells;

    explicit Row(
        std::size_t cells,
        const fall_n::Material<mat::Solid3D>& material = fall_n::Material<mat::Solid3D>{steel()})
        : model{(build_row(domain, cells), domain), material}, num_cells{cells}
    {
        model.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
        for (std::size_t n = 4 * num_cells; n < 4 * (num_cells + 1); ++n) {
            model.prescribe(n, 0, 0.0);
        }
        model.setup();
    }

    // Moves the end to x and solves.
    bool move_end(double x)
    {
        for (std::size_t n = 4 * num_cells; n < 4 * (num_cells + 1); ++n) {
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
double value(const ModelType& model, PetscInt dof)
{
    return values_of(model.displacement())[static_cast<std::size_t>(dof)];
}

template <class ModelType>
std::vector<double> internal_force(ModelType& model)
{
    const petsc::OwnedDofField f = petsc::duplicate(model.displacement());
    FALL_N_PETSC_CHECK(VecSet(f, 0.0));
    model.add_internal_force(petsc::DofField{model.displacement()}, f);
    return values_of(f);
}

// A field of a program that repeats under tags.
struct Opening {
    static constexpr std::string_view name = "opening";
    static constexpr std::size_t num_components = 2;
};

// Demand of a point: its strain along x against a limit.
struct StretchLimit {
    using space_type = mat::Solid3D;
    double limit{1.0e-3};

    void advance(const mat::CriterionInput<StretchLimit>& in,
                 mat::CriterionOutput<StretchLimit>& out) const
    {
        out.demand = std::abs(in.strain.components()[0]) / limit;
    }
};

static_assert(elem::HistoryTaking<Solid> && elem::HistoryTaking<Bar>);
static_assert(elem::HistoryTaking<fall_n::Element>);
static_assert(elem::HistoryTaking<elem::StructuralElement>);

} // namespace

TEST_CASE("a plastic bar goes on in another model with the same bits")
{
    Row stays{3};
    REQUIRE(stays.move_end(pull));
    REQUIRE(stays.move_end(0.5 * pull));

    Row moved{3};
    const TransferReport report = fall_n::transfer_state(stays.model, moved.model);
    CHECK(report == TransferReport{.num_nodes = 16, .num_elements = 3, .num_virgin = 0});
    CHECK(values_of(moved.model.displacement()) == values_of(stays.model.displacement()));
    CHECK(moved.model.load_factor() == stays.model.load_factor());
    CHECK(internal_force(moved.model) == internal_force(stays.model));

    REQUIRE(stays.move_end(1.5 * pull));
    REQUIRE(moved.move_end(1.5 * pull));
    CHECK(values_of(moved.model.displacement()) == values_of(stays.model.displacement()));
    CHECK(internal_force(moved.model) == internal_force(stays.model));

    // The displacement alone, on virgin points, is another state.
    Row virgin{3};
    REQUIRE(virgin.move_end(1.5 * pull));
    CHECK(internal_force(virgin.model) != internal_force(stays.model));
}

TEST_CASE("a second stage takes the state of the first and starts virgin elsewhere")
{
    Row first{2};
    REQUIRE(first.move_end(pull));
    Row second{3};
    const TransferReport report = fall_n::transfer_state(first.model, second.model);
    CHECK(report == TransferReport{.num_nodes = 12, .num_elements = 2, .num_virgin = 0});

    for (std::size_t id = 0; id < 16; ++id) {
        for (std::size_t c = 0; c < 3; ++c) {
            const double u = value(second.model, second.model.node(id).dof(c));
            CHECK(u == (id < 12 ? value(first.model, first.model.node(id).dof(c)) : 0.0));
        }
    }
    // At rest, the cells of the first stage keep the stress of their plastic strain, and the
    // new cell, which was never strained, has none.
    const auto strained = [](Row& row, std::size_t e) {
        const petsc::OwnedDofField zero = petsc::duplicate(row.model.displacement());
        const petsc::OwnedDofField f = petsc::duplicate(row.model.displacement());
        FALL_N_PETSC_CHECK(VecSet(zero, 0.0));
        FALL_N_PETSC_CHECK(VecSet(f, 0.0));
        row.model.elements()[e].add_internal_force(zero, f);
        FALL_N_PETSC_CHECK(VecAssemblyBegin(f));
        FALL_N_PETSC_CHECK(VecAssemblyEnd(f));
        PetscReal size = 0.0;
        FALL_N_PETSC_CHECK(VecNorm(f, NORM_2, &size));
        return size;
    };
    CHECK(strained(second, 0) == strained(first, 0));
    CHECK(strained(second, 0) > 0.0);
    CHECK(strained(second, 2) == 0.0);
}

TEST_CASE("the fields pair by name and tag, and the load factors by name")
{
    fall_n::Domain<3> domain;
    build_row(domain, 1);
    const fall_n::Material<mat::Solid3D> elastic{mat::LinearElastic3D{200.0, 0.3}};
    SolidModel before{domain, elastic};
    before.dof_map().declare<Opening>(5, 7);
    before.setup();
    SolidModel after{domain, elastic};
    after.dof_map().declare<Opening>(5, 9);
    after.dof_map().declare<Opening>(5, 7);
    after.dof_map().declare<Opening>(6, 7);
    after.setup();

    using Entries = std::vector<fall_n::DofMap::FieldEntry>;
    CHECK(before.dof_map().fields() ==
          Entries{{.name = "displacement", .tag = 0, .num_components = 3},
                  {.name = "opening", .tag = 7, .num_components = 2}});
    CHECK(before.dof_map().dofs(5, "opening", 7).front() ==
          before.dof_map().dofs<Opening>(5, 7).front());
    CHECK(before.dof_map().dofs(6, "opening", 7).empty());

    before.load_case("dead").add_load(3, 0.0, 0.0, 1.0);
    before.load_case("wind").add_load(3, 1.0, 0.0, 0.0);
    after.load_case("live").add_load(3, 0.0, 0.0, 1.0);
    after.load_case("dead").add_load(3, 0.0, 0.0, 1.0);
    before.set_load_factor(0.25);
    before.set_load_factor("dead", 1.2);
    before.set_load_factor("wind", 0.5);
    before.set_time(3.0);

    // Every unknown takes a value of its own, and the state is accepted.
    const petsc::OwnedDofField u = petsc::duplicate(before.displacement());
    PetscInt size = 0;
    FALL_N_PETSC_CHECK(VecGetLocalSize(u, &size));
    for (PetscInt i = 0; i < size; ++i) {
        FALL_N_PETSC_CHECK(VecSetValue(u, i, 1.0 + i, INSERT_VALUES));
    }
    FALL_N_PETSC_CHECK(VecAssemblyBegin(u));
    FALL_N_PETSC_CHECK(VecAssemblyEnd(u));
    before.commit(petsc::DofField{u});

    CHECK(fall_n::transfer_state(before, after).num_nodes == 8);
    for (std::size_t id = 0; id < 8; ++id) {
        for (std::size_t c = 0; c < 3; ++c) {
            CHECK(value(after, after.node(id).dof(c)) == value(before, before.node(id).dof(c)));
        }
    }
    const auto same = after.node(5).dofs<Opening>(7);
    const auto source = before.node(5).dofs<Opening>(7);
    CHECK(value(after, same[0]) == value(before, source[0]));
    CHECK(value(after, same[1]) == value(before, source[1]));
    for (const PetscInt dof : after.node(5).dofs<Opening>(9)) {
        CHECK(value(after, dof) == 0.0);
    }
    for (const PetscInt dof : after.node(6).dofs<Opening>(7)) {
        CHECK(value(after, dof) == 0.0);
    }

    CHECK(after.load_factor() == 0.25);
    CHECK(after.load_factor("dead") == 1.2);
    CHECK(after.load_factor("live") == 0.0);
    CHECK(after.time() == 3.0);
    CHECK(after.trial_time() == 3.0);
}

TEST_CASE("erased elements pass their history to elements of the same type")
{
    const fall_n::Material<mat::Uniaxial> hysteretic{
        mat::MenegottoPinto{{.E = 200.0, .fy = 0.4, .b = 0.01}}};
    const auto make = [&](fall_n::Domain<3>& domain, bool is_plastic) {
        domain.add_node(0, 0.0, 0.0, 0.0);
        domain.add_node(1, 1.0, 0.0, 0.0);
        std::array<PetscInt, 2> ends{0, 1};
        domain.add_cell<fall_n::mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<1>{}, 0, ends.data());
        domain.build();
        std::vector<elem::StructuralElement> elements;
        if (is_plastic) {
            elements.emplace_back(Bar{&domain.cell(0), hysteretic, 1.0});
        } else {
            const fall_n::Material<mat::Uniaxial> elastic{mat::LinearElastic1D{200.0}};
            elements.emplace_back(Bar{&domain.cell(0), elastic, 1.0});
        }
        auto model = std::make_unique<fall_n::FrameModel>(domain, std::move(elements));
        model->setup();
        return model;
    };
    fall_n::Domain<3> one;
    fall_n::Domain<3> two;
    fall_n::Domain<3> three;
    const auto before = make(one, true);
    const auto after = make(two, true);
    const auto elastic = make(three, false);

    const petsc::OwnedDofField u = petsc::duplicate(before->displacement());
    FALL_N_PETSC_CHECK(VecSet(u, 0.0));
    FALL_N_PETSC_CHECK(VecSetValue(u, before->node(1).dof(0), 0.02, INSERT_VALUES));
    FALL_N_PETSC_CHECK(VecAssemblyBegin(u));
    FALL_N_PETSC_CHECK(VecAssemblyEnd(u));
    before->commit(petsc::DofField{u});

    CHECK(fall_n::transfer_state(*before, *after) ==
          TransferReport{.num_nodes = 2, .num_elements = 1, .num_virgin = 0});
    CHECK(internal_force(*after) == internal_force(*before));

    // An elastic bar has no variables to take them: it is counted, and it stays virgin.
    const fall_n::util::Level level = fall_n::util::level();
    fall_n::util::set_level(fall_n::util::Level::error);
    CHECK(fall_n::transfer_state(*before, *elastic) ==
          TransferReport{.num_nodes = 2, .num_elements = 0, .num_virgin = 1});
    fall_n::util::set_level(level);
    CHECK(internal_force(*elastic)[static_cast<std::size_t>(elastic->node(1).dof(0))] ==
          doctest::Approx(200.0 * 0.02));
}

TEST_CASE("the demand of a criterion passes with the history of its point")
{
    const fall_n::Material<mat::Solid3D> followed =
        fall_n::Material<mat::Solid3D>{steel()}.with(mat::Envelope{StretchLimit{}});
    Row first{2, followed};
    REQUIRE(first.move_end(pull));
    REQUIRE(first.move_end(0.0));
    Row second{3, followed};
    CHECK(fall_n::transfer_state(first.model, second.model).num_elements == 2);
    const auto demand = [](Row& row, std::size_t e) {
        return row.model.elements()[e].points().demand(0);
    };
    CHECK(demand(first, 0) > 0.0);
    CHECK(demand(second, 0) == demand(first, 0));
    CHECK(demand(second, 1) == demand(first, 1));
    CHECK(demand(second, 2) == 0.0);
}

TEST_CASE("a history does not pass to a cell of another size")
{
    Row first{1};
    REQUIRE(first.move_end(pull));
    fall_n::Domain<3> domain;
    build_row(domain, 1, 0.5);
    SolidModel second{domain, fall_n::Material<mat::Solid3D>{steel()}};
    second.setup();
    const fall_n::util::Level level = fall_n::util::level();
    fall_n::util::set_level(fall_n::util::Level::error);
    CHECK(fall_n::transfer_state(first.model, second) ==
          TransferReport{.num_nodes = 8, .num_elements = 0, .num_virgin = 1});
    fall_n::util::set_level(level);
}

TEST_CASE("a transfer needs the unknowns of both models")
{
    fall_n::Domain<3> domain;
    build_row(domain, 1);
    const fall_n::Material<mat::Solid3D> material{steel()};
    SolidModel ready{domain, material};
    ready.setup();
    SolidModel open{domain, material};
    CHECK_THROWS_KIND(fall_n::transfer_state(ready, open), ErrorKind::usage);
    CHECK_THROWS_KIND(fall_n::transfer_state(open, ready), ErrorKind::usage);
}
