// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the load cases of a model. A case has a name, its own loads and its own load factor in
// the two slots of the state, and the external force of the model is the sum of the cases at
// their factors. Loads enter a case through its handle, before or after setup, and a load
// combination sets the factors of the cases that it names and leaves the others.

#include <cstddef>
#include <string_view>
#include <utility>
#include <vector>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Error.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/LoadCombination.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/petsc/vec.hh>

namespace {

namespace petsc = fall_n::petsc;
namespace bc = fall_n::bc;

using Solid = fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>;
using SolidModel = fall_n::Model<Solid>;

/// An elastic bar of four cells along z, clamped at z = 0.
struct Bar {
    std::pair<fall_n::Domain<3>, fall_n::mesh::BoxGrid> mesh; ///< domain and grid of the bar
    SolidModel model;

    /// \param set_up  false leaves the model before its setup
    explicit Bar(bool set_up = true)
        : mesh{fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = 1.0,
                                                            .height = 1.0,
                                                            .length = 4.0,
                                                            .num_cells_x = 1,
                                                            .num_cells_y = 1,
                                                            .num_cells_z = 4})},
          model{mesh.first, fall_n::mat::LinearElastic3D{200.0, 0.3}}
    {
        model.fix(bc::OnPlane{.axis = 2, .at = 0.0});
        if (set_up) {
            model.setup();
        }
    }

    /// Node of the top face.
    [[nodiscard]] std::size_t top(int i, int j) const
    {
        return static_cast<std::size_t>(mesh.second.node_id(i, j, 4));
    }
};

double largest(Vec v)
{
    PetscReal norm = 0.0;
    REQUIRE(VecNorm(v, NORM_INFINITY, &norm) == PETSC_SUCCESS);
    return static_cast<double>(norm);
}

double total(Vec v)
{
    PetscScalar sum = 0.0;
    REQUIRE(VecSum(v, &sum) == PETSC_SUCCESS);
    return static_cast<double>(sum);
}

/// The loads of a case passed to the unknowns.
petsc::OwnedUnknowns on_unknowns(SolidModel& model, petsc::DofField loads)
{
    petsc::OwnedUnknowns f = model.make_vector();
    petsc::to_unknowns(model.dm(), loads, ADD_VALUES, f);
    return f;
}

} // namespace

TEST_CASE("a load case with a name keeps its own loads")
{
    Bar bar;
    auto& model = bar.model;

    model.add_load(bar.top(0, 0), 1.0, 0.0, 0.0);
    const auto dead = model.load_case("dead");
    dead.add_load(bar.top(1, 1), 0.0, 0.0, -2.0);

    CHECK(dead.name() == "dead");
    CHECK(model.load_case("").name().empty());
    CHECK(model.has_load_case("dead"));
    CHECK(model.has_load_case(""));
    CHECK_FALSE(model.has_load_case("live"));

    // Asking for the case again gives the same case and creates none.
    model.load_case("dead").add_load(bar.top(1, 1), 0.0, 0.0, -1.0);
    const std::vector<std::string_view> names = model.load_cases();
    REQUIRE(names.size() == 1);
    CHECK(names[0] == "dead");

    CHECK(largest(model.loads()) == 1.0);
    CHECK(largest(model.loads("dead")) == 3.0);
    CHECK(model.loads("").get() == model.loads().get());
    CHECK(dead.loads().get() == model.loads("dead").get());
}

TEST_CASE("the external force is the sum of the cases at their trial load factors")
{
    Bar bar;
    auto& model = bar.model;
    model.add_load(bar.top(0, 0), 1.0, 0.0, 0.0);
    model.load_case("dead").add_load(bar.top(1, 1), 0.0, 0.0, -2.0);
    model.load_case("live").add_load(bar.top(0, 1), 0.0, 4.0, 0.0);

    const petsc::OwnedUnknowns f_own = on_unknowns(model, model.loads());
    const petsc::OwnedUnknowns f_dead = on_unknowns(model, model.loads("dead"));
    const petsc::OwnedUnknowns f_live = on_unknowns(model, model.loads("live"));

    // Every case starts at 0, so the model starts without external force.
    const petsc::OwnedUnknowns f = model.make_vector();
    model.external_force(f);
    CHECK(largest(f) == 0.0);

    model.set_load_factor(0.5);
    model.set_load_factor("dead", 1.5);
    model.set_load_factor("live", 0.25);
    model.external_force(f);

    const petsc::OwnedUnknowns expected = model.make_vector();
    REQUIRE(VecAXPY(expected, 0.5, f_own) == PETSC_SUCCESS);
    REQUIRE(VecAXPY(expected, 1.5, f_dead) == PETSC_SUCCESS);
    REQUIRE(VecAXPY(expected, 0.25, f_live) == PETSC_SUCCESS);
    REQUIRE(VecAXPY(expected, -1.0, f) == PETSC_SUCCESS);
    CHECK(largest(expected) <= 1.0e-15);
    CHECK(largest(f) == 3.0);

    // The reference force of the model is that of its default case.
    const petsc::OwnedUnknowns f_ref = model.make_vector();
    model.reference_force(f_ref);
    PetscBool equal = PETSC_FALSE;
    REQUIRE(VecEqual(f_ref, f_own, &equal) == PETSC_SUCCESS);
    CHECK(equal == PETSC_TRUE);
}

TEST_CASE("each case has its load factor in the two slots of the state")
{
    Bar bar;
    auto& model = bar.model;
    model.load_case("dead").add_load(bar.top(1, 1), 0.0, 0.0, -2.0);
    const petsc::OwnedUnknowns u = model.make_vector();

    CHECK(model.load_factor("dead") == 0.0);
    model.set_load_factor("dead", 1.2);
    CHECK(model.trial_load_factor("dead") == 1.2);
    CHECK(model.load_factor("dead") == 0.0);
    // The default case is another one.
    CHECK(model.trial_load_factor() == 0.0);

    model.revert();
    CHECK(model.trial_load_factor("dead") == 0.0);

    model.set_load_factor("dead", 1.2);
    model.set_load_factor(0.3);
    model.commit(u);
    CHECK(model.load_factor("dead") == 1.2);
    CHECK(model.load_factor() == 0.3);
    CHECK(model.load_factor("") == 0.3);

    const auto kept = model.checkpoint();
    model.set_load_factor("dead", 2.0);
    model.commit(u);
    CHECK(model.load_factor("dead") == 2.0);
    model.restore(kept);
    CHECK(model.load_factor("dead") == 1.2);
    CHECK(model.trial_load_factor("dead") == 1.2);
}

TEST_CASE("a combination sets the factors of its cases and leaves the others")
{
    Bar bar;
    auto& model = bar.model;
    model.load_case("dead");
    model.load_case("live");
    model.load_case("wind");
    model.set_load_factor("wind", 0.7);

    const bc::LoadCombination strength{{"dead", 1.2}, {"live", 1.6}};
    CHECK_FALSE(strength.empty());
    CHECK(bc::LoadCombination{}.empty());

    model.set_load_factors(strength, 0.5);
    CHECK(model.trial_load_factor("dead") == 0.6);
    CHECK(model.trial_load_factor("live") == 0.8);
    CHECK(model.trial_load_factor("wind") == 0.7);
    CHECK(model.trial_load_factor() == 0.0);

    // The level is 1 by default, and the empty name is the default case.
    model.set_load_factors(bc::LoadCombination{{"", 2.0}, {"wind", 1.0}});
    CHECK(model.trial_load_factor() == 2.0);
    CHECK(model.trial_load_factor("wind") == 1.0);
    CHECK(model.trial_load_factor("dead") == 0.6);
}

TEST_CASE("a name that the model does not have is an error")
{
    Bar bar;
    auto& model = bar.model;
    model.load_case("dead");

    CHECK_THROWS_AS(model.set_load_factor("deda", 1.0), fall_n::Error);
    CHECK_THROWS_AS((void)model.load_factor("live"), fall_n::Error);
    CHECK_THROWS_AS((void)model.trial_load_factor("live"), fall_n::Error);
    CHECK_THROWS_AS((void)model.loads("live"), fall_n::Error);
    CHECK_THROWS_AS(model.set_load_factors(bc::LoadCombination{{"dead", 1.0}, {"live", 1.0}}),
                    fall_n::Error);
}

TEST_CASE("loads enter a case before setup as they do after it")
{
    Bar early{false};
    early.model.load_case("dead").add_load(early.top(1, 1), 0.0, 0.0, -2.0);
    early.model.add_load(early.top(0, 0), 1.0, 0.0, 0.0);
    early.model.setup();

    Bar late;
    late.model.load_case("dead").add_load(late.top(1, 1), 0.0, 0.0, -2.0);
    late.model.add_load(late.top(0, 0), 1.0, 0.0, 0.0);

    PetscBool equal = PETSC_FALSE;
    REQUIRE(VecEqual(early.model.loads("dead"), late.model.loads("dead"), &equal) == PETSC_SUCCESS);
    CHECK(equal == PETSC_TRUE);
    REQUIRE(VecEqual(early.model.loads(), late.model.loads(), &equal) == PETSC_SUCCESS);
    CHECK(equal == PETSC_TRUE);
    CHECK(largest(early.model.loads("dead")) == 2.0);
}

TEST_CASE("a surface traction enters the case of its handle")
{
    Bar bar;
    auto& model = bar.model;
    bar.mesh.first.add_plane_faces("top", 2, 4.0);
    model.load_case("live").apply_surface_traction("top", 0.0, 0.0, -3.0);

    // The traction on the unit top face adds up to its resultant, and the default case holds
    // nothing.
    model.set_load_factor("live", 1.0);
    const petsc::OwnedUnknowns f = model.make_vector();
    model.external_force(f);
    CHECK(total(f) == doctest::Approx(-3.0));
    CHECK(largest(model.loads()) == 0.0);
}
