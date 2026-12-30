// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// The restart file of an analysis. A run that stops after five of its eight steps, and another one
// that goes on from the file of the third, end with the same bits as a run without the stop: under
// load control and displacement control, along a path of arc length, in implicit and in explicit
// dynamics, and behind the handle of a problem. A file that is missing, was cut or changed, or is of
// another analysis or another model is an error, and so is a state without a form as bytes, which is
// named before the first step.

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include <petsc.h>

#include "doctest.h"
#include "paths.hh"

#include <fall_n/Domain.hh>
#include <fall_n/DofMap.hh>
#include <fall_n/DynamicAnalysis.hh>
#include <fall_n/Error.hh>
#include <fall_n/ExplicitAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/Pattern.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/KoBathe3D.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/ArcLength.hh>
#include <fall_n/solve/Control.hh>
#include <fall_n/solve/Problem.hh>
#include <fall_n/solve/RestartOptions.hh>

namespace {

namespace bc = fall_n::bc;
namespace mat = fall_n::mat;
namespace mesh = fall_n::mesh;
namespace solve = fall_n::solve;
using Solid = fall_n::elem::Continuum<mat::Solid3D, fall_n::kin::SmallStrain>;
using SolidModel = fall_n::Model<Solid>;
using Handled = fall_n::NonlinearAnalysis<solve::Problem>;

static_assert(solve::StateArchiving<fall_n::NonlinearAnalysis<SolidModel>>);
static_assert(solve::StateArchiving<fall_n::DynamicAnalysis<SolidModel>>);
static_assert(solve::StateArchiving<fall_n::ExplicitAnalysis<SolidModel>>);
static_assert(solve::StateArchiving<solve::ArcLength<SolidModel>>);
static_assert(solve::StateArchiving<Handled>);

using Law = fall_n::Material<mat::Solid3D>;

Law plastic()
{
    return Law{
        mat::J2Plasticity<mat::Solid3D>{{.E = 200.0, .nu = 0.3, .sigma_y = 0.25, .H = 10.0}}};
}

/// A column of cubes fixed at its base, with a load on a corner of its top.
struct Column {
    std::pair<fall_n::Domain<3>, mesh::BoxGrid> mesh;
    SolidModel model;

    explicit Column(const Law& law = plastic(), int num_cells = 3)
        : mesh{mesh::make_box({.width = 1.0,
                               .height = 1.0,
                               .length = static_cast<double>(num_cells),
                               .num_cells_x = 1,
                               .num_cells_y = 1,
                               .num_cells_z = num_cells})},
          model{mesh.first, law}
    {
        model.fix(bc::OnPlane{.axis = 2, .at = 0.0});
        model.set_density(1.0e-3);
    }

    [[nodiscard]] std::size_t corner() const
    {
        return static_cast<std::size_t>(mesh.second.node_id(1, 1, mesh.second.num_cells_z));
    }
};

/// True when the two vectors hold the same values, entry by entry.
bool same(Vec a, Vec b)
{
    PetscBool equal = PETSC_FALSE;
    REQUIRE(VecEqual(a, b, &equal) == PETSC_SUCCESS);
    return equal == PETSC_TRUE;
}

/// Load control, with one step that fails and is split.
struct Pushed : Column {
    fall_n::NonlinearAnalysis<SolidModel> analysis{model};

    Pushed() { model.add_load(corner(), 0.05, 0.02, 0.0); }
    void begin() { analysis.begin_incremental({.count = 8, .max_bisections = 3}); }
    void resume(const std::string& path) { analysis.resume(path); }
};

/// The same behind the handle of a problem.
struct Erased : Column {
    solve::Problem problem{model};
    Handled analysis{problem};

    Erased() { model.add_load(corner(), 0.05, 0.02, 0.0); }
    void begin() { analysis.begin_incremental({.count = 8}); }
    void resume(const std::string& path) { analysis.resume(path); }
};

/// Concrete that cracks under a displacement that grows.
struct Pulled : Column {
    fall_n::NonlinearAnalysis<SolidModel> analysis{model};

    Pulled() : Column{Law{mat::KoBathe3D{30.0}}, 1}
    {
        for (int i = 0; i <= 1; ++i) {
            for (int j = 0; j <= 1; ++j) {
                model.prescribe(node(i, j), 2, 0.0);
            }
        }
    }
    [[nodiscard]] std::size_t node(int i, int j) const
    {
        return static_cast<std::size_t>(mesh.second.node_id(i, j, 1));
    }
    [[nodiscard]] solve::DisplacementControl law() const
    {
        const double descent = 4.0e-4;
        return solve::DisplacementControl{{{node(0, 0), 2, descent},
                                           {node(1, 0), 2, descent},
                                           {node(0, 1), 2, descent},
                                           {node(1, 1), 2, 1.2 * descent}}};
    }
    void begin() { analysis.begin_incremental({.count = 8, .max_bisections = 4}, law()); }
    void resume(const std::string& path) { analysis.resume(path, law()); }
};

/// A path of arc length.
struct Followed : Column {
    solve::ArcLength<SolidModel> analysis{model};

    Followed()
    {
        model.add_load(corner(), 0.05, 0.02, 0.0);
        analysis.set_arc_length(0.002);
    }
    void begin() {}
    void resume(const std::string& path) { analysis.resume(path); }
};

/// Implicit dynamics under a motion of the base and a load that varies in time.
struct Shaken : Column {
    fall_n::DynamicAnalysis<SolidModel> analysis{model};

    Shaken()
    {
        bc::Pattern<3> pattern;
        pattern.add_load({.node_id = corner(), .components = {bc::harmonic(0.05, 3.0), {}, {}}});
        pattern.add_excitation({.axis = 1, .acceleration = bc::harmonic(4.0, 5.0)});
        model.set_pattern(std::move(pattern));
    }
    void begin()
    {
        analysis.setup();
        analysis.set_time_step(0.02);
    }
    void resume(const std::string& path) { analysis.resume(path); }
};

/// Explicit dynamics under a load that varies in time.
struct Struck : Column {
    fall_n::ExplicitAnalysis<SolidModel> analysis{model};

    Struck()
    {
        bc::Pattern<3> pattern;
        pattern.add_load({.node_id = corner(), .components = {bc::harmonic(0.5, 20.0), {}, {}}});
        model.set_pattern(std::move(pattern));
    }
    void begin() { analysis.set_time_step(0.25 * analysis.critical_time_step()); }
    void resume(const std::string& path) { analysis.resume(path); }
};

/// Path of a file of this test, in a directory of its own.
std::string file(const std::string& name)
{
    return (fall_n::test::out_dir("solve.restart") / name).string();
}

/// Kind of the error that a call throws.
template <typename Call>
fall_n::ErrorKind error_of(Call&& call)
{
    try {
        call();
    } catch (const fall_n::Error& error) {
        MESSAGE(std::string{error.what()});
        return error.kind();
    }
    FAIL("no error");
    return fall_n::ErrorKind::domain;
}

/// A term with memory that does not list it.
struct Opaque {
    std::vector<double> memory{1.0};

    void index_dofs(const fall_n::DofMap&) {}
    void add_K(Mat) {}
    void add_internal_force(fall_n::petsc::DofField, fall_n::petsc::DofField) {}
    void add_K_T(fall_n::petsc::DofField, Mat) {}
    void commit(fall_n::petsc::DofField) { memory.push_back(0.0); }
    void revert() {}
};

} // namespace

TEST_CASE_TEMPLATE("a run goes on from its restart file with the same bits",
                   Run,
                   Pushed,
                   Erased,
                   Pulled,
                   Followed,
                   Shaken,
                   Struck)
{
    const std::string path = file("run.ckpt");
    Run whole;
    whole.begin();
    REQUIRE(whole.analysis.step_n(8) == solve::StepVerdict::proceed);
    {
        Run cut;
        cut.begin();
        cut.analysis.set_restart({.path = path, .every = 3});
        REQUIRE(cut.analysis.step_n(5) == solve::StepVerdict::proceed);
        CHECK_FALSE(same(cut.model.displacement(), whole.model.displacement()));
    }
    CHECK(std::filesystem::exists(path));
    CHECK_FALSE(std::filesystem::exists(path + ".part"));

    Run rest;
    rest.resume(path);
    CHECK(rest.analysis.num_steps() == 3);
    REQUIRE(rest.analysis.step_n(5) == solve::StepVerdict::proceed);
    CHECK(rest.analysis.num_steps() == whole.analysis.num_steps());
    CHECK(rest.analysis.time() == whole.analysis.time());
    CHECK(rest.model.load_factor() == whole.model.load_factor());
    CHECK(same(rest.model.displacement(), whole.model.displacement()));
}

TEST_CASE("a restart file that is not of the run is refused")
{
    const std::string path = file("refused.ckpt");
    {
        Pushed run;
        run.begin();
        run.analysis.set_restart({.path = path});
        REQUIRE(run.analysis.step_n(2) == solve::StepVerdict::proceed);
    }
    const auto resume = [&path] {
        Pushed run;
        run.resume(path);
    };

    SUBCASE("no file")
    {
        std::filesystem::remove(path);
        CHECK(error_of(resume) == fall_n::ErrorKind::io);
    }
    SUBCASE("a file that was cut")
    {
        std::filesystem::resize_file(path, std::filesystem::file_size(path) / 2);
        CHECK(error_of(resume) == fall_n::ErrorKind::io);
    }
    SUBCASE("a file with a byte changed")
    {
        std::fstream bytes{path, std::ios::in | std::ios::out | std::ios::binary};
        bytes.seekg(200);
        const char value = static_cast<char>(bytes.get());
        bytes.seekp(200);
        bytes.put(static_cast<char>(value ^ 1));
        bytes.close();
        CHECK(error_of(resume) == fall_n::ErrorKind::io);
    }
    SUBCASE("another analysis")
    {
        Followed run;
        CHECK(error_of([&] { run.resume(path); }) == fall_n::ErrorKind::io);
    }
    SUBCASE("another mesh")
    {
        Column longer{plastic(), 4};
        fall_n::NonlinearAnalysis analysis{longer.model};
        CHECK(error_of([&] { analysis.resume(path); }) == fall_n::ErrorKind::io);
    }
    SUBCASE("another law")
    {
        Column elastic{Law{mat::LinearElastic3D{200.0, 0.3}}};
        fall_n::NonlinearAnalysis analysis{elastic.model};
        CHECK(error_of([&] { analysis.resume(path); }) == fall_n::ErrorKind::io);
    }
}

TEST_CASE("a restart file that cannot be written is an error of the call that asks for it")
{
    Pushed run;
    run.begin();
    SUBCASE("no path")
    {
        CHECK(error_of([&] { run.analysis.set_restart({}); }) == fall_n::ErrorKind::usage);
    }
    SUBCASE("no steps between two writes")
    {
        CHECK(error_of([&] { run.analysis.set_restart({.path = file("a.ckpt"), .every = 0}); }) ==
              fall_n::ErrorKind::usage);
    }
    SUBCASE("a term that does not list its memory")
    {
        run.model.add_term(Opaque{});
        const auto kept = run.model.checkpoint(); // in memory it is a copy
        CHECK(kept.unwritable_type().find("Opaque") != std::string_view::npos);
        CHECK(error_of([&] { run.analysis.set_restart({.path = file("a.ckpt")}); }) ==
              fall_n::ErrorKind::usage);
    }
    SUBCASE("a directory that does not exist")
    {
        run.analysis.set_restart({.path = file("missing/a.ckpt")});
        CHECK(error_of([&] { static_cast<void>(run.analysis.step()); }) == fall_n::ErrorKind::io);
    }
}
