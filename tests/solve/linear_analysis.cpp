// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests fall_n::LinearAnalysis on a cantilever block: a linear solve that fails leaves the model
// untouched, and a second solve gives the same field as the first.

#include <cstddef>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/LinearAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/box.hh>

namespace {

// Material
constexpr double E_mod = 200.0;
constexpr double nu = 0.3;

using BeamModel =
    fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>>;

} // namespace

// =============================================================================
//  A failed linear solve and a repeated solve
// =============================================================================

namespace {

// Sets PETSc options for the lifetime of the object and clears them after, so
// the solvers of other test cases keep their defaults.
struct ScopedPetscOptions {
    std::vector<std::string> names;
    ScopedPetscOptions(std::initializer_list<std::pair<const char*, const char*>> options)
    {
        for (const auto& [name, value] : options) {
            PetscOptionsSetValue(nullptr, name, value);
            names.emplace_back(name);
        }
    }
    ~ScopedPetscOptions()
    {
        for (const auto& name : names)
            PetscOptionsClearValue(nullptr, name.c_str());
    }
    ScopedPetscOptions(const ScopedPetscOptions&) = delete;
    ScopedPetscOptions& operator=(const ScopedPetscOptions&) = delete;
};

double state_norm(BeamModel& M)
{
    PetscReal norm = 0.0;
    VecNorm(M.displacement(), NORM_INFINITY, &norm);
    return static_cast<double>(norm);
}

} // namespace

TEST_CASE("LinearAnalysis leaves the model untouched when the linear solve fails")
{
    auto [D, grid] = fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = 1.0,
                                                                  .height = 0.8,
                                                                  .length = 1.2,
                                                                  .num_cells_x = 2,
                                                                  .num_cells_y = 2,
                                                                  .num_cells_z = 4});
    fall_n::mat::ElasticMaterial3D mat_inst{E_mod, nu};
    fall_n::Material<fall_n::mat::Solid3D> mat{mat_inst, fall_n::mat::ElasticUpdate{}};
    BeamModel M{D, mat};
    M.fix(fall_n::bc::OnPlane{2, 0.0});
    M.setup();
    const auto tip = static_cast<std::size_t>(
        grid.node_id(grid.num_nodes_x() - 1, grid.num_nodes_y() - 1, grid.num_nodes_z() - 1));
    M.add_load(tip, 0.0, 0.01, -0.01);
    REQUIRE(state_norm(M) == 0.0);

    {
        // One unpreconditioned CG iteration cannot reach the default tolerance.
        const ScopedPetscOptions capped{
            {"-ksp_type", "cg"}, {"-pc_type", "none"}, {"-ksp_max_it", "1"}};
        fall_n::LinearAnalysis solver{M};
        CHECK_FALSE(solver.solve());
        CHECK(solver.converged_reason() == KSP_DIVERGED_ITS);
    }
    // The partial iterate is not committed.
    CHECK(state_norm(M) == 0.0);

    fall_n::LinearAnalysis solver{M};
    CHECK(solver.solve());
    CHECK(solver.converged_reason() > 0);
    CHECK(state_norm(M) > 0.0);
}

TEST_CASE("LinearAnalysis gives the same field when solved twice")
{
    auto [D, grid] = fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = 1.0,
                                                                  .height = 0.8,
                                                                  .length = 1.2,
                                                                  .num_cells_x = 2,
                                                                  .num_cells_y = 2,
                                                                  .num_cells_z = 4});
    fall_n::mat::ElasticMaterial3D mat_inst{E_mod, nu};
    fall_n::Material<fall_n::mat::Solid3D> mat{mat_inst, fall_n::mat::ElasticUpdate{}};
    BeamModel M{D, mat};
    M.fix(fall_n::bc::OnPlane{2, 0.0});
    M.setup();
    const auto tip = static_cast<std::size_t>(
        grid.node_id(grid.num_nodes_x() - 1, grid.num_nodes_y() - 1, grid.num_nodes_z() - 1));
    M.add_load(tip, 0.0, 0.01, -0.01);

    fall_n::LinearAnalysis solver{M};
    REQUIRE(solver.solve());
    const double first = state_norm(M);
    // The second solve rebuilds K, U and F after releasing those of the first.
    REQUIRE(solver.solve());
    CHECK(state_norm(M) == doctest::Approx(first).epsilon(1e-12));
    CHECK(first > 0.0);
}
