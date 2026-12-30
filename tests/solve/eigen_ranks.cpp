// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// The modal and the buckling analysis of a model spread over several MPI ranks.
//
// Each rank also solves the whole model by itself, and the frequencies, the effective masses and
// the load factors of the two agree within the tolerance of the eigenvalue solver. The test runs
// on one, two and three ranks.

#include <cmath>
#include <cstddef>
#include <utility>

#include <petsc.h>

#include "doctest.h"
#include "ranks.hh"

#include <fall_n/BucklingAnalysis.hh>
#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/ModalAnalysis.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/LoadCombination.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/box.hh>

namespace {

namespace bc = fall_n::bc;
namespace mat = fall_n::mat;
namespace mesh = fall_n::mesh;
using Solid = fall_n::elem::Continuum<mat::Solid3D, fall_n::kin::SmallStrain>;
using fall_n::test::world_size;

/// A slender cantilever of solid cells, whole or spread over the ranks of a communicator, with
/// a unit push and a unit pull on its tip as two load cases.
struct Column {
    std::pair<fall_n::Domain<3>, mesh::BoxGrid> mesh;
    fall_n::Model<Solid> model;

    explicit Column(MPI_Comm comm)
        : mesh{mesh::make_box({.width = 1.0,
                               .height = 2.0,
                               .length = 12.0,
                               .num_cells_x = 1,
                               .num_cells_y = 2,
                               .num_cells_z = 12},
                              comm)},
          model{mesh.first, mat::LinearElastic3D{1000.0, 0.2}}
    {
        mesh.first.add_plane_faces("tip", 2, 12.0);
        model.fix(bc::OnPlane{.axis = 2, .at = 0.0});
        model.set_density(2.0e-3);
        model.load_case("push").apply_surface_traction("tip", 0.0, 0.0, -1.0);
        model.load_case("pull").apply_surface_traction("tip", 0.0, 0.0, 1.0);
        model.setup();
    }
};

} // namespace

TEST_CASE("the modes of a model on several ranks are those of the whole model")
{
    Column part{PETSC_COMM_WORLD};
    Column whole{PETSC_COMM_SELF};
    if (world_size() > 1) {
        CHECK(part.mesh.first.num_cells() < whole.mesh.first.num_cells());
    }

    fall_n::ModalAnalysis spread{part.model};
    fall_n::ModalAnalysis alone{whole.model};
    constexpr int count = 6;
    REQUIRE(spread.solve(count));
    REQUIRE(alone.solve(count));
    for (int k = 0; k < count; ++k) {
        CAPTURE(k);
        CHECK(spread.eigenvalue(k) == doctest::Approx(alone.eigenvalue(k)).epsilon(1.0e-8));
        for (std::size_t axis = 0; axis < 3; ++axis) {
            // Against the total: a mode that moves across an axis has no mass along it.
            const double apart = spread.effective_mass(k, axis) - alone.effective_mass(k, axis);
            CHECK(std::abs(apart) < 1.0e-6 * alone.total_mass(axis));
        }
    }
    for (std::size_t axis = 0; axis < 3; ++axis) {
        CHECK(spread.total_mass(axis) == doctest::Approx(alone.total_mass(axis)).epsilon(1.0e-12));
    }
}

TEST_CASE("the load factors of a model on several ranks are those of the whole model")
{
    Column part{PETSC_COMM_WORLD};
    Column whole{PETSC_COMM_SELF};
    fall_n::BucklingAnalysis spread{part.model};
    fall_n::BucklingAnalysis alone{whole.model};
    const bc::LoadCombination push{{"push", 1.0}};
    constexpr int count = 3;
    REQUIRE(spread.solve(count, push));
    REQUIRE(alone.solve(count, push));
    for (int k = 0; k < count; ++k) {
        CAPTURE(k);
        CHECK(alone.critical_factor(k) > 0.0);
        CHECK(spread.critical_factor(k) ==
              doctest::Approx(alone.critical_factor(k)).epsilon(1.0e-8));
    }
}
