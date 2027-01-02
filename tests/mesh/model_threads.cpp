// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests that the sum of a model does not depend on the number of threads. Model evaluates the
// elements in parallel and adds their contributions one after the other, in element order, so
// the internal force and the tangent stiffness must be the same, bit for bit, with one thread
// and with four. The body is a block of J2 plasticity at a displacement that takes part of it
// past yield, so the parallel pass runs return mappings and writes trial states.
//
// Without OpenMP the two evaluations are the same serial loop and the test checks nothing more
// than their repeatability.

#include <cmath>
#include <cstddef>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/vec.hh>

namespace {

namespace petsc = fall_n::petsc;

using Space = fall_n::mat::Solid3D;
using Solid = fall_n::elem::Continuum<Space, fall_n::kin::SmallStrain>;
using SolidModel = fall_n::Model<Solid>;

/// A unit block of 4 × 4 × 4 cells of J2 plasticity, clamped at z = 0.
struct Block {
    std::pair<fall_n::Domain<3>, fall_n::mesh::BoxGrid> mesh; ///< domain and grid of the block
    SolidModel model;

    Block()
        : mesh{fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = 1.0,
                                                            .height = 1.0,
                                                            .length = 1.0,
                                                            .num_cells_x = 4,
                                                            .num_cells_y = 4,
                                                            .num_cells_z = 4})},
          model{mesh.first, fall_n::mat::J2Plasticity<Space>{
                                {.E = 200.0, .nu = 0.3, .sigma_y = 0.25, .H = 10.0}}}
    {
        model.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
        model.setup();
    }

    /// Unknowns that vary from one entry to the next, with strains of a few times the yield
    /// strain of the law.
    [[nodiscard]] petsc::OwnedUnknowns wavy() const
    {
        petsc::OwnedUnknowns u = model.make_vector();
        PetscInt n = 0;
        REQUIRE(VecGetSize(u, &n) == PETSC_SUCCESS);
        PetscScalar* values = nullptr;
        REQUIRE(VecGetArray(u, &values) == PETSC_SUCCESS);
        for (PetscInt i = 0; i < n; ++i)
            values[i] = 2.0e-3 * std::sin(0.7 * static_cast<double>(i));
        REQUIRE(VecRestoreArray(u, &values) == PETSC_SUCCESS);
        return u;
    }
};

/// Internal force and tangent stiffness of a model at given unknowns.
struct Evaluation {
    petsc::OwnedUnknowns force;
    petsc::OwnedMat tangent;
};

/// Evaluates the model at u with the given number of threads, and discards the trial state.
Evaluation evaluate(SolidModel& model, petsc::Unknowns u, [[maybe_unused]] int threads)
{
#ifdef _OPENMP
    const int before = omp_get_max_threads();
    omp_set_num_threads(threads);
    REQUIRE(omp_get_max_threads() == threads);
#endif
    Evaluation out{model.make_vector(), model.make_matrix()};
    model.add_internal_force(u, out.force);
    model.assemble_K_T(u, out.tangent);
    model.revert();
#ifdef _OPENMP
    omp_set_num_threads(before);
#endif
    return out;
}

bool same(Vec a, Vec b)
{
    PetscBool equal = PETSC_FALSE;
    REQUIRE(VecEqual(a, b, &equal) == PETSC_SUCCESS);
    return equal == PETSC_TRUE;
}

bool same(Mat a, Mat b)
{
    PetscBool equal = PETSC_FALSE;
    REQUIRE(MatEqual(a, b, &equal) == PETSC_SUCCESS);
    return equal == PETSC_TRUE;
}

double frobenius(Mat A)
{
    PetscReal norm = 0.0;
    REQUIRE(MatNorm(A, NORM_FROBENIUS, &norm) == PETSC_SUCCESS);
    return static_cast<double>(norm);
}

/// Frobenius norm of A − B, two matrices of the same model.
double apart(Mat A, Mat B)
{
    petsc::OwnedMat gap;
    REQUIRE(MatDuplicate(A, MAT_COPY_VALUES, gap.ptr()) == PETSC_SUCCESS);
    REQUIRE(MatAXPY(gap, -1.0, B, DIFFERENT_NONZERO_PATTERN) == PETSC_SUCCESS);
    return frobenius(gap);
}

/// Evaluates the model at u with the given number of threads, which writes the trial state of
/// its points in the parallel pass, and commits that state.
void commit_evaluated(SolidModel& model, petsc::Unknowns u, [[maybe_unused]] int threads)
{
#ifdef _OPENMP
    const int before = omp_get_max_threads();
    omp_set_num_threads(threads);
#endif
    const petsc::OwnedUnknowns force = model.make_vector();
    model.add_internal_force(u, force);
    model.commit(u);
#ifdef _OPENMP
    omp_set_num_threads(before);
#endif
}

} // namespace

TEST_CASE("the internal force and the tangent of a model are the same with one thread and four")
{
    Block block;
    const petsc::OwnedUnknowns u = block.wavy();

    const Evaluation one = evaluate(block.model, u, 1);
    const Evaluation four = evaluate(block.model, u, 4);

    PetscReal size = 0.0;
    REQUIRE(VecNorm(one.force, NORM_2, &size) == PETSC_SUCCESS);
    CHECK(size > 0.0);

    CHECK(same(one.force, four.force));
    CHECK(same(one.tangent, four.tangent));

    // The law did leave its elastic range: the tangent at u is far from the linear stiffness.
    const petsc::OwnedMat linear = block.model.make_matrix();
    block.model.assemble_K(linear);
    CHECK(apart(one.tangent, linear) > 1.0e-3 * frobenius(linear));
}

TEST_CASE("a commit accepts the same history whatever the threads that wrote the trial state")
{
    Block serial;
    Block threaded;
    petsc::OwnedUnknowns u = serial.wavy();
    petsc::OwnedUnknowns v = threaded.wavy();

    commit_evaluated(serial.model, u, 1);
    commit_evaluated(threaded.model, v, 4);

    // The two models hold the same committed history when they give the same force and the
    // same tangent at other unknowns, here the committed ones scaled by one half.
    REQUIRE(VecScale(u, 0.5) == PETSC_SUCCESS);
    REQUIRE(VecScale(v, 0.5) == PETSC_SUCCESS);
    const Evaluation one = evaluate(serial.model, u, 1);
    const Evaluation four = evaluate(threaded.model, v, 4);
    CHECK(same(one.force, four.force));
    CHECK(same(one.tangent, four.tangent));
}
