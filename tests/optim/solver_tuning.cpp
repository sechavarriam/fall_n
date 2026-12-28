// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests that the cultural algorithm tunes the Levenberg-Marquardt continuation config on a
// problem where the default config stalls.
//
// The 1-DOF cubic R(u)=(u-1)(u-2)(u-4) from u0=3.5 stalls under the default LM:
// the Newton step overshoots root 4 to ~4.5, where the residual is larger, and
// the monotone-residual acceptance rejects it. More regularisation (a larger
// mu_max_frac) shrinks the step so it lands below 4.5 and the iteration accepts
// and converges. The CA searches the config box and must find such a config
// (genome = solver config, objective = a replay of one continuation step,
// fitness = -|R|).

#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/RegularizedNewton.hh>
#include <fall_n/optim/BoxSpace.hh>
#include <fall_n/optim/CulturalAlgorithm.hh>
#include <fall_n/optim/KnowledgeSource.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/DMLocalVector.hh>
#include <fall_n/petsc/OwnedHandle.hh>

#include <petsc.h>

#include "doctest.h"

#include <cmath>
#include <span>
#include <vector>

using fall_n::solve::LevenbergMarquardt;
using fall_n::solve::RegularizedOptions;
using fall_n::solve::RegularizedNewton;
using fall_n::optim::BoxSpace;
using fall_n::optim::CulturalAlgorithm;
using fall_n::optim::CulturalOptions;
using fall_n::optim::NormativeKnowledge;
using fall_n::optim::SituationalKnowledge;

namespace {

double get1(Vec v)
{
    const PetscScalar* a = nullptr;
    VecGetArrayRead(v, &a);
    const double x = PetscRealPart(a[0]);
    VecRestoreArrayRead(v, &a);
    return x;
}
void set1(Vec v, double val)
{
    VecSetValue(v, 0, val, INSERT_VALUES);
    VecAssemblyBegin(v);
    VecAssemblyEnd(v);
}
double cubic(double u)
{
    return (u - 1.0) * (u - 2.0) * (u - 4.0);
}

struct CubicBackend {
    [[nodiscard]] fall_n::petsc::OwnedUnknowns make_vector() const
    {
        Vec v = nullptr;
        VecCreateSeq(PETSC_COMM_SELF, 1, &v);
        VecSet(v, 0.0);
        return fall_n::petsc::OwnedUnknowns(v);
    }
    [[nodiscard]] fall_n::petsc::OwnedMat make_matrix() const
    {
        Mat k = nullptr;
        MatCreateSeqDense(PETSC_COMM_SELF, 1, 1, nullptr, &k);
        MatZeroEntries(k);
        return fall_n::petsc::OwnedMat(k);
    }
    void apply_control(double) const {}
    void residual(fall_n::petsc::Unknowns u, fall_n::petsc::Unknowns r) const
    {
        set1(r, cubic(get1(u)));
    }
    void K_T(fall_n::petsc::Unknowns u, Mat k) const
    {
        const double uu = get1(u);
        MatSetValue(k, 0, 0, 3.0 * uu * uu - 14.0 * uu + 14.0, INSERT_VALUES);
        MatAssemblyBegin(k, MAT_FINAL_ASSEMBLY);
        MatAssemblyEnd(k, MAT_FINAL_ASSEMBLY);
    }
    void commit(fall_n::petsc::Unknowns, double) const {}
};

// Run one continuation step from u0=3.5 with the given (cfg, lm) and return |R|.
double step_residual(const fall_n::solve::RegularizedOptions& cfg,
                     const fall_n::solve::LevenbergMarquardt& lm)
{
    fall_n::solve::RegularizedNewton<CubicBackend> solver(CubicBackend{}, cfg, lm);
    Vec s = nullptr;
    VecCreateSeq(PETSC_COMM_SELF, 1, &s);
    set1(s, 3.5);
    solver.set_solution(fall_n::petsc::Unknowns{s});
    VecDestroy(&s);
    solver.advance(0.0);
    return std::abs(cubic(get1(solver.solution())));
}

// Genome -> (config, LM schedule).
//   g[0] log10(mu0) in [-4,0]   g[1] grow in [1.5,10]   g[2] drop in [0.05,0.9]
//   g[3] mu_max_frac in [0.02,2] (the decisive knob)    g[4] stag_max in [4,40]
void decode(std::span<const double> g,
            fall_n::solve::RegularizedOptions& cfg,
            fall_n::solve::LevenbergMarquardt& lm)
{
    cfg = fall_n::solve::RegularizedOptions{};
    cfg.max_iter = 200;
    cfg.shift_cap = g[3];
    cfg.max_stall = static_cast<int>(std::lround(g[4]));
    lm = fall_n::solve::LevenbergMarquardt{};
    lm.start = std::pow(10.0, g[0]);
    lm.grow = g[1];
    lm.drop = g[2];
}

double objective(std::span<const double> g)
{
    fall_n::solve::RegularizedOptions cfg;
    fall_n::solve::LevenbergMarquardt lm;
    decode(g, cfg, lm);
    return -step_residual(cfg, lm); // maximise => minimise |R|
}

using Tuner = fall_n::optim::CulturalAlgorithm<fall_n::optim::BoxSpace,
                                               fall_n::optim::NormativeKnowledge,
                                               fall_n::optim::SituationalKnowledge>;

// One seeded tuning run over the config box.
auto run_tuner()
{
    fall_n::optim::BoxSpace space(std::vector<double>{-4.0, 1.5, 0.05, 0.02, 4.0},
                                  std::vector<double>{0.0, 10.0, 0.90, 2.00, 40.0});
    fall_n::optim::CulturalOptions cfg;
    cfg.num_individuals = 16;
    cfg.max_generations = 30;
    cfg.seed = 20260715;
    cfg.target_fitness = -1.0e-6; // stop early once a converging config is found

    Tuner ca(space, cfg);
    return ca.maximize(objective);
}

} // namespace

TEST_CASE("default LM config stalls from u0 = 3.5")
{
    const double r_default =
        step_residual(fall_n::solve::RegularizedOptions{}, fall_n::solve::LevenbergMarquardt{});
    CHECK(r_default > 1.0e-2);
}

TEST_CASE("cultural algorithm finds a config that converges from u0 = 3.5")
{
    const auto result = run_tuner();

    fall_n::solve::RegularizedOptions best_cfg;
    fall_n::solve::LevenbergMarquardt best_lm;
    decode(std::span<const double>(result.best.traits), best_cfg, best_lm);
    INFO("mu0 = " << best_lm.start << ", grow = " << best_lm.grow << ", drop = " << best_lm.drop
                  << ", mu_max_frac = " << best_cfg.shift_cap << ", stag_max = "
                  << best_cfg.max_stall << ", generations = " << result.num_generations);

    CHECK(-result.best.fitness < 1.0e-4);
    // The tuned config uses more regularisation than the default.
    CHECK(best_cfg.shift_cap > fall_n::solve::RegularizedOptions{}.shift_cap);
}

TEST_CASE("cultural algorithm tuning is deterministic under a fixed seed")
{
    const auto result = run_tuner();
    const auto result2 = run_tuner();
    CHECK(result2.best.fitness == result.best.fitness);
}
