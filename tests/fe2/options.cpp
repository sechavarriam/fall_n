// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Checks the default of every field of fe2::AnalysisOptions and of its groups, value by value;
// that the constructor of fe2::Analysis brings every out-of-range value into range as the
// analysis applies it (detail::normalize); the acceptance test of a two-way iterate; and the
// relaxers built from the relaxation parameters.

#include <cstddef>
#include <limits>
#include <optional>
#include <variant>

#include <Eigen/Dense>

#include "doctest.h"

#include <fall_n/fe2/AffineLocal.hh>
#include <fall_n/fe2/Analysis.hh>
#include <fall_n/fe2/AnalysisOptions.hh>
#include <fall_n/fe2/Coordinator.hh>
#include <fall_n/fe2/CoupledModel.hh>
#include <fall_n/fe2/Relaxation.hh>

namespace fe2 = fall_n::fe2;

namespace {

/// Macro solver with the members fe2::Analysis requires; nothing here steps it.
struct Solver {
    struct Checkpoint {};
    using checkpoint_type = Checkpoint;

    bool step() { return true; }
    fall_n::solve::StepVerdict step_n(int) { return fall_n::solve::StepVerdict::proceed; }
    fall_n::solve::StepVerdict step_until(double) { return fall_n::solve::StepVerdict::proceed; }
    [[nodiscard]] checkpoint_type checkpoint() const { return {}; }
    void restore(const checkpoint_type&) {}
    [[nodiscard]] double time() const noexcept { return 0.0; }
    [[nodiscard]] int num_steps() const noexcept { return 0; }
    void set_commit_rule(fall_n::solve::CommitRule) {}
    void commit() {}
};

/// Bridge with the four members fe2::Analysis calls.
struct Bridge {
    [[nodiscard]] fe2::BeamEnds extract_ends(std::size_t) const { return {}; }
    [[nodiscard]] fe2::SectionState extract(const fe2::Site& site) const { return {.site = site}; }
    void inject(const fe2::SectionResponse&) {}
    void clear(const fe2::Site&) {}
};

using Model = fe2::CoupledModel<Bridge, fe2::AffineLocal>;
using TestAnalysis = fe2::Analysis<Solver, Bridge, fe2::AffineLocal>;

/// Coupled model with one affine site.
Model one_site()
{
    Model model{Bridge{}};
    model.add(fe2::Site{}, fe2::AffineLocal{0, Eigen::Matrix<double, 6, 6>::Identity(),
                                            Eigen::Vector<double, 6>::Zero()});
    return model;
}

} // namespace

TEST_CASE("the option groups default to the values the analysis used")
{
    CHECK(fe2::Tolerances{} == fe2::Tolerances{.force = 0.05,
                                               .tangent = 0.05,
                                               .component = std::nullopt,
                                               .column = std::nullopt,
                                               .force_scale = 1.0,
                                               .tangent_scale = 1.0});
    CHECK(fe2::SectionSize{} == fe2::SectionSize{.width = 0.30, .height = 0.30});
    CHECK(fe2::FdTangentOptions{} == fe2::FdTangentOptions{.scheme = fe2::FdScheme::central,
                                                           .h_rel = 1.0e-5,
                                                           .min_h = 1.0e-8,
                                                           .max_h = 1.0e-3,
                                                           .check_rtol = 5.0e-2,
                                                           .column_rtol = 1.0e-1,
                                                           .reuse_rtol = 0.0});
    CHECK(fe2::TangentOptions{} == fe2::TangentOptions{.mode = fe2::TangentMode::condensed,
                                                       .fd = fe2::FdTangentOptions{},
                                                       .h = 1.0e-6});
    // the filter had no default number of blends; an engaged group blends once
    CHECK(fe2::PredictorFilter{} ==
          fe2::PredictorFilter{.min_eigen = 0.0, .max_cuts = 1, .cut_factor = 0.5});
    CHECK(fe2::Cutback{} == fe2::Cutback{.max_cuts = 0, .cut_factor = 0.5, .min_dt = std::nullopt});
    CHECK(fe2::AdaptiveRelaxation{} ==
          fe2::AdaptiveRelaxation{
              .growth_limit = 1.25, .max_cuts = 4, .cut_factor = 0.5, .min_alpha = 0.05});
    CHECK(fe2::Regularization{} == fe2::Regularization{.mode = fe2::Regularizer::none,
                                                       .blend_alpha = 0.35,
                                                       .negative_floor = 0.25,
                                                       .positive_floor = 0.02});
    CHECK(fe2::JumpLimit{} == fe2::JumpLimit{.limit = 0.05, .min_alpha = 0.01});
    CHECK(fe2::GapLimit{} == fe2::GapLimit{.limit = 0.05, .min_alpha = 0.0});
    CHECK(fe2::Recovery{} == fe2::Recovery{.mode = fe2::Regime::strict,
                                           .max_hybrid_steps = std::nullopt,
                                           .return_steps = 5,
                                           .jump_rtol = 0.05,
                                           .residual_rtol = 0.05,
                                           .strict_jump = false,
                                           .evolve_locals = false,
                                           .clear_on_failure = false});
    CHECK(fe2::RuntimeOptions{} ==
          fe2::RuntimeOptions{
              .timing = true,
              .seeds =
                  fe2::SeedCache{.restore = true, .capacity = std::nullopt, .prefer_active = true},
              .activation = std::nullopt});
    CHECK(fe2::ActivationRule{} ==
          fe2::ActivationRule{.release_below = std::nullopt,
                              .skipped = fe2::InactiveResponse::last_accepted,
                              .triggers = {.strain = std::nullopt,
                                           .increment = std::nullopt,
                                           .force = std::nullopt,
                                           .degradation = std::nullopt}});
}

TEST_CASE("AnalysisOptions defaults are a two-way coupling of four iterations without safeguards")
{
    const fe2::AnalysisOptions defaults{};
    CHECK(defaults ==
          fe2::AnalysisOptions{.coupling = fe2::Coupling::two_way,
                               .max_iter = 4,
                               .exchange_start = fe2::ExchangeStart::step_start,
                               .rtol = {.force = 0.05, .tangent = 0.05},
                               .relaxation = fe2::NoRelaxation{},
                               .start_step = 0,
                               .section = {.width = 0.30, .height = 0.30},
                               .tangent = {.mode = fe2::TangentMode::condensed, .h = 1.0e-6},
                               .force_norm = fe2::Norm::state_weighted,
                               .tangent_norm = fe2::Norm::state_weighted,
                               .predictor = std::nullopt,
                               .macro_cutback = {.max_cuts = 0, .cut_factor = 0.5},
                               .backtrack = {.max_cuts = 0, .cut_factor = 0.5},
                               .adaptive = std::nullopt,
                               .regularization = {.mode = fe2::Regularizer::none},
                               .jump_limit = std::nullopt,
                               .gap_limit = std::nullopt,
                               .recovery = {.mode = fe2::Regime::strict},
                               .local_cutback = {.max_cuts = 0, .cut_factor = 0.5},
                               .runtime = {}});
    CHECK(std::holds_alternative<fe2::NoRelaxation>(defaults.relaxation));
    // the defaults are in range
    CHECK(fe2::detail::normalize(defaults) == defaults);
}

TEST_CASE("the relaxation parameters keep their factors and build relaxers with empty history")
{
    CHECK(fe2::FixedRelaxation{} == fe2::FixedRelaxation{.omega = 0.7});
    CHECK(fe2::Aitken{} == fe2::Aitken{.omega = 0.5, .omega_min = 0.05, .omega_max = 1.0});

    const auto none = fe2::detail::make_relaxer(fe2::NoRelaxation{});
    CHECK(none->name() == "none");
    CHECK(none->omega() == 1.0);
    const auto fixed = fe2::detail::make_relaxer(fe2::FixedRelaxation{.omega = 0.4});
    CHECK(fixed->name() == "constant");
    CHECK(fixed->omega() == 0.4);
    CHECK(fixed->clone()->omega() == 0.4);
    const auto aitken = fe2::detail::make_relaxer(fe2::Aitken{});
    CHECK(aitken->name() == "aitken");
    // no relax() call yet
    CHECK(aitken->omega() == 0.0);

    // the first iterations of a step take the starting factor
    fe2::SectionResponse current{};
    current.forces.setConstant(1.0);
    current.consistent = false;
    const fe2::SectionResponse previous{};
    aitken->relax(current, previous, 0);
    CHECK(aitken->omega() == 0.5);
    CHECK(current.forces[0] == 0.5);
}

TEST_CASE("an analysis built without options runs with the defaults")
{
    Solver solver;
    const TestAnalysis implicit{solver, one_site()};
    // the defaults written out: two-way with four iterations, 0.05 on every residual and no
    // relaxation
    const TestAnalysis spelled{solver,
                               one_site(),
                               {.coupling = fe2::Coupling::two_way,
                                .max_iter = 4,
                                .rtol = {.force = 0.05, .tangent = 0.05},
                                .relaxation = fe2::NoRelaxation{}}};
    CHECK(implicit.options() == fe2::AnalysisOptions{});
    CHECK(implicit.options() == spelled.options());
    CHECK(implicit.relaxation_name() == "none");

    const TestAnalysis aitken{solver, one_site(), {.relaxation = fe2::Aitken{}}};
    CHECK(aitken.relaxation_name() == "aitken");
    const TestAnalysis fixed{
        solver, one_site(), {.relaxation = fe2::FixedRelaxation{.omega = 0.6}}};
    CHECK(fixed.relaxation_name() == "constant");
    CHECK(std::get<fe2::FixedRelaxation>(fixed.options().relaxation).omega == 0.6);
}

TEST_CASE("the constructor brings out-of-range options into range")
{
    Solver solver;
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    const TestAnalysis analysis{
        solver,
        one_site(),
        {.rtol = {.force = 0.01, .tangent = 0.02, .component = -1.0, .column = nan},
         .predictor = fe2::PredictorFilter{.min_eigen = -3.0, .max_cuts = 2, .cut_factor = 1.5},
         .macro_cutback = {.max_cuts = -2, .cut_factor = -0.5},
         .backtrack = {.max_cuts = 3, .cut_factor = 2.0},
         .adaptive =
             fe2::AdaptiveRelaxation{
                 .growth_limit = 0.5, .max_cuts = -1, .cut_factor = 1.5, .min_alpha = -0.2},
         .regularization = {.mode = fe2::Regularizer::blend,
                            .blend_alpha = 1.5,
                            .negative_floor = -1.0,
                            .positive_floor = -0.5},
         .jump_limit = fe2::JumpLimit{.limit = -0.1, .min_alpha = 2.0},
         .gap_limit = fe2::GapLimit{.limit = 0.2, .min_alpha = -1.0},
         .recovery = {.mode = fe2::Regime::hybrid,
                      .max_hybrid_steps = -4,
                      .return_steps = 0,
                      .jump_rtol = -0.1,
                      .residual_rtol = -0.2},
         .local_cutback = {.max_cuts = -1, .cut_factor = 3.0, .min_dt = -1.0e-3}}};
    const auto& options = analysis.options();

    // a negative or NaN component or column tolerance takes the force or tangent tolerance
    CHECK(options.rtol == fe2::Tolerances{.force = 0.01, .tangent = 0.02});
    CHECK(options.predictor ==
          fe2::PredictorFilter{.min_eigen = -3.0, .max_cuts = 2, .cut_factor = 1.0});
    CHECK(options.macro_cutback == fe2::Cutback{.max_cuts = 0, .cut_factor = 0.0});
    CHECK(options.backtrack == fe2::Cutback{.max_cuts = 3, .cut_factor = 1.0});
    CHECK(options.adaptive ==
          fe2::AdaptiveRelaxation{
              .growth_limit = 1.0, .max_cuts = 0, .cut_factor = 1.0, .min_alpha = 0.0});
    CHECK(options.regularization == fe2::Regularization{.mode = fe2::Regularizer::blend,
                                                        .blend_alpha = 1.0,
                                                        .negative_floor = 0.0,
                                                        .positive_floor = 0.0});
    // a jump limit of 0 stays engaged and leaves every response as it is
    CHECK(options.jump_limit == fe2::JumpLimit{.limit = 0.0, .min_alpha = 1.0});
    CHECK(options.gap_limit == fe2::GapLimit{.limit = 0.2, .min_alpha = 0.0});
    CHECK(options.recovery == fe2::Recovery{.mode = fe2::Regime::hybrid,
                                            .max_hybrid_steps = std::nullopt,
                                            .return_steps = 1,
                                            .jump_rtol = 0.0,
                                            .residual_rtol = 0.0});
    CHECK(options.local_cutback == fe2::Cutback{.max_cuts = 0, .cut_factor = 1.0});
}

TEST_CASE("the groups that a value turns off come back empty")
{
    // no blends, a gap limit that is not positive, and 0 hybrid steps (no bound)
    const auto options = fe2::detail::normalize({.predictor = fe2::PredictorFilter{.max_cuts = 0},
                                                 .gap_limit = fe2::GapLimit{.limit = 0.0},
                                                 .recovery = {.max_hybrid_steps = 0}});
    CHECK(!options.predictor.has_value());
    CHECK(!options.gap_limit.has_value());
    CHECK(!options.recovery.max_hybrid_steps.has_value());

    // values in range are kept
    const auto kept = fe2::detail::normalize(
        {.rtol = {.component = 0.0, .column = 0.3},
         .gap_limit = fe2::GapLimit{.limit = 1.0e-3},
         .recovery = {.max_hybrid_steps = 7},
         .local_cutback = {.max_cuts = 2, .cut_factor = 0.25, .min_dt = 1.0e-4}});
    CHECK(kept.rtol.component == 0.0);
    CHECK(kept.rtol.column == 0.3);
    CHECK(kept.gap_limit == fe2::GapLimit{.limit = 1.0e-3});
    CHECK(kept.recovery.max_hybrid_steps == 7);
    CHECK(kept.local_cutback == fe2::Cutback{.max_cuts = 2, .cut_factor = 0.25, .min_dt = 1.0e-4});
}

TEST_CASE("the acceptance test reads the component and column tolerances or their fallbacks")
{
    fe2::CouplingReport report{};
    report.worst.force = 0.04;
    report.worst.component = 0.06;
    report.worst.tangent = 0.01;
    report.worst.column = 0.02;

    // an empty component tolerance takes the force tolerance, which the component gap exceeds
    CHECK(!fe2::detail::is_converged(fe2::Tolerances{}, report));
    CHECK(fe2::detail::is_converged(fe2::Tolerances{.component = 0.1}, report));
    // an empty column tolerance takes the tangent tolerance
    CHECK(!fe2::detail::is_converged(fe2::Tolerances{.tangent = 0.015, .component = 0.1}, report));
    CHECK(fe2::detail::is_converged(
        fe2::Tolerances{.tangent = 0.015, .component = 0.1, .column = 0.03}, report));
}
