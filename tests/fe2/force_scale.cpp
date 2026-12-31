// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// fe2::Tolerances::force_scale and tangent_scale: the quantities below which a gap between the two
// scales is measured in absolute terms.
//
// They are 1 in the units of the program, so a model in MN accepts a shear force of 25 kN for one
// of 30 kN with a tolerance of 0.05. With the scale of the forces of the section it does not, and
// a model gives the same residuals in kN and in MN when its scales are converted with it.

#include <fall_n/fe2/Analysis.hh>

#include <fall_n/fe2/AffineLocal.hh>
#include <fall_n/fe2/AnalysisOptions.hh>
#include <fall_n/fe2/Coordinator.hh>
#include <fall_n/fe2/CoupledModel.hh>
#include <fall_n/fe2/GapScales.hh>
#include <fall_n/fe2/SectionResponse.hh>
#include <fall_n/solve/Steppable.hh>

#include <cstddef>
#include <limits>
#include <optional>
#include <utility>

#include <Eigen/Dense>

#include "doctest.h"

namespace {

using namespace fall_n;

using Vector6 = Eigen::Vector<double, 6>;
using Matrix6 = Eigen::Matrix<double, 6, 6>;

// Macro model whose section always carries the same forces.
struct StillBridge {
    Vector6 forces{Vector6::Zero()};

    [[nodiscard]] fe2::SectionState extract(const fe2::Site& site) const
    {
        fe2::SectionState state{.site = site};
        state.forces = forces;
        return state;
    }
    [[nodiscard]] fe2::BeamEnds extract_ends(std::size_t) const { return {}; }
    void inject(const fe2::SectionResponse&) {}
    void clear(const fe2::Site&) {}
};

// Macro solver that only counts its steps.
struct StillSolver {
    using checkpoint_type = int;

    bool step()
    {
        ++num_steps_;
        return true;
    }
    solve::StepVerdict step_n(int) { return solve::StepVerdict::proceed; }
    solve::StepVerdict step_until(double) { return solve::StepVerdict::proceed; }
    [[nodiscard]] int checkpoint() const { return num_steps_; }
    void restore(const int& num_steps) { num_steps_ = num_steps; }
    [[nodiscard]] double time() const noexcept { return num_steps_; }
    [[nodiscard]] int num_steps() const noexcept { return num_steps_; }
    void set_commit_rule(solve::CommitRule) {}
    void commit() {}

private:
    int num_steps_{0};
};

// What one step leaves.
struct Result {
    bool accepted{false};
    double force{0.0};
    double component{0.0};
};

// One step with a shear force of 30 kN in the macro section and of 25 kN in the local model.
//
// unit is the number of model units in 1 MN: 1 for a model in MN and 1000 for one in kN.
[[nodiscard]] Result
take_step(double unit, std::optional<double> force_scale, std::optional<fe2::GapLimit> limit = {})
{
    const Vector6 macro = 0.030 * unit * Vector6::Unit(4);
    const Vector6 local = 0.025 * unit * Vector6::Unit(4);
    fe2::CoupledModel<StillBridge, fe2::AffineLocal> model{StillBridge{macro}};
    model.add(fe2::Site{}, fe2::AffineLocal{0, unit * Matrix6::Identity(), local});

    fe2::Tolerances rtol{.force = 0.05, .tangent = 0.05};
    if (force_scale) {
        rtol.force_scale = *force_scale;
    }
    StillSolver solver;
    fe2::Analysis analysis{solver,
                           std::move(model),
                           {.max_iter = 4,
                            .rtol = rtol,
                            .force_norm = fe2::Norm::relative,
                            .tangent_norm = fe2::Norm::relative,
                            .gap_limit = limit}};
    Result out;
    out.accepted = analysis.step();
    out.force = analysis.report().worst.force;
    out.component = analysis.report().worst.component;
    return out;
}

} // namespace

TEST_CASE("without a scale of its own a model in MN accepts a gap of a sixth of the force")
{
    const auto plain = take_step(1.0, std::nullopt);
    CHECK(plain.accepted);
    CHECK(plain.force == doctest::Approx(0.005));
    CHECK(plain.component == doctest::Approx(0.005));

    const auto scaled = take_step(1.0, 0.003);
    CHECK_FALSE(scaled.accepted);
    CHECK(scaled.force == doctest::Approx(0.005 / 0.030));
    CHECK(scaled.component == doctest::Approx(0.005 / 0.030));
}

TEST_CASE("a scale converted with the units gives the same verdict")
{
    for (const double scale : {0.003, 0.030, 0.150}) {
        CAPTURE(scale);
        const auto in_MN = take_step(1.0, scale);
        const auto in_kN = take_step(1000.0, 1000.0 * scale);
        CHECK(in_MN.accepted == in_kN.accepted);
        CHECK(in_MN.force == doctest::Approx(in_kN.force).epsilon(1.0e-12));
        CHECK(in_MN.component == doctest::Approx(in_kN.component).epsilon(1.0e-12));
    }
    // Without them the model in MN is accepted and the one in kN is not.
    CHECK(take_step(1.0, std::nullopt).accepted);
    CHECK_FALSE(take_step(1000.0, std::nullopt).accepted);
}

TEST_CASE("the gap limiter bounds the forces by the same scale")
{
    // Limits of 0.04: the residual in MN with the scale 1 is 0.005 and leaves the forces as they
    // are, and with a small scale they are pulled to 4 % of the macro force.
    const fe2::GapLimit limit{.limit = 0.04};
    CHECK(take_step(1.0, std::nullopt, limit).force == doctest::Approx(0.005));
    const auto pulled = take_step(1.0, 0.003, limit);
    CHECK(pulled.accepted);
    CHECK(pulled.force <= 0.04 * (1.0 + 1.0e-12));
    CHECK(pulled.component <= 0.04 * (1.0 + 1.0e-12));
}

TEST_CASE("a measured gap is relative above the floor of its scales")
{
    fe2::GapScales scales;
    CHECK(scales.floor == 1.0);
    const Matrix6 a = 0.030 * Matrix6::Identity();
    const Matrix6 b = 0.025 * Matrix6::Identity();
    const double absolute = fe2::measure_gap(a, b, scales).gap;
    scales.floor = 1.0e-6;
    const double relative = fe2::measure_gap(a, b, scales).gap;
    CHECK(relative == doctest::Approx(0.005 / 0.030));
    CHECK(absolute < 0.1 * relative);
}

TEST_CASE("a scale that is not a positive number is 1")
{
    CHECK(fe2::Tolerances{}.force_scale == 1.0);
    CHECK(fe2::Tolerances{}.tangent_scale == 1.0);
    for (const double value : {0.0, -2.0, std::numeric_limits<double>::quiet_NaN(),
                               std::numeric_limits<double>::infinity()}) {
        CAPTURE(value);
        const auto options = fe2::detail::normalize(
            fe2::AnalysisOptions{.rtol = {.force_scale = value, .tangent_scale = value}});
        CHECK(options.rtol.force_scale == 1.0);
        CHECK(options.rtol.tangent_scale == 1.0);
    }
    const auto kept = fe2::detail::normalize(
        fe2::AnalysisOptions{.rtol = {.force_scale = 0.03, .tangent_scale = 2.0}});
    CHECK(kept.rtol.force_scale == 0.03);
    CHECK(kept.rtol.tangent_scale == 2.0);
}
