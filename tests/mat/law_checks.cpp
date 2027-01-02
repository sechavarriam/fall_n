// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests mat::check_law: laws that keep the contract pass, and a law made to break one rule is
// reported under that rule. A check that no broken law can fail would protect nothing.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <vector>

#include "doctest.h"

#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/check_law.hh>
#include <fall_n/mat/spaces.hh>

namespace {

using namespace fall_n;
using mat::LawRule;
using mat::LawStatus;
using Strain1 = mat::Strain<1>;

/// Plastic strain and hardening. It has no ==, so the checks compare responses.
struct PlasticVariables {
    double eps_p{0.0};
    double alpha{0.0};
};

struct PlasticBranch {
    bool plastic{false};
};

/// What a law does wrong.
enum class Flaw : unsigned char {
    none,
    not_finite,
    counts_calls,
    reads_output,
    needs_tangent,
    wrong_linearize,
    wrong_tangent,
    no_virgin,
};

/// Uniaxial plasticity with linear hardening and one flaw.
struct Flawed {
    using space_type = mat::Uniaxial;
    using variables_type = PlasticVariables;
    using trial_data_type = PlasticBranch;

    Flaw flaw{Flaw::none};
    std::shared_ptr<std::atomic<int>> calls{std::make_shared<std::atomic<int>>(0)};

    static constexpr double E = 200.0;
    static constexpr double fy = 1.0;
    static constexpr double H = 10.0;

    LawStatus respond(const mat::LawInput<Flawed>& in, mat::LawOutput<Flawed>& out) const
    {
        const double left_behind = out.stress[0];
        const double trial = E * (in.strain[0] - in.variables.eps_p);
        const double f = std::abs(trial) - (fy + H * in.variables.alpha);
        const double dgamma = f > 0.0 ? f / (E + H) : 0.0;
        out.variables = {.eps_p = in.variables.eps_p + std::copysign(dgamma, trial),
                         .alpha = in.variables.alpha + dgamma};
        out.trial_data.plastic = f > 0.0;
        double sigma = trial - std::copysign(E * dgamma, trial);
        double D = f > 0.0 ? E * H / (E + H) : E;
        switch (flaw) {
        case Flaw::not_finite:
            sigma = f > 0.0 ? std::numeric_limits<double>::quiet_NaN() : sigma;
            break;
        case Flaw::counts_calls:
            sigma += 1.0e-9 * ++*calls;
            break;
        case Flaw::reads_output:
            sigma += 1.0e-9 * left_behind;
            break;
        case Flaw::needs_tangent:
            sigma += out.tangent != nullptr ? 1.0e-9 : 0.0;
            break;
        case Flaw::wrong_tangent:
            D *= 1.001;
            break;
        case Flaw::no_virgin:
            if (in.strain[0] == 0.0) {
                return LawStatus::no_solution;
            }
            break;
        case Flaw::none:
        case Flaw::wrong_linearize:
            break;
        }
        out.stress.set_components(sigma);
        if (out.tangent != nullptr) {
            (*out.tangent)(0, 0) = D;
        }
        return LawStatus::solved;
    }

    void linearize(const mat::LawInput<Flawed>&,
                   const mat::LawTrial<Flawed>& trial,
                   mat::SpaceTangent<mat::Uniaxial>& tangent) const
    {
        tangent(0, 0) = trial.trial_data.plastic ? E * H / (E + H) : E;
        if (flaw == Flaw::wrong_linearize) {
            tangent(0, 0) = std::nextafter(tangent(0, 0), 0.0);
        }
        if (flaw == Flaw::wrong_tangent) {
            tangent(0, 0) *= 1.001;
        }
    }
};

/// Isotropic elasticity in three dimensions with one entry of the tangent changed.
struct Solid {
    using space_type = mat::Solid3D;
    double error{0.0};

    LawStatus respond(const mat::LawInput<Solid>& in, mat::LawOutput<Solid>& out) const
    {
        Eigen::Matrix<double, 6, 6> C = Eigen::Matrix<double, 6, 6>::Identity();
        C.topLeftCorner<3, 3>().array() += 0.5;
        out.stress.set_components(C * in.strain.vector());
        if (out.tangent != nullptr) {
            *out.tangent = C;
            (*out.tangent)(0, 3) += error;
        }
        return LawStatus::solved;
    }
};

/// The variables of a law that lists one of its two fields.
struct HalfListed {
    double largest{0.0};
    double smallest{0.0};
    bool operator==(const HalfListed&) const = default;

    template <class Visitor>
    void each_variable(Visitor&& visit)
    {
        visit(largest);
    }
};

/// Elasticity that keeps the extremes of the strain and does not use them.
struct Forgetful {
    using space_type = mat::Uniaxial;
    using variables_type = HalfListed;

    LawStatus respond(const mat::LawInput<Forgetful>& in, mat::LawOutput<Forgetful>& out) const
    {
        out.variables = {.largest = std::max(in.variables.largest, in.strain[0]),
                         .smallest = std::min(in.variables.smallest, in.strain[0])};
        out.stress.set_components(200.0 * in.strain[0]);
        if (out.tangent != nullptr) {
            (*out.tangent)(0, 0) = 200.0;
        }
        return LawStatus::solved;
    }
};

std::vector<Strain1> cyclic_path()
{
    std::vector<Strain1> path;
    for (const double peak : {0.003, -0.012, 0.02, -0.03, 0.0}) {
        const double start = path.empty() ? 0.0 : path.back()[0];
        for (int i = 1; i <= 8; ++i) {
            Strain1 k;
            k.set_components(start + (peak - start) * i / 8.0);
            path.push_back(k);
        }
    }
    return path;
}

} // namespace

TEST_CASE("a law that keeps the contract passes")
{
    const auto path = cyclic_path();
    const auto report = mat::check_law(Flawed{}, path);
    CHECK_MESSAGE(report.passed(), report.message());
    CHECK(report.num_solved == path.size());
    CHECK(report.num_tangents > path.size() / 2);
    CHECK(report.message().empty());
}

TEST_CASE("each broken rule is reported under its name")
{
    const auto path = cyclic_path();
    const auto breaks = [&](Flaw flaw, LawRule rule) {
        const auto report = mat::check_law(Flawed{.flaw = flaw}, path);
        INFO(mat::to_string(rule), "\n", report.message());
        CHECK(report.breaks(rule));
        CHECK(report.message().find(mat::to_string(rule)) != std::string::npos);
    };
    breaks(Flaw::no_virgin, LawRule::virgin);
    breaks(Flaw::not_finite, LawRule::finite);
    breaks(Flaw::counts_calls, LawRule::repeatable);
    breaks(Flaw::counts_calls, LawRule::committed);
    breaks(Flaw::counts_calls, LawRule::shareable);
    breaks(Flaw::reads_output, LawRule::overwrites);
    breaks(Flaw::needs_tangent, LawRule::on_request);
    breaks(Flaw::wrong_linearize, LawRule::linearized);
    breaks(Flaw::wrong_tangent, LawRule::derivative);
}

TEST_CASE("a field that each_variable leaves out is reported")
{
    const auto path = cyclic_path();
    const auto report = mat::check_law(Forgetful{}, path);
    REQUIRE(report.findings.size() == 1);
    CHECK(report.breaks(LawRule::archived));
    // The first steps are in tension: the field that is missing changes at the first reversal.
    CHECK(path[report.findings.front().step][0] < 0.0);
    CHECK(report.message().find("each_variable") != std::string::npos);
}

TEST_CASE("a tangent that is not a derivative is accepted when the caller says so")
{
    const auto path = cyclic_path();
    const auto report =
        mat::check_law(Flawed{.flaw = Flaw::wrong_tangent}, path, {.tangent_rtol = std::nullopt});
    CHECK_MESSAGE(report.passed(), report.message());
    CHECK(report.num_tangents == 0);
}

TEST_CASE("the report names the entry of the tangent that differs most")
{
    std::vector<mat::Strain<6>> path(3);
    for (std::size_t i = 0; i < path.size(); ++i) {
        Eigen::Vector<double, 6> v = Eigen::Vector<double, 6>::Constant(1.0e-3);
        v(static_cast<Eigen::Index>(i)) = -2.0e-3;
        path[i].set_components(v);
    }
    CHECK(mat::check_law(Solid{}, path).passed());
    const auto report = mat::check_law(Solid{.error = 0.01}, path);
    CHECK(report.breaks(LawRule::derivative));
    CHECK(report.message().find("(0, 3)") != std::string::npos);
}
