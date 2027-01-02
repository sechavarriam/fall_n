// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// mat::check_law runs a law along a strain path and reports where it breaks its contract. The
/// concept ConstitutiveLaw checks the form of a law at compile time. The rules that only an
/// evaluation can show are checked here: LawRule lists them and LawReport gives the findings.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Dense>

#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/make_strain.hh>
#include <fall_n/mat/HostPoint.hh>
#include <fall_n/mat/PointBlock.hh>
#include <fall_n/mat/StateStorage.hh>
#include <fall_n/mat/archive.hh>
#include <fall_n/util/bytes.hh>

namespace fall_n::mat {

/// A rule of the contract of a law that check_law verifies.
enum class LawRule : unsigned char {
    virgin,     ///< the virgin material has a finite response at zero strain
    finite,     ///< a solved response has finite components
    repeatable, ///< the same input gives the same bits, whatever was evaluated in between
    overwrites, ///< the outputs do not depend on what they held before the call
    on_request, ///< the stress and α do not depend on whether the tangent is asked for
    linearized, ///< linearize gives the bits of the tangent of respond
    derivative, ///< the tangent is the derivative of the stress
    committed,  ///< a commit gives one state, whatever was evaluated before it
    shareable,  ///< one law object gives the serial bits when several threads use it
    archived,   ///< α read from the bytes written from it is the same (mat::Archivable)
};

/// Name of a rule.
[[nodiscard]] constexpr const char* to_string(LawRule rule) noexcept
{
    switch (rule) {
    case LawRule::virgin:
        return "virgin";
    case LawRule::finite:
        return "finite";
    case LawRule::repeatable:
        return "repeatable";
    case LawRule::overwrites:
        return "overwrites";
    case LawRule::on_request:
        return "on_request";
    case LawRule::linearized:
        return "linearized";
    case LawRule::derivative:
        return "derivative";
    case LawRule::committed:
        return "committed";
    case LawRule::shareable:
        return "shareable";
    case LawRule::archived:
        return "archived";
    }
    return "unknown";
}

/// What check_law compares the tangent with.
struct LawCheckOptions {
    /// Largest difference between the tangent and the central difference, in the Frobenius norm and
    /// relative to the larger of the tangent and D₀. Empty for a law whose tangent is not a
    /// derivative, such as a secant one.
    std::optional<double> tangent_rtol{1.0e-5};
    /// Strain step of the differences [-].
    double h{1.0e-7};
};

/// One place where a law breaks a rule.
struct LawFinding {
    LawRule rule;        ///< rule that does not hold
    std::size_t step{0}; ///< index in the strain path
    std::string detail;  ///< what was compared and by how much it differs
};

/// Result of check_law.
struct LawReport {
    /// Places where the law breaks a rule, in path order, at most one per rule.
    std::vector<LawFinding> findings;
    /// Steps of the path that the law solved.
    std::size_t num_solved{0};
    /// Steps where the tangent was compared with a difference.
    std::size_t num_tangents{0};
    /// Steps where it was not, because the stress has a kink there.
    std::size_t num_kinks{0};

    /// Whether the law keeps every rule on the path.
    [[nodiscard]] bool passed() const noexcept { return findings.empty(); }

    /// Whether a rule was broken.
    [[nodiscard]] bool breaks(LawRule rule) const noexcept
    {
        return std::ranges::any_of(findings, [&](const LawFinding& f) { return f.rule == rule; });
    }

    /// One line per finding, empty when the law passed.
    [[nodiscard]] std::string message() const
    {
        std::string text;
        for (const LawFinding& f : findings) {
            text += std::format("step {}: {}: {}\n", f.step, to_string(f.rule), f.detail);
        }
        return text;
    }
};

namespace detail {

/// Runs the rules of check_law along a path.
template <ConstitutiveLaw LawType>
class LawChecker {
    using Space = typename LawType::space_type;
    using Strain = typename Space::strain_type;
    using Stress = typename Space::stress_type;
    using Tangent = SpaceTangent<Space>;
    using Variables = VariablesOf<LawType>;
    using HostContext = HostContextOf<LawType>;
    using TrialData = TrialDataOf<LawType>;
    static constexpr std::size_t num_components = Strain::num_components;

    struct Response {
        LawStatus status{LawStatus::solved};
        Stress stress{};
        Tangent tangent = Tangent::Zero();
        Variables variables{};
        TrialData trial_data{};
    };

public:
    LawChecker(const LawType& law,
               std::span<const Strain> path,
               const LawCheckOptions& options,
               const HostContext& context)
        : law_{law}, path_{path}, options_{options}, context_{context}
    {
    }

    LawReport run()
    {
        check_virgin();
        Variables alpha{};
        for (step_ = 0; step_ < path_.size(); ++step_) {
            const Strain& k = path_[step_];
            const Response r = evaluate(k, alpha);
            if (r.status == LawStatus::solved) {
                ++report_.num_solved;
                check_response(k, alpha, r);
                check_archive(r.variables);
                check_derivative(k, alpha, r);
            }
            alpha = r.variables;
        }
        check_commit();
        check_threads();
        return std::move(report_);
    }

private:
    void add(LawRule rule, std::string detail)
    {
        if (!report_.breaks(rule)) {
            report_.findings.push_back({rule, step_, std::move(detail)});
        }
    }

    [[nodiscard]] Response
    evaluate(const Strain& k, const Variables& alpha, Response start = {}, bool wanted = true) const
    {
        LawOutput<LawType> out{start.stress, start.variables, start.trial_data,
                               wanted ? &start.tangent : nullptr};
        const LawCause<Space> cause{k};
        start.status = law_.respond(LawInput<LawType>{cause, alpha, context_}, out);
        return start;
    }

    [[nodiscard]] static bool same_tangent(const Tangent& a, const Tangent& b)
    {
        for (Eigen::Index i = 0; i < a.size(); ++i) {
            if (std::bit_cast<std::uint64_t>(a.data()[i]) !=
                std::bit_cast<std::uint64_t>(b.data()[i])) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] static bool same_stress(const Stress& a, const Stress& b)
    {
        for (std::size_t i = 0; i < num_components; ++i) {
            if (std::bit_cast<std::uint64_t>(double{a[i]}) !=
                std::bit_cast<std::uint64_t>(double{b[i]})) {
                return false;
            }
        }
        return true;
    }

    /// Two values of α are the same when they compare equal, or, for a type without ==, when the
    /// law answers alike from both at strains of the path.
    [[nodiscard]] bool same_variables(const Variables& a, const Variables& b) const
    {
        if constexpr (std::equality_comparable<Variables>) {
            return a == b;
        } else {
            const std::size_t stride = std::max<std::size_t>(1, path_.size() / 5);
            for (std::size_t i = 0; i < path_.size(); i += stride) {
                const Response from_a = evaluate(path_[i], a);
                const Response from_b = evaluate(path_[i], b);
                if (from_a.status != from_b.status || !same_stress(from_a.stress, from_b.stress)) {
                    return false;
                }
            }
            return true;
        }
    }

    [[nodiscard]] static double distance(const Stress& a, const Stress& b)
    {
        double largest = 0.0;
        for (std::size_t i = 0; i < num_components; ++i) {
            largest = std::max(largest, std::abs(a[i] - b[i]));
        }
        return largest;
    }

    [[nodiscard]] static bool is_finite(const Response& r)
    {
        for (std::size_t i = 0; i < num_components; ++i) {
            if (!std::isfinite(r.stress[i])) {
                return false;
            }
        }
        return r.tangent.allFinite();
    }

    void check_virgin()
    {
        const Response r = evaluate(Strain{}, Variables{});
        if (r.status != LawStatus::solved || !is_finite(r)) {
            add(LawRule::virgin, "no finite response at zero strain");
        } else {
            virgin_norm_ = r.tangent.norm();
        }
    }

    void check_response(const Strain& k, const Variables& alpha, const Response& r)
    {
        if (!is_finite(r)) {
            add(LawRule::finite, "a component of the stress or of the tangent is not finite");
            return;
        }
        // Another strain in between, from the same α.
        const Response other = evaluate(path_[(step_ + path_.size() / 2) % path_.size()], alpha);
        const Response again = evaluate(k, alpha);
        if (!same_stress(r.stress, again.stress) || !same_tangent(r.tangent, again.tangent) ||
            !same_variables(r.variables, again.variables)) {
            add(LawRule::repeatable, std::format("the stress of the same input differs by {:.3g}",
                                                 distance(r.stress, again.stress)));
            return;
        }
        // Outputs that hold the result of another evaluation.
        const Response over = evaluate(k, alpha, other);
        if (!same_stress(r.stress, over.stress) || !same_tangent(r.tangent, over.tangent) ||
            !same_variables(r.variables, over.variables)) {
            add(LawRule::overwrites, "the result depends on what the outputs held before the call");
        }
        const Response bare = evaluate(k, alpha, {}, false);
        if (!same_stress(r.stress, bare.stress) || !same_variables(r.variables, bare.variables)) {
            add(LawRule::on_request, std::format("without the tangent the stress differs by {:.3g}",
                                                 distance(r.stress, bare.stress)));
        }
        if constexpr (LinearizableLaw<LawType>) {
            Tangent D = Tangent::Zero();
            const LawCause<Space> cause{k};
            law_.linearize(LawInput<LawType>{cause, alpha, context_},
                           LawTrial<LawType>{bare.variables, bare.trial_data}, D);
            if (!same_tangent(D, r.tangent)) {
                add(LawRule::linearized,
                    std::format("differs from the tangent of respond by {:.3g}",
                                (D - r.tangent).cwiseAbs().maxCoeff()));
            }
        }
    }

    /// A law whose variables have no form as bytes has nothing to check.
    void check_archive([[maybe_unused]] const Variables& alpha)
    {
        if constexpr (Archivable<Variables>) {
            util::ByteWriter out;
            write_value(out, alpha);
            util::ByteReader in{out.bytes()};
            Variables read{};
            read_value(in, read);
            if (in.remaining() != 0 || !same_variables(alpha, read)) {
                add(LawRule::archived,
                    "the variables read from their bytes are not the ones written: "
                    "each_variable may miss a field");
            }
        }
    }

    [[nodiscard]] static Strain moved(const Strain& k, std::size_t j, double h)
    {
        Strain result = k;
        if constexpr (num_components == 1 && ScalarSettable<Strain>) {
            result.set_components(k[0] + h);
        } else {
            static_assert(ComponentSettable<Strain>,
                          "check_law needs set_components on the strain of the space.");
            Eigen::Vector<double, static_cast<int>(num_components)> v;
            for (std::size_t i = 0; i < num_components; ++i) {
                v(static_cast<Eigen::Index>(i)) = k[i] + (i == j ? h : 0.0);
            }
            result.set_components(v);
        }
        return result;
    }

    void check_derivative(const Strain& k, const Variables& alpha, const Response& r)
    {
        if (!options_.tangent_rtol) {
            return;
        }
        const double h = options_.h;
        Tangent forward;
        Tangent backward;
        for (std::size_t j = 0; j < num_components; ++j) {
            const Response up = evaluate(moved(k, j, h), alpha, {}, false);
            const Response down = evaluate(moved(k, j, -h), alpha, {}, false);
            if (up.status != LawStatus::solved || down.status != LawStatus::solved) {
                ++report_.num_kinks;
                return;
            }
            for (std::size_t i = 0; i < num_components; ++i) {
                const auto row = static_cast<Eigen::Index>(i);
                const auto col = static_cast<Eigen::Index>(j);
                forward(row, col) = (up.stress[i] - r.stress[i]) / h;
                backward(row, col) = (r.stress[i] - down.stress[i]) / h;
            }
        }
        const double scale = std::max(forward.norm(), backward.norm());
        // One-sided differences of a smooth stress agree to first order in h. At a change of
        // branch they do not, and the stress has no derivative to compare with.
        constexpr double kink_rtol = 1.0e-2;
        if ((forward - backward).norm() > kink_rtol * scale) {
            ++report_.num_kinks;
            return;
        }
        ++report_.num_tangents;
        const Tangent difference = r.tangent - 0.5 * (forward + backward);
        const double reference = std::max({scale, r.tangent.norm(), virgin_norm_});
        // Where the curvature of the stress jumps, the central difference is off by as much as the
        // one-sided ones disagree.
        const double allowed = *options_.tangent_rtol * reference + (forward - backward).norm();
        if (difference.norm() > allowed) {
            Eigen::Index row = 0;
            Eigen::Index col = 0;
            difference.cwiseAbs().maxCoeff(&row, &col);
            add(LawRule::derivative,
                std::format("relative difference {:.3g} with the central one, largest in ({}, {})",
                            difference.norm() / reference, row, col));
        }
    }

    void check_commit()
    {
        const auto source = [this](const HostPoint&) { return context_; };
        if constexpr (std::same_as<HostContext, Absent>) {
            compare_commits(PointBlock<LawType>{law_, 1}, PointBlock<LawType>{law_, 1});
        } else {
            compare_commits(PointBlock<LawType>{law_, 1, source},
                            PointBlock<LawType>{law_, 1, source});
        }
    }

    void compare_commits(PointBlock<LawType> direct, PointBlock<LawType> wandering)
    {
        for (step_ = 0; step_ < path_.size(); ++step_) {
            const Strain& k = path_[step_];
            Stress stress;
            (void)direct.respond(0, k, stress);
            (void)direct.commit(0, k);
            (void)wandering.respond(0, k, stress);
            (void)wandering.respond(0, path_[(step_ + 1) % path_.size()], stress);
            (void)wandering.commit(0, k);
            if (!same_variables(direct.variables(0), wandering.variables(0))) {
                add(LawRule::committed, "the state depends on the trials before the commit");
                return;
            }
        }
    }

    /// Stresses along the path from the virgin point.
    void drive(std::vector<Stress>& stresses) const
    {
        Variables alpha{};
        for (const Strain& k : path_) {
            const Response r = evaluate(k, alpha);
            stresses.push_back(r.stress);
            alpha = r.variables;
        }
    }

    void check_threads()
    {
        std::vector<Stress> serial;
        drive(serial);
        constexpr std::size_t num_threads = 4;
        std::array<std::vector<Stress>, num_threads> parallel;
        {
            std::vector<std::jthread> workers;
            workers.reserve(num_threads);
            for (auto& stresses : parallel) {
                workers.emplace_back([this, &stresses] { drive(stresses); });
            }
        }
        for (const auto& stresses : parallel) {
            for (step_ = 0; step_ < path_.size(); ++step_) {
                if (!same_stress(serial[step_], stresses[step_])) {
                    add(LawRule::shareable,
                        std::format("a thread gives a stress that differs by {:.3g}",
                                    distance(serial[step_], stresses[step_])));
                    return;
                }
            }
        }
    }

    const LawType& law_;
    std::span<const Strain> path_;
    LawCheckOptions options_;
    HostContext context_;
    LawReport report_{};
    std::size_t step_{0};
    double virgin_norm_{0.0};
};

} // namespace detail

/// Checks that a law keeps its contract along a strain path.
///
/// The path is followed from the virgin point, committing every step, and at each step the law
/// is evaluated under the rules of LawRule. The path has to reach the regimes of interest:
/// loading, unloading, reversal and return to zero. A rule that holds on it may still fail
/// elsewhere. The threads of LawRule::shareable compare results, so they show a data race only
/// when it changes one.
///
/// \code
/// const auto report = mat::check_law(MyLaw{parameters}, path, {.tangent_rtol = 1e-6});
/// if (!report.passed()) {
///     std::print("{}", report.message());
/// }
/// \endcode
///
/// \tparam LawType  law type
/// \param law      the law
/// \param path     strains to commit in order, not empty
/// \param options  tolerance and step of the tangent comparison
/// \param context  host context of the point, the neutral one by default
/// \return  the findings, one per broken rule
template <ConstitutiveLaw LawType>
[[nodiscard]] LawReport check_law(const LawType& law,
                                  std::span<const typename LawType::space_type::strain_type> path,
                                  const LawCheckOptions& options,
                                  const HostContextOf<LawType>& context)
{
    return detail::LawChecker<LawType>{law, path, options, context}.run();
}

/// The same with the neutral host context of the law.
template <ConstitutiveLaw LawType>
[[nodiscard]] LawReport check_law(const LawType& law,
                                  std::span<const typename LawType::space_type::strain_type> path,
                                  const LawCheckOptions& options = {})
{
    return check_law(law, path, options, neutral_host_context(law));
}

} // namespace fall_n::mat
