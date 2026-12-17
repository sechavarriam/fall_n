#ifndef FALL_N_SRC_ANALYSIS_COUPLING_STRATEGY_HH
#define FALL_N_SRC_ANALYSIS_COUPLING_STRATEGY_HH

#include <algorithm>
#include <memory>
#include <string_view>

#include "MultiscaleTypes.hh"

namespace fall_n::fe2 {

struct CouplingAlgorithm {
    virtual ~CouplingAlgorithm() = default;
    virtual CouplingMode mode() const = 0;
    virtual int max_iterations() const = 0;
};

class OneWayDownscaling final : public CouplingAlgorithm {
public:
    CouplingMode mode() const override {
        return CouplingMode::OneWayDownscaling;
    }
    int max_iterations() const override { return 1; }
};

class LaggedFeedbackCoupling final : public CouplingAlgorithm {
public:
    CouplingMode mode() const override {
        return CouplingMode::LaggedFeedbackCoupling;
    }
    int max_iterations() const override { return 1; }
};

class IteratedTwoWayFE2 final : public CouplingAlgorithm {
    int max_iter_;
public:
    explicit IteratedTwoWayFE2(int max_iter = 4) : max_iter_{max_iter} {}
    CouplingMode mode() const override {
        return CouplingMode::IteratedTwoWayFE2;
    }
    int max_iterations() const override { return max_iter_; }
};

struct CouplingConvergence {
    virtual ~CouplingConvergence() = default;
    virtual bool converged(const CouplingIterationReport& report) const = 0;
};

class ForceAndTangentConvergence final : public CouplingConvergence {
    double force_tol_;
    double tangent_tol_;
    double force_component_tol_;
    double tangent_column_tol_;
public:
    ForceAndTangentConvergence(double force_tol = 0.05,
                               double tangent_tol = 0.05,
                               double force_component_tol = -1.0,
                               double tangent_column_tol = -1.0)
        : force_tol_{force_tol}
        , tangent_tol_{tangent_tol}
        , force_component_tol_{
              force_component_tol >= 0.0 ? force_component_tol : force_tol}
        , tangent_column_tol_{
              tangent_column_tol >= 0.0 ? tangent_column_tol : tangent_tol}
    {}

    bool converged(const CouplingIterationReport& report) const override
    {
        return report.max_force_residual_rel <= force_tol_
            && report.max_force_component_residual_rel <= force_component_tol_
            && report.max_tangent_residual_rel <= tangent_tol_
            && report.max_tangent_column_residual_rel <= tangent_column_tol_;
    }
};

class FrobeniusConvergence final : public CouplingConvergence {
    double tol_;
public:
    explicit FrobeniusConvergence(double tol = 0.05) : tol_{tol} {}

    bool converged(const CouplingIterationReport& report) const override
    {
        return report.max_tangent_residual_rel <= tol_;
    }
};

}  // namespace fall_n::fe2

namespace fall_n::fe2::detail {

struct RelaxationPolicy {
    virtual ~RelaxationPolicy() = default;
    virtual void relax(SectionHomogenizedResponse& current,
                       const SectionHomogenizedResponse& previous,
                       int iteration) = 0;

    //  Stateful policies (Aitken) keep per-site history, so the analysis needs
    //  one independent instance per coupling site.  clone() returns a fresh
    //  copy with the same parameters and empty history.
    [[nodiscard]] virtual std::unique_ptr<RelaxationPolicy> clone() const = 0;

    //  Observability of the policy actually in force.  Campaign records must
    //  be able to distinguish a constant factor from a dynamic one after the
    //  fact, so the analysis stores name() once and last_omega() per site and
    //  iteration.
    [[nodiscard]] virtual std::string_view name() const noexcept = 0;
    [[nodiscard]] virtual double last_omega() const noexcept = 0;
};

[[nodiscard]] inline Eigen::Vector<double, 6> affine_force_at(
    const SectionHomogenizedResponse& response,
    const Eigen::Vector<double, 6>& strain_ref)
{
    return response.forces
         + response.tangent * (strain_ref - response.strain_ref);
}

inline void blend_section_response(
    SectionHomogenizedResponse& current,
    const SectionHomogenizedResponse& previous,
    double alpha)
{
    const double beta = 1.0 - alpha;
    const auto relaxed_tangent =
        alpha * current.tangent + beta * previous.tangent;

    if (current.forces_consistent_with_tangent
        && previous.forces_consistent_with_tangent)
    {
        const auto strain_ref = current.strain_ref;
        const auto current_force_at_ref =
            affine_force_at(current, strain_ref);
        const auto previous_force_at_ref =
            affine_force_at(previous, strain_ref);
        current.forces = alpha * current_force_at_ref
                       + beta * previous_force_at_ref;
        current.tangent = relaxed_tangent;
        current.forces_consistent_with_tangent = true;
        refresh_section_operator_diagnostics(current);
        return;
    }

    current.tangent = relaxed_tangent;
    current.forces = alpha * current.forces + beta * previous.forces;
    current.forces_consistent_with_tangent = false;
    refresh_section_operator_diagnostics(current);
}

}  // namespace fall_n::fe2::detail

namespace fall_n::fe2 {

class ConstantRelaxation final : public detail::RelaxationPolicy {
    double omega_;
public:
    explicit ConstantRelaxation(double omega = 0.7) : omega_{omega} {}

    void relax(SectionHomogenizedResponse& current,
               const SectionHomogenizedResponse& previous,
               [[maybe_unused]] int iteration) override
    {
        detail::blend_section_response(current, previous, omega_);
    }

    [[nodiscard]] std::unique_ptr<detail::RelaxationPolicy> clone() const override
    {
        return std::make_unique<ConstantRelaxation>(omega_);
    }

    [[nodiscard]] std::string_view name() const noexcept override
    {
        return "constant";
    }
    [[nodiscard]] double last_omega() const noexcept override
    {
        return omega_;
    }
};

class NoRelaxation final : public detail::RelaxationPolicy {
public:
    void relax(SectionHomogenizedResponse&,
               const SectionHomogenizedResponse&,
               [[maybe_unused]] int iteration) override
    {}

    [[nodiscard]] std::unique_ptr<detail::RelaxationPolicy> clone() const override
    {
        return std::make_unique<NoRelaxation>();
    }

    [[nodiscard]] std::string_view name() const noexcept override
    {
        return "none";
    }
    [[nodiscard]] double last_omega() const noexcept override
    {
        return 1.0;
    }
};

//  Aitken (Δ²) dynamic relaxation on the section force vector
//  (Küttler & Wall, Comput Mech 2008). The factor ω adapts from the
//  successive increments of the staggered fixed point,
//      ω_{k+1} = −ω_k · Δr_k·(Δr_{k+1}−Δr_k) / |Δr_{k+1}−Δr_k|²,
//  and kills the period-2 oscillation that a constant relaxation sustains
//  (the step-by-step "sawtooth" signature of the two-way path in heavily
//  cracked states). The internal state resets when iteration <= 1, i.e. at
//  the start of each macro step's staggered loop.
//  STATE: it holds ONE scalar/vector history, so each coupling site needs its
//  own instance.  MultiscaleAnalysis clones this prototype once per site (see
//  site_relaxations_), which is what makes it correct on multi-site buildings.
class AitkenRelaxation final : public detail::RelaxationPolicy {
    double omega_init_;
    double omega_min_;
    double omega_max_;
    double omega_{0.0};
    Eigen::Vector<double, 6> prev_delta_ = Eigen::Vector<double, 6>::Zero();
    bool has_prev_{false};

public:
    explicit AitkenRelaxation(double omega_init = 0.5,
                              double omega_min = 0.05,
                              double omega_max = 1.0)
        : omega_init_{omega_init}
        , omega_min_{omega_min}
        , omega_max_{omega_max}
    {}

    void relax(SectionHomogenizedResponse& current,
               const SectionHomogenizedResponse& previous,
               int iteration) override
    {
        const auto ref = current.strain_ref;
        const Eigen::Vector<double, 6> delta =
            detail::affine_force_at(current, ref) - detail::affine_force_at(previous, ref);

        if (iteration <= 1 || !has_prev_) {
            omega_ = omega_init_;
        } else {
            const Eigen::Vector<double, 6> diff = delta - prev_delta_;
            const double n2 = diff.squaredNorm();
            if (n2 > 1.0e-24) {
                omega_ = -omega_ * prev_delta_.dot(diff) / n2;
                omega_ = std::clamp(omega_, omega_min_, omega_max_);
            }
        }
        prev_delta_ = delta;
        has_prev_ = true;

        detail::blend_section_response(current, previous, omega_);
    }

    //  Clones carry the parameters and start with empty history, which is what
    //  makes one instance per coupling site correct.
    [[nodiscard]] std::unique_ptr<detail::RelaxationPolicy> clone() const override
    {
        return std::make_unique<AitkenRelaxation>(
            omega_init_, omega_min_, omega_max_);
    }

    [[nodiscard]] std::string_view name() const noexcept override
    {
        return "aitken";
    }
    //  Factor of the LAST relax() call of this instance (per site).
    [[nodiscard]] double last_omega() const noexcept override
    {
        return omega_;
    }
};

struct SiteAdaptiveRelaxationSettings {
    bool enabled{false};
    double residual_growth_limit{1.25};
    int max_backtracking_attempts{4};
    double backtracking_factor{0.5};
    double min_alpha{0.05};
};

}  // namespace fall_n::fe2

#endif // FALL_N_SRC_ANALYSIS_COUPLING_STRATEGY_HH
