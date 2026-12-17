#pragma once

/// \file
/// Coupling strategies of the FE² analysis: the coupling algorithms (one-way, lagged, iterated
/// two-way), the convergence tests of the staggered iteration (Tolerances, FrobeniusConvergence),
/// and the relaxation of the section responses between iterations: none, constant and Aitken
/// dynamic relaxation, plus the settings of the per-site adaptive relaxation
/// [KuttlerWall2008_FixedPointFSI, FeyelChaboche2000_FE2].

#include <algorithm>
#include <memory>
#include <string_view>

#include <fall_n/fe2/SectionResponse.hh>

namespace fall_n::fe2 {

/// Coupling algorithm of an analysis: the coupling mode and the cap on staggered iterations.
struct CouplingAlgorithm {
    virtual ~CouplingAlgorithm() = default;
    /// Coupling mode; it selects the step procedure of the analysis.
    virtual Coupling mode() const = 0;
    /// Cap on the staggered iterations of one step [-]. The two-way procedure runs at most
    /// max(2, max_iterations()); one-way and lagged steps run once whatever the value.
    virtual int max_iterations() const = 0;
};

/// One-way downscaling (Coupling::one_way): one pass, nothing returns to the macro model.
class OneWayDownscaling final : public CouplingAlgorithm {
public:
    /// Coupling::one_way.
    Coupling mode() const override {
        return Coupling::one_way;
    }
    /// 1.
    int max_iterations() const override { return 1; }
};

/// Lagged feedback (Coupling::lagged): one pass, the responses act from the next step on.
class LaggedFeedbackCoupling final : public CouplingAlgorithm {
public:
    /// Coupling::lagged.
    Coupling mode() const override {
        return Coupling::lagged;
    }
    /// 1.
    int max_iterations() const override { return 1; }
};

/// Iterated two-way FE² (Coupling::two_way): staggered fixed-point iteration within the step
/// [FeyelChaboche2000_FE2].
class IteratedTwoWayFE2 final : public CouplingAlgorithm {
    int max_iter_;  ///< cap on staggered iterations [-]
public:
    /// \param max_iter  cap on staggered iterations [-]; the analysis treats values below 2 as 2
    explicit IteratedTwoWayFE2(int max_iter = 4) : max_iter_{max_iter} {}
    /// Coupling::two_way.
    Coupling mode() const override {
        return Coupling::two_way;
    }
    /// The cap given at construction.
    int max_iterations() const override { return max_iter_; }
};

/// Convergence test of the staggered two-way iteration.
///
/// The analysis evaluates it after every staggered iteration in which no site failed, on the
/// residuals of that iteration in the CouplingReport, and commits the step as
/// StopReason::converged when it passes. Passing the test is the only way to end a step with
/// StopReason::converged, but not the only way to accept one: in the hybrid observation window
/// (Recovery) a step that never passed it is accepted with CouplingReport::converged = true and
/// StopReason::hybrid_done.
struct CouplingConvergence {
    virtual ~CouplingConvergence() = default;
    /// Whether the residuals in `report` meet the test.
    virtual bool is_converged(const CouplingReport& report) const = 0;
};

/// Convergence test on the force and tangent residuals of the staggered iteration.
///
/// With the gap g of Norm (scaled, relative with a floor of 1) the analysis computes, per site:
/// the force residual g(s_M, s̃) between the macro section forces s_M and the forces s̃ of the
/// processed response, Euclidean, and its largest component gap; the tangent residual g(D̃,
/// D_pred) between the processed tangent and the tangent of the predictor injected for the macro
/// solve, Frobenius, and its largest column gap. The processed response is the local response
/// after relaxation, adaptive relaxation, two-way regularization and limiters. The test passes
/// when the largest value over the sites of each residual is at most its tolerance:
///   max_force_residual_rel ≤ force_tol, max_force_component_residual_rel ≤ force_component_tol,
///   max_tangent_residual_rel ≤ tangent_tol, max_tangent_column_residual_rel ≤ tangent_column_tol.
/// Known limitations:
///   - The residuals are measured after relaxation. When the macro section reproduces the
///     injected affine law of the predictor, s_M − s̃ = ω (s_M − s_new) for a relaxation factor
///     ω, with s_new the fresh local forces, so the test sees ω times the defect of the fixed
///     point and accepts unrelaxed defects up to tol / ω. The tangent residual carries the same
///     factor.
///   - Without a predictor (first iteration of the first coupled step) the tangent residuals are
///     zero and only the force residuals are tested.
///   - With GapLimit enabled the component force residual is at most its limit by construction.
class Tolerances final : public CouplingConvergence {
    double force_tol_;            ///< tolerance on the force residual [-]
    double tangent_tol_;          ///< tolerance on the tangent residual [-]
    double force_component_tol_;  ///< tolerance on the largest component force residual [-]
    double tangent_column_tol_;   ///< tolerance on the largest column tangent residual [-]
public:
    /// \param force_tol            tolerance on the force residual [-]
    /// \param tangent_tol          tolerance on the tangent residual [-]
    /// \param force_component_tol  tolerance on the largest component force residual [-];
    ///                             negative takes force_tol
    /// \param tangent_column_tol   tolerance on the largest column tangent residual [-];
    ///                             negative takes tangent_tol
    Tolerances(double force_tol = 0.05,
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

    /// Whether all four residual maxima of `report` are within their tolerances.
    bool is_converged(const CouplingReport& report) const override
    {
        return report.max_force_residual_rel <= force_tol_
            && report.max_force_component_residual_rel <= force_component_tol_
            && report.max_tangent_residual_rel <= tangent_tol_
            && report.max_tangent_column_residual_rel <= tangent_column_tol_;
    }
};

/// Convergence test on the tangent residual alone: max_tangent_residual_rel ≤ tol.
///
/// The residual is the scaled Frobenius gap of Tolerances between the processed tangent and the
/// predictor tangent. Known limitations: the forces are not tested at all, so the macro and local
/// section forces may disagree at acceptance; without a predictor the tangent residual is zero
/// and the test passes at the first iteration whatever the response; the relaxation factor ω
/// scales the residual as in Tolerances.
class FrobeniusConvergence final : public CouplingConvergence {
    double tol_;  ///< tolerance on the tangent residual [-]
public:
    /// \param tol  tolerance on the tangent residual [-]
    explicit FrobeniusConvergence(double tol = 0.05) : tol_{tol} {}

    /// Whether max_tangent_residual_rel of `report` is within the tolerance.
    bool is_converged(const CouplingReport& report) const override
    {
        return report.max_tangent_residual_rel <= tol_;
    }
};

}  // namespace fall_n::fe2

namespace fall_n::fe2::detail {

/// Relaxation of the section response of one site between staggered iterations.
///
/// With u_k the response injected into the macro solve of iteration k (the predictor), ũ the
/// fresh local response and r_k = ũ − u_k, a policy returns u_{k+1} = u_k + ω r_k, applied to
/// forces and tangent by detail::blend [KuttlerWall2008_FixedPointFSI]. At the first iteration of
/// the first coupled step, which has no predictor, the analysis relaxes against a zero response.
struct Relaxer {
    virtual ~Relaxer() = default;
    /// Replaces `current` by the relaxed response.
    ///
    /// \param current    fresh local response ũ on entry, relaxed response u_{k+1} on exit
    /// \param previous   predictor u_k of the iteration
    /// \param iteration  index of the staggered iteration within the step; the analysis passes
    ///                   it counted from 0 [-]
    virtual void relax(SectionResponse& current,
                       const SectionResponse& previous,
                       int iteration) = 0;

    /// Copy with the same parameters and an empty history.
    ///
    /// Stateful policies (Aitken) keep a history per site, so the analysis clones the prototype
    /// once per coupling site.
    [[nodiscard]] virtual std::unique_ptr<Relaxer> clone() const = 0;

    /// Label of the policy, written once per run so that a record tells a constant factor from a
    /// dynamic one: "none", "constant" or "aitken". The strings are an output schema.
    [[nodiscard]] virtual std::string_view name() const noexcept = 0;
    /// Factor ω applied by the last relax() call of this instance [-], written per site and
    /// iteration (SiteRecord::omega).
    [[nodiscard]] virtual double omega() const noexcept = 0;
};

/// Section forces of the affine law of `response` at the generalized strain `strain_ref`:
/// s(ε̄) = s₀ + D (ε̄ − ε̄₀).
///
/// \param response    response that defines s₀ = forces, D = tangent and ε̄₀ = strain_ref
/// \param strain_ref  generalized strain ε̄ at which the law is evaluated
/// \return s(ε̄) [F, F·L, F·L, F, F, F·L]
[[nodiscard]] inline Eigen::Vector<double, 6> affine_force(
    const SectionResponse& response,
    const Eigen::Vector<double, 6>& strain_ref)
{
    return response.forces
         + response.tangent * (strain_ref - response.strain_ref);
}

/// Blends `current` toward `previous`: u ← α u_cur + (1 − α) u_prev = u_prev + α (u_cur − u_prev).
///
/// The tangent becomes D ← α D_cur + (1 − α) D_prev. When both responses are consistent the
/// forces are blended at the reference strain ε̄₀ of `current`,
/// s ← α s_cur(ε̄₀) + (1 − α) s_prev(ε̄₀) with affine_force, and the result stays consistent.
/// Otherwise the stored forces are blended as they are, whatever their reference strains, and the
/// result is marked inconsistent. strain_ref of `current` is kept and the spectral diagnostics
/// are refreshed.
///
/// \param current   response u_cur, replaced by the blend
/// \param previous  response u_prev
/// \param alpha     weight α of `current` [-]; not clamped
inline void blend(
    SectionResponse& current,
    const SectionResponse& previous,
    double alpha)
{
    const double beta = 1.0 - alpha;
    const auto relaxed_tangent =
        alpha * current.tangent + beta * previous.tangent;

    if (current.consistent
        && previous.consistent)
    {
        const auto strain_ref = current.strain_ref;
        const auto current_force_at_ref =
            affine_force(current, strain_ref);
        const auto previous_force_at_ref =
            affine_force(previous, strain_ref);
        current.forces = alpha * current_force_at_ref
                       + beta * previous_force_at_ref;
        current.tangent = relaxed_tangent;
        current.consistent = true;
        refresh_spectrum(current);
        return;
    }

    current.tangent = relaxed_tangent;
    current.forces = alpha * current.forces + beta * previous.forces;
    current.consistent = false;
    refresh_spectrum(current);
}

}  // namespace fall_n::fe2::detail

namespace fall_n::fe2 {

/// Constant relaxation: u_{k+1} = u_k + ω r_k with a fixed ω [KuttlerWall2008_FixedPointFSI].
class FixedRelaxation final : public detail::Relaxer {
    double omega_;  ///< relaxation factor ω [-]
public:
    /// \param omega  relaxation factor ω [-]; 1 takes the fresh response, below 1 under-relaxes
    explicit FixedRelaxation(double omega = 0.7) : omega_{omega} {}

    /// blend(current, previous, ω); the iteration index is not used.
    void relax(SectionResponse& current,
               const SectionResponse& previous,
               [[maybe_unused]] int iteration) override
    {
        detail::blend(current, previous, omega_);
    }

    /// Copy with the same ω.
    [[nodiscard]] std::unique_ptr<detail::Relaxer> clone() const override
    {
        return std::make_unique<FixedRelaxation>(omega_);
    }

    /// "constant".
    [[nodiscard]] std::string_view name() const noexcept override
    {
        return "constant";
    }
    /// The fixed ω.
    [[nodiscard]] double omega() const noexcept override
    {
        return omega_;
    }
};

/// No relaxation: u_{k+1} = ũ, the fresh response is injected unchanged (ω = 1).
class NoRelaxation final : public detail::Relaxer {
public:
    /// Leaves `current` unchanged.
    void relax(SectionResponse&,
               const SectionResponse&,
               [[maybe_unused]] int iteration) override
    {}

    /// Fresh NoRelaxation.
    [[nodiscard]] std::unique_ptr<detail::Relaxer> clone() const override
    {
        return std::make_unique<NoRelaxation>();
    }

    /// "none".
    [[nodiscard]] std::string_view name() const noexcept override
    {
        return "none";
    }
    /// 1.
    [[nodiscard]] double omega() const noexcept override
    {
        return 1.0;
    }
};

/// Aitken (Δ²) dynamic relaxation on the section force vector [KuttlerWall2008_FixedPointFSI].
///
/// The residual of iteration k is the force difference r_k = s̃(ε̄₀) − s_k(ε̄₀) between the fresh
/// response and the predictor, both evaluated with their affine laws at the reference strain ε̄₀
/// of the fresh response. The factor follows
///     ω_k = −ω_{k−1} r_{k−1}ᵀ (r_k − r_{k−1}) / ‖r_k − r_{k−1}‖²,
/// clamped to [ω_min, ω_max] and kept unchanged when ‖r_k − r_{k−1}‖² ≤ 10⁻²⁴, and the response
/// is relaxed with blend(current, previous, ω_k). The factor restarts at ω_init when the iteration
/// index is at most 1 or there is no history. The dynamic factor is meant to damp the period-2
/// oscillation between iterations that a constant factor can sustain in heavily cracked states.
/// The policy holds the history of one site, so each coupling site needs its own instance; the
/// analysis clones the prototype once per site.
/// Deviation from [KuttlerWall2008_FixedPointFSI]: ω comes from the six section forces only and
/// is applied to forces and tangent alike; it is clamped to [ω_min, ω_max]; the 10⁻²⁴ guard is
/// absolute, in squared force units; and since the analysis counts iterations from 0, ω restarts
/// at the first two iterations of every step, so the Aitken update first acts at the third
/// iteration although two residuals already exist at the second.
class Aitken final : public detail::Relaxer {
    double omega_init_;   ///< factor ω_init of the first iterations [-]
    double omega_min_;    ///< lower clamp ω_min [-]
    double omega_max_;    ///< upper clamp ω_max [-]
    double omega_{0.0};   ///< factor of the last relax() call; 0 before the first [-]
    /// Force residual r_{k−1} of the previous call [F, F·L, F·L, F, F, F·L].
    Eigen::Vector<double, 6> prev_delta_ = Eigen::Vector<double, 6>::Zero();
    bool has_prev_{false};  ///< prev_delta_ holds a residual

public:
    /// \param omega_init  factor ω_init of the first iterations [-]
    /// \param omega_min   lower clamp ω_min [-]
    /// \param omega_max   upper clamp ω_max [-]
    explicit Aitken(double omega_init = 0.5,
                              double omega_min = 0.05,
                              double omega_max = 1.0)
        : omega_init_{omega_init}
        , omega_min_{omega_min}
        , omega_max_{omega_max}
    {}

    /// Updates ω from the force residuals and blends `current` toward `previous` with it.
    void relax(SectionResponse& current,
               const SectionResponse& previous,
               int iteration) override
    {
        const auto ref = current.strain_ref;
        const Eigen::Vector<double, 6> delta =
            detail::affine_force(current, ref) - detail::affine_force(previous, ref);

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

        detail::blend(current, previous, omega_);
    }

    /// Copy with the same parameters and an empty history, one per coupling site.
    [[nodiscard]] std::unique_ptr<detail::Relaxer> clone() const override
    {
        return std::make_unique<Aitken>(
            omega_init_, omega_min_, omega_max_);
    }

    /// "aitken".
    [[nodiscard]] std::string_view name() const noexcept override
    {
        return "aitken";
    }
    /// Factor of the last relax() call of this instance, that is of its site [-].
    [[nodiscard]] double omega() const noexcept override
    {
        return omega_;
    }
};

/// Settings of the per-site adaptive relaxation of the two-way iteration.
///
/// From the second iteration on, when the force residual of a site exceeds growth_limit times
/// its residual of the previous iteration, the analysis retries the relaxed response u with
/// α_a = max(min_alpha, factor^a), a = 1, …, max_cuts: trial = blend(u, u_k, α_a), so the
/// effective factor becomes α_a ω. It keeps the trial with the smallest force residual and stops
/// once that residual is within the growth cap or α_a reaches min_alpha. The analysis clamps
/// growth_limit to ≥ 1, max_cuts to ≥ 0 and factor and min_alpha to [0, 1].
struct AdaptiveRelaxation {
    /// Applies the adaptive relaxation.
    bool enabled{false};
    /// Allowed growth of the force residual of a site between iterations [-].
    double growth_limit{1.25};
    /// Largest number of retries [-].
    int max_cuts{4};
    /// Factor of the geometric sequence of retry weights [-].
    double factor{0.5};
    /// Smallest retry weight [-].
    double min_alpha{0.05};
};

}  // namespace fall_n::fe2
