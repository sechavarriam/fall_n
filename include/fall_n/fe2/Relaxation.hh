#pragma once

/// \file
/// Relaxation of the section responses between the staggered iterations of a two-way FE² step:
/// the parameter types NoRelaxation, FixedRelaxation (constant factor) and Aitken (dynamic
/// factor), the closed choice RelaxationVariant that fe2::AnalysisOptions holds, and the per-site
/// state detail::Relaxer that applies them [KuttlerWall2008_FixedPointFSI, FeyelChaboche2000_FE2].

#include <algorithm>
#include <memory>
#include <string_view>
#include <type_traits>
#include <variant>

#include <fall_n/fe2/SectionResponse.hh>

namespace fall_n::fe2 {

/// No relaxation: u_{k+1} = ũ, the fresh response is injected unchanged (ω = 1).
struct NoRelaxation {
    /// Memberwise equality; every NoRelaxation is equal to every other.
    [[nodiscard]] constexpr bool operator==(const NoRelaxation&) const = default;
};

/// Constant relaxation: u_{k+1} = u_k + ω r_k with a fixed ω [KuttlerWall2008_FixedPointFSI].
struct FixedRelaxation {
    /// Relaxation factor ω [-]; 0.7 by default. 1 takes the fresh response, below 1
    /// under-relaxes.
    double omega{0.7};

    /// Memberwise equality.
    [[nodiscard]] constexpr bool operator==(const FixedRelaxation&) const = default;
};

/// Aitken (Δ²) dynamic relaxation on the section force vector [KuttlerWall2008_FixedPointFSI].
///
/// The residual of iteration k is the force difference r_k = s̃(ε̄₀) − s_k(ε̄₀) between the fresh
/// response and the predictor, both evaluated with their affine laws at the reference strain ε̄₀
/// of the fresh response. The factor follows
///     ω_k = −ω_{k−1} r_{k−1}ᵀ (r_k − r_{k−1}) / ‖r_k − r_{k−1}‖²,
/// clamped to [omega_min, omega_max] and kept unchanged when ‖r_k − r_{k−1}‖² ≤ 10⁻²⁴, and the
/// response is relaxed with detail::blend(current, previous, ω_k). The factor restarts at `omega`
/// when the iteration index is at most 1 or there is no history. The dynamic factor is meant to
/// damp the period-2 oscillation between iterations that a constant factor can sustain in
/// heavily cracked states. Each coupling site keeps its own history.
/// Deviation from [KuttlerWall2008_FixedPointFSI]: ω comes from the six section forces only and
/// is applied to forces and tangent alike; it is clamped to [omega_min, omega_max]; the 10⁻²⁴
/// guard is absolute, in squared force units; and since the analysis counts iterations from 0,
/// ω restarts at the first two iterations of every step, so the Aitken update first acts at the
/// third iteration although two residuals already exist at the second.
///
/// The fields follow the order of use: the starting factor, then the two bounds of the update.
struct Aitken {
    /// Factor ω of the first two iterations of every step [-]; 0.5 by default.
    double omega{0.5};
    /// Lower bound of the updated factor [-]; 0.05 by default.
    double omega_min{0.05};
    /// Upper bound of the updated factor [-]; 1 by default.
    double omega_max{1.0};

    /// Memberwise equality.
    [[nodiscard]] constexpr bool operator==(const Aitken&) const = default;
};

/// Relaxation of a two-way FE² step: none, a constant factor or the Aitken factor.
/// NoRelaxation when default-constructed.
using RelaxationVariant = std::variant<NoRelaxation, FixedRelaxation, Aitken>;

}  // namespace fall_n::fe2

namespace fall_n::fe2::detail {

/// Relaxation of the section response of one site between staggered iterations.
///
/// With u_k the response injected into the macro solve of iteration k (the predictor), ũ the
/// fresh local response and r_k = ũ − u_k, a relaxer returns u_{k+1} = u_k + ω r_k, applied to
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
    /// The Aitken relaxer keeps a history per site, so the analysis clones its prototype once
    /// per coupling site.
    [[nodiscard]] virtual std::unique_ptr<Relaxer> clone() const = 0;

    /// Label of the relaxation, written once per run so that a record tells a constant factor
    /// from a dynamic one: "none", "constant" or "aitken". The strings are an output schema.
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

/// Relaxer of NoRelaxation: leaves the fresh response unchanged.
class NoRelaxer final : public Relaxer {
public:
    /// Leaves `current` unchanged.
    void relax(SectionResponse&,
               const SectionResponse&,
               [[maybe_unused]] int iteration) override
    {}

    /// Fresh NoRelaxer.
    [[nodiscard]] std::unique_ptr<Relaxer> clone() const override
    {
        return std::make_unique<NoRelaxer>();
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

/// Relaxer of FixedRelaxation: blend(current, previous, ω) with the fixed ω.
class FixedRelaxer final : public Relaxer {
    FixedRelaxation parameters_;  ///< relaxation factor ω

public:
    /// \param parameters  relaxation factor ω
    explicit FixedRelaxer(const FixedRelaxation& parameters) : parameters_{parameters} {}

    /// blend(current, previous, ω); the iteration index is not used.
    void relax(SectionResponse& current,
               const SectionResponse& previous,
               [[maybe_unused]] int iteration) override
    {
        blend(current, previous, parameters_.omega);
    }

    /// Copy with the same ω.
    [[nodiscard]] std::unique_ptr<Relaxer> clone() const override
    {
        return std::make_unique<FixedRelaxer>(parameters_);
    }

    /// "constant".
    [[nodiscard]] std::string_view name() const noexcept override
    {
        return "constant";
    }
    /// The fixed ω.
    [[nodiscard]] double omega() const noexcept override
    {
        return parameters_.omega;
    }
};

/// Relaxer of Aitken: the dynamic factor of one site, with its history (see Aitken).
class AitkenRelaxer final : public Relaxer {
    Aitken parameters_;   ///< starting factor and bounds of the update
    double omega_{0.0};   ///< factor of the last relax() call; 0 before the first [-]
    /// Force residual r_{k−1} of the previous call [F, F·L, F·L, F, F, F·L].
    Eigen::Vector<double, 6> prev_delta_ = Eigen::Vector<double, 6>::Zero();
    bool has_prev_{false};  ///< prev_delta_ holds a residual

public:
    /// \param parameters  starting factor and bounds of the update
    explicit AitkenRelaxer(const Aitken& parameters) : parameters_{parameters} {}

    /// Updates ω from the force residuals and blends `current` toward `previous` with it.
    void relax(SectionResponse& current,
               const SectionResponse& previous,
               int iteration) override
    {
        const auto ref = current.strain_ref;
        const Eigen::Vector<double, 6> delta =
            affine_force(current, ref) - affine_force(previous, ref);

        if (iteration <= 1 || !has_prev_) {
            omega_ = parameters_.omega;
        } else {
            const Eigen::Vector<double, 6> diff = delta - prev_delta_;
            const double n2 = diff.squaredNorm();
            if (n2 > 1.0e-24) {
                omega_ = -omega_ * prev_delta_.dot(diff) / n2;
                omega_ = std::clamp(omega_, parameters_.omega_min, parameters_.omega_max);
            }
        }
        prev_delta_ = delta;
        has_prev_ = true;

        blend(current, previous, omega_);
    }

    /// Copy with the same parameters and an empty history, one per coupling site.
    [[nodiscard]] std::unique_ptr<Relaxer> clone() const override
    {
        return std::make_unique<AitkenRelaxer>(parameters_);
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

/// Relaxer with the parameters of `relaxation` and an empty history.
///
/// \param relaxation  NoRelaxation, FixedRelaxation or Aitken
/// \return a NoRelaxer, FixedRelaxer or AitkenRelaxer, never null
[[nodiscard]] inline std::unique_ptr<Relaxer> make_relaxer(const RelaxationVariant& relaxation)
{
    return std::visit(
        [](const auto& parameters) -> std::unique_ptr<Relaxer> {
            using P = std::remove_cvref_t<decltype(parameters)>;
            if constexpr (std::is_same_v<P, FixedRelaxation>) {
                return std::make_unique<FixedRelaxer>(parameters);
            } else if constexpr (std::is_same_v<P, Aitken>) {
                return std::make_unique<AitkenRelaxer>(parameters);
            } else {
                return std::make_unique<NoRelaxer>();
            }
        },
        relaxation);
}

}  // namespace fall_n::fe2::detail
