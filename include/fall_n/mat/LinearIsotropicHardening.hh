// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Linear isotropic hardening σ_y = σ_y0 + H ε̄ᵖ: the HardeningLaw mat::LinearIsotropicHardening
/// and its state IsotropicVariables, which holds the equivalent plastic strain ε̄ᵖ
/// [SimoHughes1998_ComputationalInelasticity].

#include <cmath>

#include <fall_n/mat/YieldCriterion.hh>

namespace fall_n::mat {

/// State of an isotropic hardening law: the equivalent plastic strain ε̄ᵖ.
///
/// The yield surface expands uniformly as ε̄ᵖ grows. The default value ε̄ᵖ = 0 is the
/// virgin state.
struct IsotropicVariables {
    /// Accumulated equivalent plastic strain ε̄ᵖ ≥ 0 [-].
    double eps_bar_p = 0.0;

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const IsotropicVariables&) const = default;
};

/// Linear isotropic hardening σ_y(ε̄ᵖ) = σ_y0 + H ε̄ᵖ, a bilinear uniaxial backbone.
///
/// H = 0 gives perfect plasticity. H < 0 gives softening, whose solution depends on the mesh
/// unless the model is regularized; neither sign is checked.
///
/// \ingroup plasticity_policies
class LinearIsotropicHardening {
public:
    /// Hardening state, the equivalent plastic strain ε̄ᵖ.
    using variables_type = IsotropicVariables;
    /// True: H does not depend on the state, which makes the law a LinearHardening.
    static constexpr bool has_constant_modulus = true;

private:
    /// Initial yield stress σ_y0 [F/L²].
    double sigma_y0_{0.0};
    /// Hardening modulus H, the slope of σ_y against ε̄ᵖ [F/L²].
    double H_{0.0};

public:
    /// Yield stress σ_y = σ_y0 + H ε̄ᵖ at a state [F/L²].
    [[nodiscard]] double yield_stress(const variables_type& state) const noexcept
    {
        return sigma_y0_ + H_ * state.eps_bar_p;
    }

    /// Hardening modulus dσ_y/dε̄ᵖ = H, the same at every state [F/L²].
    [[nodiscard]] double modulus([[maybe_unused]] const variables_type& state) const noexcept
    {
        return H_;
    }

    /// State after a plastic correction: ε̄ᵖ + √(2/3) Δγ.
    ///
    /// The plastic strain tensor grows by Δγ n̂ with ‖n̂‖ = 1, and the equivalent plastic strain
    /// increment is Δε̄ᵖ = √(2/3) ‖Δεᵖ‖ = √(2/3) Δγ [SimoHughes1998_ComputationalInelasticity].
    ///
    /// \param state        state before the correction (left unchanged)
    /// \param delta_gamma  consistency parameter Δγ ≥ 0 [-]
    [[nodiscard]] variables_type evolve(const variables_type& state, double delta_gamma) const
    {
        return variables_type{state.eps_bar_p + std::sqrt(2.0 / 3.0) * delta_gamma};
    }

    /// Initial yield stress σ_y0 [F/L²].
    [[nodiscard]] double initial_yield_stress() const noexcept { return sigma_y0_; }
    /// Hardening modulus H [F/L²].
    [[nodiscard]] double hardening_modulus() const noexcept { return H_; }

    /// Law from σ_y0 [F/L²] and H [F/L²].
    constexpr LinearIsotropicHardening(double sigma_y0, double H) : sigma_y0_{sigma_y0}, H_{H} {}

    /// Law with σ_y0 = 0 and H = 0, which yields at zero stress; assign a constructed law
    /// before use (not checked).
    constexpr LinearIsotropicHardening() = default;
};

// Compile-time check that LinearIsotropicHardening models HardeningLaw and LinearHardening.

static_assert(LinearHardening<LinearIsotropicHardening>,
              "LinearIsotropicHardening must satisfy HardeningLaw with a constant modulus");

} // namespace fall_n::mat
