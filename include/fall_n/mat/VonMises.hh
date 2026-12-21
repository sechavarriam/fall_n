// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// The von Mises (J₂) yield criterion mat::VonMises: equivalent stress q = √(3J₂) = √(3/2)‖s‖
/// and unit normal n̂ = s/‖s‖ [SimoHughes1998_ComputationalInelasticity].

#include <cmath>

#include <fall_n/mat/YieldCriterion.hh>

namespace fall_n::mat {

/// Von Mises (J₂) yield criterion, a YieldCriterion for 1, 3 and 6 Voigt components.
///
/// The surface f = q − σ_y = 0 with q = √(3J₂), J₂ = ½ s : s, s = dev σ, is a cylinder of
/// radius √(2/3) σ_y about the hydrostatic axis in principal stress space. The criterion has
/// no parameters; σ_y comes from the HardeningLaw.
///
/// It reads deviatoric and deviatoric_norm of the trial as given, so the relation that fills
/// the trial fixes the norm: mat::Plasticity stores the tensor norm
/// ‖s‖² = s₁² + s₂² + s₃² + 2(s₄² + s₅² + s₆²) for N = 6 and σ itself as the deviator for
/// N = 1. For N = 3 the criterion is only as meaningful as the norm its caller stores; no
/// relation of the library fills a three-component trial.
///
/// \ingroup plasticity_policies
struct VonMises {

    /// Equivalent stress q = √(3/2)‖s‖ [F/L²]; |σ| for N = 1, read from deviatoric[0].
    template <std::size_t N>
    [[nodiscard]] static double equivalent_stress(const ElasticTrial<N>& trial)
    {
        if constexpr (N == 1) {
            // Uniaxial stress: √(3J₂) reduces to |σ|.
            return std::abs(trial.deviatoric[0]);
        } else {
            return std::sqrt(1.5) * trial.deviatoric_norm;
        }
    }

    /// Unit normal n̂ = s/‖s‖ to the surface, tensor Voigt components [-]; sign(σ) for N = 1.
    ///
    /// The gradient of q is ∂q/∂σ = √(3/2) n̂. The unit normal is returned because the return
    /// map defines its multiplier Δγ along it (the plastic strain tensor grows by Δγ n̂), and
    /// the factor √(2/3) appears in the consistency modulus instead
    /// [SimoHughes1998_ComputationalInelasticity]. A deviator norm at or below 1e-30 [F/L²]
    /// returns the zero vector: a point on the hydrostatic axis has no normal, and the
    /// threshold only guards the division.
    template <std::size_t N>
    [[nodiscard]] static Eigen::Vector<double, N> gradient(const ElasticTrial<N>& trial)
    {
        if (trial.deviatoric_norm > 1e-30) {
            return trial.deviatoric / trial.deviatoric_norm;
        }
        return Eigen::Vector<double, N>::Zero();
    }
};

// Compile-time checks that VonMises models YieldCriterion for 6, 3 and 1 components.

static_assert(YieldCriterion<VonMises, 6>, "VonMises must satisfy YieldCriterion<6>");
static_assert(YieldCriterion<VonMises, 3>, "VonMises must satisfy YieldCriterion<3>");
static_assert(YieldCriterion<VonMises, 1>, "VonMises must satisfy YieldCriterion<1>");

} // namespace fall_n::mat
