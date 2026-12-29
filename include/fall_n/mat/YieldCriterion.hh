// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Vocabulary of the composable plasticity law mat::Plasticity: ElasticTrial (the elastic
/// predictor), PlasticVariables (the internal variables α = (εᵖ, hardening state)) with its field
/// export, EquivalentPlasticStrain for the states that report ε̄ᵖ, and the concepts
/// YieldCriterion, HardeningLaw, LinearHardening and FlowRule that the law composes.
/// Follows the return-map structure of [SimoHughes1998_ComputationalInelasticity].

#include <concepts>
#include <fall_n/mat/FieldSnapshot.hh>
#include <fall_n/mat/archive.hh>
#include <cstddef>
#include <cmath>

#include <Eigen/Dense>

namespace fall_n::mat {

/// Stress state under evaluation by a return map, with its deviatoric split computed once.
///
/// elastic_predictor fills it with the trial stress σ_trial = Dᵉ (ε − εᵖ); make_trial fills it
/// with any stress, such as a corrected one. Yield criteria, flow rules and the consistent
/// tangent read the cached deviator and norm instead of recomputing them. The relation that
/// fills it fixes the conventions; mat::Plasticity stores σ itself in deviatoric for N = 1.
///
/// \tparam N  number of Voigt components, 1, 3 or 6
template <std::size_t N>
struct ElasticTrial {
    /// Stress σ (σ_trial for the predictor) in tensor Voigt components [F/L²].
    Eigen::Vector<double, N> stress;
    /// Deviator s = dev σ in tensor Voigt components [F/L²]; σ itself for N = 1.
    Eigen::Vector<double, N> deviatoric;
    /// Tensor norm ‖s‖ = √(s : s), shear terms counted twice [F/L²]; |σ| for N = 1.
    double deviatoric_norm = 0;
    /// Mean stress p = tr σ / 3 [F/L²].
    double hydrostatic = 0;
};

/// Internal variables α = (εᵖ, hardening state) of a point governed by mat::Plasticity.
///
/// The hardening state is opaque here; its type is the variables_type of the HardeningLaw.
/// IsotropicVariables holds ε̄ᵖ. A state with a member backstress makes the law translate
/// the surface (see detail::HasBackstress). The default state is the virgin material: zero
/// plastic strain and the default hardening state.
///
/// \tparam N                number of Voigt components, 6 or 1
/// \tparam HardeningState  variables_type of the hardening law
template <std::size_t N, typename HardeningState>
struct PlasticVariables {
    /// Number of Voigt components N.
    static constexpr std::size_t num_components = N;

    /// Plastic strain εᵖ in engineering Voigt form (shear γ = 2ε), like the total strain [-].
    Eigen::Vector<double, N> plastic_strain = Eigen::Vector<double, N>::Zero();
    /// State of the hardening law.
    HardeningState hardening{};

    /// Plastic strain εᵖ, the member plastic_strain [-].
    [[nodiscard]] const auto& eps_p() const noexcept { return plastic_strain; }

    /// Equivalent plastic strain ε̄ᵖ [-]; available when the hardening state has a member
    /// eps_bar_p.
    [[nodiscard]] double eps_bar_p() const noexcept
        requires requires(const HardeningState& h) { h.eps_bar_p; }
    {
        return hardening.eps_bar_p;
    }

    /// Lists the fields, for the bytes of a checkpoint. See mat::Archivable.
    ///
    /// \param visit  callable that takes every field
    template <class Visitor>
    void each_variable(Visitor&& visit)
        requires Archivable<HardeningState>
    {
        visit(plastic_strain, hardening);
    }

    /// Memberwise equality, for a hardening state that compares.
    [[nodiscard]] bool operator==(const PlasticVariables&) const
        requires std::equality_comparable<HardeningState>
    = default;

    /// Virgin state: zero plastic strain and the default hardening state.
    PlasticVariables() = default;
    /// Destroys the state.
    ~PlasticVariables() = default;
    /// Copies plastic strain and hardening state.
    PlasticVariables(const PlasticVariables&) = default;
    /// Moves plastic strain and hardening state.
    PlasticVariables(PlasticVariables&&) noexcept = default;
    /// Copy assignment of plastic strain and hardening state.
    PlasticVariables& operator=(const PlasticVariables&) = default;
    /// Move assignment of plastic strain and hardening state.
    PlasticVariables& operator=(PlasticVariables&&) noexcept = default;
};

/// Internal-variable state that reports the equivalent plastic strain ε̄ᵖ [-] through
/// eps_bar_p(), on a const state.
///
/// fields exports ε̄ᵖ of such a state and Plasticity prints it. PlasticVariables models it when its
/// hardening state carries a member eps_bar_p.
///
/// \tparam S  state type
template <typename S>
concept EquivalentPlasticStrain = requires(const S& s) { s.eps_bar_p(); };

/// Exports the fields of a plastic state: εᵖ, and ε̄ᵖ when the hardening state carries one.
///
/// \param s    state to export
/// \param out  snapshot; it receives a copy of the plastic strain
template <std::size_t N, typename HardeningState>
void fields(const PlasticVariables<N, HardeningState>& s, FieldSnapshot& out)
{
    set_plastic_strain(out, s.eps_p());
    if constexpr (EquivalentPlasticStrain<PlasticVariables<N, HardeningState>>) {
        out.eps_bar_p = s.eps_bar_p();
    }
}

/// Geometry of a yield surface in stress space: an equivalent stress and a unit normal.
///
/// y.equivalent_stress(trial) returns the scalar measure q compared with the yield stress,
/// e.g. q = √(3J₂) = √(3/2)‖s‖ for von Mises [F/L²]. y.gradient(trial) returns the unit normal
/// n̂ to the surface through the trial state, in tensor Voigt components [-]; associative flow
/// uses it as the flow direction. The yield function f = q − σ_y is formed by a YieldFunction
/// policy, with σ_y from the HardeningLaw, so a criterion holds no hardening state. A
/// pressure-dependent criterion would store its material parameters.
///
/// \tparam Y  the criterion
/// \tparam N  number of Voigt components
template <typename Y, std::size_t N>
concept YieldCriterion = requires(const Y& y, const ElasticTrial<N>& trial) {
    { y.equivalent_stress(trial) } -> std::convertible_to<double>;
    { y.gradient(trial) } -> std::same_as<Eigen::Vector<double, N>>;
};

/// Evolution of the yield stress with the plastic history.
///
/// H::variables_type is the hardening state; its default value is the virgin state and it must be
/// copyable. h.yield_stress(state) returns σ_y [F/L²], h.modulus(state) the modulus
/// H = dσ_y/dε̄ᵖ [F/L²], and h.evolve(state, Δγ) the state after a plastic correction of
/// consistency parameter Δγ [-]. evolve returns the updated state by value and leaves its
/// argument unchanged, so a trial update never touches the committed state.
///
/// Known limitation: evolve receives Δγ and not the flow direction, so a law whose state
/// evolves along n̂, such as the back stress of kinematic hardening, cannot be expressed
/// through this concept.
///
/// \tparam H  the hardening law
template <typename H>
concept HardeningLaw =
    requires { typename H::variables_type; } &&
    requires(const H& h, const typename H::variables_type& state, double delta_gamma) {
        { h.yield_stress(state) } -> std::convertible_to<double>;
        { h.modulus(state) } -> std::convertible_to<double>;
        { h.evolve(state, delta_gamma) } -> std::same_as<typename H::variables_type>;
    } && std::default_initializable<typename H::variables_type> &&
    std::copyable<typename H::variables_type>;

/// Hardening law whose modulus H is the same at every state, so σ_y is linear in ε̄ᵖ.
///
/// The law declares it with `static constexpr bool has_constant_modulus = true`. The consistency
/// condition is then linear in Δγ and has the closed form of RadialReturn. A law without the
/// member counts as nonlinear, and needs a return that solves the condition, such as
/// NewtonReturn.
///
/// \tparam H  the hardening law
template <typename H>
concept LinearHardening = HardeningLaw<H> && requires { requires H::has_constant_modulus; };

/// Direction of the plastic strain increment.
///
/// f.direction(yield, trial) returns the unit flow direction n̂ in tensor Voigt components [-].
/// In three dimensions the plastic strain tensor grows by Δγ n̂. The criterion is an argument
/// rather than a stored reference, so associative flow returns its gradient without holding a
/// pointer that a copy would invalidate, and a non-associative rule returns the normal of its
/// own plastic potential and ignores the argument. Associative flow gives a symmetric
/// consistent tangent [SimoHughes1998_ComputationalInelasticity].
///
/// \tparam F  the flow rule
/// \tparam N  number of Voigt components
/// \tparam Y  the yield criterion passed to direction
template <typename F, std::size_t N, typename Y>
concept FlowRule = requires(const F& f, const Y& yield, const ElasticTrial<N>& trial) {
    { f.direction(yield, trial) } -> std::same_as<Eigen::Vector<double, N>>;
};

} // namespace fall_n::mat
