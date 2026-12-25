// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Uniaxial cyclic concrete law fall_n::mat::KentPark, with its history KentParkState and its
/// constants KentParkParameters. Compression follows the Kent and Park envelope with the
/// confinement factor of Scott, Park and Priestley (1982), unloads linearly and reloads along the
/// same line. Tension softens linearly after a parabolic arc that rounds the peak, and an open
/// crack unloads and reloads along the chord to the origin
/// [KentPark1971_FlexuralMembersConfinedConcrete] [ParkPaulay1975_RCStructures].

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <optional>

#include <Eigen/Dense>

#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/Law.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mat/branches.hh>
#include <fall_n/mat/FieldSnapshot.hh>

namespace fall_n::mat {

/// Committed history of one fall_n::mat::KentPark material point (a fiber or a component).
///
/// Strain is positive in tension; every stress carries the sign of its strain. The stress depends
/// on eps_min, sigma_at_min, eps_pl, eps_t_max and sigma_t_max. branch, eps_committed,
/// sigma_committed and cracked are records for output and do not affect the stress. A
/// value-initialized state is the virgin material.
struct KentParkState {
    /// Most compressive committed strain ε_min ≤ 0 [-].
    double eps_min{0.0};
    /// Envelope stress at ε_min, σ_min ≤ 0 [F/L²].
    double sigma_at_min{0.0};

    /// Strain where the unloading line from (ε_min, σ_min) with slope E_c reaches zero stress,
    /// ε_pl = ε_min − σ_min/E_c ≤ 0 [-].
    double eps_pl{0.0};

    /// Branch of the law selected by the last commit.
    fall_n::mat::KentParkBranch branch{fall_n::mat::KentParkBranch::virgin};

    /// Strain of the last commit [-].
    double eps_committed{0.0};
    /// Stress of the last commit [F/L²].
    double sigma_committed{0.0};

    /// True once a committed strain has reached the cracking strain ε_cr = f_t/E_c.
    bool cracked{false};
    /// Largest committed tensile strain ε_t,max ≥ 0 [-].
    double eps_t_max{0.0};
    /// Tension envelope stress at ε_t,max [F/L²]; zero once the envelope has softened to zero.
    double sigma_t_max{0.0};

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const KentParkState&) const = default;
};

/// Writes the branch and the history points of a KentParkState into an output snapshot.
///
/// \param s    committed state of one material point
/// \param out  snapshot that receives kent_park_branch and uniaxial
inline void fields(const KentParkState& s, FieldSnapshot& out)
{
    out.kent_park_branch = s.branch;
    out.uniaxial.min_strain = s.eps_min;
    out.uniaxial.min_stress = s.sigma_at_min;
    out.uniaxial.closure_strain = s.eps_pl;
    out.uniaxial.max_tensile_strain = s.eps_t_max;
    out.uniaxial.max_tensile_stress = s.sigma_t_max;
    out.uniaxial.committed_strain = s.eps_committed;
    out.uniaxial.committed_stress = s.sigma_committed;
    out.uniaxial.cracked = s.cracked;
}
static_assert(FieldSource<KentParkState>);

/// Constants of KentPark: compressive and tensile strength, confinement by hoops and the tension
/// branch.
///
/// The fields follow the order of use: f'c and f_t, the four confinement constants of Scott, Park
/// and Priestley (1982), then the shape of the tension branch. ρ_s = 0, the default, is unconfined
/// concrete and leaves f_yh, h' and s_h unread. f'c has no meaningful default; a law built from
/// the zero default is not usable.
struct KentParkParameters {
    /// Peak compressive strength f'c > 0 of the unconfined concrete, in MPa [F/L²]; 0 by default,
    /// which the caller must replace.
    double fc{0.0};
    /// Tensile strength f_t ≥ 0 [F/L²]; empty, the default, selects f_t = 0.10 f'c. f_t = 0 is
    /// concrete without tension: σ = 0 with the residual tangent for every ε > 0, and softening
    /// and transition are not read.
    std::optional<double> ft{};
    /// Volume of transverse reinforcement over volume of the confined core ρ_s ≥ 0 [-]; 0 by
    /// default, which is unconfined concrete.
    double rho_s{0.0};
    /// Yield stress f_yh of the transverse reinforcement [F/L²]; 0 by default. Read when ρ_s > 0.
    double fy_hoop{0.0};
    /// Width h' of the confined core [L]; 0 by default. Read when ρ_s > 0.
    double h_core{0.0};
    /// Spacing s_h > 0 of the hoops [L]; 0 by default. Read when ρ_s > 0.
    double s_hoop{0.0};
    /// Length of the linear softening branch in units of the cracking strain ε_cr = f_t/E_c [-],
    /// 0 by default. The stress falls from f_t at ε_cr to zero at ε_cr (1 + softening). Zero cuts
    /// the stress to zero at ε_cr; a negative value is taken as zero.
    double softening{0.0};
    /// Tangent on the zero-stress tension branch as a fraction of E_c [-]; 10⁻⁶ by default. It
    /// keeps the tangent nonzero after full softening; a negative value is taken as zero.
    double residual_tangent{1.0e-6};
    /// Rounding of the peak [-], clamped to [0, 1]; 0 by default. 0 keeps the corner at f_t and 1
    /// is the widest parabolic arc that keeps the strength f_t and the zero-stress strain ε_t0.
    /// It acts only on a softening branch.
    double transition{0.0};

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const KentParkParameters&) const = default;
};

/// Uniaxial cyclic concrete: Kent–Park compression envelope and a softening tension branch.
///
/// Compression is negative in strain and stress; f'c and f_t are positive inputs. stress() and
/// tangent() evaluate σ(ε) and D = dσ/dε at a trial strain from a committed KentParkState
/// without changing it, and commit() advances the state with a converged strain.
///
/// Compression envelope [KentPark1971_FlexuralMembersConfinedConcrete], with η = ε/ε_c0:
///   σ = −K f'c (2η − η²)                       for ε_c0 ≤ ε ≤ 0,
///   σ = −K f'c max(1 − Z (ε_c0 − ε), 0.2)      for ε < ε_c0,
///   Z = 0.5 / (ε_50u + ε_50h − |ε_c0|),
///   ε_50u = (3 + 0.29 f'c) / (145 f'c − 1000)  with f'c in MPa,
///   ε_50h = 0.75 ρ_s √(h'/s_h).
/// Confined concrete takes K = 1 + ρ_s f_yh/f'c and ε_c0 = −0.002 K, the modification of
/// Scott, Park and Priestley (1982); unconfined concrete takes K = 1, ε_c0 = −0.002 and
/// ε_50h = 0. E_c = 2 K f'c/|ε_c0| is the slope of the parabola at the origin.
///
/// Tension envelope: σ = E_c ε up to ε_cr = f_t/E_c, then the linear softening line
/// σ = f_t − E_ts (ε − ε_cr) down to zero at ε_t0, and σ = 0 beyond it. With
/// KentParkParameters::transition > 0 a parabolic arc rounds the peak (see init_tension): the
/// tangent is continuous, the largest stress is f_t and the stress still vanishes at ε_t0.
/// f_t = 0 cuts the tension off: σ = 0 for every ε > 0, as flexural theory assumes.
///
/// Cyclic rules, in the order in which they are tested:
///  - ε ≤ ε_min: compression envelope.
///  - 0 < ε < ε_t,max once ε_t,max has left the elastic line: the chord σ = σ_t,max ε/ε_t,max from
///    the origin to the envelope point of the largest tensile strain, for unloading and
///    reloading. A crack that has softened to zero carries no tension again.
///  - any other ε > 0: tension envelope.
///  - ε_pl ≤ ε ≤ 0: zero stress, the open compression gap.
///  - ε_min < ε < ε_pl: unloading and reloading line σ = σ_min (ε − ε_pl)/(ε_min − ε_pl),
///    whose slope is E_c.
///
/// Deviation from [KentPark1971_FlexuralMembersConfinedConcrete]: the reference gives the
/// monotonic compression envelope only. The unloading line, the tension branch with its rounded
/// peak and the chord belong to this law. The chord ends at the origin, where the tension
/// envelope starts, so a closed strain cycle never returns more work than it took. On the
/// residual plateau, in the open gap and on a fully open crack the stress is constant and the
/// tangent is a small fraction of E_c instead of zero, so the tangent stays nonzero.
class KentPark {
public:
    /// One-dimensional constitutive space of the law.
    using space_type = Uniaxial;
    /// Axial strain ε [-].
    using strain_type = Strain<1>;
    /// Axial stress σ [F/L²].
    using stress_type = Stress<1>;
    /// Tangent D = dσ/dε as a 1×1 matrix [F/L²].
    using tangent_type = Eigen::Matrix<double, 1, 1>;
    /// Committed history of one material point.
    using state_type = KentParkState;
    /// Internal variables of the law, its history.
    using variables_type = KentParkState;
    /// Tangent of a trial [F/L²], which linearize returns.
    using trial_data_type = double;
    /// Constants of the law.
    using parameters_type = KentParkParameters;

    /// Number of strain components, one.
    static constexpr std::size_t num_components = 1;
    /// Dimension of the constitutive space, one.
    static constexpr std::size_t dim = 1;

private:
    /// Peak compressive strength f'c of the unconfined concrete, positive [F/L²] (MPa).
    double fc_{0.0};
    /// Strain at the peak compressive stress ε_c0 < 0 [-]: −0.002, or −0.002 K when confined.
    double eps0_{-0.002};
    /// Initial modulus E_c = 2 K f'c/|ε_c0| [F/L²].
    double Ec_{0.0};
    /// Tensile strength f_t > 0 [F/L²].
    double ft_{0.0};
    /// Slope Z of the descending compression branch, per unit strain [-].
    double Z_{0.0};
    /// Confinement factor K = 1 + ρ_s f_yh/f'c, 1 for unconfined concrete [-].
    double K_{1.0};

    /// Residual compressive strength 0.2 K f'c, positive [F/L²].
    double fc_res_{0.0};
    /// Strain where the descending branch reaches the residual strength, ε_c0 − 0.8/Z [-].
    /// Stored for inspection; the law does not read it.
    double eps_u_{-0.01};

    /// Cracking strain ε_cr = f_t/E_c [-].
    double eps_t_crack_{0.0};
    /// Strain ε_t0 where the softening line reaches zero stress [-]; ε_cr under a cut-off.
    double eps_t_zero_{0.0};
    /// Magnitude E_ts = σ_x/(ε_t0 − ε_x) of the softening slope [F/L²]; zero under a cut-off.
    double Ets_{0.0};
    /// Strain ε_x of the corner between the elastic and the softening lines [-]; ε_cr without
    /// rounding, beyond it when the peak is rounded.
    double eps_t_corner_{0.0};
    /// Stress σ_x = E_c ε_x of that corner [F/L²]; f_t without rounding.
    double sig_t_corner_{0.0};
    /// Softening length in units of ε_cr, KentParkParameters::softening clamped at zero [-].
    double softening_{0.0};
    /// Tangent on the zero-stress tension branch, residual_tangent · E_c [F/L²].
    double D_res_{0.0};
    /// Rounding of the peak, KentParkParameters::transition clamped to [0, 1] [-].
    double transition_{0.0};
    /// Strain where the envelope leaves the elastic line [-]; ε_cr without rounding.
    double eps_t_start_{0.0};
    /// Strain where the arc joins the softening line [-]; ε_cr without rounding.
    double eps_t_end_{0.0};

    /// Committed state read by the overloads that take no state argument.
    KentParkState state_{};

    /// Stress and tangent of the law at one strain.
    struct Response {
        /// Stress σ [F/L²].
        double sigma{0.0};
        /// Tangent D = dσ/dε [F/L²].
        double tangent{0.0};
    };

    /// Sets f_t, ε_cr, the softening line and the rounded peak from the tension parameters.
    ///
    /// The arc is a parabola on [ε_x − δ, ε_x + δ] with slope E_c at its start and −E_ts at its
    /// end, tangent to the two lines that meet at the corner (ε_x, E_c ε_x). Its largest stress
    /// is E_c ε_x (1 − δ/ε_t0), and setting it to f_t gives ε_x = ε_cr/(1 − δ/ε_t0). The widest
    /// half width is δ = min(ε_t0 (1 − √(ε_cr/ε_t0)), ε_cr/2): the first bound ends the arc at
    /// ε_t0 and the second keeps the first half of the elastic line.
    ///
    /// With f_t = 0 there is no softening line and no arc, whatever the softening length.
    ///
    /// \param tension  tension parameters; needs f'c and E_c already set
    void init_tension(const KentParkParameters& tension) noexcept
    {
        ft_ = tension.ft ? *tension.ft : 0.10 * fc_;
        softening_ = std::max(tension.softening, 0.0);
        D_res_ = std::max(tension.residual_tangent, 0.0) * Ec_;
        transition_ = std::clamp(tension.transition, 0.0, 1.0);
        eps_t_crack_ = ft_ / std::max(Ec_, 1.0e-12);
        eps_t_corner_ = eps_t_crack_;
        sig_t_corner_ = ft_;
        eps_t_start_ = eps_t_crack_;
        eps_t_end_ = eps_t_crack_;

        if (softening_ > 0.0 && ft_ > 0.0) {
            // The 1e-12 floor keeps E_ts finite for a vanishing softening length.
            const double softening_span = std::max(softening_ * eps_t_crack_, 1.0e-12);
            eps_t_zero_ = eps_t_crack_ + softening_span;
            Ets_ = ft_ / softening_span;
            if (transition_ > 0.0) {
                const double widest =
                    std::min(eps_t_zero_ * (1.0 - std::sqrt(eps_t_crack_ / eps_t_zero_)),
                             0.5 * eps_t_crack_);
                const double delta = transition_ * widest;
                eps_t_corner_ = eps_t_crack_ / (1.0 - delta / eps_t_zero_);
                sig_t_corner_ = Ec_ * eps_t_corner_;
                Ets_ = sig_t_corner_ / (eps_t_zero_ - eps_t_corner_);
                eps_t_start_ = eps_t_corner_ - delta;
                eps_t_end_ = eps_t_corner_ + delta;
            }
        } else {
            eps_t_zero_ = eps_t_crack_;
            Ets_ = 0.0;
        }
    }

    /// Softening line past the peak, and zero stress beyond it.
    ///
    /// σ = max(σ_x − E_ts (ε − ε_x), 0) with D = −E_ts for ε < ε_t0; σ = 0 with D = D_res for
    /// ε ≥ ε_t0 and under a cut-off.
    ///
    /// \param eps  tensile strain past the peak [-]
    /// \return     σ and D = dσ/dε [F/L²]
    [[nodiscard]] Response softening(double eps) const noexcept
    {
        if (softening_ > 0.0 && eps < eps_t_zero_) {
            return {.sigma = std::max(sig_t_corner_ - Ets_ * (eps - eps_t_corner_), 0.0),
                    .tangent = -Ets_};
        }

        return {.sigma = 0.0, .tangent = D_res_};
    }

    /// Parabolic arc of the rounded peak.
    ///
    /// With x = ε − (ε_x − δ) ∈ [0, 2δ]: D = E_c − (E_c + E_ts) x/(2δ) and
    /// σ = E_c ε − (E_c + E_ts) x²/(4δ).
    ///
    /// \param eps  tensile strain in [ε_x − δ, ε_x + δ] [-]
    /// \return     σ and D = dσ/dε [F/L²]
    [[nodiscard]] Response transition(double eps) const noexcept
    {
        const double x = eps - eps_t_start_;
        const double curvature = (Ec_ + Ets_) / (eps_t_end_ - eps_t_start_);
        return {.sigma = Ec_ * eps - 0.5 * curvature * x * x, .tangent = Ec_ - curvature * x};
    }

    /// Sets Z, the residual strength and ε_u of unconfined concrete (ε_50h = 0).
    ///
    /// The 1e-6 floors keep Z finite and positive. They act when f'c ≤ 1000/145 MPa makes ε_50u
    /// negative, or when ε_50u ≤ |ε_c0|.
    void init_unconfined() noexcept
    {
        const double eps_50u = std::max((3.0 + 0.29 * fc_) / (145.0 * fc_ - 1000.0), 1.0e-6);
        const double denom_z = std::max(eps_50u + eps0_, 1.0e-6);
        Z_ = 0.5 / denom_z;
        fc_res_ = 0.2 * K_ * fc_;
        eps_u_ = eps0_ - (1.0 - 0.2) / Z_;
    }

    /// Sets Z, the residual strength and ε_u of confined concrete.
    ///
    /// \param confinement  constants of the law; reads ρ_s, h' and s_h
    void init_confined(const KentParkParameters& confinement) noexcept
    {
        const double eps_50u = std::max((3.0 + 0.29 * fc_) / (145.0 * fc_ - 1000.0), 1.0e-6);
        const double eps_50h =
            0.75 * confinement.rho_s * std::sqrt(confinement.h_core / confinement.s_hoop);
        const double denom_z = std::max(eps_50u + eps_50h + eps0_, 1.0e-6);
        Z_ = 0.5 / denom_z;
        fc_res_ = 0.2 * K_ * fc_;
        eps_u_ = eps0_ - (1.0 - 0.2) / Z_;
    }

    /// Monotonic compression envelope and its slope, for ε ≤ 0.
    ///
    /// \param eps  compressive strain ε ≤ 0 [-]
    /// \return     σ ≤ 0 and D = dσ/dε [F/L²]; D = 10⁻⁶ E_c on the residual plateau
    [[nodiscard]] Response compression_envelope(double eps) const noexcept
    {
        const double eta = eps / eps0_;
        const double fpc_K = K_ * fc_;

        if (eps >= eps0_) {
            return {.sigma = -fpc_K * (2.0 * eta - eta * eta),
                    .tangent = -fpc_K * (2.0 - 2.0 * eta) / eps0_};
        }

        const double descent = 1.0 - Z_ * (eps0_ - eps);
        if (descent >= 0.2) {
            return {.sigma = -fpc_K * descent, .tangent = -fpc_K * Z_};
        }

        return {.sigma = -fc_res_, .tangent = 1.0e-6 * Ec_};
    }

    /// Monotonic tension envelope: elastic line, rounded peak and softening line.
    ///
    /// \param eps  tensile strain ε ≥ 0 [-]
    /// \return     σ ≥ 0 and D = dσ/dε [F/L²]
    [[nodiscard]] Response tension_envelope(double eps) const noexcept
    {
        if (eps <= eps_t_start_) {
            return {.sigma = Ec_ * eps, .tangent = Ec_};
        }

        if (eps < eps_t_end_) {
            return transition(eps);
        }

        return softening(eps);
    }

    /// Stress and tangent at a trial strain from a committed state, by the cyclic rules of the class.
    ///
    /// \param eps          trial strain ε [-]
    /// \param local_state  committed state, taken by value and not returned
    /// \return             σ and D = dσ/dε at ε [F/L²]
    [[nodiscard]] Response evaluate(double eps, KentParkState local_state) const
    {
        if (eps <= local_state.eps_min) {
            return compression_envelope(eps);
        }

        if (eps > 0.0) {
            if (eps < local_state.eps_t_max && local_state.eps_t_max > eps_t_start_) {
                const double slope = local_state.sigma_t_max / local_state.eps_t_max;
                return {.sigma = slope * eps, .tangent = slope > 0.0 ? slope : D_res_};
            }
            return tension_envelope(eps);
        }

        const double denom = local_state.eps_min - local_state.eps_pl;
        if (std::abs(denom) < 1.0e-30) {
            return {.sigma = 0.0, .tangent = Ec_};
        }

        if (eps >= local_state.eps_pl) {
            return {.sigma = 0.0, .tangent = 1.0e-6 * Ec_};
        }

        const double ratio = (eps - local_state.eps_pl) / denom;
        return {.sigma = local_state.sigma_at_min * ratio,
                .tangent = local_state.sigma_at_min / denom};
    }

    /// Advances a committed state to a converged strain and the stress evaluated there.
    ///
    /// A strain below ε_min moves (ε_min, σ_min) along the envelope and sets
    /// ε_pl = ε_min − σ_min/E_c. A strain above ε_t,max moves (ε_t,max, σ_t,max) along the
    /// tension envelope.
    ///
    /// \param state  committed state, updated in place
    /// \param eps    converged strain ε [-]
    /// \param sig    stress σ evaluated at ε from state [F/L²]
    void advance(KentParkState& state, double eps, double sig) const noexcept
    {
        if (eps < state.eps_min) {
            state.eps_min = eps;
            state.sigma_at_min = compression_envelope(eps).sigma;
            state.eps_pl = eps - state.sigma_at_min / Ec_;
            state.branch = KentParkBranch::compression;
        } else if (eps <= 0.0) {
            state.branch = KentParkBranch::unload_reload;
        }

        if (eps > 0.0) {
            const double sig_t = tension_envelope(eps).sigma;
            if (eps > state.eps_t_max) {
                state.eps_t_max = eps;
                state.sigma_t_max = sig_t;
            }
            state.cracked = state.cracked || (eps >= eps_t_crack_ - 1.0e-14);
            state.branch = KentParkBranch::tension;
        }

        state.eps_committed = eps;
        state.sigma_committed = sig;
    }

public:
    /// Concrete from its constants, for example KentPark{{.fc = 30.0, .ft = 3.0}}.
    ///
    /// Unconfined concrete (ρ_s = 0) takes K = 1, ε_c0 = −0.002 and E_c = 1000 f'c. Confined
    /// concrete (ρ_s > 0) takes K = 1 + ρ_s f_yh/f'c, ε_c0 = −0.002 K and E_c = 2 K f'c/|ε_c0|.
    ///
    /// \param parameters  constants of the law
    /// \pre  f'c > 1000/145 MPa, so that ε_50u is positive, f_t ≥ 0 when given, and s_h > 0 when
    ///       ρ_s > 0 (not checked)
    explicit KentPark(const KentParkParameters& parameters) : fc_{parameters.fc}
    {
        if (parameters.rho_s > 0.0) {
            eps0_ = -0.002 * (1.0 + parameters.rho_s * parameters.fy_hoop / parameters.fc);
            K_ = 1.0 + parameters.rho_s * parameters.fy_hoop / parameters.fc;
            Ec_ = 2.0 * K_ * fc_ / std::abs(eps0_);
            init_tension(parameters);
            init_confined(parameters);
        } else {
            eps0_ = -0.002;
            K_ = 1.0;
            Ec_ = 2.0 * fc_ / std::abs(eps0_);
            init_tension(parameters);
            init_unconfined();
        }
    }

    ~KentPark() = default;                              ///< Destroys the law.
    KentPark(const KentPark&) = default;                ///< Copies parameters and state.
    KentPark(KentPark&&) noexcept = default;            ///< Moves parameters and state.
    KentPark& operator=(const KentPark&) = default;     ///< Copies parameters and state.
    KentPark& operator=(KentPark&&) noexcept = default; ///< Moves parameters and state.

    /// Response at a strain from the committed variables. See mat::ConstitutiveLaw.
    ///
    /// \param in   strain ε and committed history
    /// \param out  stress σ [F/L²], history after the increment and tangent D [F/L²]
    /// \return  LawStatus::solved, because the response is explicit
    LawStatus respond(const LawInput<KentPark>& in, LawOutput<KentPark>& out) const
    {
        const double eps = in.strain.components();
        const Response response = evaluate(eps, in.variables);
        out.stress.set_components(response.sigma);
        out.variables = in.variables;
        advance(out.variables, eps, response.sigma);
        out.trial_data = response.tangent;
        if (out.tangent != nullptr) {
            (*out.tangent)(0, 0) = response.tangent;
        }
        return LawStatus::solved;
    }

    /// Tangent of a trial that respond evaluated.
    ///
    /// \param trial    the trial
    /// \param tangent  D = dσ/dε [F/L²]
    void linearize(const LawInput<KentPark>&,
                   const LawTrial<KentPark>& trial,
                   SpaceTangent<Uniaxial>& tangent) const
    {
        tangent(0, 0) = trial.trial_data;
    }

    /// Stress at a trial strain from a committed state, which is not changed.
    ///
    /// \param strain  trial strain ε [-]
    /// \param state   committed history
    /// \return        stress σ [F/L²]
    [[nodiscard]] stress_type stress(const strain_type& strain, const state_type& state) const
    {
        stress_type stress;
        stress.set_components(evaluate(strain.components(), state).sigma);
        return stress;
    }

    /// Tangent at a trial strain from a committed state, which is not changed.
    ///
    /// \param strain  trial strain ε [-]
    /// \param state   committed history
    /// \return        D = dσ/dε [F/L²]
    [[nodiscard]] tangent_type tangent(const strain_type& strain, const state_type& state) const
    {
        tangent_type C;
        C(0, 0) = evaluate(strain.components(), state).tangent;
        return C;
    }

    /// Advances a committed state to a converged strain.
    ///
    /// \param state   committed history, updated in place
    /// \param strain  converged strain ε [-]
    void commit(state_type& state, const strain_type& strain) const
    {
        const double eps = strain.components();
        advance(state, eps, evaluate(eps, state).sigma);
    }

    /// Stress at a trial strain from the law's own committed state.
    ///
    /// \param strain  trial strain ε [-]
    /// \return        stress σ [F/L²]
    [[nodiscard]] stress_type stress(const strain_type& strain) const
    {
        return stress(strain, state_);
    }

    /// Tangent at a trial strain from the law's own committed state.
    ///
    /// \param strain  trial strain ε [-]
    /// \return        D = dσ/dε [F/L²]
    [[nodiscard]] tangent_type tangent(const strain_type& strain) const
    {
        return tangent(strain, state_);
    }

    /// Advances the law's own committed state to a converged strain.
    ///
    /// \param strain  converged strain ε [-]
    void commit(const strain_type& strain)
    {
        const double eps = strain.components();
        advance(state_, eps, evaluate(eps, state_).sigma);
    }

    /// The law's own committed state.
    [[nodiscard]] const state_type& state() const { return state_; }

    /// Peak compressive strength f'c of the unconfined concrete [F/L²]; the confined peak is K f'c.
    [[nodiscard]] double peak_strength() const noexcept { return fc_; }
    /// Strain at the peak compressive stress ε_c0 < 0 [-].
    [[nodiscard]] double strain_at_peak() const noexcept { return eps0_; }
    /// Initial modulus E_c [F/L²].
    [[nodiscard]] double initial_modulus() const noexcept { return Ec_; }
    /// Tensile strength f_t [F/L²].
    [[nodiscard]] double tensile_strength() const noexcept { return ft_; }
    /// Cracking strain ε_cr = f_t/E_c [-].
    [[nodiscard]] double cracking_strain() const noexcept { return eps_t_crack_; }
    /// Strain ε_t0 where the softening line reaches zero stress [-].
    [[nodiscard]] double zero_stress_strain() const noexcept { return eps_t_zero_; }
    /// Magnitude E_ts of the softening slope [F/L²]; zero under a cut-off.
    [[nodiscard]] double tension_slope() const noexcept { return Ets_; }
    /// Softening length in units of ε_cr [-].
    [[nodiscard]] double tension_softening() const noexcept { return softening_; }
    /// Rounding of the peak, from 0 (corner) to 1 (widest arc) [-].
    [[nodiscard]] double tension_transition() const noexcept { return transition_; }
    /// Strain where the rounded peak joins the softening line [-]; ε_cr without rounding.
    [[nodiscard]] double transition_strain() const noexcept { return eps_t_end_; }
    /// Confinement factor K [-].
    [[nodiscard]] double confinement_factor() const noexcept { return K_; }
    /// Slope Z of the descending compression branch [-].
    [[nodiscard]] double z_slope() const noexcept { return Z_; }

    /// Writes the parameters to a stream; the labels assume stresses in MPa.
    ///
    /// \param os  stream that receives the text, std::cout by default
    void print_parameters(std::ostream& os = std::cout) const
    {
        os << "=== Kent-Park Concrete ===\n";
        os << "f'c  = " << fc_ << " MPa\n";
        os << "eps0 = " << eps0_ << "\n";
        os << "Ec   = " << Ec_ << " MPa\n";
        os << "ft   = " << ft_ << " MPa\n";
        os << "eps_t_crack = " << eps_t_crack_ << "\n";
        os << "eps_t_zero  = " << eps_t_zero_ << "\n";
        os << "eps_t_transition_end = " << eps_t_end_ << "\n";
        os << "Ets  = " << Ets_ << " MPa\n";
        os << "K    = " << K_ << "\n";
        os << "Z    = " << Z_ << "\n";
    }
};

static_assert(Law<KentPark>, "KentPark must satisfy Law");

static_assert(InelasticLaw<KentPark>, "KentPark must satisfy InelasticLaw");

static_assert(DrivenLaw<KentPark>, "KentPark must satisfy DrivenLaw");

static_assert(LinearizableLaw<KentPark>, "KentPark must satisfy LinearizableLaw");

} // namespace fall_n::mat
