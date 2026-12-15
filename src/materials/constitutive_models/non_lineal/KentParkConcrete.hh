#ifndef FN_KENT_PARK_CONCRETE_HH
#define FN_KENT_PARK_CONCRETE_HH

/// \file
/// Uniaxial cyclic concrete law fall_n::mat::KentPark, with its history KentParkState and its
/// tension parameters KentParkParameters. Compression follows the Kent and Park envelope with
/// the confinement factor of Scott, Park and Priestley (1982), unloads linearly and reloads along
/// the same line; tension softens linearly, with Hermite cubics that smooth the tension peak and
/// the reclosure path [KentPark1971_FlexuralMembersConfinedConcrete] [ParkPaulay1975_RCStructures].

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>

#include <Eigen/Dense>

#include "../../ConstitutiveRelation.hh"
#include "../../MaterialPolicy.hh"
#include "../../MaterialBranch.hh"
#include "../../InternalFieldSnapshot.hh"

/// Committed history of one fall_n::mat::KentPark material point (a fiber or a component).
///
/// Strain is positive in tension; every stress carries the sign of its strain. The stress depends
/// on eps_min, sigma_at_min, eps_pl, eps_t_max and sigma_t_max. eps_unload, sigma_unload, branch,
/// eps_committed, sigma_committed and cracked are records for output and do not affect the
/// stress. A value-initialized state is the virgin material.
struct KentParkState {
    /// Most compressive committed strain ε_min ≤ 0 [-].
    double eps_min{0.0};
    /// Envelope stress at ε_min, σ_min ≤ 0 [F/L²].
    double sigma_at_min{0.0};

    /// Strain where the unloading line from (ε_min, σ_min) with slope E_c reaches zero stress,
    /// ε_pl = ε_min − σ_min/E_c ≤ 0 [-].
    double eps_pl{0.0};
    /// Strain committed by the commit before the last one [-].
    double eps_unload{0.0};
    /// Stress committed by the commit before the last one [F/L²].
    double sigma_unload{0.0};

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
};

namespace fall_n::mat {

/// Writes the branch and the history points of a KentParkState into an output snapshot.
///
/// \param s    committed state of one material point
/// \param out  snapshot that receives kent_park_branch and the history_* fields
inline void fields(const KentParkState& s, FieldSnapshot& out)
{
    out.kent_park_branch = s.branch;
    out.history_min_strain = s.eps_min;
    out.history_min_stress = s.sigma_at_min;
    out.history_closure_strain = s.eps_pl;
    out.history_max_tensile_strain = s.eps_t_max;
    out.history_max_tensile_stress = s.sigma_t_max;
    out.history_committed_strain = s.eps_committed;
    out.history_committed_stress = s.sigma_committed;
    out.history_cracked = s.cracked;
}
static_assert(FieldSource<KentParkState>);

/// Tension branch of KentPark: strength, softening span, residual tangent and peak smoothing.
struct KentParkParameters {
    /// Tensile strength f_t [F/L²]. A value ≤ 0 selects f_t = 0.10 f'c.
    double ft{0.0};
    /// Length of the linear softening branch in units of the cracking strain ε_cr = f_t/E_c [-].
    /// The stress falls from f_t at ε_cr to zero at ε_cr (1 + softening). Zero cuts the stress
    /// to zero at ε_cr; a negative value is taken as zero.
    double softening{0.0};
    /// Tangent on the zero-stress tension branch as a fraction of E_c [-]. It keeps the tangent
    /// nonzero after full softening; a negative value is taken as zero.
    double residual_tangent{1.0e-6};
    /// Fraction of the softening branch replaced by the Hermite cubic that joins the elastic
    /// line to the softening line with a continuous slope [-], clamped to [0, 1]. Zero keeps the
    /// corner at f_t.
    double transition{0.0};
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
/// KentParkParameters::transition > 0 a Hermite cubic replaces the softening line on
/// [ε_cr, ε_t1].
///
/// Cyclic rules, in the order in which they are tested:
///  - ε ≤ ε_min: compression envelope.
///  - with tensile history (ε_t,max > 0 and σ_t,max > 0) and ε ≥ min(ε_pl, 0): the tension
///    envelope for ε ≥ ε_t,max, otherwise the reclosure cubic from zero stress at min(ε_pl, 0)
///    with slope E_c to the envelope point (ε_t,max, σ_t,max) with the envelope slope there.
///  - ε > 0: tension envelope.
///  - ε_pl ≤ ε ≤ 0: zero stress, the open compression gap.
///  - ε_min < ε < ε_pl: unloading and reloading line σ = σ_min (ε − ε_pl)/(ε_min − ε_pl),
///    whose slope is E_c.
///
/// Deviation from [KentPark1971_FlexuralMembersConfinedConcrete]: the reference gives the
/// monotonic compression envelope only. The unloading line, the tension branch and the two
/// Hermite cubics belong to this law; the cubics remove the corners at f_t and at reclosure so
/// that the tangent is continuous there. On the residual plateau and in the open gap the stress
/// is constant and the tangent is 10⁻⁶ E_c instead of zero, so the tangent stays nonzero.
///
/// Known limitation: σ_t,max is zero when the envelope has softened to zero at ε_t,max, which
/// happens at the first crack under a cut-off. The tensile history is then ignored and a later
/// tensile strain below ε_cr follows the elastic line σ = E_c ε up to f_t again; the cracked
/// flag does not enter the stress.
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
    double Kconf_{1.0};

    /// Residual compressive strength 0.2 K f'c, positive [F/L²].
    double fc_res_{0.0};
    /// Strain where the descending branch reaches the residual strength, ε_c0 − 0.8/Z [-].
    /// Stored for inspection; the law does not read it.
    double eps_u_{-0.01};

    /// Cracking strain ε_cr = f_t/E_c [-].
    double eps_t_crack_{0.0};
    /// Strain ε_t0 where the softening line reaches zero stress [-]; ε_cr under a cut-off.
    double eps_t_zero_{0.0};
    /// Magnitude E_ts = f_t/(ε_t0 − ε_cr) of the softening slope [F/L²]; zero under a cut-off.
    double Ets_{0.0};
    /// Softening length in units of ε_cr, KentParkParameters::softening clamped at zero [-].
    double softening_{0.0};
    /// Tangent on the zero-stress tension branch, residual_tangent · E_c [F/L²].
    double D_res_{0.0};
    /// Fraction of the softening length covered by the peak cubic, in [0, 1] [-].
    double transition_{0.0};
    /// Strain ε_t1 where the peak cubic joins the softening line [-]; ε_cr without a cubic.
    double eps_t_end_{0.0};

    /// Committed state read by the overloads that take no state argument.
    KentParkState state_{};

    /// Sets f_t, ε_cr, the softening line and ε_t1 from the tension parameters.
    ///
    /// \param tension  tension parameters; needs f'c and E_c already set
    void init_tension(const KentParkParameters& tension) noexcept
    {
        ft_ = tension.ft > 0.0 ? tension.ft : 0.10 * fc_;
        softening_ = std::max(tension.softening, 0.0);
        D_res_ =
            std::max(tension.residual_tangent, 0.0) * Ec_;
        transition_ =
            std::clamp(tension.transition, 0.0, 1.0);
        eps_t_crack_ = ft_ / std::max(Ec_, 1.0e-12);

        if (softening_ > 0.0) {
            // The 1e-12 floor keeps E_ts finite for a vanishing softening length.
            const double softening_span =
                std::max(softening_ * eps_t_crack_, 1.0e-12);
            eps_t_zero_ = eps_t_crack_ + softening_span;
            Ets_ = ft_ / softening_span;
            eps_t_end_ = std::min(
                eps_t_crack_ + transition_ * softening_span,
                eps_t_zero_);
        } else {
            eps_t_zero_ = eps_t_crack_;
            Ets_ = 0.0;
            eps_t_end_ = eps_t_crack_;
        }
    }

    /// Softening line past the cracking strain, and zero stress beyond it.
    ///
    /// σ = max(f_t − E_ts (ε − ε_cr), 0) with D = −E_ts for ε < ε_t0; σ = 0 with D = D_res for
    /// ε ≥ ε_t0 and under a cut-off.
    ///
    /// \param eps  tensile strain ε ≥ ε_cr [-]
    /// \param sig  receives σ [F/L²]
    /// \param Et   receives D = dσ/dε [F/L²]
    void softening(double eps, double& sig, double& Et) const noexcept
    {
        if (softening_ > 0.0 && eps < eps_t_zero_) {
            sig = std::max(ft_ - Ets_ * (eps - eps_t_crack_), 0.0);
            Et = -Ets_;
            return;
        }

        sig = 0.0;
        Et = D_res_;
    }

    /// Hermite cubic on [ε_cr, ε_t1] that joins (ε_cr, f_t) with slope E_c to the softening line.
    ///
    /// With Δ = ε_t1 − ε_cr and t = (ε − ε_cr)/Δ:
    ///   σ = h₀₀ f_t + h₁₀ Δ E_c + h₀₁ σ(ε_t1) + h₁₁ Δ D(ε_t1),
    ///   h₀₀ = 2t³ − 3t² + 1, h₁₀ = t³ − 2t² + t, h₀₁ = −2t³ + 3t², h₁₁ = t³ − t²,
    /// and D is the derivative of σ with respect to ε. Because the cubic leaves ε_cr with slope
    /// E_c, σ exceeds f_t inside the transition; the excess grows with softening × transition.
    ///
    /// \param eps  tensile strain in [ε_cr, ε_t1] [-]
    /// \param sig  receives σ [F/L²]
    /// \param Et   receives D = dσ/dε [F/L²]
    void transition(
        double eps,
        double& sig,
        double& Et) const noexcept
    {
        const double x0 = eps_t_crack_;
        const double x1 = std::max(eps_t_end_, x0 + 1.0e-12);
        const double span = x1 - x0;

        if (span <= 1.0e-12) {
            softening(eps, sig, Et);
            return;
        }

        double sig1 = 0.0;
        double Et1 = 0.0;
        softening(x1, sig1, Et1);

        const double t = std::clamp((eps - x0) / span, 0.0, 1.0);
        const double t2 = t * t;
        const double t3 = t2 * t;

        const double h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        const double h10 = t3 - 2.0 * t2 + t;
        const double h01 = -2.0 * t3 + 3.0 * t2;
        const double h11 = t3 - t2;

        sig = h00 * ft_ +
              h10 * span * Ec_ +
              h01 * sig1 +
              h11 * span * Et1;

        const double dh00 = 6.0 * t2 - 6.0 * t;
        const double dh10 = 3.0 * t2 - 4.0 * t + 1.0;
        const double dh01 = -6.0 * t2 + 6.0 * t;
        const double dh11 = 3.0 * t2 - 2.0 * t;

        Et = (dh00 * ft_ +
              dh10 * span * Ec_ +
              dh01 * sig1 +
              dh11 * span * Et1) /
             span;
    }

    /// Sets Z, the residual strength and ε_u of unconfined concrete (ε_50h = 0).
    ///
    /// The 1e-6 floors keep Z finite and positive. They act when f'c ≤ 1000/145 MPa makes ε_50u
    /// negative, or when ε_50u ≤ |ε_c0|.
    void init_unconfined() noexcept
    {
        const double eps_50u = std::max(
            (3.0 + 0.29 * fc_) / (145.0 * fc_ - 1000.0),
            1.0e-6);
        const double denom_z = std::max(eps_50u + eps0_, 1.0e-6);
        Z_ = 0.5 / denom_z;
        fc_res_ = 0.2 * Kconf_ * fc_;
        eps_u_ = eps0_ - (1.0 - 0.2) / Z_;
    }

    /// Sets Z, the residual strength and ε_u of confined concrete.
    ///
    /// \param rho_s    volume of transverse reinforcement over volume of the confined core [-]
    /// \param h_prime  width h' of the confined core [L]
    /// \param sh       spacing s_h of the hoops [L]
    void init_confined(
        double rho_s,
        double /*fyh*/,
        double h_prime,
        double sh) noexcept
    {
        const double eps_50u = std::max(
            (3.0 + 0.29 * fc_) / (145.0 * fc_ - 1000.0),
            1.0e-6);
        const double eps_50h = 0.75 * rho_s * std::sqrt(h_prime / sh);
        const double denom_z = std::max(eps_50u + eps_50h + eps0_, 1.0e-6);
        Z_ = 0.5 / denom_z;
        fc_res_ = 0.2 * Kconf_ * fc_;
        eps_u_ = eps0_ - (1.0 - 0.2) / Z_;
    }

    /// Monotonic compression envelope and its slope, for ε ≤ 0.
    ///
    /// \param eps  compressive strain ε ≤ 0 [-]
    /// \param sig  receives σ ≤ 0 [F/L²]
    /// \param Et   receives D = dσ/dε [F/L²]; 10⁻⁶ E_c on the residual plateau
    void compression_envelope(double eps, double& sig, double& Et) const noexcept
    {
        const double eta = eps / eps0_;
        const double fpc_K = Kconf_ * fc_;

        if (eps >= eps0_) {
            sig = -fpc_K * (2.0 * eta - eta * eta);
            Et = -fpc_K * (2.0 - 2.0 * eta) / eps0_;
            return;
        }

        const double descent = 1.0 - Z_ * (eps0_ - eps);
        if (descent >= 0.2) {
            sig = -fpc_K * descent;
            Et = -fpc_K * Z_;
            return;
        }

        sig = -fc_res_;
        Et = 1.0e-6 * Ec_;
    }

    /// Monotonic tension envelope: elastic up to ε_cr, then the peak cubic and the softening line.
    ///
    /// \param eps  tensile strain ε ≥ 0 [-]
    /// \param sig  receives σ ≥ 0 [F/L²]
    /// \param Et   receives D = dσ/dε [F/L²]
    void tension_envelope(double eps, double& sig, double& Et) const noexcept
    {
        if (eps <= eps_t_crack_) {
            sig = Ec_ * eps;
            Et = Ec_;
            return;
        }

        if (eps_t_end_ > eps_t_crack_ && eps < eps_t_end_) {
            transition(eps, sig, Et);
            return;
        }

        softening(eps, sig, Et);
    }

    /// Slope σ_min/(ε_min − ε_pl) of the compression unloading line, equal to E_c by the
    /// definition of ε_pl; E_c when ε_min = ε_pl (no compression committed).
    ///
    /// \param local_state  committed state
    /// \return             slope of the unloading line [F/L²]
    [[nodiscard]] double unload_slope(
        const KentParkState& local_state) const noexcept
    {
        const double denom = local_state.eps_min - local_state.eps_pl;
        if (std::abs(denom) < 1.0e-30) {
            return Ec_;
        }
        return local_state.sigma_at_min / denom;
    }

    /// Reclosure cubic between the compression closure point and the largest tensile point.
    ///
    /// Hermite cubic on [x₀, x₁] = [min(ε_pl, 0), ε_t,max] from zero stress with the unloading
    /// slope to the tension envelope point at ε_t,max with the envelope slope there. The path is
    /// the same for loading and unloading, so the law dissipates no energy inside it. A span
    /// below 1e-12 falls back to the tension envelope.
    ///
    /// \param eps          trial strain in [x₀, x₁) [-]
    /// \param local_state  committed state that supplies ε_pl, ε_min and ε_t,max
    /// \param sig          receives σ [F/L²]
    /// \param Et           receives D = dσ/dε [F/L²]
    void reclosure(
        double eps,
        const KentParkState& local_state,
        double& sig,
        double& Et) const noexcept
    {
        const double x0 = std::min(local_state.eps_pl, 0.0);
        const double x1 = std::max(local_state.eps_t_max, x0 + 1.0e-12);
        const double span = x1 - x0;

        if (span <= 1.0e-12) {
            tension_envelope(std::max(eps, 0.0), sig, Et);
            return;
        }

        double sig_t_max = 0.0;
        double Et_t_max = 0.0;
        tension_envelope(local_state.eps_t_max, sig_t_max, Et_t_max);

        const double m0 = unload_slope(local_state);
        const double m1 = Et_t_max;
        const double t = std::clamp((eps - x0) / span, 0.0, 1.0);
        const double t2 = t * t;
        const double t3 = t2 * t;

        const double h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        const double h10 = t3 - 2.0 * t2 + t;
        const double h01 = -2.0 * t3 + 3.0 * t2;
        const double h11 = t3 - t2;

        sig = h00 * 0.0 +
              h10 * span * m0 +
              h01 * sig_t_max +
              h11 * span * m1;

        const double dh00 = 6.0 * t2 - 6.0 * t;
        const double dh10 = 3.0 * t2 - 4.0 * t + 1.0;
        const double dh01 = -6.0 * t2 + 6.0 * t;
        const double dh11 = 3.0 * t2 - 2.0 * t;

        Et = (dh00 * 0.0 +
              dh10 * span * m0 +
              dh01 * sig_t_max +
              dh11 * span * m1) /
             span;
    }

    /// Stress and tangent at a trial strain from a committed state, by the cyclic rules of the class.
    ///
    /// The tolerances 1e-14 absorb round-off at the branch limits ε_t,max and min(ε_pl, 0).
    ///
    /// \param eps          trial strain ε [-]
    /// \param sig          receives σ [F/L²]
    /// \param Et           receives D = dσ/dε [F/L²]
    /// \param local_state  committed state, taken by value and not returned
    void evaluate(double eps, double& sig, double& Et, KentParkState local_state) const
    {
        if (eps <= local_state.eps_min) {
            compression_envelope(eps, sig, Et);
            return;
        }

        const bool has_tension_history =
            local_state.eps_t_max > 1.0e-14 &&
            local_state.sigma_t_max > 1.0e-14;
        const double closure_strain = std::min(local_state.eps_pl, 0.0);

        if (has_tension_history && eps >= closure_strain - 1.0e-14) {
            if (eps >= local_state.eps_t_max - 1.0e-14) {
                tension_envelope(std::max(eps, 0.0), sig, Et);
                return;
            }

            reclosure(eps, local_state, sig, Et);
            return;
        }

        if (eps > 0.0) {
            tension_envelope(eps, sig, Et);
            return;
        }

        const double denom = local_state.eps_min - local_state.eps_pl;
        if (std::abs(denom) < 1.0e-30) {
            sig = 0.0;
            Et = Ec_;
            return;
        }

        if (eps >= local_state.eps_pl) {
            sig = 0.0;
            Et = 1.0e-6 * Ec_;
            return;
        }

        const double ratio = (eps - local_state.eps_pl) / denom;
        sig = local_state.sigma_at_min * ratio;
        Et = local_state.sigma_at_min / denom;
    }

    /// Advances a committed state to a converged strain and the stress evaluated there.
    ///
    /// A strain below ε_min moves (ε_min, σ_min) along the envelope and sets
    /// ε_pl = ε_min − σ_min/E_c. A strain above ε_t,max moves (ε_t,max, σ_t,max) along the
    /// tension envelope. The point of the last commit moves to (eps_unload, sigma_unload).
    ///
    /// \param state  committed state, updated in place
    /// \param eps    converged strain ε [-]
    /// \param sig    stress σ evaluated at ε from state [F/L²]
    void advance(KentParkState& state, double eps, double sig) const noexcept
    {
        if (eps < state.eps_min) {
            double Et_env = 0.0;
            state.eps_min = eps;
            compression_envelope(eps, state.sigma_at_min, Et_env);
            state.eps_pl = eps - state.sigma_at_min / Ec_;
            state.branch = KentParkBranch::compression_envelope;
        } else if (eps <= 0.0) {
            state.branch = KentParkBranch::compression_unload_reload;
        }

        if (eps > 0.0) {
            double sig_t = 0.0;
            double Et_t = 0.0;
            tension_envelope(eps, sig_t, Et_t);
            if (eps > state.eps_t_max) {
                state.eps_t_max = eps;
                state.sigma_t_max = sig_t;
            }
            state.cracked = state.cracked || (eps >= eps_t_crack_ - 1.0e-14);
            state.branch = KentParkBranch::tension;
        }

        state.eps_unload = state.eps_committed;
        state.sigma_unload = state.sigma_committed;
        state.eps_committed = eps;
        state.sigma_committed = sig;
    }

public:
    /// Zero-strength law (f'c = 0); assign a constructed law before evaluating.
    KentPark() = default;

    /// Unconfined concrete: K = 1, ε_c0 = −0.002 and E_c = 1000 f'c.
    ///
    /// \param fpc      peak compressive strength f'c > 0, in MPa [F/L²]
    /// \param tension  tension branch parameters
    /// \pre  f'c > 1000/145 MPa, so that ε_50u is positive (not checked)
    explicit KentPark(double fpc, KentParkParameters tension = {})
        : fc_{fpc}, eps0_{-0.002}, Kconf_{1.0}
    {
        Ec_ = 2.0 * fc_ / std::abs(eps0_);
        init_tension(tension);
        init_unconfined();
    }

    /// Unconfined concrete with tensile strength f_t and a tension cut-off at ε_cr.
    ///
    /// \param fpc  peak compressive strength f'c > 0, in MPa [F/L²]
    /// \param ft   tensile strength f_t [F/L²]; a value ≤ 0 selects 0.10 f'c
    KentPark(double fpc, double ft)
        : KentPark(
              fpc,
              KentParkParameters{.ft = ft})
    {}

    /// Confined concrete: K = 1 + ρ_s f_yh/f'c, ε_c0 = −0.002 K and E_c = 2 K f'c/|ε_c0|.
    ///
    /// \param fpc      peak compressive strength f'c > 0 of the unconfined concrete, in MPa [F/L²]
    /// \param tension  tension branch parameters
    /// \param rho_s    volume of transverse reinforcement over volume of the confined core [-]
    /// \param fyh      yield stress f_yh of the transverse reinforcement [F/L²]
    /// \param h_prime  width h' of the confined core [L]
    /// \param sh       spacing s_h of the hoops [L]
    /// \pre  f'c > 1000/145 MPa and s_h > 0 (not checked)
    KentPark(
        double fpc,
        KentParkParameters tension,
        double rho_s,
        double fyh,
        double h_prime,
        double sh)
        : fc_{fpc},
          eps0_{-0.002 * (1.0 + rho_s * fyh / fpc)},
          Kconf_{1.0 + rho_s * fyh / fpc}
    {
        Ec_ = 2.0 * Kconf_ * fc_ / std::abs(eps0_);
        init_tension(tension);
        init_confined(rho_s, fyh, h_prime, sh);
    }

    /// Confined concrete with tensile strength f_t and a tension cut-off at ε_cr.
    ///
    /// \param fpc      peak compressive strength f'c > 0 of the unconfined concrete, in MPa [F/L²]
    /// \param ft       tensile strength f_t [F/L²]; a value ≤ 0 selects 0.10 f'c
    /// \param rho_s    volume of transverse reinforcement over volume of the confined core [-]
    /// \param fyh      yield stress f_yh of the transverse reinforcement [F/L²]
    /// \param h_prime  width h' of the confined core [L]
    /// \param sh       spacing s_h of the hoops [L]
    KentPark(
        double fpc,
        double ft,
        double rho_s,
        double fyh,
        double h_prime,
        double sh)
        : KentPark(
              fpc,
              KentParkParameters{.ft = ft},
              rho_s,
              fyh,
              h_prime,
              sh)
    {}

    ~KentPark() = default;                                       ///< Destroys the law.
    KentPark(const KentPark&) = default;                         ///< Copies parameters and state.
    KentPark(KentPark&&) noexcept = default;                     ///< Moves parameters and state.
    KentPark& operator=(const KentPark&) = default;              ///< Copies parameters and state.
    KentPark& operator=(KentPark&&) noexcept = default;          ///< Moves parameters and state.

    /// Stress at a trial strain from a committed state, which is not changed.
    ///
    /// \param strain  trial strain ε [-]
    /// \param state   committed history
    /// \return        stress σ [F/L²]
    [[nodiscard]] stress_type stress(
        const strain_type& strain,
        const state_type& state) const
    {
        double sig = 0.0;
        double Et = 0.0;
        evaluate(strain.components(), sig, Et, state);
        stress_type stress;
        stress.set_components(sig);
        return stress;
    }

    /// Tangent at a trial strain from a committed state, which is not changed.
    ///
    /// \param strain  trial strain ε [-]
    /// \param state   committed history
    /// \return        D = dσ/dε [F/L²]
    [[nodiscard]] tangent_type tangent(
        const strain_type& strain,
        const state_type& state) const
    {
        double sig = 0.0;
        double Et = 0.0;
        evaluate(strain.components(), sig, Et, state);
        tangent_type C;
        C(0, 0) = Et;
        return C;
    }

    /// Advances a committed state to a converged strain.
    ///
    /// \param state   committed history, updated in place
    /// \param strain  converged strain ε [-]
    void commit(state_type& state, const strain_type& strain) const
    {
        double sig = 0.0;
        double Et = 0.0;
        const double eps = strain.components();
        evaluate(eps, sig, Et, state);
        advance(state, eps, sig);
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
        double sig = 0.0;
        double Et = 0.0;
        const double eps = strain.components();
        evaluate(eps, sig, Et, state_);
        advance(state_, eps, sig);
    }

    /// The law's own committed state.
    [[nodiscard]] const state_type& state() const
    {
        return state_;
    }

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
    [[nodiscard]] double tension_softening_multiplier() const noexcept
    {
        return softening_;
    }
    /// Fraction of the softening length covered by the peak cubic [-].
    [[nodiscard]] double tension_crack_transition_multiplier() const noexcept
    {
        return transition_;
    }
    /// Strain ε_t1 where the peak cubic joins the softening line [-].
    [[nodiscard]] double transition_strain() const noexcept
    {
        return eps_t_end_;
    }
    /// Confinement factor K [-].
    [[nodiscard]] double confinement_factor() const noexcept { return Kconf_; }
    /// Slope Z of the descending compression branch [-].
    [[nodiscard]] double z_slope() const noexcept { return Z_; }

    /// Writes the parameters to std::cout; the labels assume stresses in MPa.
    void print_constitutive_parameters() const
    {
        std::cout << "=== Kent-Park Concrete ===\n";
        std::cout << "f'c  = " << fc_ << " MPa\n";
        std::cout << "eps0 = " << eps0_ << "\n";
        std::cout << "Ec   = " << Ec_ << " MPa\n";
        std::cout << "ft   = " << ft_ << " MPa\n";
        std::cout << "eps_t_crack = " << eps_t_crack_ << "\n";
        std::cout << "eps_t_zero  = " << eps_t_zero_ << "\n";
        std::cout << "eps_t_transition_end = " << eps_t_end_ << "\n";
        std::cout << "Ets  = " << Ets_ << " MPa\n";
        std::cout << "K    = " << Kconf_ << "\n";
        std::cout << "Z    = " << Z_ << "\n";
    }
};

static_assert(
    Law<KentPark>,
    "KentParkConcrete must satisfy ConstitutiveRelation");

static_assert(
    InelasticLaw<KentPark>,
    "KentParkConcrete must satisfy InelasticConstitutiveRelation");

static_assert(
    DrivenLaw<KentPark>,
    "KentParkConcrete must satisfy ExternallyStateDrivenConstitutiveRelation");

}  // namespace fall_n::mat

#endif // FN_KENT_PARK_CONCRETE_HH
