// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Uniaxial cyclic steel law fall_n::mat::MenegottoPinto and its history MenegottoPintoState:
/// the Menegotto–Pinto transition curve between an elastic and a hardening asymptote
/// [MenegottoPinto1973_SteelHysteresis], the curvature degradation R(ξ) of Filippou, Popov and
/// Bertero [hystereticDeteriorarionRC_filippou1983], an optional isotropic hardening of the yield
/// stress, and the branch rules of OpenSees Steel02 [Mazzoni2006_OpenSeesManual].

#include <cmath>
#include <cstddef>
#include <iostream>
#include <algorithm>

#include <Eigen/Dense>

#include <fall_n/mat/spaces.hh>
#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/Law.hh>

namespace fall_n::mat {

/// Committed history of one fall_n::mat::MenegottoPinto material point (a fiber or a bar).
///
/// The active branch is the Menegotto–Pinto curve that starts at the reversal point (ε_r, σ_r)
/// and tends to the hardening asymptote past the asymptote intersection (ε₀, σ₀). A
/// value-initialized state is the virgin material (direction = 0). yielded is a record for output
/// and does not affect the stress.
struct MenegottoPintoState {
    /// Strain at the last reversal ε_r [-].
    double eps_r{0.0};
    /// Stress at the last reversal σ_r [F/L²].
    double sigma_r{0.0};

    /// Strain ε₀ at the intersection of the elastic and hardening asymptotes of the active
    /// branch [-].
    double eps_0{0.0};
    /// Stress σ₀ at the intersection of the asymptotes of the active branch [F/L²].
    double sigma_0{0.0};

    /// Largest |ε − σ/E₀| over the committed points, the strain that drives the isotropic
    /// hardening [-].
    double eps_p_max{0.0};
    /// ξ = |ε_pl − ε₀|/ε_y of the active branch, which sets its curvature R(ξ) [-].
    double xi{0.0};

    /// Largest strain at a reversal where the strain starts to decrease [-]. ε_pl reads it
    /// raised to at least ε_y.
    double eps_peak_pos{0.0};
    /// Smallest strain at a reversal where the strain starts to increase [-]. ε_pl reads it
    /// lowered to at most −ε_y.
    double eps_peak_neg{0.0};

    /// Sign of the strain increment along the active branch: +1 increasing, −1 decreasing,
    /// 0 for the virgin material.
    int direction{0};

    /// Strain of the last commit, the reference for detecting a reversal [-].
    double eps_committed{0.0};
    /// Stress of the last commit [F/L²].
    double sigma_committed{0.0};

    /// True once a committed |σ| has reached the effective yield stress f_y,eff.
    bool yielded{false};

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const MenegottoPintoState&) const = default;
};

/// Constants of the uniaxial steel law MenegottoPinto.
///
/// The fields follow the order of use: E, f_y and b are the inputs of every bar, R₀, c_R1 and c_R2
/// shape the curvature of the branches, and a₁, a₂ switch on the isotropic hardening. E, f_y and
/// b have no meaningful default; a law built from the zero defaults is not usable. The other
/// defaults are typical of reinforcing bars [hystereticDeteriorarionRC_filippou1983].
struct MenegottoPintoParameters {
    /// Initial elastic modulus E₀ > 0 [F/L²]; 0 by default, which the caller must replace.
    double E{0.0};
    /// Initial yield stress f_y > 0 [F/L²]; 0 by default, which the caller must replace.
    double fy{0.0};
    /// Hardening ratio b = E_h/E₀, typically 0.005 to 0.02 [-]; 0 by default.
    double b{0.0};
    /// Curvature R₀ of the virgin branch, typically 15 to 25 [-]; 20 by default.
    double R0{20.0};
    /// Curvature degradation amplitude c_R1 of R(ξ) [-]; 18.5 by default.
    double cR1{18.5};
    /// Curvature degradation constant c_R2 of R(ξ) [-]; 0.15 by default.
    double cR2{0.15};
    /// Isotropic hardening amplitude a₁ [-]; a₁ ≤ 0 switches the hardening off; 0 by default.
    double a1{0.0};
    /// Isotropic hardening saturation strain a₂ ≥ 0 [-]; 0 applies the whole hardening at the
    /// first plastic strain; 1 by default.
    double a2{1.0};

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const MenegottoPintoParameters&) const = default;
};

/// Uniaxial cyclic steel: Menegotto–Pinto curve with the curvature degradation of Filippou et al.
///
/// With (ε_r, σ_r) the last reversal and (ε₀, σ₀) the intersection of the asymptotes of the
/// active branch [MenegottoPinto1973_SteelHysteresis]:
///   ε* = (ε − ε_r)/(ε₀ − ε_r),   σ* = (σ − σ_r)/(σ₀ − σ_r),
///   σ* = b ε* + (1 − b) ε* / (1 + |ε*|^R)^(1/R),
///   D  = (σ₀ − σ_r)/(ε₀ − ε_r) · [b + (1 − b) (1 + |ε*|^R)^(−1/R − 1)],
/// with b = E_h/E₀ and D = dσ/dε. The curvature decays with the plastic excursion of earlier
/// branches [hystereticDeteriorarionRC_filippou1983]:
///   R(ξ) = R₀ − c_R1 ξ/(c_R2 + ξ),   ξ = |ε_pl − ε₀|/ε_y,
/// where ε_pl is the extreme strain of an earlier reversal on the side toward which the active
/// branch moves, at least ε_y in magnitude. OpenSees Steel02 [Mazzoni2006_OpenSeesManual] writes
/// R = R₀ (1 − c_R1 ξ/(c_R2 + ξ)), so its c_R1 is c_R1/R₀ of the one used here.
///
/// Branch rules, as in Steel02: the virgin branch starts at the origin toward the asymptote
/// intersection (±f_y,eff/E₀, ±f_y,eff) on the side of the first strain. A trial strain that
/// moves against the direction of the active branch starts a branch at the last committed point;
/// its target (ε₀, σ₀) is the intersection of the elastic line through that point with the
/// hardening asymptote σ = d f_y,eff + E_h (ε − d f_y,eff/E₀), d = ±1 the sign of the motion.
/// stress() and tangent() detect the reversal on a copy of the state; commit() records it.
///
/// Isotropic hardening (off by default, a₁ = 0):
///   f_y,eff = f_y [1 + a₁ ε_p,max/(a₂ + ε_p,max)],   ε_p,max = max |ε − σ/E₀|.
/// Deviation from [hystereticDeteriorarionRC_filippou1983] and Steel02: their isotropic hardening
/// shifts the hardening asymptote with the strain range of earlier cycles; this law scales the
/// yield stress by a saturating function of ε_p,max instead.
///
/// Deviation from [hystereticDeteriorarionRC_filippou1983]: R is bounded below by 1, which keeps
/// the curve defined when c_R1 ≥ R₀. With the default parameters R tends to R₀ − c_R1 = 1.5 and
/// the bound does not act.
class MenegottoPinto {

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
    using state_type = MenegottoPintoState;
    /// Internal variables of the law, its history.
    using variables_type = MenegottoPintoState;
    /// Tangent of a trial [F/L²], which linearize returns.
    using trial_data_type = double;
    /// Constants of the law.
    using parameters_type = MenegottoPintoParameters;

    /// Number of strain components, one.
    static constexpr std::size_t num_components = 1;
    /// Dimension of the constitutive space, one.
    static constexpr std::size_t dim = 1;

private:
    /// Initial elastic modulus E₀ [F/L²].
    double Es_{0.0};
    /// Initial yield stress f_y > 0 [F/L²].
    double fy_{0.0};
    /// Hardening ratio b = E_h/E₀ [-].
    double b_{0.0};

    /// Curvature R₀ of the virgin branch [-].
    double R0_{0.0};
    /// Curvature degradation amplitude c_R1 of R(ξ) [-].
    double cR1_{0.0};
    /// Curvature degradation constant c_R2 of R(ξ) [-].
    double cR2_{0.0};

    /// Isotropic hardening amplitude a₁ [-]; a₁ ≤ 0 switches the hardening off.
    double a1_{0.0};
    /// Isotropic hardening saturation strain a₂ ≥ 0 [-]; 0 applies the whole hardening at the
    /// first plastic strain.
    double a2_{0.0};

    /// Yield strain ε_y = f_y/E₀ [-].
    double ey_{0.0};
    /// Hardening modulus E_h = b E₀ [F/L²].
    double Eh_{0.0};

    /// Committed state read by the overloads that take no state argument.
    MenegottoPintoState state_{};

    /// Stress and tangent of the law at one strain.
    struct Response {
        /// Stress σ [F/L²].
        double sigma{0.0};
        /// Tangent D = dσ/dε [F/L²].
        double tangent{0.0};
    };

    /// Stress and tangent at a trial strain from a committed state, by the rules of the class.
    ///
    /// Works on local_state, a copy: it starts the virgin branch when direction = 0, starts a
    /// reversed branch when ε moves against the active direction, then evaluates the curve with
    /// R(ξ). A strain change below 1e-20 keeps the active direction.
    ///
    /// \param eps          trial strain ε [-]
    /// \param local_state  committed state, taken by value and not returned
    /// \return             σ and D = dσ/dε at ε [F/L²]
    [[nodiscard]] Response evaluate(double eps, MenegottoPintoState local_state) const
    {
        // The virgin branch already follows the curve from the origin toward (±ε_y, ±f_y). The
        // curve is tangent to E₀ at the origin, so the response stays almost elastic well below
        // yield, and it is continuous at first yield. An elastic line up to f_y followed by the
        // curve would jump at ε_y from f_y to [b + (1 − b) 2^(−1/R₀)] f_y.
        if (local_state.direction == 0) {
            start_virgin(local_state, eps);
        }

        // Reversal: the trial strain moves against the active direction.
        int trial_direction = (eps > local_state.eps_committed) ? 1 : -1;
        if (std::abs(eps - local_state.eps_committed) < 1e-20) {
            trial_direction = local_state.direction;
        }

        if (local_state.direction != 0 && trial_direction != local_state.direction) {
            start_reversed_branch_(local_state, trial_direction);
        }

        // Curvature of the active branch, bounded below by 1.
        double xi = local_state.xi;
        double R = R0_ - cR1_ * xi / (cR2_ + xi);
        R = std::max(R, 1.0);

        // Coincident reversal and target points: the branch has no extent.
        double denom = local_state.eps_0 - local_state.eps_r;
        if (std::abs(denom) < 1e-30) {
            return {.sigma = local_state.sigma_r, .tangent = Es_};
        }

        double eps_star = (eps - local_state.eps_r) / denom;

        // σ* = b ε* + (1 − b) ε* (1 + |ε*|^R)^(−1/R) and dσ*/dε* = b + (1 − b) (1 + |ε*|^R)^(−1/R − 1).
        double abs_eps_star = std::abs(eps_star);
        double pow_term = std::pow(abs_eps_star, R);
        double bracket = 1.0 + pow_term;
        double bracket_inv = std::pow(bracket, -1.0 / R);

        double sig_star = b_ * eps_star + (1.0 - b_) * eps_star * bracket_inv;

        double dsig_deps_star = b_ + (1.0 - b_) * bracket_inv / bracket;

        // Back to physical stress and tangent.
        double sig_range = local_state.sigma_0 - local_state.sigma_r;
        return {.sigma = sig_star * sig_range + local_state.sigma_r,
                .tangent = dsig_deps_star * sig_range / denom};
    }

    /// Effective yield stress f_y,eff = f_y [1 + a₁ ε_p,max/(a₂ + ε_p,max)] of a state.
    ///
    /// \param s  committed state that supplies ε_p,max
    /// \return   f_y,eff [F/L²]; f_y when a₁ ≤ 0 and while ε_p,max = 0, also for a₂ = 0
    double yield_stress(const MenegottoPintoState& s) const
    {
        const double eps_max = s.eps_p_max;
        if (a1_ <= 0.0 || eps_max <= 0.0)
            return fy_;

        double shift = a1_ * eps_max / (a2_ + eps_max);
        return fy_ * (1.0 + shift);
    }

    /// Starts the virgin branch at the origin toward (±f_y,eff/E₀, ±f_y,eff) on the side of ε.
    ///
    /// \param s    state to set: direction, reversal point and target
    /// \param eps  first strain ε [-]; ε ≤ 0 selects the compressive side
    void start_virgin(MenegottoPintoState& s, double eps) const
    {
        const double fy_eff = yield_stress(s);
        s.direction = (eps > 0.0) ? 1 : -1;
        s.eps_r = 0.0;
        s.sigma_r = 0.0;
        const double sgn = static_cast<double>(s.direction);
        s.eps_0 = sgn * fy_eff / Es_;
        s.sigma_0 = sgn * fy_eff;
    }

    /// Starts a branch at a strain reversal located at the last committed point.
    ///
    /// The committed point becomes (ε_r, σ_r) and the target (ε₀, σ₀) is the intersection of the
    /// elastic line through it with the hardening asymptote on the side d:
    ///   ε₀ = [d (1 − b) f_y,eff − σ_r + E₀ ε_r]/(E₀ − E_h),   σ₀ = σ_r + E₀ (ε₀ − ε_r).
    /// The reversal strain updates eps_peak_pos or eps_peak_neg, and ξ is measured from the
    /// extreme reversal strain ε_pl on the side d [hystereticDeteriorarionRC_filippou1983].
    ///
    /// \param s        state to update
    /// \param trial_direction  direction d = ±1 of the branch that starts
    void start_reversed_branch_(MenegottoPintoState& s, int trial_direction) const
    {
        s.eps_r = s.eps_committed;
        s.sigma_r = s.sigma_committed;

        const double d = static_cast<double>(trial_direction);
        const double fy_eff = yield_stress(s);
        s.eps_0 = (d * (1.0 - b_) * fy_eff - s.sigma_r + Es_ * s.eps_r) / (Es_ - Eh_);
        s.sigma_0 = s.sigma_r + Es_ * (s.eps_0 - s.eps_r);

        s.direction = trial_direction;

        if (trial_direction < 0) {
            s.eps_peak_pos = std::max(s.eps_peak_pos, s.eps_r);
        } else {
            s.eps_peak_neg = std::min(s.eps_peak_neg, s.eps_r);
        }
        const double eps_pl =
            (trial_direction < 0) ? std::min(s.eps_peak_neg, -ey_) : std::max(s.eps_peak_pos, ey_);
        s.xi = std::abs(eps_pl - s.eps_0) / ey_;
    }

    /// Advances a committed state to a converged strain and the stress evaluated there.
    ///
    /// Repeats the branch decisions of evaluate() on the state itself, sets yielded, updates
    /// ε_p,max with |ε − σ/E₀| and records (ε, σ) as the committed point.
    ///
    /// \param state  committed state, updated in place
    /// \param eps    converged strain ε [-]
    /// \param sig    stress σ evaluated at ε from state [F/L²]
    void advance(MenegottoPintoState& state, double eps, double sig) const
    {
        const bool moved = std::abs(eps - state.eps_committed) >= 1e-20;
        if (state.direction == 0 && moved) {
            start_virgin(state, eps);
        }

        int trial_direction = (eps > state.eps_committed) ? 1 : -1;
        if (!moved) {
            trial_direction = state.direction;
        }

        // yielded is a record for output; the branch rules do not read it.
        if (!state.yielded && std::abs(sig) >= yield_stress(state)) {
            state.yielded = true;
        }

        if (state.direction != 0 && trial_direction != state.direction) {
            start_reversed_branch_(state, trial_direction);
        }

        double eps_p = eps - sig / Es_;
        state.eps_p_max = std::max(state.eps_p_max, std::abs(eps_p));

        state.eps_committed = eps;
        state.sigma_committed = sig;
    }

public:
    /// Response at a strain from the committed variables. See mat::ConstitutiveLaw.
    ///
    /// \param in   strain ε and committed history
    /// \param out  stress σ [F/L²], history after the increment and tangent D [F/L²]
    /// \return  LawStatus::solved, because the response is explicit
    LawStatus respond(const LawInput<MenegottoPinto>& in, LawOutput<MenegottoPinto>& out) const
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
    void linearize(const LawInput<MenegottoPinto>&,
                   const LawTrial<MenegottoPinto>& trial,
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
        stress_type stress;
        stress.set_components(evaluate(strain.components(), state_).sigma);
        return stress;
    }

    /// Tangent at a trial strain from the law's own committed state.
    ///
    /// \param strain  trial strain ε [-]
    /// \return        D = dσ/dε [F/L²]
    [[nodiscard]] tangent_type tangent(const strain_type& strain) const
    {
        tangent_type C;
        C(0, 0) = evaluate(strain.components(), state_).tangent;
        return C;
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

    /// Replaces the law's own committed state, for example with a state built by another model.
    ///
    /// \param s  committed state to copy
    void set_state(const state_type& s) { state_ = s; }

    /// Initial elastic modulus E₀ [F/L²].
    [[nodiscard]] double young_modulus() const noexcept { return Es_; }
    /// Initial yield stress f_y, without isotropic hardening [F/L²].
    [[nodiscard]] double yield_stress() const noexcept { return fy_; }
    /// Hardening ratio b = E_h/E₀ [-].
    [[nodiscard]] double hardening_ratio() const noexcept { return b_; }
    /// Curvature R₀ of the virgin branch [-].
    [[nodiscard]] double R0() const noexcept { return R0_; }
    /// Curvature degradation amplitude c_R1 [-].
    [[nodiscard]] double cR1() const noexcept { return cR1_; }
    /// Curvature degradation constant c_R2 [-].
    [[nodiscard]] double cR2() const noexcept { return cR2_; }
    /// Constants the law was built from.
    [[nodiscard]] MenegottoPintoParameters parameters() const noexcept
    {
        return {.E = Es_,
                .fy = fy_,
                .b = b_,
                .R0 = R0_,
                .cR1 = cR1_,
                .cR2 = cR2_,
                .a1 = a1_,
                .a2 = a2_};
    }

    /// Steel from its constants, for example
    /// MenegottoPinto{{.E = 200000.0, .fy = 420.0, .b = 0.01}}.
    ///
    /// \param parameters  constants of the law
    /// \pre  E₀ > 0, f_y > 0, 0 ≤ b < 1 and a₂ ≥ 0 (not checked)
    constexpr explicit MenegottoPinto(const MenegottoPintoParameters& parameters)
        : Es_{parameters.E},
          fy_{parameters.fy},
          b_{parameters.b},
          R0_{parameters.R0},
          cR1_{parameters.cR1},
          cR2_{parameters.cR2},
          a1_{parameters.a1},
          a2_{parameters.a2},
          ey_{parameters.fy / parameters.E},
          Eh_{parameters.b * parameters.E}
    {
    }

    ~MenegottoPinto() = default; ///< Destroys the law.

    MenegottoPinto(const MenegottoPinto&) = default;            ///< Copies parameters and state.
    MenegottoPinto(MenegottoPinto&&) noexcept = default;        ///< Moves parameters and state.
    MenegottoPinto& operator=(const MenegottoPinto&) = default; ///< Copies parameters and state.
    MenegottoPinto& operator=(MenegottoPinto&&) noexcept = default; ///< Moves parameters and state.

    /// Writes the parameters to a stream.
    ///
    /// \param os  stream that receives the text, std::cout by default
    void print_parameters(std::ostream& os = std::cout) const
    {
        os << "=== Menegotto-Pinto Steel ===" << std::endl;
        os << "E0 = " << Es_ << ",  fy = " << fy_ << std::endl;
        os << "b  = " << b_ << ",  εy = " << ey_ << std::endl;
        os << "R0 = " << R0_ << ",  cR1 = " << cR1_ << ",  cR2 = " << cR2_ << std::endl;
        os << "a1 = " << a1_ << ",  a2 = " << a2_ << std::endl;
    }
};

static_assert(Law<MenegottoPinto>, "MenegottoPinto must satisfy Law");

static_assert(InelasticLaw<MenegottoPinto>, "MenegottoPinto must satisfy InelasticLaw");

static_assert(DrivenLaw<MenegottoPinto>, "MenegottoPinto must satisfy DrivenLaw");

static_assert(InjectableLaw<MenegottoPinto>, "MenegottoPinto must satisfy InjectableLaw");

static_assert(LinearizableLaw<MenegottoPinto>, "MenegottoPinto must satisfy LinearizableLaw");

} // namespace fall_n::mat
