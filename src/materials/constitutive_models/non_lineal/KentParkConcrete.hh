#ifndef FN_KENT_PARK_CONCRETE_HH
#define FN_KENT_PARK_CONCRETE_HH

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>

#include <Eigen/Dense>

#include "../../ConstitutiveRelation.hh"
#include "../../MaterialPolicy.hh"
#include "../../MaterialBranch.hh"
#include "../../InternalFieldSnapshot.hh"

struct KentParkState {
    double eps_min{0.0};
    double sigma_at_min{0.0};

    double eps_pl{0.0};
    double eps_unload{0.0};
    double sigma_unload{0.0};

    fall_n::mat::KentParkBranch branch{fall_n::mat::KentParkBranch::virgin};

    double eps_committed{0.0};
    double sigma_committed{0.0};

    bool cracked{false};
    double eps_t_max{0.0};
    double sigma_t_max{0.0};
};

namespace fall_n::mat {

/// Exported fields: branch and the history points of the uniaxial law.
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

struct KentParkParameters {
    double ft{0.0};
    double softening{0.0};
    double residual_tangent{1.0e-6};
    double transition{0.0};
};

class KentPark {
public:
    using space_type = Uniaxial;
    using strain_type = Strain<1>;
    using stress_type = Stress<1>;
    using tangent_type = Eigen::Matrix<double, 1, 1>;
    using state_type = KentParkState;

    static constexpr std::size_t num_components = 1;
    static constexpr std::size_t dim = 1;

private:
    double fc_{0.0};
    double eps0_{-0.002};
    double Ec_{0.0};
    double ft_{0.0};
    double Z_{0.0};
    double Kconf_{1.0};

    double fc_res_{0.0};
    double eps_u_{-0.01};

    double eps_t_crack_{0.0};
    double eps_t_zero_{0.0};
    double Ets_{0.0};
    double softening_{0.0};
    double D_res_{0.0};
    double transition_{0.0};
    double eps_t_end_{0.0};

    KentParkState state_{};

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

    [[nodiscard]] double unload_slope(
        const KentParkState& local_state) const noexcept
    {
        const double denom = local_state.eps_min - local_state.eps_pl;
        if (std::abs(denom) < 1.0e-30) {
            return Ec_;
        }
        return local_state.sigma_at_min / denom;
    }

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
    KentPark() = default;

    explicit KentPark(double fpc, KentParkParameters tension = {})
        : fc_{fpc}, eps0_{-0.002}, Kconf_{1.0}
    {
        Ec_ = 2.0 * fc_ / std::abs(eps0_);
        init_tension(tension);
        init_unconfined();
    }

    KentPark(double fpc, double ft)
        : KentPark(
              fpc,
              KentParkParameters{.ft = ft})
    {}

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

    ~KentPark() = default;
    KentPark(const KentPark&) = default;
    KentPark(KentPark&&) noexcept = default;
    KentPark& operator=(const KentPark&) = default;
    KentPark& operator=(KentPark&&) noexcept = default;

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

    void commit(state_type& state, const strain_type& strain) const
    {
        double sig = 0.0;
        double Et = 0.0;
        const double eps = strain.components();
        evaluate(eps, sig, Et, state);
        advance(state, eps, sig);
    }

    [[nodiscard]] stress_type stress(const strain_type& strain) const
    {
        return stress(strain, state_);
    }

    [[nodiscard]] tangent_type tangent(const strain_type& strain) const
    {
        return tangent(strain, state_);
    }

    void commit(const strain_type& strain)
    {
        double sig = 0.0;
        double Et = 0.0;
        const double eps = strain.components();
        evaluate(eps, sig, Et, state_);
        advance(state_, eps, sig);
    }

    [[nodiscard]] const state_type& state() const
    {
        return state_;
    }

    [[nodiscard]] double peak_strength() const noexcept { return fc_; }
    [[nodiscard]] double strain_at_peak() const noexcept { return eps0_; }
    [[nodiscard]] double initial_modulus() const noexcept { return Ec_; }
    [[nodiscard]] double tensile_strength() const noexcept { return ft_; }
    [[nodiscard]] double cracking_strain() const noexcept { return eps_t_crack_; }
    [[nodiscard]] double zero_stress_strain() const noexcept { return eps_t_zero_; }
    [[nodiscard]] double tension_slope() const noexcept { return Ets_; }
    [[nodiscard]] double tension_softening_multiplier() const noexcept
    {
        return softening_;
    }
    [[nodiscard]] double tension_crack_transition_multiplier() const noexcept
    {
        return transition_;
    }
    [[nodiscard]] double transition_strain() const noexcept
    {
        return eps_t_end_;
    }
    [[nodiscard]] double confinement_factor() const noexcept { return Kconf_; }
    [[nodiscard]] double z_slope() const noexcept { return Z_; }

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
