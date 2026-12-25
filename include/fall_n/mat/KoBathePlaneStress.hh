// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Ko–Bathe concrete in plane stress [Ko-Bathe2026_NewConcreteMaterialModel]: the 3D law
/// mat::KoBathe3D with the strain normal to the plane condensed out, as the source prescribes for
/// plane stress. Provides the history KoBatheState and the law mat::KoBathePlaneStress. Stresses
/// and moduli are in MPa, as the fits of the law require.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <ostream>
#include <utility>

#include <Eigen/Dense>

#include <fall_n/mat/spaces.hh>
#include <fall_n/mat/FieldSnapshot.hh>
#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/KoBathe3D.hh>
#include <fall_n/mat/Law.hh>
#include <fall_n/Error.hh>

namespace fall_n::mat {

/// History variables of the plane-stress Ko–Bathe law, mat::KoBathePlaneStress.
struct KoBatheState {
    /// History of the 3D law, whose third axis is normal to the plane.
    KoBatheState3D solid{};
    /// ε_zz that left σ_zz = 0 at the last commit [-].
    double eps_zz{0.0};

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const KoBatheState&) const = default;
};

/// Writes the fields of a plane-stress Ko–Bathe state into a field snapshot, as those of its 3D
/// history.
///
/// \param s   State to export.
/// \param out Snapshot that receives the fields.
inline void fields(const KoBatheState& s, FieldSnapshot& out)
{
    fields(s.solid, out);
}
static_assert(FieldSource<KoBatheState>);

/// Ko–Bathe plastic-fracturing concrete law in plane stress.
///
/// Evaluates KoBathe3D at (ε_xx, ε_yy, ε_zz, 0, 0, γ_xy), where ε_zz solves σ_zz = 0, and returns
/// the in-plane stress and the condensed tangent D_pp − D_pz·D_zp/D_zz. In the finite-difference
/// modes (Tangent::forward_fd, central_fd and central_fallback), D is the difference of the 3D
/// stress before symmetrization, and the condensed tangent is symmetrized. The options default to KoBathe3DOptions::paper(), the
/// retention factors of the source. Strains and stresses are Voigt vectors (ε_xx, ε_yy, γ_xy)
/// and (σ_xx, σ_yy, τ_xy), stresses in MPa. Models mat::DrivenLaw: the const overloads
/// evaluate against an external state, and commit(strain) advances the state the law owns.
class KoBathePlaneStress {

public:
    using space_type = Plane2D;                       ///< Plane-stress constitutive space.
    using strain_type = Strain<3>;                    ///< Strain (ε_xx, ε_yy, γ_xy) [-].
    using stress_type = Stress<3>;                    ///< Stress (σ_xx, σ_yy, τ_xy) [F/L²].
    using tangent_type = Eigen::Matrix<double, 3, 3>; ///< D = ∂σ/∂ε [F/L²].
    using state_type = KoBatheState;                  ///< History variables.
    using variables_type = state_type;                ///< Internal variables, the history.

    static constexpr std::size_t num_components = 3; ///< Voigt components [-].
    static constexpr std::size_t dim = 2;            ///< Spatial dimension [-].

private:
    /// 3D law. Its owned state is not used; the history of the point is in KoBatheState.
    KoBathe3D solid_;
    /// State that commit(strain) advances; the overloads with an explicit state ignore it.
    KoBatheState state_{};

    /// Positions of (xx, yy, xy) in the 3D Voigt order (xx, yy, zz, yz, xz, xy).
    static constexpr std::array<int, 3> in_plane{0, 1, 5};

    /// Static condensation of the normal component of a 3D tangent, D_pp − D_pz·D_zp/D_zz.
    ///
    /// \param D Tangent of the 3D law [F/L²].
    /// \return The in-plane tangent [F/L²].
    [[nodiscard]] static tangent_type condense(const Eigen::Matrix<double, 6, 6>& D)
    {
        tangent_type condensed;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                condensed(i, j) =
                    D(in_plane[i], in_plane[j]) - D(in_plane[i], 2) * D(2, in_plane[j]) / D(2, 2);
            }
        }
        return condensed;
    }

    /// 3D strain of a plane strain and a normal strain.
    ///
    /// \param eps    Strain (ε_xx, ε_yy, γ_xy) [-].
    /// \param eps_zz ε_zz [-].
    /// \return The strain in the 3D Voigt order.
    [[nodiscard]] static Strain<6> solid_strain(const Eigen::Vector3d& eps, double eps_zz)
    {
        Eigen::Matrix<double, 6, 1> voigt;
        voigt << eps[0], eps[1], eps_zz, 0.0, 0.0, eps[2];
        Strain<6> strain;
        strain.set_components(voigt);
        return strain;
    }

    /// Normal strain that makes σ_zz vanish.
    ///
    /// Newton with the tangent D_zz from the committed ε_zz, inside a bracket of the root: a step
    /// that leaves the bracket, or a slope that is not positive, is replaced by the midpoint, and
    /// the bracket opens from the committed value while σ_zz keeps its sign, by half the cracking
    /// strain at a time. σ_zz grows with ε_zz up to f_t, above its root, so the root nearest to
    /// the committed value is the one found. A root on the cracked branch, far from the committed
    /// value, takes a few hundred evaluations to bracket.
    ///
    /// \param eps   Strain (ε_xx, ε_yy, γ_xy) [-].
    /// \param state History at the start of the step.
    /// \return ε_zz [-].
    /// \throws fall_n::DomainError when no ε_zz with σ_zz = 0 was found, or when the 3D law
    ///         refuses a trial state.
    [[nodiscard]] double normal_strain(const Eigen::Vector3d& eps, const KoBatheState& state) const
    {
        constexpr int max_iter = 400;
        constexpr double unset = 1.0e30;
        const double atol = 1.0e-10 * solid_.compressive_strength();
        const double widest =
            0.5 * solid_.parameters().tp * solid_.compressive_strength() / solid_.young_modulus();
        double lo = -unset; // σ_zz(lo) < 0
        double hi = unset;  // σ_zz(hi) > 0
        double x = state.eps_zz;
        for (int it = 0; it < max_iter; ++it) {
            const auto strain = solid_strain(eps, x);
            const double sigma_zz = solid_.stress(strain, state.solid)[2];
            if (std::abs(sigma_zz) <= atol) {
                return x;
            }
            (sigma_zz < 0.0 ? lo : hi) = x;
            const double slope = solid_.tangent(strain, state.solid)(2, 2);
            double next = x - sigma_zz / slope;
            if (lo > -unset && hi < unset) {
                if (!(slope > 0.0) || !(next > lo && next < hi)) {
                    next = 0.5 * (lo + hi);
                }
                if (next == lo || next == hi) {
                    return x; // the bracket is down to neighboring numbers
                }
            } else if (!(slope > 0.0) || std::abs(next - x) > widest) {
                // Not bracketed yet: advance by at most half the cracking strain, so that the
                // search does not step over the root into the cracked branch.
                next = x + (sigma_zz < 0.0 ? widest : -widest);
            }
            x = next;
        }
        throw DomainError{
            "KoBathePlaneStress: no normal strain makes the out-of-plane stress vanish"};
    }

    /// Condensed tangent of the selected mode at a solid strain whose σ_zz vanishes.
    ///
    /// \param strain_3d  solid strain with the out-of-plane strain of the plane stress state
    /// \param alpha      committed history
    /// \throws fall_n::DomainError when the plastic return of the solid did not converge
    [[nodiscard]] tangent_type condensed_tangent(const Strain<6>& strain_3d,
                                                 const KoBatheState& alpha) const
    {
        const Tangent mode = solid_.tangent_mode();
        if (mode == Tangent::forward_fd) {
            const tangent_type C =
                condense(solid_.forward_fd_columns(strain_3d.components(), alpha.solid));
            return 0.5 * (C + C.transpose());
        }
        if (mode == Tangent::central_fd || mode == Tangent::central_fallback) {
            if (const auto D = solid_.central_fd_columns(strain_3d.components(), alpha.solid,
                                                         mode == Tangent::central_fallback)) {
                const tangent_type C = condense(*D);
                return 0.5 * (C + C.transpose());
            }
        }
        return condense(solid_.tangent(strain_3d, alpha.solid));
    }

public:
    /// Response at a strain from the committed variables. See mat::ConstitutiveLaw.
    ///
    /// The out-of-plane strain is solved once, and one evaluation of the solid at it gives the
    /// stress and the state that commit writes.
    ///
    /// \param in   strain (ε_xx, ε_yy, γ_xy) [-] and committed history
    /// \param out  stress [MPa], history after the increment and, when requested, the condensed
    ///             tangent of the selected mode [MPa]
    /// \return  LawStatus::no_solution when the plastic return of the solid did not converge; the
    ///          outputs then hold its last iterate, with the condensed secant matrix as tangent
    /// \throws fall_n::DomainError when no out-of-plane strain makes σ_zz vanish
    LawStatus respond(const LawInput<KoBathePlaneStress>& in,
                      LawOutput<KoBathePlaneStress>& out) const
    {
        const Eigen::Vector3d eps = in.strain.components();
        out.variables.eps_zz = normal_strain(eps, in.variables);
        const auto strain_3d = solid_strain(eps, out.variables.eps_zz);
        const auto result = solid_.evaluate(strain_3d.components(), in.variables.solid);
        out.variables.solid = result.next_state;
        out.stress.set_components(
            Eigen::Vector3d{result.stress[0], result.stress[1], result.stress[5]});
        if (!result.converged) {
            if (out.tangent != nullptr) {
                *out.tangent = condense(solid_.secant_tangent(result, in.variables.solid));
            }
            return LawStatus::no_solution;
        }
        if (out.tangent != nullptr) {
            *out.tangent = condensed_tangent(strain_3d, in.variables);
        }
        return LawStatus::solved;
    }

    /// Stress at a trial strain from an explicit state; the state is not modified.
    ///
    /// \param strain Total strain ε [-].
    /// \param alpha  History at the start of the step.
    /// \return σ [F/L²] in MPa.
    /// \throws fall_n::DomainError when the plastic return or the condensation did not
    ///         converge.
    [[nodiscard]] stress_type stress(const strain_type& strain, const state_type& alpha) const
    {
        const Eigen::Vector3d eps = strain.components();
        const auto solid = solid_.stress(solid_strain(eps, normal_strain(eps, alpha)), alpha.solid);
        stress_type stress;
        stress.set_components(Eigen::Vector3d{solid[0], solid[1], solid[5]});
        return stress;
    }

    /// Condensed tangent at a trial strain from an explicit state.
    ///
    /// In the finite-difference modes (Tangent::forward_fd, central_fd and central_fallback) the
    /// differences of the 3D stress are condensed before they are symmetrized, so the result
    /// approximates the symmetric part of the derivative of the plane stress. Condensing the
    /// symmetric part of the 3D differences instead would not, because the 3D derivative is not
    /// symmetric while the point flows. When an entry of the central differences is not finite,
    /// the mode condenses the tangent of the 3D trial evaluation.
    ///
    /// \param strain Total strain ε [-].
    /// \param alpha  History at the start of the step.
    /// \return D_pp − D_pz·D_zp/D_zz [F/L²] in MPa, with D the tangent of the 3D law, and its
    ///         symmetric part in the finite-difference modes.
    /// \throws fall_n::DomainError when the plastic return or the condensation did not
    ///         converge.
    [[nodiscard]] tangent_type tangent(const strain_type& strain, const state_type& alpha) const
    {
        const Eigen::Vector3d eps = strain.components();
        return condensed_tangent(solid_strain(eps, normal_strain(eps, alpha)), alpha);
    }

    /// Advances an explicit state to an accepted strain.
    ///
    /// \param alpha  History, replaced by the history at `strain`.
    /// \param strain Accepted total strain ε [-].
    /// \throws fall_n::DomainError when the condensation did not converge.
    void commit(state_type& alpha, const strain_type& strain) const
    {
        const Eigen::Vector3d eps = strain.components();
        alpha.eps_zz = normal_strain(eps, alpha);
        solid_.commit(alpha.solid, solid_strain(eps, alpha.eps_zz));
    }

    /// Stress at a trial strain from the owned state.
    ///
    /// \param strain Total strain ε [-].
    /// \return σ [F/L²] in MPa.
    /// \throws fall_n::DomainError as stress(strain, alpha).
    [[nodiscard]] stress_type stress(const strain_type& strain) const
    {
        return stress(strain, state_);
    }

    /// Condensed tangent at a trial strain from the owned state.
    ///
    /// \param strain Total strain ε [-].
    /// \return D [F/L²] in MPa.
    /// \throws fall_n::DomainError as tangent(strain, alpha).
    [[nodiscard]] tangent_type tangent(const strain_type& strain) const
    {
        return tangent(strain, state_);
    }

    /// Advances the owned state to an accepted strain.
    ///
    /// \param strain Accepted total strain ε [-].
    /// \throws fall_n::DomainError when the condensation did not converge.
    void commit(const strain_type& strain) { commit(state_, strain); }

    /// Owned state, as the last commit(strain) left it.
    [[nodiscard]] const state_type& state() const { return state_; }

    /// Selects the tangent of the 3D law that tangent() condenses.
    ///
    /// \param mode Tangent mode.
    void set_tangent_mode(Tangent mode) noexcept { solid_.set_tangent_mode(mode); }

    /// 3D law that the plane-stress law condenses.
    [[nodiscard]] const KoBathe3D& solid() const noexcept { return solid_; }

    /// Coefficients fitted from f'c.
    [[nodiscard]] const KoBatheParameters& parameters() const noexcept
    {
        return solid_.parameters();
    }

    /// f'c, compressive strength [F/L²] in MPa.
    [[nodiscard]] double compressive_strength() const noexcept
    {
        return solid_.compressive_strength();
    }

    /// Initial Young's modulus E [F/L²] in MPa.
    [[nodiscard]] double young_modulus() const noexcept { return solid_.young_modulus(); }

    /// Initial Poisson's ratio ν [-].
    [[nodiscard]] double poisson_ratio() const noexcept { return solid_.poisson_ratio(); }

    /// Law with the given coefficients and options of the 3D law, and a virgin state.
    ///
    /// \param params   Coefficients, usually KoBatheParameters({.fc_MPa = …}).
    /// \param options  Options of the 3D law that the plane law condenses;
    ///                 KoBathe3DOptions::paper(), the retention factors of the source, by default.
    explicit KoBathePlaneStress(KoBatheParameters params,
                                KoBathe3DOptions options = KoBathe3DOptions::paper())
        : solid_(std::move(params), options)
    {
    }

    /// Law from f'c alone, with the default t_p, G_f and l_b of KoBatheSpec.
    ///
    /// \param fc_MPa f'c, compressive strength, positive [F/L²] in MPa.
    explicit KoBathePlaneStress(double fc_MPa)
        : KoBathePlaneStress(KoBatheParameters({.fc_MPa = fc_MPa}))
    {
    }

    /// Prints f'c, the elastic constants, t_p with f_t and the crack count of the owned state.
    ///
    /// \param os Stream to write to.
    /// \param m  Law to describe.
    /// \return `os`.
    friend std::ostream& operator<<(std::ostream& os, const KoBathePlaneStress& m)
    {
        const auto& p = m.parameters();
        os << "KoBathePlaneStress(f'c = " << p.fc << " MPa)\n"
           << "  Ke = " << p.Ke << " MPa,  Ge = " << p.Ge << " MPa\n"
           << "  E  = " << p.E << " MPa,  ν  = " << p.nu << "\n"
           << "  tp = " << p.tp << "  (ft = " << p.tp * p.fc << " MPa)\n"
           << "  Cracks: " << m.state_.solid.num_cracks << "\n";
        return os;
    }
};

static_assert(Law<KoBathePlaneStress>, "KoBathePlaneStress must satisfy Law");
static_assert(InelasticLaw<KoBathePlaneStress>, "KoBathePlaneStress must satisfy InelasticLaw");
static_assert(DrivenLaw<KoBathePlaneStress>, "KoBathePlaneStress must satisfy DrivenLaw");
static_assert(ConstitutiveLaw<KoBathePlaneStress>,
              "KoBathePlaneStress must satisfy ConstitutiveLaw");

} // namespace fall_n::mat
