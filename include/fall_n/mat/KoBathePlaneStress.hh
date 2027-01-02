// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Ko–Bathe concrete in plane stress [Ko-Bathe2026_NewConcreteMaterialModel]: the 3D law
/// mat::KoBathe3D with the strain normal to the plane condensed out, as the source prescribes for
/// plane stress. Provides the history KoBatheVariables and the law mat::KoBathePlaneStress. Stresses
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
#include <fall_n/mat/ConjugatePair.hh>
#include <fall_n/mat/BandLength.hh>
#include <fall_n/Error.hh>

namespace fall_n::mat {

/// History variables of the plane-stress Ko–Bathe law, mat::KoBathePlaneStress.
struct KoBatheVariables {
    /// History of the 3D law, whose third axis is normal to the plane.
    KoBatheVariables3D solid{};
    /// ε_zz that left σ_zz = 0 at the last commit [-].
    double eps_zz{0.0};

    /// Lists the fields, for the bytes of a checkpoint. See mat::Archivable.
    ///
    /// \param visit  callable that takes every field
    template <class Visitor>
    void each_variable(Visitor&& visit)
    {
        visit(solid, eps_zz);
    }

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const KoBatheVariables&) const = default;
};

/// Writes the fields of a plane-stress Ko–Bathe state into a field snapshot, as those of its 3D
/// history.
///
/// \param s   State to export.
/// \param out Snapshot that receives the fields.
inline void fields(const KoBatheVariables& s, FieldSnapshot& out)
{
    fields(s.solid, out);
}
static_assert(FieldSource<KoBatheVariables>);

/// Ko–Bathe plastic-fracturing concrete law in plane stress.
///
/// Evaluates KoBathe3D at (ε_xx, ε_yy, ε_zz, 0, 0, γ_xy), where ε_zz solves σ_zz = 0, and returns
/// the in-plane stress and the condensed tangent D_pp − D_pz·D_zp/D_zz. In the finite-difference
/// modes (Tangent::forward_fd, central_fd and central_fallback), D is the difference of the 3D
/// stress before symmetrization, and the condensed tangent is symmetrized. The options default to KoBathe3DOptions::paper(), the
/// retention factors of the source. Strains and stresses are Voigt vectors (ε_xx, ε_yy, γ_xy)
/// and (σ_xx, σ_yy, τ_xy), stresses in MPa. The history is the one of the 3D law and the
/// out-of-plane strain ε_zz of the last accepted step.
class KoBathePlaneStress {

public:
    using space_type = Plane2D;                       ///< Plane-stress constitutive space.
    using strain_type = Strain<3>;                    ///< Strain (ε_xx, ε_yy, γ_xy) [-].
    using stress_type = Stress<3>;                    ///< Stress (σ_xx, σ_yy, τ_xy) [F/L²].
    using tangent_type = Eigen::Matrix<double, 3, 3>; ///< D = ∂σ/∂ε [F/L²].
    using variables_type = KoBatheVariables;          ///< Internal variables, the history.
    /// What the law reads from the host of a point: the band length l_b of its cracks [L] in mm.
    using host_context_type = BandLength;

    static constexpr std::size_t num_components = 3; ///< Voigt components [-].
    static constexpr std::size_t dim = 2;            ///< Spatial dimension [-].

private:
    /// 3D law. The history of the point is in KoBatheVariables.
    KoBathe3D solid_;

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
    /// \param lb    l_b, band length of the point [L] in mm.
    /// \return ε_zz [-].
    /// \throws fall_n::DomainError when no ε_zz with σ_zz = 0 was found, or when the 3D law
    ///         refuses a trial state.
    [[nodiscard]] double
    normal_strain(const Eigen::Vector3d& eps, const KoBatheVariables& state, double lb) const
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
            const double sigma_zz =
                solid_.evaluate_trial_(strain.components(), state.solid, lb).stress[2];
            if (std::abs(sigma_zz) <= atol) {
                return x;
            }
            (sigma_zz < 0.0 ? lo : hi) = x;
            const double slope = solid_.tangent_at(strain.components(), state.solid, lb)(2, 2);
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
    /// \param lb         l_b, band length of the point [L] in mm
    /// \throws fall_n::DomainError when the plastic return of the solid did not converge
    [[nodiscard]] tangent_type
    condensed_tangent(const Strain<6>& strain_3d, const KoBatheVariables& alpha, double lb) const
    {
        const Tangent mode = solid_.tangent_mode();
        if (mode == Tangent::forward_fd) {
            const tangent_type C =
                condense(solid_.forward_fd_columns(strain_3d.components(), alpha.solid, lb));
            return 0.5 * (C + C.transpose());
        }
        if (mode == Tangent::central_fd || mode == Tangent::central_fallback) {
            if (const auto D = solid_.central_fd_columns(strain_3d.components(), alpha.solid,
                                                         mode == Tangent::central_fallback, lb)) {
                const tangent_type C = condense(*D);
                return 0.5 * (C + C.transpose());
            }
        }
        return condense(solid_.tangent_at(strain_3d.components(), alpha.solid, lb));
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
        const double lb = in.host_context.value;
        const Eigen::Vector3d eps = in.strain.components();
        out.variables.eps_zz = normal_strain(eps, in.variables, lb);
        const auto strain_3d = solid_strain(eps, out.variables.eps_zz);
        const auto result = solid_.evaluate(strain_3d.components(), in.variables.solid, lb);
        out.variables.solid = result.next_variables;
        out.stress.set_components(
            Eigen::Vector3d{result.stress[0], result.stress[1], result.stress[5]});
        if (!result.converged) {
            if (out.tangent != nullptr) {
                *out.tangent = condense(solid_.secant_tangent(result, in.variables.solid));
            }
            return LawStatus::no_solution;
        }
        if (out.tangent != nullptr) {
            *out.tangent = condensed_tangent(strain_3d, in.variables, lb);
        }
        return LawStatus::solved;
    }

    /// 3D law that the plane-stress law condenses.
    [[nodiscard]] const KoBathe3D& solid() const noexcept { return solid_; }

    /// Host context of a point without a source: the band length l_b of the parameters [L] in mm.
    [[nodiscard]] BandLength neutral_host_context() const noexcept
    {
        return solid_.neutral_host_context();
    }

    /// Coefficients fitted from f'c.
    [[nodiscard]] const KoBatheParameters& parameters() const noexcept
    {
        return solid_.parameters();
    }

    /// Options of the 3D law that the plane law condenses, as stored.
    [[nodiscard]] const KoBathe3DOptions& options() const noexcept { return solid_.options(); }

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
    /// \param options  Options of the 3D law that the plane law condenses, with the tangent
    ///                 that it gives; KoBathe3DOptions::paper(), the retention factors of the
    ///                 source, by default. A caller that changes one option starts from
    ///                 paper() to keep those factors.
    explicit KoBathePlaneStress(KoBatheParameters params,
                                KoBathe3DOptions options = KoBathe3DOptions::paper())
        : solid_(std::move(params), options)
    {
    }

    /// Law from f'c, with the default t_p, G_f and l_b of KoBatheSpec.
    ///
    /// \param fc_MPa   f'c, compressive strength, positive [F/L²] in MPa.
    /// \param options  Options of the 3D law that the plane law condenses, with the tangent
    ///                 that it gives; KoBathe3DOptions::paper() by default.
    explicit KoBathePlaneStress(double fc_MPa, KoBathe3DOptions options = KoBathe3DOptions::paper())
        : KoBathePlaneStress(KoBatheParameters({.fc_MPa = fc_MPa}), options)
    {
    }

    /// Prints f'c, the elastic constants and t_p with f_t.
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
           << "  tp = " << p.tp << "  (ft = " << p.tp * p.fc << " MPa)\n";
        return os;
    }
};

static_assert(ConstitutiveLaw<KoBathePlaneStress>,
              "KoBathePlaneStress must satisfy ConstitutiveLaw");

} // namespace fall_n::mat
