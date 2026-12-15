#ifndef FALL_N_COMPONENTWISE_KENT_PARK_CONCRETE_3D_HH
#define FALL_N_COMPONENTWISE_KENT_PARK_CONCRETE_3D_HH

/// \file
/// Diagnostic 3D concrete law ComponentwiseKentParkConcrete3D and its state: the uniaxial law
/// fall_n::mat::KentPark applied independently to each normal strain component, with elastic
/// shear [KentPark1971_FlexuralMembersConfinedConcrete]. A continuum model with this law and a
/// fiber section with KentPark share the concrete backbone, so a difference between them comes
/// from kinematics, discretization, boundary conditions or the transfer to embedded steel.

#include "../../ConstitutiveRelation.hh"
#include "../../ConstitutiveState.hh"
#include "../../MaterialPolicy.hh"
#include "../../MaterialBranch.hh"
#include "../../InternalFieldSnapshot.hh"
#include "../../DeformationLaw.hh"
#include "KentParkConcrete.hh"

#include <algorithm>
#include <array>
#include <cmath>

#include <Eigen/Dense>

/// Committed history of one ComponentwiseKentParkConcrete3D material point.
///
/// Each normal component keeps its own KentParkState. The crack fields describe smeared cracks
/// normal to the coordinate axes, for output only: an axis is cracked once its uniaxial history
/// has reached the cracking strain. crack_strain, crack_strain_max and crack_closed are indexed
/// by axis (x, y, z), while crack_normals lists the cracked axes first, in that order.
struct ComponentwiseKentParkConcrete3DState {
    /// Voigt vector of six components.
    using Vec6 = Eigen::Matrix<double, 6, 1>;

    /// Uniaxial histories of the normal components xx, yy and zz.
    std::array<KentParkState, 3> normal_states{};
    /// Strain of the last commit, [ε_xx, ε_yy, ε_zz, γ_yz, γ_xz, γ_xy] with engineering shear [-].
    Vec6 eps_committed = Vec6::Zero();
    /// Stress of the last commit, [σ_xx, σ_yy, σ_zz, σ_yz, σ_xz, σ_xy] [F/L²].
    Vec6 sigma_committed = Vec6::Zero();

    /// Number of cracked axes, 0 to 3.
    int num_cracks{0};
    /// Unit crack normals: the first num_cracks entries are the cracked axes in the order x, y,
    /// z; the others keep their last values.
    std::array<Eigen::Vector3d, 3> crack_normals{
        Eigen::Vector3d::UnitX(),
        Eigen::Vector3d::UnitY(),
        Eigen::Vector3d::UnitZ()};
    /// Tensile strain past cracking per axis, max(ε_t,max − ε_cr, 0) [-]. It is computed from
    /// the largest committed tensile strain, so it does not decrease when the crack closes.
    std::array<double, 3> crack_strain{0.0, 0.0, 0.0};
    /// Running maximum of crack_strain per axis [-].
    std::array<double, 3> crack_strain_max{0.0, 0.0, 0.0};
    /// Per axis: cracked and the committed normal strain of the axis is ≤ 0.
    std::array<bool, 3> crack_closed{false, false, false};

    /// Meaning of max_principal and max_shear: peaks of the principal stresses.
    static constexpr fall_n::mat::PeakMeasure fracture_history_measure =
        fall_n::mat::PeakMeasure::principal_peak;
    /// Largest tensile principal stress max(σ₁, 0) reached at a commit [F/L²].
    double max_principal{0.0};
    /// Largest Tresca radius (σ₁ − σ₃)/2 reached at a commit [F/L²].
    double max_shear{0.0};

    /// Damage indicator for output, the fraction of cracked axes num_cracks/3 [-].
    [[nodiscard]] double d() const noexcept
    {
        return static_cast<double>(num_cracks) / 3.0;
    }
};

namespace fall_n::mat {

/// Writes the damage indicator, the smeared cracks and the stress peaks into an output snapshot.
///
/// \param s    committed state of one material point
/// \param out  snapshot that receives damage, the crack fields and the fracture history
inline void fields(const ComponentwiseKentParkConcrete3DState& s, FieldSnapshot& out)
{
    out.damage = s.d();
    set_cracks(out, s);
    set_fracture_history(out, s.max_principal, s.max_shear, s.fracture_history_measure);
}
static_assert(FieldSource<ComponentwiseKentParkConcrete3DState>);

}  // namespace fall_n::mat

/// Diagnostic 3D concrete: uniaxial Kent–Park on each normal strain component, elastic shear.
///
/// σ_ii = σ_KP(ε_ii) with the history of component i, for i = x, y, z, without Poisson coupling
/// between normal components, and τ = G γ for the three engineering shear strains, with
/// G = E_c/(2(1 + ν)) and E_c the initial modulus of the uniaxial law. The stress reproduces the
/// uniaxial law exactly on each axis.
///
/// The tangent is diagonal. Each normal entry is the uniaxial tangent when it is at least
/// 10⁻⁶ E_c; otherwise the secant σ_ii/ε_ii when that is at least 10⁻⁶ E_c; otherwise 10⁻⁶ E_c.
/// On softening branches it is therefore not the derivative of the stress, and a Newton solver
/// iterates as a modified Newton method toward the same stress with a positive definite tangent.
class ComponentwiseKentParkConcrete3D {
public:
    /// Three-dimensional constitutive space of the law.
    using space_type = fall_n::mat::Solid3D;
    /// Small strain ε in engineering Voigt form [ε_xx, ε_yy, ε_zz, γ_yz, γ_xz, γ_xy] [-].
    using strain_type = typename space_type::strain_type;
    /// Stress σ in Voigt form [σ_xx, σ_yy, σ_zz, σ_yz, σ_xz, σ_xy] [F/L²].
    using stress_type = typename space_type::stress_type;
    /// 6×6 material tangent D [F/L²].
    using tangent_type = fall_n::mat::TangentMatrix<strain_type, stress_type>;
    /// Committed history of one material point.
    using state_type = ComponentwiseKentParkConcrete3DState;

    /// Alias of strain_type.
    using StrainT = strain_type;
    /// Alias of stress_type.
    using StressT = stress_type;
    /// Storage of the last committed strain at a material point that holds this law.
    using storage_type = CommittedConstitutiveState<strain_type>;
    /// Alias of storage_type.
    using MaterialStateT = storage_type;
    /// Alias of storage_type::StateVariableT, the stored strain type, equal to strain_type.
    using StateVariableT = typename storage_type::StateVariableT;

    /// Spatial dimension, three.
    static constexpr std::size_t dim = strain_type::dim;
    /// Number of Voigt components, six.
    static constexpr std::size_t num_components = strain_type::num_components;

private:
    /// Voigt vector of six components.
    using Vec6 = Eigen::Matrix<double, 6, 1>;
    /// 3×3 tensor.
    using Mat3 = Eigen::Matrix3d;

    /// Uniaxial law applied to each normal component.
    fall_n::mat::KentPark normal_law_{};
    /// Elastic shear modulus G [F/L²]; the default is E_c = 30000 MPa with ν = 0.2.
    double G_{12500.0};
    /// Lower bound of each normal tangent entry as a fraction of E_c [-].
    double tangent_floor_ratio_{1.0e-6};

    /// Uniaxial strain object that holds a scalar strain ε [-].
    [[nodiscard]] static fall_n::mat::Strain<1> uniaxial_strain(double eps) noexcept
    {
        fall_n::mat::Strain<1> out;
        out.set_components(eps);
        return out;
    }

    /// Uniaxial stress of one normal component at strain ε from its history [F/L²].
    [[nodiscard]] double normal_stress(
        double eps,
        const KentParkState& state) const
    {
        return normal_law_.stress(uniaxial_strain(eps), state)
            .components();
    }

    /// Positive normal tangent entry: the uniaxial tangent, else the secant, else the floor [F/L²].
    ///
    /// \param eps    normal strain of the component [-]
    /// \param state  committed history of the component
    /// \return       an entry ≥ 10⁻⁶ E_c; the secant is tried only for |ε| > 1e-14
    [[nodiscard]] double normal_tangent(
        double eps,
        const KentParkState& state) const
    {
        const double exact =
            normal_law_.tangent(uniaxial_strain(eps), state)(0, 0);
        const double floor =
            tangent_floor_ratio_ * normal_law_.initial_modulus();
        if (std::isfinite(exact) && exact >= floor) {
            return exact;
        }

        if (std::abs(eps) > 1.0e-14) {
            const double secant = normal_stress(eps, state) / eps;
            if (std::isfinite(secant) && secant >= floor) {
                return secant;
            }
        }
        return floor;
    }

    /// Voigt stress at a trial strain from a committed state [F/L²].
    [[nodiscard]] Vec6 stress_components(
        const strain_type& strain,
        const state_type& alpha) const
    {
        Vec6 stress = Vec6::Zero();
        for (int i = 0; i < 3; ++i) {
            stress(i) = normal_stress(strain[i], alpha.normal_states[i]);
        }
        stress(3) = G_ * strain[3];
        stress(4) = G_ * strain[4];
        stress(5) = G_ * strain[5];
        return stress;
    }

    /// Symmetric stress tensor from a Voigt stress; the shear entries are copied without factors.
    [[nodiscard]] static Mat3 stress_tensor_from_voigt(
        const Vec6& stress) noexcept
    {
        Mat3 sig = Mat3::Zero();
        sig(0, 0) = stress(0);
        sig(1, 1) = stress(1);
        sig(2, 2) = stress(2);
        sig(1, 2) = sig(2, 1) = stress(3);
        sig(0, 2) = sig(2, 0) = stress(4);
        sig(0, 1) = sig(1, 0) = stress(5);
        return sig;
    }

    /// Updates the crack fields and the stress peaks of a state whose uniaxial histories advanced.
    ///
    /// \param next    state after the uniaxial commits, updated in place
    /// \param stress  Voigt stress at the converged strain [F/L²]
    void update_crack_diagnostics(
        state_type& next,
        const Vec6& stress) const
    {
        next.num_cracks = 0;
        const std::array<Eigen::Vector3d, 3> axes{
            Eigen::Vector3d::UnitX(),
            Eigen::Vector3d::UnitY(),
            Eigen::Vector3d::UnitZ()};

        for (int i = 0; i < 3; ++i) {
            const auto& st = next.normal_states[i];
            const double opening =
                std::max(st.eps_t_max - normal_law_.cracking_strain(),
                         0.0);
            next.crack_strain[i] = opening;
            next.crack_strain_max[i] =
                std::max(next.crack_strain_max[i], opening);
            next.crack_closed[i] = st.cracked && st.eps_committed <= 0.0;
            if (st.cracked && next.num_cracks < 3) {
                next.crack_normals[next.num_cracks] = axes[i];
                ++next.num_cracks;
            }
        }

        // Eigenvalues in ascending order: principal(2) = σ₁, principal(0) = σ₃.
        Eigen::SelfAdjointEigenSolver<Mat3> stress_solver{
            stress_tensor_from_voigt(stress)};
        const auto principal = stress_solver.eigenvalues();
        const double sigma_o = std::max(principal(2), 0.0);
        const double tau_o =
            0.5 * std::max(principal(2) - principal(0), 0.0);
        next.max_principal = std::max(next.max_principal, sigma_o);
        next.max_shear = std::max(next.max_shear, tau_o);
    }

public:
    /// Law with a zero-strength uniaxial law; assign a constructed law before evaluating.
    ComponentwiseKentParkConcrete3D() = default;

    /// Unconfined concrete on each normal component.
    ///
    /// \param fpc_mpa             peak compressive strength f'c > 0, in MPa [F/L²]
    /// \param tension             tension branch of the uniaxial law
    /// \param poisson_like_ratio  ν that sets G only, clamped to [−0.99, 0.49] [-]
    ComponentwiseKentParkConcrete3D(
        double fpc_mpa,
        fall_n::mat::KentParkParameters tension,
        double poisson_like_ratio)
        : normal_law_{fpc_mpa, tension}
    {
        const double bounded_poisson =
            std::clamp(poisson_like_ratio, -0.99, 0.49);
        G_ =
            normal_law_.initial_modulus() /
            (2.0 * (1.0 + bounded_poisson));
    }

    /// Confined concrete on each normal component.
    ///
    /// \param fpc_mpa             peak compressive strength f'c > 0 of the unconfined concrete,
    ///                            in MPa [F/L²]
    /// \param tension             tension branch of the uniaxial law
    /// \param rho_s               volume of transverse reinforcement over volume of the core [-]
    /// \param fyh                 yield stress of the transverse reinforcement [F/L²]
    /// \param h_prime             width h' of the confined core [L]
    /// \param sh                  spacing s_h of the hoops [L]
    /// \param poisson_like_ratio  ν that sets G only, clamped to [−0.99, 0.49] [-]
    ComponentwiseKentParkConcrete3D(
        double fpc_mpa,
        fall_n::mat::KentParkParameters tension,
        double rho_s,
        double fyh,
        double h_prime,
        double sh,
        double poisson_like_ratio)
        : normal_law_{fpc_mpa, tension, rho_s, fyh, h_prime, sh}
    {
        const double bounded_poisson =
            std::clamp(poisson_like_ratio, -0.99, 0.49);
        G_ =
            normal_law_.initial_modulus() /
            (2.0 * (1.0 + bounded_poisson));
    }

    /// Uniaxial law applied to each normal component.
    [[nodiscard]] const fall_n::mat::KentPark& normal_law() const noexcept
    {
        return normal_law_;
    }

    /// Elastic shear modulus G [F/L²], in MPa when f'c is in MPa.
    [[nodiscard]] double shear_modulus_mpa() const noexcept
    {
        return G_;
    }

    /// Stress at a trial strain from a committed state, which is not changed.
    ///
    /// \param strain  trial strain ε [-]
    /// \param alpha   committed history
    /// \return        stress σ [F/L²]
    [[nodiscard]] stress_type stress(
        const strain_type& strain,
        const state_type& alpha) const
    {
        stress_type stress;
        stress.set_components(stress_components(strain, alpha));
        return stress;
    }

    /// Diagonal positive tangent at a trial strain from a committed state (see the class).
    ///
    /// \param strain  trial strain ε [-]
    /// \param alpha   committed history
    /// \return        tangent D [F/L²]
    [[nodiscard]] tangent_type tangent(
        const strain_type& strain,
        const state_type& alpha) const
    {
        tangent_type C = tangent_type::Zero();
        for (int i = 0; i < 3; ++i) {
            C(i, i) = normal_tangent(strain[i], alpha.normal_states[i]);
        }
        C(3, 3) = G_;
        C(4, 4) = G_;
        C(5, 5) = G_;
        return C;
    }

    /// Advances a committed state to a converged strain.
    ///
    /// Each normal component commits its own strain; the crack fields and the stress peaks are
    /// then updated from the stress at the converged strain.
    ///
    /// \param alpha   committed history, updated in place
    /// \param strain  converged strain ε [-]
    void commit(state_type& alpha, const strain_type& strain) const
    {
        auto next = alpha;
        const Vec6 stress = stress_components(strain, alpha);
        for (int i = 0; i < 3; ++i) {
            normal_law_.commit(next.normal_states[i],
                               uniaxial_strain(strain[i]));
        }
        next.eps_committed = strain.components();
        next.sigma_committed = stress;
        update_crack_diagnostics(next, stress);
        alpha = next;
    }

    /// Stress at the active strain of the kinematic measures, read as the small strain ε.
    ///
    /// \param kin    kinematic measures of the integration point
    /// \param alpha  committed history
    /// \return       stress σ [F/L²]
    [[nodiscard]] stress_type stress(
        const fall_n::kin::Measures<3>& kin,
        const state_type& alpha) const
    {
        return stress(
            fall_n::mat::make_strain<strain_type>(kin),
            alpha);
    }

    /// Tangent at the active strain of the kinematic measures, read as the small strain ε.
    ///
    /// \param kin    kinematic measures of the integration point
    /// \param alpha  committed history
    /// \return       tangent D [F/L²]
    [[nodiscard]] tangent_type tangent(
        const fall_n::kin::Measures<3>& kin,
        const state_type& alpha) const
    {
        return tangent(
            fall_n::mat::make_strain<strain_type>(kin),
            alpha);
    }

    /// Advances a committed state to the active strain of the kinematic measures.
    ///
    /// \param alpha  committed history, updated in place
    /// \param kin    kinematic measures at convergence
    void commit(
        state_type& alpha,
        const fall_n::kin::Measures<3>& kin) const
    {
        commit(alpha, fall_n::mat::make_strain<strain_type>(kin));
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
    /// \return        tangent D [F/L²]
    [[nodiscard]] tangent_type tangent(const strain_type& strain) const
    {
        return tangent(strain, state_);
    }

    /// Advances the law's own committed state to a converged strain.
    ///
    /// \param strain  converged strain ε [-]
    void commit(const strain_type& strain)
    {
        commit(state_, strain);
    }

    /// The law's own committed state.
    [[nodiscard]] const state_type& state() const
    {
        return state_;
    }

    /// Replaces the law's own committed state, for example with a state built by another model.
    ///
    /// \param state  committed state to copy
    void set_state(const state_type& state)
    {
        state_ = state;
    }

private:
    /// Committed state read by the overloads that take no state argument.
    state_type state_{};
};

static_assert(
    fall_n::mat::Law<ComponentwiseKentParkConcrete3D>,
    "ComponentwiseKentParkConcrete3D must satisfy ConstitutiveRelation");

static_assert(
    fall_n::mat::InelasticLaw<ComponentwiseKentParkConcrete3D>,
    "ComponentwiseKentParkConcrete3D must satisfy InelasticConstitutiveRelation");

static_assert(
    fall_n::mat::DrivenLaw<ComponentwiseKentParkConcrete3D>,
    "ComponentwiseKentParkConcrete3D must support external state");

#endif // FALL_N_COMPONENTWISE_KENT_PARK_CONCRETE_3D_HH
