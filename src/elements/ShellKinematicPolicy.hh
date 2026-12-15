#ifndef FALL_N_SHELL_KINEMATIC_POLICY_HH
#define FALL_N_SHELL_KINEMATIC_POLICY_HH

/// \file
/// Kinematic formulations of the flat shell element MITCShellElement: the concept
/// kin::shell::Formulation, the small-rotation formulation kin::shell::SmallRotation, the
/// corotational implementation kin::shell::detail::Corotational, the public tag
/// kin::shell::Corotational (not available in fall_n 0.1, known limitation T2) and the traits that
/// register them for the shell family. The corotational split of the element motion follows, in
/// outline, Felippa and Haugen (2005) and Battini and Pacoste (2006).

#include <cstddef>
#include <cmath>
#include <concepts>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include "../continuum/FormulationScopeAudit.hh"
#include <fall_n/mesh/Cell.hh>
#include "MITCShellPolicy.hh"

namespace fall_n::kin::shell {

/// Shell kinematic formulation: the two compile-time flags that MITCShellElement reads.
///
/// P::is_linear (bool) selects the code path of the element. When it is true the frame stays at
/// the reference configuration and the local DOFs are T·u. When it is false the element rebuilds
/// the frame with P::update_frame, extracts the local DOFs with the five-argument
/// P::extract_local_dofs and adds P::tension_stiffness to its tangent. P::has_geometric_stiffness
/// (bool) declares whether the formulation contributes a geometric stiffness; the element does
/// not read it. The concept checks only the two flags, not the members make_axes, update_frame,
/// extract_local_dofs and tension_stiffness that the element calls.
///
/// \tparam P  formulation type with the static constexpr flags is_linear and
///            has_geometric_stiffness
template <typename P>
concept Formulation = requires {
    { P::is_linear }   -> std::convertible_to<bool>;
    { P::has_geometric_stiffness } -> std::convertible_to<bool>;
};


/// Small-rotation shell formulation: the element frame stays at the reference configuration.
///
/// The local DOFs are the global DOFs rotated into the reference frame, u_loc = T·u, with no
/// removal of rigid-body motion, and no geometric stiffness enters the tangent. The formulation
/// holds for small displacements and small rotations. It is the default of MITCShellElement.
struct SmallRotation {

    /// True: the frame is fixed and the local DOFs are T·u.
    static constexpr bool is_linear   = true;
    /// False: no geometric stiffness is added to the tangent.
    static constexpr bool has_geometric_stiffness = false;

    /// Element frame R at the center ξ = η = 0 of the reference configuration.
    ///
    /// With the tangents g_ξ = ∂x/∂ξ and g_η = ∂x/∂η, the columns of J at the center, the axes
    /// are e₁ = g_ξ/‖g_ξ‖, e₃ = (g_ξ × g_η)/‖g_ξ × g_η‖ and e₂ = e₃ × e₁. The normal e₃ follows the
    /// orientation of the node numbering, not an inside or outside convention.
    ///
    /// \param geometry  surface cell of the element (tdim 2 in 3D). Non-owning, not null
    ///                  (not checked)
    /// \return R with rows e₁, e₂, e₃ in global components [-], so that v_loc = R·v
    /// \pre  g_ξ and g_η are not parallel at the center (not checked; otherwise e₂ = e₃ = 0)
    static Eigen::Matrix3d make_axes(
        fall_n::mesh::Cell<3>* geometry)
    {
        const std::array<double, 2> center = {0.0, 0.0};
        auto J = geometry->jacobian(center); // 3×2

        Eigen::Vector3d e1 = J.col(0).normalized();
        Eigen::Vector3d e3 = J.col(0).cross(J.col(1)).normalized();
        Eigen::Vector3d e2 = e3.cross(e1);

        Eigen::Matrix3d R;
        R.row(0) = e1.transpose();
        R.row(1) = e2.transpose();
        R.row(2) = e3.transpose();
        return R;
    }

    /// Returns the reference frame unchanged, since this frame does not follow the motion.
    ///
    /// MITCShellElement calls update_frame only when is_linear is false, so it does not call
    /// this member.
    ///
    /// \param R_ref     reference frame from make_axes, rows e₁, e₂, e₃ [-]
    /// \param geometry  unused
    /// \param u_global  unused
    /// \return R_ref
    static Eigen::Matrix3d update_frame(
        const Eigen::Matrix3d& R_ref,
        [[maybe_unused]] fall_n::mesh::Cell<3>* geometry,
        [[maybe_unused]] const Eigen::VectorXd& u_global)
    {
        return R_ref;
    }

    /// Local DOFs u_loc = T·u, every nodal translation and rotation rotated into the frame.
    ///
    /// \tparam TotalDofs  number of element DOFs, 6 per node
    /// \param u_global  element DOFs in global components, per node (u₁, u₂, u₃, θ₁, θ₂, θ₃),
    ///                  translations [L] and rotations [rad]
    /// \param T         block-diagonal transformation with R on every 3×3 block [-]
    /// \return T·u_global, the same DOFs in the element frame
    template <int TotalDofs>
    static Eigen::Vector<double, TotalDofs> extract_local_dofs(
        const Eigen::Vector<double, TotalDofs>& u_global,
        const Eigen::Matrix<double, TotalDofs, TotalDofs>& T)
    {
        return T * u_global;
    }
};

static_assert(Formulation<SmallRotation>);


/// Implementation details of the shell formulations.
namespace detail {

/// Corotational formulation of flat shell elements, the implementation behind the public tag
/// kin::shell::Corotational, which fall_n 0.1 does not offer (known limitation T2).
///
/// The element motion is split into a rigid motion of a frame and a deformation measured in that
/// frame, after Felippa and Haugen (2005) in outline:
///  1. make_axes builds the reference frame R₀ as SmallRotation does.
///  2. update_frame rebuilds the frame R_n at the element center from the deformed tangents, by
///     Gram–Schmidt.
///  3. extract_local_dofs takes the nodal positions relative to the centroid in R_n and in R₀ as
///     the deformational translations, and rotates the nodal rotations into R_n.
///  4. tension_stiffness adds a heuristic stiffness on the transverse translations.
/// Deviation from Felippa and Haugen (2005): the tangent does not contain their consistent
/// geometric stiffness, which follows from the variation of the frame and of the projector that
/// removes the rigid motion. tension_stiffness takes its place. The nodal rotations are
/// corrected only for the rotation of the frame about its normal.
struct Corotational {

    /// False: the element rebuilds the frame and removes the rigid motion at every evaluation.
    static constexpr bool is_linear   = false;
    /// True: declares the stiffness of tension_stiffness, which the element adds to its tangent.
    static constexpr bool has_geometric_stiffness = true;

    /// Reference frame R₀, the same as SmallRotation::make_axes.
    ///
    /// \param geometry  surface cell of the element. Non-owning, not null (not checked)
    /// \return R₀ with rows e₁, e₂, e₃ in global components [-]
    static Eigen::Matrix3d make_axes(fall_n::mesh::Cell<3>* geometry) {
        return SmallRotation::make_axes(geometry);
    }

    /// Current frame R_n from the deformed tangents at the element center, by Gram–Schmidt.
    ///
    /// The deformed tangents at ξ = η = 0 are t_k = J₀(:,k) + Σ_I ∂N_I/∂ξ_k u_I, k = 1, 2, with
    /// J₀ the reference Jacobian and u_I the nodal translations. The nodal rotations are not read.
    /// The axes are e₁ = t₁/‖t₁‖, e₃ = (t₁ × t₂)/‖t₁ × t₂‖ and e₂ = e₃ × e₁. This is not a polar
    /// decomposition, so e₁ follows t₁ and the frame is not the best-fit rotation of the element.
    ///
    /// \param R_ref     reference frame R₀, rows e₁, e₂, e₃ [-]
    /// \param geometry  surface cell of the element. Non-owning, not null (not checked)
    /// \param u_global  element DOFs in global components, 6 per node (u₁, u₂, u₃, θ₁, θ₂, θ₃),
    ///                  translations [L] and rotations [rad]. The node count is its size / 6.
    /// \return R_n with rows e₁, e₂, e₃ [-], or R_ref when t₁ × t₂ is exactly zero. The test is
    ///         made on the normalized e₃, so nearly parallel tangents are not detected.
    static Eigen::Matrix3d update_frame(
        const Eigen::Matrix3d& R_ref,
        fall_n::mesh::Cell<3>* geometry,
        const Eigen::VectorXd& u_global)
    {
        // Number of nodes from the global DOF vector (6 DOFs per node)
        const std::size_t n_nodes = u_global.size() / 6;

        // Displacement part of the deformed tangents at the center
        const std::array<double, 2> center = {0.0, 0.0};

        Eigen::Vector3d t1 = Eigen::Vector3d::Zero();
        Eigen::Vector3d t2 = Eigen::Vector3d::Zero();

        for (std::size_t I = 0; I < n_nodes; ++I) {
            double dN_dxi  = geometry->shape_derivative(I, 0, center);
            double dN_deta = geometry->shape_derivative(I, 1, center);

            // Translation u_I of node I in global components
            Eigen::Vector3d u_I(u_global[I * 6], u_global[I * 6 + 1], u_global[I * 6 + 2]);

            t1 += dN_dxi  * u_I;
            t2 += dN_deta * u_I;
        }

        // Deformed tangents = reference tangents + displacement gradient
        auto J_ref = geometry->jacobian(center); // 3×2
        Eigen::Vector3d t1_def = J_ref.col(0) + t1;
        Eigen::Vector3d t2_def = J_ref.col(1) + t2;

        // Corotated frame by Gram–Schmidt
        Eigen::Vector3d e1 = t1_def.normalized();
        Eigen::Vector3d e3 = t1_def.cross(t2_def).normalized();
        Eigen::Vector3d e2 = e3.cross(e1);

        Eigen::Matrix3d R;
        R.row(0) = e1.transpose();
        R.row(1) = e2.transpose();
        R.row(2) = e3.transpose();

        // normalized() leaves a zero vector unchanged, so e₃ = 0 only when t₁ × t₂ = 0
        if (e3.norm() < 1e-12) return R_ref;

        return R;
    }

    /// Local deformational DOFs: the rigid translation and the frame rotation are removed.
    ///
    /// With x̄₀ and x̄_n the reference and deformed centroids of the nodes, the deformational
    /// translation of node I in the current frame is
    ///   d_I = R_n (X_I + u_I − x̄_n) − R₀ (X_I − x̄₀).
    /// The local rotations are θ_I,loc = R_n θ_I − (0, 0, α), where α = atan2(ΔR(0,1), ΔR(0,0))
    /// with ΔR = R_n R₀ᵀ is the rotation of the frame about its normal, removed from the drilling
    /// component only. Known limitation: the rotation of the frame about e₁ and e₂ is not removed,
    /// so a rigid rotation about an in-plane axis leaves θ₁ or θ₂ equal to the rotation angle and
    /// produces transverse shear strain. θ_I is used as an additive rotation vector, which holds
    /// for small nodal rotations.
    ///
    /// \tparam TotalDofs  number of element DOFs, 6 per node
    /// \param u_global   element DOFs in global components, per node (u₁, u₂, u₃, θ₁, θ₂, θ₃),
    ///                   translations [L] and rotations [rad]
    /// \param T_current  unused
    /// \param R_current  current frame R_n from update_frame, rows e₁, e₂, e₃ [-]
    /// \param R_ref      reference frame R₀ from make_axes, rows e₁, e₂, e₃ [-]
    /// \param geometry   surface cell whose node positions X_I are read. Non-owning, not null
    ///                   (not checked)
    /// \return per node (d_I, θ_I,loc) in the frame R_n, translations [L] and rotations [rad]
    template <int TotalDofs>
    static Eigen::Vector<double, TotalDofs> extract_local_dofs(
        const Eigen::Vector<double, TotalDofs>& u_global,
        [[maybe_unused]] const Eigen::Matrix<double, TotalDofs, TotalDofs>& T_current,
        const Eigen::Matrix3d& R_current,
        const Eigen::Matrix3d& R_ref,
        fall_n::mesh::Cell<3>* geometry)
    {
        constexpr int n_nodes = TotalDofs / 6;
        Eigen::Vector<double, TotalDofs> u_local = Eigen::Vector<double, TotalDofs>::Zero();

        // Reference centroid
        Eigen::Vector3d x_ref_bar = Eigen::Vector3d::Zero();
        for (int I = 0; I < n_nodes; ++I) {
            auto coords = geometry->node_p(I).coord();
            x_ref_bar += Eigen::Vector3d(coords[0], coords[1], coords[2]);
        }
        x_ref_bar /= n_nodes;

        // Deformed centroid
        Eigen::Vector3d x_def_bar = Eigen::Vector3d::Zero();
        for (int I = 0; I < n_nodes; ++I) {
            auto coords = geometry->node_p(I).coord();
            Eigen::Vector3d x_def(
                coords[0] + u_global[I * 6 + 0],
                coords[1] + u_global[I * 6 + 1],
                coords[2] + u_global[I * 6 + 2]);
            x_def_bar += x_def;
        }
        x_def_bar /= n_nodes;

        // Deformational displacement for each node
        for (int I = 0; I < n_nodes; ++I) {
            auto coords = geometry->node_p(I).coord();
            Eigen::Vector3d X_I(coords[0], coords[1], coords[2]);
            Eigen::Vector3d u_I(u_global[I*6], u_global[I*6+1], u_global[I*6+2]);
            Eigen::Vector3d x_I = X_I + u_I;

            // Position in current frame minus position in reference frame
            Eigen::Vector3d d_I = R_current * (x_I - x_def_bar)
                                - R_ref * (X_I - x_ref_bar);
            u_local[I*6 + 0] = d_I[0];
            u_local[I*6 + 1] = d_I[1];
            u_local[I*6 + 2] = d_I[2];

            // Rotational DOFs: the nodal rotation vector in components of the current frame
            Eigen::Vector3d theta_I(u_global[I*6+3], u_global[I*6+4], u_global[I*6+5]);
            Eigen::Vector3d theta_local = R_current * theta_I;

            // Only the rotation of the frame about its normal is removed, from the drilling
            // component. ΔR = R_n R₀ᵀ is the relative rotation of the frame.
            Eigen::Matrix3d dR = R_current * R_ref.transpose();
            // Extract rotation angle about local z from dR.  The frames map
            // global to local components, so a rotation Q of the element by
            // +α about its normal gives dR = Q_locᵀ and dR(0,1) = sin α.
            double elem_rot_z = std::atan2(dR(0,1), dR(0,0));
            theta_local[2] -= elem_rot_z;

            u_local[I*6 + 3] = theta_local[0];
            u_local[I*6 + 4] = theta_local[1];
            u_local[I*6 + 5] = theta_local[2];
        }

        return u_local;
    }

    /// Local DOFs u_loc = T·u without removal of the rigid motion, as in SmallRotation.
    ///
    /// MITCShellElement calls the five-argument overload whenever is_linear is false, so it does
    /// not call this one.
    ///
    /// \tparam TotalDofs  number of element DOFs, 6 per node
    /// \param u_global   element DOFs in global components [L], [rad]
    /// \param T_current  block-diagonal transformation with R_n on every 3×3 block [-]
    /// \return T_current·u_global
    template <int TotalDofs>
    static Eigen::Vector<double, TotalDofs> extract_local_dofs(
        const Eigen::Vector<double, TotalDofs>& u_global,
        const Eigen::Matrix<double, TotalDofs, TotalDofs>& T_current)
    {
        return T_current * u_global;
    }

    /// Heuristic membrane stiffness on the transverse translations, the subject of limitation T2.
    ///
    /// What it computes. From the local internal force vector f it forms the mean magnitude of the
    /// in-plane nodal forces, f̄ = (1/n) Σ_I √(f_I,1² + f_I,2²) [F], divides it by the area
    /// density det J(0) = ‖g_ξ × g_η‖ at the element center [L²] to get s = f̄ / det J(0), and
    /// couples the local transverse translations u₃ of every node pair with
    ///   K_σ(u₃I, u₃J) = s ∫ (∂N_I/∂x₁ ∂N_J/∂x₁ + ∂N_I/∂x₂ ∂N_J/∂x₂) dA,
    /// integrated with the element rule and gradients from in_plane_jacobian. All other entries
    /// are zero, and the matrix is returned in global components as Tᵀ K_σ T.
    ///
    /// Why it is a heuristic. The geometric stiffness of a plate under membrane forces N_αβ is
    /// ∫ N_αβ ∂N_I/∂x_α ∂N_J/∂x_β dA. Here one scalar s replaces the tensor N_αβ, so the direction
    /// and the shear of the membrane state are lost, and nodal forces stand in for the membrane
    /// force field. The magnitude discards the sign, so compression stiffens the element as
    /// tension does (tension-only) and the stiffness never softens toward buckling.
    ///
    /// Why the units do not match. N_αβ is a force per unit length [F/L] and gives entries in
    /// [F/L], the unit of the rest of the tangent on translations. The scalar s is a force per unit
    /// area [F/L²], because a nodal force [F] is divided by an area density [L²] instead of a
    /// length, so the entries come out in [F/L²] and their size relative to the elastic stiffness
    /// depends on the unit of length. det J(0) is moreover a quarter of the element area for an
    /// affinely mapped element, not the area.
    ///
    /// Known defect: the gradients come from the private member in_plane_jacobian, which calls
    /// itself without end, so the function does not return once f̄ and det J(0) pass the
    /// thresholds below.
    ///
    /// \tparam TotalDofs  number of element DOFs, 6 per node
    /// \param f_local   local internal force vector of the element in the frame R, per node forces
    ///                  [F] and moments [F·L]. Only the in-plane force components 1 and 2 are read.
    /// \param T         block-diagonal transformation with R on every 3×3 block [-]
    /// \param geometry  surface cell of the element. Non-owning, not null (not checked)
    /// \param R         current frame, rows e₁, e₂, e₃ [-]
    /// \return Tᵀ K_σ T in [F/L²], or zero when det J(0) < 1e-15 or f̄ < 1e-15 (absolute thresholds
    ///         in the units of the model)
    template <int TotalDofs>
    static Eigen::Matrix<double, TotalDofs, TotalDofs> tension_stiffness(
        const Eigen::VectorXd& f_local,
        const Eigen::Matrix<double, TotalDofs, TotalDofs>& T,
        fall_n::mesh::Cell<3>* geometry,
        const Eigen::Matrix3d& R)
    {
        Eigen::Matrix<double, TotalDofs, TotalDofs> K_g =
            Eigen::Matrix<double, TotalDofs, TotalDofs>::Zero();

        const std::size_t n_nodes = TotalDofs / 6;

        // Area density det J at the center [L²], a quarter of the area of a parallelogram
        const std::array<double, 2> center = {0.0, 0.0};
        double area = geometry->measure_density(center);

        // Mean magnitude f̄ of the in-plane nodal forces [F]. Taking the magnitude discards the
        // sign, so compression and tension give the same positive value.
        double f_membrane = 0.0;
        for (std::size_t I = 0; I < n_nodes; ++I) {
            double fx = f_local[I * 6 + 0];
            double fy = f_local[I * 6 + 1];
            f_membrane += std::sqrt(fx * fx + fy * fy);
        }
        f_membrane /= n_nodes;

        // s = f̄ / det J(0) [F/L²], where a membrane force per unit length [F/L] belongs
        if (area < 1e-15 || f_membrane < 1e-15) return K_g;
        const double sigma = f_membrane / area;

        // K_σ(u₃I, u₃J) = s ∫ (∂N_I/∂x₁ ∂N_J/∂x₁ + ∂N_I/∂x₂ ∂N_J/∂x₂) dA
        const auto ngp = geometry->num_points();
        for (std::size_t gp = 0; gp < ngp; ++gp) {
            auto xi_view = geometry->xi(gp);
            const double w  = geometry->weight(gp);
            const double dm = geometry->measure_density(xi_view);

            // Gradients in the local axes: ∂N/∂x = j⁻ᵀ ∂N/∂ξ
            Eigen::Matrix2d j = in_plane_jacobian(geometry, R, xi_view[0], xi_view[1]);
            Eigen::Matrix2d j_inv = j.inverse();

            for (std::size_t I = 0; I < n_nodes; ++I) {
                double dN_I_dxi  = geometry->shape_derivative(I, 0, xi_view);
                double dN_I_deta = geometry->shape_derivative(I, 1, xi_view);

                double dN_I_dx1 = j_inv(0,0)*dN_I_dxi + j_inv(1,0)*dN_I_deta;
                double dN_I_dx2 = j_inv(0,1)*dN_I_dxi + j_inv(1,1)*dN_I_deta;

                for (std::size_t J = I; J < n_nodes; ++J) {
                    double dN_J_dxi  = geometry->shape_derivative(J, 0, xi_view);
                    double dN_J_deta = geometry->shape_derivative(J, 1, xi_view);

                    double dN_J_dx1 = j_inv(0,0)*dN_J_dxi + j_inv(1,0)*dN_J_deta;
                    double dN_J_dx2 = j_inv(0,1)*dN_J_dxi + j_inv(1,1)*dN_J_deta;

                    double val = sigma * w * dm *
                        (dN_I_dx1 * dN_J_dx1 + dN_I_dx2 * dN_J_dx2);

                    // Local transverse translation u₃ of node I sits at index I*6+2
                    K_g(I*6+2, J*6+2) += val;
                    if (I != J)
                        K_g(J*6+2, I*6+2) += val;
                }
            }
        }

        // Transform to global
        return T.transpose() * K_g * T;
    }

private:
    /// Meant to forward to the free function kin::shell::in_plane_jacobian.
    ///
    /// Known defect: inside the class the unqualified call finds this member first and
    /// argument-dependent lookup does not apply, so the function calls itself without end.
    static Eigen::Matrix2d in_plane_jacobian(
        fall_n::mesh::Cell<3>* geometry,
        const Eigen::Matrix3d& R,
        double xi, double eta)
    {
        return shell::in_plane_jacobian(geometry, R, xi, eta);
    }
};

} // namespace detail

/// \brief Corotational shell formulation: not available in fall_n 0.1.
///
/// Known limitation T2: the implementation (kin::shell::detail::Corotational) adds a
/// tension stiffness that is a tension-only heuristic whose units ([F/L²]) do not match the rest
/// of the element tangent ([F/L]); detail::Corotational::tension_stiffness explains both. Until
/// it is corrected (planned for 0.2, see docs/future-changes), this public name is only a tag:
/// MITCShellElement rejects it with a static_assert that names limitation T2, so a shell element
/// that names it as its formulation fails to compile. Use kin::shell::SmallRotation.
struct Corotational {
    /// False, as in the implementation, so that the tag models Formulation.
    static constexpr bool is_linear = false;
    /// True, as in the implementation, so that the tag models Formulation.
    static constexpr bool has_geometric_stiffness = true;
};


static_assert(Formulation<detail::Corotational>);

/// Formulation kind and scope record of a shell kinematic formulation, one specialization each.
template <typename Policy>
struct ShellKinematicFormulationTraits;

/// SmallRotation is the small-strain formulation of the shell family.
template <>
struct ShellKinematicFormulationTraits<SmallRotation> {
    /// Kind of the formulation: small strain.
    static constexpr FormulationKind formulation_kind =
        FormulationKind::small_strain;
    /// Scope record of the shell family for this kind.
    static constexpr FamilyFormulationAuditScope audit_scope =
        canonical_family_formulation_audit_scope(
            ElementFamilyKind::shell_2d,
            formulation_kind);
};

/// detail::Corotational is the corotational formulation of the shell family.
template <>
struct ShellKinematicFormulationTraits<detail::Corotational> {
    /// Kind of the formulation: corotational.
    static constexpr FormulationKind formulation_kind =
        FormulationKind::corotational;
    /// Scope record of the shell family for this kind.
    static constexpr FamilyFormulationAuditScope audit_scope =
        canonical_family_formulation_audit_scope(
            ElementFamilyKind::shell_2d,
            formulation_kind);
};

}  // namespace fall_n::kin::shell

namespace fall_n::kin {

/// Registers SmallRotation as available to the shell family, with its scope record.
template <>
struct FamilyKinematicPolicyAuditTraits<ElementFamilyKind::shell_2d, shell::SmallRotation> {
    /// True: MITCShellElement accepts the formulation.
    static constexpr bool available = true;
    /// Scope record taken from ShellKinematicFormulationTraits.
    static constexpr FamilyFormulationAuditScope audit_scope =
        shell::ShellKinematicFormulationTraits<shell::SmallRotation>::audit_scope;
};

/// Registers detail::Corotational as available to the shell family, with its scope record.
template <>
struct FamilyKinematicPolicyAuditTraits<ElementFamilyKind::shell_2d, shell::detail::Corotational> {
    /// True: MITCShellElement accepts the implementation type.
    static constexpr bool available = true;
    /// Scope record taken from ShellKinematicFormulationTraits.
    static constexpr FamilyFormulationAuditScope audit_scope =
        shell::ShellKinematicFormulationTraits<shell::detail::Corotational>::audit_scope;
};

/// Registers the tag kin::shell::Corotational with the scope record of its implementation.
///
/// The tag passes the family constraint of the element so that the element's own
/// static_assert, which names limitation T2, is the diagnostic the user sees.
template <>
struct FamilyKinematicPolicyAuditTraits<ElementFamilyKind::shell_2d, shell::Corotational> {
    /// True, so that the tag reaches the static_assert of MITCShellElement.
    static constexpr bool available = true;
    /// Scope record of the implementation detail::Corotational.
    static constexpr FamilyFormulationAuditScope audit_scope =
        shell::ShellKinematicFormulationTraits<shell::detail::Corotational>::audit_scope;
};

}  // namespace fall_n::kin

#endif // FALL_N_SHELL_KINEMATIC_POLICY_HH
