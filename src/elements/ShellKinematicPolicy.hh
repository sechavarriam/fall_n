#ifndef FALL_N_SHELL_KINEMATIC_POLICY_HH
#define FALL_N_SHELL_KINEMATIC_POLICY_HH

// =============================================================================
//  ShellKinematicPolicy.hh — Kinematic strategies for shell elements
// =============================================================================
//
//  Provides compile-time kinematic policies for shells, analogous to
//  BeamKinematicPolicy.hh for beams:
//
//    shell::SmallRotation   — Linear kinematics. Frame computed once from
//                             reference configuration. No geometric stiffness.
//
//    shell::Corotational    — CR formulation for shells. The mid-surface
//                             frame is updated from the deformed configuration
//                             at each iteration. Geometric stiffness appended.
//
//  The shell corotational approach (Battini & Pacoste, 2006; Felippa &
//  Haugen, 2005) decomposes the element motion into:
//    (a) Rigid-body rotation/translation of the shell mid-surface
//    (b) Deformational strains in the corotated local frame
//
//  Concept:
//    A policy P must expose:
//      P::is_geometrically_linear       (bool)
//      P::needs_geometric_stiffness     (bool)
//
//  References:
//    Battini, J.-M. & Pacoste, C. (2006). "On the choice of the
//      linear element for corotational triangular shells." CMAME.
//    Felippa, C.A. & Haugen, B. (2005). "A unified formulation of
//      small-strain corotational finite elements: I. Theory." CMAME.
//
// =============================================================================

#include <cstddef>
#include <cmath>
#include <concepts>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include "../continuum/FormulationScopeAudit.hh"
#include <fall_n/mesh/Cell.hh>
#include "MITCShellPolicy.hh"

namespace fall_n::kin::shell {

// =============================================================================
//  ShellKinematicPolicyConcept
// =============================================================================

template <typename P>
concept Formulation = requires {
    { P::is_linear }   -> std::convertible_to<bool>;
    { P::has_geometric_stiffness } -> std::convertible_to<bool>;
};


// =============================================================================
//  SmallRotation — default linear kinematic policy for shells
// =============================================================================

struct SmallRotation {

    static constexpr bool is_linear   = true;
    static constexpr bool has_geometric_stiffness = false;

    /// Compute the local frame from the REFERENCE configuration.
    /// e₁ = tangent in ξ (normalized), e₃ = outward normal, e₂ = e₃ × e₁.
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

    /// Update frame — no-op for small rotation.
    static Eigen::Matrix3d update_frame(
        const Eigen::Matrix3d& R_ref,
        [[maybe_unused]] fall_n::mesh::Cell<3>* geometry,
        [[maybe_unused]] const Eigen::VectorXd& u_global)
    {
        return R_ref;
    }

    /// Local DOFs — simple block-diagonal rotation T·u.
    template <int TotalDofs>
    static Eigen::Vector<double, TotalDofs> extract_local_dofs(
        const Eigen::Vector<double, TotalDofs>& u_global,
        const Eigen::Matrix<double, TotalDofs, TotalDofs>& T)
    {
        return T * u_global;
    }
};

static_assert(Formulation<SmallRotation>);


// =============================================================================
//  Corotational — CR kinematic policy for shells
// =============================================================================
//
//  Element-level corotational formulation for flat shell elements.
//
//  Strategy (Felippa & Haugen, 2005):
//
//    1. Reference frame R₀ computed from initial geometry (same as SmallRotation).
//
//    2. At each iteration, update the element frame R_n from the deformed
//       tangent vectors at the element center, orthonormalized by
//       Gram–Schmidt (not a polar decomposition).
//
//    3. Local DOFs = T(R_n)·(u_global − u_rigid), where u_rigid is the
//       rigid body motion of the element.
//
//    4. Geometric stiffness K_σ accounts for rotation of local forces
//       under global displacement perturbations.
//
//  For initially-flat quad elements (all nodes coplanar), the
//  simplified approach of projecting deformed node positions onto the
//  corotated frame works well.
//
// =============================================================================

namespace detail {

struct Corotational {

    static constexpr bool is_linear   = false;
    static constexpr bool has_geometric_stiffness = true;

    /// Initial frame from reference config.
    static Eigen::Matrix3d make_axes(fall_n::mesh::Cell<3>* geometry) {
        return SmallRotation::make_axes(geometry);
    }

    /// Update frame from deformed mid-surface.
    ///
    /// The frame is built from the deformed tangent vectors at the element
    /// center, t_k = J_ref(:,k) + Σ_I ∂N_I/∂ξ_k · u_I, by Gram–Schmidt:
    /// e1 along t1, e3 normal to t1 and t2, e2 = e3 × e1.  This is not a
    /// polar decomposition, so the frame follows t1 and is not the best-fit
    /// rotation of the element.  A degenerate pair of tangents returns R_ref.
    static Eigen::Matrix3d update_frame(
        const Eigen::Matrix3d& R_ref,
        fall_n::mesh::Cell<3>* geometry,
        const Eigen::VectorXd& u_global)
    {
        // Number of nodes from the global DOF vector (6 DOFs per node)
        const std::size_t n_nodes = u_global.size() / 6;

        // Compute deformed tangent vectors at center via shape function derivatives
        const std::array<double, 2> center = {0.0, 0.0};

        Eigen::Vector3d t1 = Eigen::Vector3d::Zero();
        Eigen::Vector3d t2 = Eigen::Vector3d::Zero();

        for (std::size_t I = 0; I < n_nodes; ++I) {
            double dN_dxi  = geometry->shape_derivative(I, 0, center);
            double dN_deta = geometry->shape_derivative(I, 1, center);

            // Displacement part of the deformed Jacobian
            Eigen::Vector3d u_I(u_global[I * 6], u_global[I * 6 + 1], u_global[I * 6 + 2]);

            t1 += dN_dxi  * u_I;
            t2 += dN_deta * u_I;
        }

        // Deformed tangents = reference tangents + displacement gradient
        auto J_ref = geometry->jacobian(center); // 3×2
        Eigen::Vector3d t1_def = J_ref.col(0) + t1;
        Eigen::Vector3d t2_def = J_ref.col(1) + t2;

        // Build corotated frame via Gram-Schmidt
        Eigen::Vector3d e1 = t1_def.normalized();
        Eigen::Vector3d e3 = t1_def.cross(t2_def).normalized();
        Eigen::Vector3d e2 = e3.cross(e1);

        Eigen::Matrix3d R;
        R.row(0) = e1.transpose();
        R.row(1) = e2.transpose();
        R.row(2) = e3.transpose();

        // Validate: check for degeneracy
        if (e3.norm() < 1e-12) return R_ref;

        return R;
    }

    /// Extract local deformational DOFs.
    ///
    /// For the corotational shell, we compute deformational displacements
    /// by comparing deformed node positions in the current frame against
    /// reference node positions in the reference frame:
    ///
    ///   d_I = R_n · (X_I + u_I - x̄_def) − R₀ · (X_I − x̄_ref)
    ///
    /// where x̄_ref and x̄_def are the centroid positions.
    /// This properly removes the rigid body translation and rotation.
    ///
    /// For rotational DOFs, we transform to the current frame.
    ///
    /// Overloaded with geometry pointer for proper rigid body subtraction.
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

            // Rotational DOFs: transform to current frame
            //   δR = R_current · R_ref^T computes the relative frame rotation.
            //   The deformational rotation is the nodal rotation minus the element rotation.
            Eigen::Vector3d theta_I(u_global[I*6+3], u_global[I*6+4], u_global[I*6+5]);
            Eigen::Vector3d theta_local = R_current * theta_I;

            // Subtract element rigid rotation about z (drilling direction)
            // The element rotation is captured by the difference R_current vs R_ref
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

    /// Fallback: no geometry, use simple projection (less accurate for large rotations).
    template <int TotalDofs>
    static Eigen::Vector<double, TotalDofs> extract_local_dofs(
        const Eigen::Vector<double, TotalDofs>& u_global,
        const Eigen::Matrix<double, TotalDofs, TotalDofs>& T_current)
    {
        return T_current * u_global;
    }

    /// Geometric stiffness for the corotational shell.
    ///
    /// The corotational geometric stiffness arises from the variation of
    /// the transformation matrix T with respect to global displacements.
    ///
    /// For a shell element with internal force vector f_int_local in the
    /// corotated frame, the geometric stiffness contribution is:
    ///
    ///   K_σ = Σ_I (∂T/∂u_I)ᵀ · f_loc + f_locᵀ · (∂T/∂u_I)
    ///
    /// This is approximated using the "projector" approach (Felippa 2005):
    ///   K_σ = (1/A) · P · S,  with S from the spin variation of nodes.
    ///
    /// Simplified implementation: axial-force-like coupling between
    /// transverse DOFs (w) at each node pair, similar to the beam
    /// corotational geometric stiffness but generalized to 2D.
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

        // Compute element area for normalization
        const std::array<double, 2> center = {0.0, 0.0};
        double area = geometry->measure_density(center);

        // Effective membrane forces from internal force vector
        // Use the average normal force per unit length along both directions
        // f_local contains the element internal force vector in local coords.
        //
        // For the geometric stiffness, we use the membrane resultant of the
        // internal forces. A simplified but effective approach is:
        //
        //   K_σ(w_I, w_J) ≈ (N_avg / A) · ∫ N_I · N_J dA
        //
        // where N_avg is the average in-plane membrane force.

        // Estimate average membrane force from the norm of translational DOF forces
        double f_membrane = 0.0;
        for (std::size_t I = 0; I < n_nodes; ++I) {
            double fx = f_local[I * 6 + 0];
            double fy = f_local[I * 6 + 1];
            f_membrane += std::sqrt(fx * fx + fy * fy);
        }
        f_membrane /= n_nodes;

        // Approximate N/A ratio
        if (area < 1e-15 || f_membrane < 1e-15) return K_g;
        const double sigma = f_membrane / area;

        // Build geometric stiffness coupling w-DOFs
        // K_σ(w_I, w_J) = σ · ∫ (∂N_I/∂x₁·∂N_J/∂x₁ + ∂N_I/∂x₂·∂N_J/∂x₂) dA
        const auto ngp = geometry->num_points();
        for (std::size_t gp = 0; gp < ngp; ++gp) {
            auto xi_view = geometry->xi(gp);
            const double w  = geometry->weight(gp);
            const double dm = geometry->measure_density(xi_view);

            // Shape function derivatives in local coords at this GP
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

                    // w DOF index: I*6+2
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
    // Import the helper from MITCShellPolicy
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
/// tension stiffness that is a tension-only heuristic whose units do not match the rest
/// of the element tangent. Until it is corrected (planned for 0.2, see
/// docs/future-changes), this public name is only a tag: a shell element that names it
/// as its formulation fails to compile with a message that points here. Use
/// kin::shell::SmallRotation.
struct Corotational {
    static constexpr bool is_linear = false;
    static constexpr bool has_geometric_stiffness = true;
};


static_assert(Formulation<detail::Corotational>);

template <typename Policy>
struct ShellKinematicFormulationTraits;

template <>
struct ShellKinematicFormulationTraits<SmallRotation> {
    static constexpr FormulationKind formulation_kind =
        FormulationKind::small_strain;
    static constexpr FamilyFormulationAuditScope audit_scope =
        canonical_family_formulation_audit_scope(
            ElementFamilyKind::shell_2d,
            formulation_kind);
};

template <>
struct ShellKinematicFormulationTraits<detail::Corotational> {
    static constexpr FormulationKind formulation_kind =
        FormulationKind::corotational;
    static constexpr FamilyFormulationAuditScope audit_scope =
        canonical_family_formulation_audit_scope(
            ElementFamilyKind::shell_2d,
            formulation_kind);
};

}  // namespace fall_n::kin::shell

namespace fall_n::kin {

template <>
struct FamilyKinematicPolicyAuditTraits<ElementFamilyKind::shell_2d, shell::SmallRotation> {
    static constexpr bool available = true;
    static constexpr FamilyFormulationAuditScope audit_scope =
        shell::ShellKinematicFormulationTraits<shell::SmallRotation>::audit_scope;
};

template <>
struct FamilyKinematicPolicyAuditTraits<ElementFamilyKind::shell_2d, shell::detail::Corotational> {
    static constexpr bool available = true;
    static constexpr FamilyFormulationAuditScope audit_scope =
        shell::ShellKinematicFormulationTraits<shell::detail::Corotational>::audit_scope;
};

// The tag passes the family constraint of the element so that the element's own
// static_assert, which names limitation T2, is the diagnostic the user sees.
template <>
struct FamilyKinematicPolicyAuditTraits<ElementFamilyKind::shell_2d, shell::Corotational> {
    static constexpr bool available = true;
    static constexpr FamilyFormulationAuditScope audit_scope =
        shell::ShellKinematicFormulationTraits<shell::detail::Corotational>::audit_scope;
};

}  // namespace fall_n::kin

#endif // FALL_N_SHELL_KINEMATIC_POLICY_HH
