#pragma once

/// \file
/// Small-rotation formulation of the flat shell element MITCShellElement,
/// kin::shell::SmallRotation, with its ShellKinematicFormulationTraits record and its
/// registration for the shell family.

#include <array>

#include <Eigen/Dense>

#include <fall_n/mesh/Cell.hh>
#include <fall_n/kin/shell/Formulation.hh>
#include "src/continuum/FormulationScopeAudit.hh"

namespace fall_n::kin::shell {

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

}  // namespace fall_n::kin
