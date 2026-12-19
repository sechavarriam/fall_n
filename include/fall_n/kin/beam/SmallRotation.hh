#pragma once

/// \file
/// Geometrically linear kinematics of the 2-node beam element, kin::beam::SmallRotation: the
/// reference frame is the local frame at every state. Also its BeamKinematicFormulationTraits
/// record and its registration for the beam_1d element family.

#include <cmath>
#include <cstddef>

#include <Eigen/Dense>

#include <fall_n/kin/beam/Formulation.hh>
#include <fall_n/kin/beam/Axes.hh>
#include <fall_n/kin/detail/scope.hh>

namespace fall_n::kin::beam {

/// Geometrically linear beam kinematics: the reference frame is the local frame at every state.
///
/// The local DOFs are u_local = T u, with T the block-diagonal rotation of the reference frame,
/// and the global force and tangent are Tᵀ f_local and Tᵀ K_local T. Rigid rotations are not
/// filtered, so the formulation holds for small rotations only. It keeps no history.
struct SmallRotation {

    /// The local DOFs are linear in the global DOFs; the global tangent needs no internal force.
    static constexpr bool is_linear    = true;
    /// No geometric stiffness: global_tangent ignores the local internal force.
    static constexpr bool has_geometric_stiffness  = false;

    /// No history between steps.
    /// \tparam Dim space dimension, 2 or 3.
    template <std::size_t Dim>
    using State = NoState<Dim>;

    /// Reference frame of the element from the reference positions of its two nodes.
    ///
    /// 2D: e₁ = (x₁ − x₀)/L₀ and e₂ is e₁ turned by +90°.
    /// 3D: e₁ = (x₁ − x₀)/L₀, e₂ = (z × e₁)/|z × e₁| with z the global z axis, and e₃ = e₁ × e₂.
    /// When |e₁·z| > 0.99 (chord within about 8° of z) the global x axis replaces z, which keeps
    /// the norm of the cross product above 0.14. The local axes e₂ and e₃ are the section axes y
    /// and z; no orientation vector is taken.
    /// \tparam Dim space dimension, 2 or 3.
    /// \param x0 reference position of the first node [L].
    /// \param x1 reference position of the second node [L].
    /// \return the frame with rows e₁, e₂ (and e₃ in 3D) and length L₀ = |x₁ − x₀| [L].
    /// \pre x1 ≠ x0 (not checked; a zero length gives non-finite axes).
    template <std::size_t Dim>
    static Axes<Dim> make_axes(
        const Eigen::Vector<double, Dim>& x0,
        const Eigen::Vector<double, Dim>& x1)
    {
        Axes<Dim> fd;
        const Eigen::Vector<double, Dim> dx = x1 - x0;
        fd.length = dx.norm();
        const Eigen::Vector<double, Dim> e1 = dx / fd.length;

        if constexpr (Dim == 2) {
            fd.R.row(0) = e1.transpose();
            fd.R(1, 0) = -e1[1];
            fd.R(1, 1) =  e1[0];
        } else {
            Eigen::Vector3d ref = Eigen::Vector3d::UnitZ();
            if (std::abs(e1.dot(ref)) > 0.99)
                ref = Eigen::Vector3d::UnitX();
            const Eigen::Vector3d e2 = ref.cross(e1).normalized();
            const Eigen::Vector3d e3 = e1.cross(e2);
            fd.R.row(0) = e1.transpose();
            fd.R.row(1) = e2.transpose();
            fd.R.row(2) = e3.transpose();
        }
        return fd;
    }

    /// Block-diagonal rotation T of the element DOFs from global to local components.
    ///
    /// 2D: T = blkdiag(R, 1, R, 1), since θ_z is the same in both frames.
    /// 3D: T = blkdiag(R, R, R, R) over the translations and rotations of the two nodes.
    /// \tparam Dim space dimension, 2 or 3.
    /// \param R rotation with rows the local axes in global components [-].
    /// \return T, 6×6 in 2D or 12×12 in 3D [-].
    template <std::size_t Dim>
    static auto transformation(const Eigen::Matrix<double, Dim, Dim>& R)
    {
        constexpr int n = (Dim == 2) ? 6 : 12;
        Eigen::Matrix<double, n, n> T = Eigen::Matrix<double, n, n>::Zero();
        if constexpr (Dim == 2) {
            for (int node = 0; node < 2; ++node) {
                T.template block<2, 2>(3 * node, 3 * node) = R;
                T(3 * node + 2, 3 * node + 2) = 1.0;
            }
        } else {
            for (int block = 0; block < 4; ++block)
                T.template block<3, 3>(3 * block, 3 * block) = R;
        }
        return T;
    }

    /// Kinematics of the small-rotation beam for given global DOFs.
    /// \tparam Dim space dimension, 2 or 3.
    template <std::size_t Dim>
    struct Kinematics {
        static constexpr int n = (Dim == 2) ? 6 : 12;   ///< number of element DOFs
        Axes<Dim> frame;                    ///< reference frame; it does not follow the motion
        Eigen::Vector<double, n> local;     ///< local DOFs T u [L, rad]
        Eigen::Matrix<double, n, n> T;      ///< DOF rotation from global to local components [-]
    };

    /// Local DOFs u_local = T u in the reference frame.
    /// \tparam Dim space dimension, 2 or 3.
    /// \tparam Vector Eigen vector of n = 6 (2D) or 12 (3D) entries.
    /// \param frame0 reference frame from make_axes.
    /// \param state unused (no history).
    /// \param x0, x1 unused reference node positions [L].
    /// \param u global element DOFs, node by node [L, rad].
    /// \return the kinematics with frame = frame0, T = transformation(frame0.R) and local = T u.
    template <std::size_t Dim, typename Vector>
    static Kinematics<Dim> evaluate(
        const Axes<Dim>& frame0, const State<Dim>& /*state*/,
        const Eigen::Vector<double, Dim>& /*x0*/, const Eigen::Vector<double, Dim>& /*x1*/,
        const Vector& u)
    {
        Kinematics<Dim> k;
        k.frame = frame0;
        k.T = transformation<Dim>(frame0.R);
        k.local = k.T * u;
        return k;
    }

    /// Global internal force Tᵀ f_local.
    /// \tparam Dim space dimension, 2 or 3.
    /// \tparam Vector Eigen vector of n entries.
    /// \param k kinematics from evaluate.
    /// \param f_local local internal force in local DOF order [F, F·L].
    /// \return the global internal force [F, F·L].
    template <std::size_t Dim, typename Vector>
    static auto global_force(const Kinematics<Dim>& k, const Vector& f_local)
    {
        return (k.T.transpose() * f_local).eval();
    }

    /// Global tangent Tᵀ K_local T; the local internal force is not used.
    /// \tparam Dim space dimension, 2 or 3.
    /// \tparam Matrix Eigen matrix of n×n entries.
    /// \tparam Vector Eigen vector of n entries.
    /// \param k kinematics from evaluate.
    /// \param K_local local tangent stiffness in local DOF order.
    /// \param f_local unused.
    /// \return the global tangent stiffness, n×n.
    template <std::size_t Dim, typename Matrix, typename Vector>
    static auto global_tangent(const Kinematics<Dim>& k, const Matrix& K_local,
                               const Vector& /*f_local*/)
    {
        return (k.T.transpose() * K_local * k.T).eval();
    }

    /// No history to update.
    /// \tparam Dim space dimension, 2 or 3.
    /// \tparam Vector Eigen vector of n entries.
    template <std::size_t Dim, typename Vector>
    static void commit(State<Dim>& /*state*/, const Vector& /*u*/) {}
};

static_assert(Formulation<SmallRotation, 2>);
static_assert(Formulation<SmallRotation, 3>);

/// The small-rotation beam is a small-strain formulation.
template <>
struct BeamKinematicFormulationTraits<SmallRotation> {
    /// Formulation kind: small strain.
    static constexpr FormulationKind formulation_kind =
        FormulationKind::small_strain;
    /// Declared support scope of this formulation for the beam_1d family.
    static constexpr FamilyFormulationAuditScope audit_scope =
        canonical_family_formulation_audit_scope(
            ElementFamilyKind::beam_1d,
            formulation_kind);
};

}  // namespace fall_n::kin::beam

namespace fall_n::kin {

/// Registers SmallRotation as a kinematic formulation of the beam_1d element family.
template <>
struct FamilyKinematicPolicyAuditTraits<ElementFamilyKind::beam_1d, beam::SmallRotation> {
    /// The formulation can be used with the beam_1d family.
    static constexpr bool available = true;
    /// Declared support scope, taken from BeamKinematicFormulationTraits.
    static constexpr FamilyFormulationAuditScope audit_scope =
        beam::BeamKinematicFormulationTraits<beam::SmallRotation>::audit_scope;
};

}  // namespace fall_n::kin
