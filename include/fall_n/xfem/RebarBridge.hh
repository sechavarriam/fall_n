// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// xfem::RebarBridge, a one-point element that carries a bar force across a shifted-Heaviside
/// crack through the enriched jump, with a uniaxial material on the strain s/l_g (a steel law
/// such as [MenegottoPinto1973_SteelHysteresis]) or a bounded slip law (elastoplastic with
/// kinematic hardening and a force cap) on the slip s, and a fixed or corotated axis. It acts on
/// one crack plane.

#include <fall_n/petsc/check.hh>
#include <fall_n/Error.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/DofMap.hh>
#include <fall_n/elem/fields.hh>
#include <fall_n/petsc/element_matrix.hh>
#include <fall_n/xfem/EnrichedDisplacement.hh>
#include <fall_n/xfem/PlaneLevelSet.hh>

#include <fall_n/kin.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mat/FieldSnapshot.hh>
#include <fall_n/elem/PointRecord.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/spaces.hh>

#include <Eigen/Dense>
#include <petsc.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace fall_n::xfem {

/// Law that gives the force of a RebarBridge.
enum class BridgeLaw {
    /// A uniaxial material on the strain ε = s/l_g, with the force N = A σ(ε).
    material_strain,
    /// evaluate_slip_law on the slip s.
    bounded_slip
};

/// Frame of the axis e_s of a RebarBridge.
enum class AxisFrame {
    /// e_s fixed in the global frame.
    fixed,
    /// e_s = R e_s0, rotated by the polar rotation R of the host F at the crossing point.
    corotated
};

/// History of the bounded slip law.
struct SlipVariables {
    /// s_p, plastic slip [L].
    double plastic_slip{0.0};
    /// q, back force of the kinematic hardening [F].
    double back_force{0.0};
};

/// Parameters of the bounded slip law, in consistent units (MN and m in the RC models).
struct SlipParameters {
    /// k₀, initial slip stiffness [F/L], floored at 10⁻¹⁸ by the law.
    double stiffness{1.0};
    /// N_y, force at first yield [F]. A value ≤ 0 makes the law elastic.
    double yield_force{1.0e-3};
    /// r, post-yield over initial stiffness [-], clamped to [0, 0.999] by the law.
    double hardening_ratio{0.0};
    /// Cap on |N| [F], infinite for none.
    double force_cap{std::numeric_limits<double>::infinity()};
};

/// Response of the bounded slip law at one slip.
struct SlipResponse {
    /// N, bridge force [F].
    double force{0.0};
    /// dN/ds, consistent tangent [F/L].
    double tangent{0.0};
    /// History after the evaluation, stored when the step commits.
    SlipVariables variables{};
};

/// One-dimensional elastoplastic slip law with linear kinematic hardening and a force cap.
///
/// A return mapping of one-dimensional plasticity [SimoHughes1998_ComputationalInelasticity],
/// written in force and slip. With H = r k₀/(1 − r), the trial force N_tr = k₀(s − s_p), the
/// relative force ξ = N_tr − q and f = |ξ| − N_y:
///  - f ≤ 0 or N_y ≤ 0: N = N_tr and dN/ds = k₀;
///  - otherwise Δγ = f/(k₀ + H), s_p += Δγ sign ξ, q += H Δγ sign ξ, N = k₀(s − s_p) and
///    dN/ds = k₀H/(k₀ + H) = r k₀.
/// Then |N| > force_cap gives N = ±force_cap and dN/ds = 0, a perfectly plastic limit on top of
/// the hardening, and the history follows the capped force. The excess slip turns plastic,
/// s_p = s ∓ force_cap/k₀, so an unloading leaves the cap along k₀. The back force stops where
/// the hardening surface met the cap, q = ±force_cap ∓ N_y, kept between its committed value
/// and the value of the return mapping, which an increment that reached the cap without
/// hardening flow leaves at the committed one.
///
/// \param p       parameters of the law
/// \param alpha   committed history
/// \param slip_m  s, slip along the bridge axis [L] (metres in the RC models)
[[nodiscard]] inline SlipResponse
evaluate_slip_law(const SlipParameters& p, const SlipVariables& alpha, double slip_m)
{
    const double k0 = std::max(p.stiffness, 1.0e-18);
    const double fy = std::max(p.yield_force, 0.0);
    const double hardening_ratio = std::clamp(p.hardening_ratio, 0.0, 0.999);
    const double H = hardening_ratio > 0.0 ? hardening_ratio * k0 / (1.0 - hardening_ratio) : 0.0;

    SlipResponse response;
    response.variables = alpha;

    const double trial_force = k0 * (slip_m - alpha.plastic_slip);
    const double shifted_trial = trial_force - alpha.back_force;
    const double yield_value = std::abs(shifted_trial) - fy;
    if (yield_value <= 0.0 || fy <= 0.0) {
        response.force = trial_force;
        response.tangent = k0;
    } else {
        const double direction = shifted_trial >= 0.0 ? 1.0 : -1.0;
        const double dgamma = yield_value / (k0 + H);
        response.variables.plastic_slip = alpha.plastic_slip + dgamma * direction;
        response.variables.back_force = alpha.back_force + H * dgamma * direction;
        response.force = k0 * (slip_m - response.variables.plastic_slip);
        response.tangent = (k0 * H) / (k0 + H);
    }

    if (std::isfinite(p.force_cap) && std::abs(response.force) > p.force_cap) {
        response.force = std::copysign(std::max(p.force_cap, 0.0), response.force);
        response.tangent = 0.0;
        response.variables.plastic_slip = slip_m - response.force / k0;
        const double cap_direction = response.force >= 0.0 ? 1.0 : -1.0;
        const double cap_back_force = response.force - cap_direction * fy;
        response.variables.back_force =
            std::clamp(cap_back_force, std::min(alpha.back_force, response.variables.back_force),
                       std::max(alpha.back_force, response.variables.back_force));
    }
    return response;
}

/// Bar force across a shifted-Heaviside crack, carried by the enriched jump at one point.
///
/// The bridge does not replace a truss. The embedded truss bars still carry the compatible
/// longitudinal strain, and the bridge adds only the transfer through the jump of one plane at
/// the crossing point ξ_c of the bar with the crack,
///     ⟦u⟧(ξ_c) = 2 Σ_I N_I(ξ_c) a_I,   s = e_s · ⟦u⟧,
/// with e_s the bridge axis, fixed or corotated with the host. The force N comes from a
/// uniaxial material on ε = s/l_g (material_strain) or from the bounded slip law
/// (bounded_slip), for dowel or bond transfer where a steel law on the strain s/l_g would give
/// stresses without physical meaning. The element gives
///     f = N ∂s/∂u_e,   K_T = (dN/ds) ∂s/∂u_e ⊗ ∂s/∂u_e,
/// plus finite-difference columns for the rotation of a corotated axis when
/// BridgeOptions::axis_tangent is set. Its state commits and reverts as an element state does.
/// The surrounding XFEM solid and the truss mesh are not modified.
///
/// The bridge is never the element type of a Model, so it declares neither space_type nor
/// ndof. Its caller calls declare_dofs(map) before the unknowns are numbered, index_dofs(map)
/// after it, and add_internal_force(), add_K_T(), commit() and revert() itself.
class RebarBridge {
public:
    /// Spatial dimension, 3.
    static constexpr std::size_t dim = 3;

    /// Shape threshold and axis frame of a RebarBridge.
    struct BridgeOptions {
        /// Nodes with |N_I(ξ_c)| ≤ min_shape get no enriched slot and no enriched DOFs [-].
        double min_shape{1.0e-14};
        /// Frame of the bridge axis (default fixed).
        AxisFrame axis_frame{AxisFrame::fixed};
        /// With the corotated frame, adds the finite-difference columns of ∂f/∂u_host for the
        /// rotation of the axis. False keeps the axis frozen in K_T.
        bool axis_tangent{false};
        /// Id of the crack plane that the bar crosses, whose enriched unknowns the bridge reads.
        int plane{1};
    };

private:
    /// Role of a column of the element vectors.
    enum class DofSlotKind {
        /// Standard DOF of a host node, read only for the host rotation (corotated frame).
        host_frame,
        /// Enriched DOF of the crossed plane that enters the jump.
        enriched_jump
    };

    /// Column of the element vectors.
    struct DofSlot {
        /// Local index of the host node [-].
        std::size_t node{0};
        /// Displacement component, 0 to 2 [-].
        std::size_t component{0};
        /// 2 N_I(ξ_c) for an enriched slot, 0 for a host slot [-].
        double shape_weight{0.0};
        /// Role of the column.
        DofSlotKind kind{DofSlotKind::enriched_jump};
    };

    /// Host cell, not owned.
    mesh::Cell<dim>* geometry_{nullptr};
    /// Point of the uniaxial material of the material_strain law, with its history; empty for
    /// bounded_slip.
    std::optional<mat::MaterialPoint<mat::Uniaxial>> material_{};
    /// Law of the bridge force.
    BridgeLaw law_kind_{BridgeLaw::material_strain};
    /// Parameters of the bounded slip law.
    SlipParameters slip_parameters_{};
    /// Committed state of the bounded slip law.
    SlipVariables bounded_slip_state_{};
    /// ξ_c, natural coordinates of the crossing point in the host cell [-].
    std::array<double, dim> local_coordinates_{};
    /// e_s0, unit bridge axis in the reference frame [-].
    Eigen::Vector3d axis_{Eigen::Vector3d::UnitZ()};
    /// A, bar area [L²].
    double area_{0.0};
    /// l_g, gauge length that turns the slip into a strain [L].
    double gauge_length_{0.0};
    /// Shape threshold and axis frame of the bridge.
    BridgeOptions options_{};
    /// Frame of the axis, a copy of options_.axis_frame.
    AxisFrame axis_frame_kind_{AxisFrame::fixed};

    /// Column descriptors node by node: host slots first (corotated frame), then enriched slots.
    /// The constructor fills them; they do not depend on the numbering of the DOFs.
    std::vector<DofSlot> dof_slots_{};
    /// Local PETSc indices of the columns, in slot order; empty before index_dofs().
    std::vector<PetscInt> dof_indices_{};

    /// N_I(ξ_c), shape function of local node `node` at the crossing point [-].
    [[nodiscard]] double shape_(std::size_t node) const
    {
        return geometry_->shape(
            node, std::span<const double>{local_coordinates_.data(), local_coordinates_.size()});
    }

    /// Column descriptors node by node.
    ///
    /// With the corotated frame every node gives its 3 displacement DOFs as host slots. Each
    /// node with |N_I(ξ_c)| > min_shape gives the enriched DOFs of the crossed plane, except,
    /// with the fixed frame, the components where e_s0 is zero.
    [[nodiscard]] std::vector<DofSlot> make_dof_slots_() const
    {
        std::vector<DofSlot> slots;
        slots.reserve(2 * num_nodes() * dim);
        for (std::size_t node = 0; node < num_nodes(); ++node) {
            if (axis_frame_kind_ == AxisFrame::corotated) {
                for (std::size_t component = 0; component < dim; ++component) {
                    slots.push_back({.node = node,
                                     .component = component,
                                     .shape_weight = 0.0,
                                     .kind = DofSlotKind::host_frame});
                }
            }

            const double N = shape_(node);
            if (std::abs(N) <= options_.min_shape) {
                continue;
            }
            for (std::size_t component = 0; component < dim; ++component) {
                if (axis_frame_kind_ == AxisFrame::fixed &&
                    std::abs(axis_[static_cast<Eigen::Index>(component)]) <= 1.0e-18) {
                    continue;
                }
                slots.push_back({.node = node,
                                 .component = component,
                                 .shape_weight = 2.0 * N,
                                 .kind = DofSlotKind::enriched_jump});
            }
        }
        return slots;
    }

    /// Bridge axis e_s at u_e [-].
    ///
    /// e_s0 for the fixed frame. For the corotated frame, R e_s0 normalized, with R the polar
    /// rotation of the host F = I + Σ u_{Ik} e_k ⊗ ∂N_I/∂X at ξ_c built from the host slots.
    [[nodiscard]] Eigen::Vector3d active_axis_(const Eigen::VectorXd& u_e) const
    {
        if (axis_frame_kind_ == AxisFrame::fixed) {
            return axis_;
        }

        Eigen::Matrix3d F = Eigen::Matrix3d::Identity();
        const auto grad = kin::material_gradients<dim>(geometry_, num_nodes(), local_coordinates_);
        for (std::size_t i = 0; i < dof_slots_.size(); ++i) {
            const auto& slot = dof_slots_[i];
            if (slot.kind != DofSlotKind::host_frame) {
                continue;
            }
            const auto row = static_cast<Eigen::Index>(slot.node);
            const auto component = static_cast<Eigen::Index>(slot.component);
            const double u = u_e[static_cast<Eigen::Index>(i)];
            for (std::size_t j = 0; j < dim; ++j) {
                F(component, static_cast<Eigen::Index>(j)) +=
                    u * grad(row, static_cast<Eigen::Index>(j));
            }
        }

        const auto R = kin::detail::Corotational::extract_rotation<dim>(math::Tensor2<dim>{F});
        return (R.matrix() * axis_).normalized();
    }

    /// ∂s/∂u_e with the axis held at e_s(u_e) [-]: 2N_I e_{s,k} on the enriched slots, 0 on the
    /// host slots.
    [[nodiscard]] Eigen::VectorXd slip_gradient_(const Eigen::VectorXd& u_e)
    {
        const Eigen::Vector3d active_axis = active_axis_(u_e);
        Eigen::VectorXd gradient =
            Eigen::VectorXd::Zero(static_cast<Eigen::Index>(dof_slots_.size()));
        for (std::size_t i = 0; i < dof_slots_.size(); ++i) {
            const auto& slot = dof_slots_[i];
            if (slot.kind != DofSlotKind::enriched_jump) {
                continue;
            }
            gradient[static_cast<Eigen::Index>(i)] =
                slot.shape_weight * active_axis[static_cast<Eigen::Index>(slot.component)];
        }
        return gradient;
    }

    /// Slip s = e_s · ⟦u⟧(ξ_c) at u_e [L].
    [[nodiscard]] double slip_(const Eigen::VectorXd& u_e) { return slip_gradient_(u_e).dot(u_e); }

    /// Bar strain ε = s/l_g at u_e [-].
    [[nodiscard]] mat::Strain<1> strain_state_(const Eigen::VectorXd& u_e)
    {
        return mat::Strain<1>{slip_(u_e) / gauge_length_};
    }

    /// Response of the bridge law at u_e.
    struct BridgeResponse {
        /// N, bridge force [F].
        double force{0.0};
        /// dN/ds [F/L].
        double tangent{0.0};
        /// σ(ε) for material_strain, N/A for bounded_slip [F/L²].
        double stress{0.0};
        /// Updated state for bounded_slip, the committed one for material_strain.
        SlipVariables bounded_state{};
    };

    /// Response of the bridge law at u_e. The committed state does not change.
    ///
    /// For material_strain, N = A σ(ε) and dN/ds = A E_t/l_g with E_t the material tangent.
    ///
    /// \throws fall_n::Error of kind usage for material_strain without a material
    [[nodiscard]] BridgeResponse bridge_response_(const Eigen::VectorXd& u_e) const
    {
        auto& self = const_cast<RebarBridge&>(*this);
        if (law_kind_ == BridgeLaw::bounded_slip) {
            const auto response =
                evaluate_slip_law(slip_parameters_, bounded_slip_state_, self.slip_(u_e));
            return BridgeResponse{.force = response.force,
                                  .tangent = response.tangent,
                                  .stress = response.force / area_,
                                  .bounded_state = response.variables};
        }

        if (!material_.has_value()) {
            throw Error{ErrorKind::usage,
                        "fall_n::xfem::RebarBridge: Material-backed crack-crossing bridge has no "
                        "material."};
        }
        const auto eps = self.strain_state_(u_e);
        const auto sigma = material_->stress(eps);
        const double Et = material_->tangent(eps)(0, 0);
        return BridgeResponse{.force = area_ * sigma.components(),
                              .tangent = area_ * Et / gauge_length_,
                              .stress = sigma.components(),
                              .bounded_state = bounded_slip_state_};
    }

    /// Element force f = N ∂s/∂u_e at u_e [F], nonzero on the enriched slots only.
    [[nodiscard]] Eigen::VectorXd local_force_vector_(const Eigen::VectorXd& u_e)
    {
        const auto response = bridge_response_(u_e);
        return response.force * slip_gradient_(u_e);
    }

    /// True when the axis is corotated and BridgeOptions::axis_tangent is set.
    [[nodiscard]] bool has_axis_tangent_() const noexcept
    {
        return axis_frame_kind_ == AxisFrame::corotated && options_.axis_tangent;
    }

    /// Step of the axis finite differences, max(10⁻⁸, 10⁻⁷(1 + |u|)) [L].
    [[nodiscard]] static double axis_step_(double value)
    {
        return std::max(1.0e-8, 1.0e-7 * (1.0 + std::abs(value)));
    }

    /// Replaces the host-slot columns of K by central differences of f in the host DOFs.
    ///
    /// A column that is not finite becomes zero. It does nothing unless
    /// has_axis_tangent_ holds.
    ///
    /// \param K    tangent to complete [F/L]
    /// \param u_e  element DOFs in slot order [L]
    /// \param f0   force at u_e [F], used only for its size
    void
    add_axis_tangent_(Eigen::MatrixXd& K, const Eigen::VectorXd& u_e, const Eigen::VectorXd& f0)
    {
        if (!has_axis_tangent_()) {
            return;
        }

        // The host-frame columns hold d(e_s)/du_host of e_s = R_host e_s0, a local
        // finite-difference Jacobian of the frame projection only. The force still acts on
        // the enriched jump DOFs alone, so a rigid rotation of the host puts no force on the
        // standard DOFs.
        for (std::size_t j = 0; j < dof_slots_.size(); ++j) {
            if (dof_slots_[j].kind != DofSlotKind::host_frame) {
                continue;
            }
            const auto col = static_cast<Eigen::Index>(j);
            const double h = axis_step_(u_e[col]);
            Eigen::VectorXd u_plus = u_e;
            Eigen::VectorXd u_minus = u_e;
            u_plus[col] += h;
            u_minus[col] -= h;
            const Eigen::VectorXd df =
                (local_force_vector_(u_plus) - local_force_vector_(u_minus)) / (2.0 * h);
            if (df.allFinite()) {
                K.col(col) = df;
            } else {
                K.col(col) = f0 * 0.0;
            }
        }
    }

public:
    /// A bridge needs a host cell, a crossing point, an axis and a law.
    RebarBridge() = delete;

    /// Bridge with a uniaxial material on the strain ε = s/l_g.
    ///
    /// \param geometry           host cell, not owned; it must outlive the bridge
    /// \param material           uniaxial material of the bar
    /// \param local_coordinates  ξ_c, natural coordinates of the crossing point [-]
    /// \param axis               bar axis e_s0, of any non-zero length
    /// \param area               A, bar area [L²], > 0
    /// \param gauge_length       l_g [L], > 0
    /// \param options            shape threshold and axis frame
    /// \throws fall_n::Error of kind usage when geometry is null, and of kind input when A ≤ 0,
    ///         l_g ≤ 0 or |axis| ≤ 10⁻¹⁴
    RebarBridge(mesh::Cell<dim>* geometry,
                Material<mat::Uniaxial> material,
                std::array<double, dim> local_coordinates,
                Eigen::Vector3d axis,
                double area,
                double gauge_length,
                BridgeOptions options)
        : geometry_{geometry},
          material_{material.point()},
          law_kind_{BridgeLaw::material_strain},
          local_coordinates_{local_coordinates},
          axis_{std::move(axis)},
          area_{area},
          gauge_length_{gauge_length},
          options_{options},
          axis_frame_kind_{options.axis_frame}
    {
        if (geometry_ == nullptr) {
            throw Error{ErrorKind::usage, "fall_n::xfem::RebarBridge: requires a host geometry."};
        }
        if (!(area_ > 0.0)) {
            throw Error{ErrorKind::input,
                        "fall_n::xfem::RebarBridge: requires a positive bar area."};
        }
        if (!(gauge_length_ > 0.0)) {
            throw Error{ErrorKind::input,
                        "fall_n::xfem::RebarBridge: requires a positive gauge length."};
        }
        const double norm = axis_.norm();
        if (norm <= 1.0e-14) {
            throw Error{ErrorKind::input,
                        "fall_n::xfem::RebarBridge: requires a non-zero bar axis."};
        }
        axis_ /= norm;
        dof_slots_ = make_dof_slots_();
    }

    /// Bridge with a uniaxial material and default options (fixed axis).
    ///
    /// \throws fall_n::Error as the form with options
    RebarBridge(mesh::Cell<dim>* geometry,
                Material<mat::Uniaxial> material,
                std::array<double, dim> local_coordinates,
                Eigen::Vector3d axis,
                double area,
                double gauge_length)
        : RebarBridge(geometry,
                      std::move(material),
                      local_coordinates,
                      std::move(axis),
                      area,
                      gauge_length,
                      BridgeOptions{})
    {
    }

    /// Bridge with the bounded slip law on the slip s.
    ///
    /// The axis may be the bar axis or any transfer direction, such as a dowel direction. The
    /// area only turns the force into the reported stress N/A, and the gauge length only turns
    /// the slip into the reported strain s/l_g.
    ///
    /// \param geometry                 host cell, not owned; it must outlive the bridge
    /// \param local_coordinates        ξ_c, natural coordinates of the crossing point [-]
    /// \param axis                     bridge axis e_s0, of any non-zero length
    /// \param area                     A [L²], > 0
    /// \param gauge_length             l_g [L], > 0
    /// \param bounded_slip_parameters  parameters of the slip law
    /// \param options                  shape threshold and axis frame
    /// \throws fall_n::Error of kind usage when geometry is null, and of kind input when A ≤ 0,
    ///         l_g ≤ 0, the stiffness is not positive or |axis| ≤ 10⁻¹⁴
    RebarBridge(mesh::Cell<dim>* geometry,
                std::array<double, dim> local_coordinates,
                Eigen::Vector3d axis,
                double area,
                double gauge_length,
                SlipParameters bounded_slip_parameters,
                BridgeOptions options)
        : geometry_{geometry},
          law_kind_{BridgeLaw::bounded_slip},
          slip_parameters_{bounded_slip_parameters},
          local_coordinates_{local_coordinates},
          axis_{std::move(axis)},
          area_{area},
          gauge_length_{gauge_length},
          options_{options},
          axis_frame_kind_{options.axis_frame}
    {
        if (geometry_ == nullptr) {
            throw Error{ErrorKind::usage, "fall_n::xfem::RebarBridge: requires a host geometry."};
        }
        if (!(area_ > 0.0)) {
            throw Error{ErrorKind::input,
                        "fall_n::xfem::RebarBridge: requires a positive bar area."};
        }
        if (!(gauge_length_ > 0.0)) {
            throw Error{ErrorKind::input,
                        "fall_n::xfem::RebarBridge: requires a positive gauge length."};
        }
        if (!(slip_parameters_.stiffness > 0.0)) {
            throw Error{ErrorKind::input,
                        "fall_n::xfem::RebarBridge: Bounded slip bridge requires positive initial "
                        "stiffness."};
        }
        const double norm = axis_.norm();
        if (norm <= 1.0e-14) {
            throw Error{ErrorKind::input,
                        "fall_n::xfem::RebarBridge: requires a non-zero bridge axis."};
        }
        axis_ /= norm;
        dof_slots_ = make_dof_slots_();
    }

    /// Bridge with the bounded slip law and default options (fixed axis).
    ///
    /// \throws fall_n::Error as the form with options
    RebarBridge(mesh::Cell<dim>* geometry,
                std::array<double, dim> local_coordinates,
                Eigen::Vector3d axis,
                double area,
                double gauge_length,
                SlipParameters bounded_slip_parameters)
        : RebarBridge(geometry,
                      local_coordinates,
                      std::move(axis),
                      area,
                      gauge_length,
                      bounded_slip_parameters,
                      BridgeOptions{})
    {
    }

    /// Number of nodes of the host cell.
    [[nodiscard]] constexpr std::size_t num_nodes() const noexcept
    {
        return geometry_->num_nodes();
    }

    /// Number of integration points, 1: the crossing point.
    [[nodiscard]] constexpr std::size_t num_points() const noexcept { return 1; }

    /// DMPlex point id of the host cell.
    [[nodiscard]] constexpr PetscInt plex_id() const noexcept { return geometry_->plex_id(); }

    /// A, bar area [L²].
    [[nodiscard]] double area() const noexcept { return area_; }
    /// l_g, gauge length [L].
    [[nodiscard]] double gauge_length() const noexcept { return gauge_length_; }
    /// e_s0, unit bridge axis in the reference frame [-].
    [[nodiscard]] const Eigen::Vector3d& axis() const noexcept { return axis_; }

    /// Declares the displacement and the enriched unknowns of the crossed plane on every host node
    /// with |N_I(ξ_c)| > min_shape, before the model numbers its unknowns.
    ///
    /// \param map  map of the model
    void declare_dofs(DofMap& map) const
    {
        for (std::size_t i = 0; i < num_nodes(); ++i) {
            if (std::abs(shape_(i)) <= options_.min_shape) {
                continue;
            }
            const auto node = static_cast<std::size_t>(geometry_->node_id(i));
            map.declare<elem::Displacement<dim>>(node);
            map.declare<EnrichedDisplacement<dim>>(node, options_.plane);
        }
    }

    /// Reads the indices of the unknowns of the bridge, in slot order. They stay with it.
    ///
    /// \param map  map of the model, after DofMap::set_up()
    /// \throws fall_n::Error of kind usage when a host node lacks the displacement (corotated
    ///         frame) or the enriched unknowns of the crossed plane
    void index_dofs(const DofMap& map)
    {
        dof_indices_.clear();
        dof_indices_.reserve(dof_slots_.size());
        for (const DofSlot& slot : dof_slots_) {
            const auto node = static_cast<std::size_t>(geometry_->node_id(slot.node));
            const mesh::DofRange dofs =
                slot.kind == DofSlotKind::host_frame
                    ? map.dofs<elem::Displacement<dim>>(node)
                    : map.dofs<EnrichedDisplacement<dim>>(node, options_.plane);
            if (dofs.empty()) {
                throw Error{ErrorKind::usage,
                            std::format("fall_n::xfem::RebarBridge::index_dofs: node {} lacks the "
                                        "displacement or the enriched unknowns of plane {}",
                                        node, options_.plane)};
            }
            dof_indices_.push_back(dofs[static_cast<PetscInt>(slot.component)]);
        }
    }

    /// Element DOFs u_e read from a local PETSc vector, in slot order [L].
    ///
    /// \param u_local  local PETSc vector of the model DOFs, not owned
    /// \throws fall_n::Error of kind usage before index_dofs(map)
    [[nodiscard]] Eigen::VectorXd gather(petsc::DofField u_local) const
    {
        const auto& indices = dofs();
        Eigen::VectorXd u_e(indices.size());
        FALL_N_PETSC_CHECK(VecGetValues(u_local, static_cast<PetscInt>(indices.size()),
                                        indices.data(), u_e.data()));
        return u_e;
    }

    /// Internal force f = N ∂s/∂u_e at u_e [F], from the committed state.
    ///
    /// \throws fall_n::Error of kind usage when u_e does not have one entry per slot
    [[nodiscard]] Eigen::VectorXd internal_force(const Eigen::VectorXd& u_e)
    {
        if (u_e.size() != static_cast<Eigen::Index>(dof_slots_.size())) {
            throw Error{
                ErrorKind::usage,
                "fall_n::xfem::RebarBridge::internal_force: local vector has incompatible size."};
        }
        return local_force_vector_(u_e);
    }

    /// Tangent K_T = (dN/ds) ∂s/∂u_e ⊗ ∂s/∂u_e at u_e [F/L].
    ///
    /// With the corotated axis and axis_tangent set, the host-slot columns are finite
    /// differences of f. Otherwise the axis is frozen and those columns are zero.
    ///
    /// \throws fall_n::Error of kind usage when u_e does not have one entry per slot
    [[nodiscard]] Eigen::MatrixXd K_T(const Eigen::VectorXd& u_e)
    {
        if (u_e.size() != static_cast<Eigen::Index>(dof_slots_.size())) {
            throw Error{ErrorKind::usage,
                        "fall_n::xfem::RebarBridge::K_T: local vector has incompatible size."};
        }
        const auto response = bridge_response_(u_e);
        const Eigen::VectorXd G = slip_gradient_(u_e);
        Eigen::MatrixXd K = response.tangent * (G * G.transpose());
        add_axis_tangent_(K, u_e, response.force * G);
        return K;
    }

    /// Stiffness before any history, at u = 0 [F/L]: virgin bar, or a bond that has not
    /// slipped. The bridge carries no force there, so the rotation of the host axis adds
    /// nothing.
    [[nodiscard]] Eigen::MatrixXd initial_stiffness_matrix()
    {
        const double stiffness_mn_per_m =
            law_kind_ == BridgeLaw::bounded_slip
                ? evaluate_slip_law(slip_parameters_, SlipVariables{}, 0.0).tangent
                : area_ * material_.value().initial_tangent()(0, 0) / gauge_length_;
        const Eigen::VectorXd u_zero =
            Eigen::VectorXd::Zero(static_cast<Eigen::Index>(dof_slots_.size()));
        const Eigen::VectorXd G = slip_gradient_(u_zero);
        return stiffness_mn_per_m * (G * G.transpose());
    }

    /// Adds f(u_e) to the local vector f_local at the element DOFs (ADD_VALUES).
    void add_internal_force(petsc::DofField u_local, petsc::DofField f_local)
    {
        const auto u_e = gather(u_local);
        const auto f_e = internal_force(u_e);
        FALL_N_PETSC_CHECK(VecSetValues(f_local, static_cast<PetscInt>(dof_indices_.size()),
                                        dof_indices_.data(), f_e.data(), ADD_VALUES));
    }

    /// Adds K_T(u_e) to K with local indices (MatSetValuesLocal, ADD_VALUES).
    void add_K_T(petsc::DofField u_local, Mat K)
    {
        const auto u_e = gather(u_local);
        const auto K_e = K_T(u_e);
        FALL_N_PETSC_CHECK(petsc::add_matrix(K, dofs(), K_e));
    }

    /// Adds the initial stiffness to K with local indices (MatSetValuesLocal, ADD_VALUES).
    void add_K(Mat K)
    {
        const auto& indices = dofs();
        const auto K_e = initial_stiffness_matrix();
        FALL_N_PETSC_CHECK(petsc::add_matrix(K, indices, K_e));
    }

    /// Commits the state at u_local: the bounded-slip state, or the material at ε = s/l_g.
    void commit(petsc::DofField u_local)
    {
        const auto u_e = gather(u_local);
        if (law_kind_ == BridgeLaw::bounded_slip) {
            bounded_slip_state_ = bridge_response_(u_e).bounded_state;
            return;
        }
        const auto eps = strain_state_(u_e);
        (void)material_->commit(eps);
    }

    /// Reverts the material to its committed state. The bounded-slip state changes only in
    /// commit, so it holds its committed value already.
    void revert()
    {
        if (material_.has_value()) {
            material_->revert();
        }
    }

    /// Lists the accepted state of the element, for a checkpoint (elem::StateListing): its
    /// material point and the bounded slip.
    ///
    /// \param visit  callable that takes the fields
    template <class Visitor>
    void each_variable(Visitor&& visit)
    {
        visit(material_, bounded_slip_state_);
    }

    /// Takes the committed history of another bridge (elem::HistoryTaking): that of its material
    /// point, or the plastic slip and the back force of the bounded slip law. The bridge keeps
    /// its own law.
    ///
    /// \param other  bridge that gives its history, on a cell of any domain
    /// \return false when the two bridges have different laws, or when their materials keep
    ///         variables of different types; nothing has then changed
    [[nodiscard]] bool take_history(const RebarBridge& other)
    {
        if (law_kind_ != other.law_kind_) {
            return false;
        }
        if (law_kind_ == BridgeLaw::bounded_slip) {
            bounded_slip_state_ = other.bounded_slip_state_;
            return true;
        }
        return material_->take_history(other.material_->history());
    }

    /// Local PETSc indices of the element DOFs, in slot order.
    ///
    /// \throws fall_n::Error of kind usage before index_dofs(map)
    [[nodiscard]] const std::vector<PetscInt>& dofs() const
    {
        if (dof_indices_.empty()) {
            throw Error{ErrorKind::usage,
                        "fall_n::xfem::RebarBridge: the bridge has no indices of unknowns yet; "
                        "call index_dofs(map) after DofMap::set_up()"};
        }
        return dof_indices_;
    }

    /// One PointRecord at the crossing point for the element DOFs u_e.
    ///
    /// The first strain component is ε = s/l_g and the first stress component is σ(ε) for
    /// material_strain or N/A for bounded_slip, the others zero. The material fields come with
    /// the record when the bridge has a material.
    [[nodiscard]] std::vector<elem::PointRecord> fields(const Eigen::VectorXd& u_e) const
    {
        auto& self = const_cast<RebarBridge&>(*this);
        const auto eps = self.strain_state_(u_e);
        const auto response = self.bridge_response_(u_e);

        elem::PointRecord rec;
        rec.strain = {eps.components(), 0.0, 0.0, 0.0, 0.0, 0.0};
        rec.stress = {response.stress, 0.0, 0.0, 0.0, 0.0, 0.0};
        if (material_.has_value()) {
            rec.fields = material_->named_fields();
        }
        return {std::move(rec)};
    }

    /// fields for the element DOFs read from a local PETSc vector.
    [[nodiscard]] std::vector<elem::PointRecord> fields(petsc::DofField u_local) const
    {
        auto& self = const_cast<RebarBridge&>(*this);
        return fields(self.gather(u_local));
    }
};

} // namespace fall_n::xfem
