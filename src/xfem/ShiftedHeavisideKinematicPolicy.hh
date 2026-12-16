#ifndef FALL_N_XFEM_SHIFTED_HEAVISIDE_KINEMATIC_POLICY_HH
#define FALL_N_XFEM_SHIFTED_HEAVISIDE_KINEMATIC_POLICY_HH

#include <fall_n/kin/Formulation.hh>
#include <fall_n/kin/Evaluation.hh>
#include <fall_n/kin/gradients.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/kin/TotalLagrangian.hh>
#include <fall_n/kin/UpdatedLagrangian.hh>
#include <fall_n/kin/Corotational.hh>
#include <fall_n/kin/assembly.hh>

#include <Eigen/Dense>

#include <concepts>
#include <cstddef>
#include <span>
#include <type_traits>

namespace fall_n::xfem {

// Shifted-Heaviside XFEM kinematics are expressed as a slot-provider contract:
//
//   u_h(X) = sum_I N_I u_I
//          + sum_{I in E} N_I (H(X) - H(X_I)) a_I.
//
// Standard DOFs have enrichment_scale = 1. Enriched DOFs receive
// enrichment_scale = H(X) - H(X_I). The same slot layout is then passed to
// small-strain, corotational, TL, or UL policies without changing the element
// class. TL/UL are intentionally marked as guarded audit paths because the
// cohesive surface work, crack-frame evolution, and material-history measures
// still need promotion-level finite-strain validation.
struct ShiftedHeavisideKinematicSlot {
    std::size_t node{0};
    std::size_t component{0};
    double enrichment_scale{1.0};
};

template <typename Policy>
struct ShiftedHeavisideKinematicPolicyTraits {
    static constexpr bool available = false;
    static constexpr bool corotates_bulk = false;
    static constexpr bool corotates_crack_frame = false;
    static constexpr bool guarded_finite_strain_audit = false;
};

template <>
struct ShiftedHeavisideKinematicPolicyTraits<kin::SmallStrain> {
    static constexpr bool available = true;
    static constexpr bool corotates_bulk = false;
    static constexpr bool corotates_crack_frame = false;
    static constexpr bool guarded_finite_strain_audit = false;
};

template <>
struct ShiftedHeavisideKinematicPolicyTraits<kin::detail::Corotational> {
    static constexpr bool available = true;
    static constexpr bool corotates_bulk = true;
    static constexpr bool corotates_crack_frame = true;
    static constexpr bool guarded_finite_strain_audit = false;
};

template <>
struct ShiftedHeavisideKinematicPolicyTraits<kin::TotalLagrangian> {
    static constexpr bool available = true;
    static constexpr bool corotates_bulk = false;
    static constexpr bool corotates_crack_frame = false;
    static constexpr bool guarded_finite_strain_audit = true;
};

template <>
struct ShiftedHeavisideKinematicPolicyTraits<kin::UpdatedLagrangian> {
    static constexpr bool available = true;
    static constexpr bool corotates_bulk = false;
    static constexpr bool corotates_crack_frame = false;
    static constexpr bool guarded_finite_strain_audit = true;
};

template <typename Policy>
concept ShiftedHeavisideKinematicPolicy =
    kin::Formulation<Policy> &&
    ShiftedHeavisideKinematicPolicyTraits<Policy>::available;

template <typename>
inline constexpr bool dependent_false_v = false;

}  // namespace fall_n::xfem

namespace fall_n::xfem::detail {

template <std::size_t dim, typename SlotProvider>
[[nodiscard]] inline auto compute_shifted_heaviside_B_from_slot_provider(
    const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad,
    std::size_t slot_count,
    SlotProvider&& slot_at)
    -> Eigen::Matrix<double,
                     static_cast<int>(math::voigt_size<dim>()),
                     Eigen::Dynamic>
{
    constexpr auto NV = math::voigt_size<dim>();
    using BMatrixT =
        Eigen::Matrix<double, static_cast<int>(NV), Eigen::Dynamic>;

    BMatrixT B = BMatrixT::Zero(
        static_cast<Eigen::Index>(NV),
        static_cast<Eigen::Index>(slot_count));

    for (std::size_t local_col = 0; local_col < slot_count; ++local_col) {
        const auto slot = slot_at(local_col);
        const auto I = static_cast<Eigen::Index>(slot.node);
        const auto col = static_cast<Eigen::Index>(local_col);
        const double scale = slot.enrichment_scale;

        if constexpr (dim == 1) {
            if (slot.component == 0) {
                B(0, col) = scale * grad(I, 0);
            }
        } else if constexpr (dim == 2) {
            const double gx = scale * grad(I, 0);
            const double gy = scale * grad(I, 1);
            if (slot.component == 0) {
                B(0, col) = gx;
                B(2, col) = gy;
            } else if (slot.component == 1) {
                B(1, col) = gy;
                B(2, col) = gx;
            }
        } else if constexpr (dim == 3) {
            const double gx = scale * grad(I, 0);
            const double gy = scale * grad(I, 1);
            const double gz = scale * grad(I, 2);
            if (slot.component == 0) {
                B(0, col) = gx;
                B(4, col) = gz;
                B(5, col) = gy;
            } else if (slot.component == 1) {
                B(1, col) = gy;
                B(3, col) = gz;
                B(5, col) = gx;
            } else if (slot.component == 2) {
                B(2, col) = gz;
                B(3, col) = gy;
                B(4, col) = gx;
            }
        }
    }
    return B;
}

}  // namespace fall_n::xfem::detail

namespace fall_n::xfem {

template <std::size_t dim>
[[nodiscard]] inline auto compute_shifted_heaviside_B_from_gradients(
    const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad,
    std::span<const ShiftedHeavisideKinematicSlot> slots)
    -> Eigen::Matrix<double,
                     static_cast<int>(math::voigt_size<dim>()),
                     Eigen::Dynamic>
{
    return detail::compute_shifted_heaviside_B_from_slot_provider<dim>(
        grad,
        slots.size(),
        [&](std::size_t i) -> ShiftedHeavisideKinematicSlot {
            return slots[i];
        });
}

template <std::size_t dim, typename SlotProvider>
[[nodiscard]] inline auto
compute_shifted_heaviside_total_lagrangian_B_from_slot_provider(
    const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad,
    std::size_t slot_count,
    SlotProvider&& slot_at,
    const math::Tensor2<dim>& F)
    -> Eigen::Matrix<double,
                     static_cast<int>(math::voigt_size<dim>()),
                     Eigen::Dynamic>
{
    constexpr auto NV = math::voigt_size<dim>();
    using BMatrixT =
        Eigen::Matrix<double, static_cast<int>(NV), Eigen::Dynamic>;

    BMatrixT B = BMatrixT::Zero(
        static_cast<Eigen::Index>(NV),
        static_cast<Eigen::Index>(slot_count));
    const auto& F_mat = F.matrix();

    for (std::size_t local_col = 0; local_col < slot_count; ++local_col) {
        const auto slot = slot_at(local_col);
        const auto I = static_cast<Eigen::Index>(slot.node);
        const auto k = static_cast<Eigen::Index>(slot.component);
        const auto col = static_cast<Eigen::Index>(local_col);
        const double G0 = slot.enrichment_scale * grad(I, 0);

        if constexpr (dim == 1) {
            if (slot.component == 0) {
                B(0, col) = F_mat(0, 0) * G0;
            }
        } else if constexpr (dim == 2) {
            const double G1 = slot.enrichment_scale * grad(I, 1);
            if (slot.component < dim) {
                B(0, col) = F_mat(k, 0) * G0;
                B(1, col) = F_mat(k, 1) * G1;
                B(2, col) = F_mat(k, 0) * G1 + F_mat(k, 1) * G0;
            }
        } else if constexpr (dim == 3) {
            const double G1 = slot.enrichment_scale * grad(I, 1);
            const double G2 = slot.enrichment_scale * grad(I, 2);
            if (slot.component < dim) {
                B(0, col) = F_mat(k, 0) * G0;
                B(1, col) = F_mat(k, 1) * G1;
                B(2, col) = F_mat(k, 2) * G2;
                B(3, col) = F_mat(k, 1) * G2 + F_mat(k, 2) * G1;
                B(4, col) = F_mat(k, 0) * G2 + F_mat(k, 2) * G0;
                B(5, col) = F_mat(k, 0) * G1 + F_mat(k, 1) * G0;
            }
        }
    }
    return B;
}

}  // namespace fall_n::xfem

namespace fall_n::xfem::detail {

template <std::size_t dim, typename SlotProvider>
[[nodiscard]] inline math::Tensor2<dim>
compute_shifted_heaviside_deformation_gradient_from_slot_provider(
    const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad,
    std::size_t slot_count,
    SlotProvider&& slot_at,
    const Eigen::VectorXd& u_e)
{
    using MatrixT =
        Eigen::Matrix<double, static_cast<int>(dim), static_cast<int>(dim)>;
    MatrixT F = MatrixT::Identity();

    for (std::size_t local_col = 0; local_col < slot_count; ++local_col) {
        const auto slot = slot_at(local_col);
        const auto I = static_cast<Eigen::Index>(slot.node);
        const auto i = static_cast<Eigen::Index>(slot.component);
        const double u = u_e[static_cast<Eigen::Index>(local_col)];
        for (std::size_t j = 0; j < dim; ++j) {
            F(i, static_cast<Eigen::Index>(j)) +=
                u * slot.enrichment_scale *
                grad(I, static_cast<Eigen::Index>(j));
        }
    }
    return math::Tensor2<dim>{F};
}

}  // namespace fall_n::xfem::detail

namespace fall_n::xfem {

template <std::size_t dim>
[[nodiscard]] inline math::Tensor2<dim>
compute_shifted_heaviside_deformation_gradient_from_gradients(
    const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad,
    std::span<const ShiftedHeavisideKinematicSlot> slots,
    const Eigen::VectorXd& u_e)
{
    return detail::compute_shifted_heaviside_deformation_gradient_from_slot_provider<
        dim>(
        grad,
        slots.size(),
        [&](std::size_t i) -> ShiftedHeavisideKinematicSlot {
            return slots[i];
        },
        u_e);
}

}  // namespace fall_n::xfem

namespace fall_n::xfem::detail {

template <typename KinematicPolicy, std::size_t dim, typename SlotProvider>
    requires ShiftedHeavisideKinematicPolicy<KinematicPolicy>
[[nodiscard]] inline kin::Evaluation<dim>
evaluate_shifted_heaviside_kinematics_from_slot_provider(
    const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad,
    std::size_t slot_count,
    SlotProvider&& slot_at,
    const Eigen::VectorXd& u_e)
{
    kin::Evaluation<dim> gp;
    gp.B = compute_shifted_heaviside_B_from_slot_provider<dim>(
        grad,
        slot_count,
        slot_at);

    if constexpr (std::same_as<KinematicPolicy, kin::SmallStrain>) {
        gp.strain = gp.B * u_e;
        gp.F = math::Tensor2<dim>::identity();
        gp.detF = 1.0;
        return gp;
    } else if constexpr (std::same_as<KinematicPolicy,
                                      kin::detail::Corotational>) {
        gp.F =
            compute_shifted_heaviside_deformation_gradient_from_slot_provider<
                dim>(
                grad,
                slot_count,
                slot_at,
                u_e);
        gp.detF = gp.F.determinant();
        gp.rotation =
            kin::detail::Corotational::extract_rotation<dim>(gp.F);
        gp.strain =
            kin::detail::Corotational::corotated_strain<dim>(
                gp.F,
                gp.rotation)
                .voigt_engineering();
        // B from the rotated gradients R ∂N/∂X, as in kin::detail::Corotational: with the
        // stress rotated to R σ̂ Rᵀ, Bᵀ gives the frozen-R nodal forces R σ̂ ∂N_I/∂X.
        gp.B = compute_shifted_heaviside_B_from_slot_provider<dim>(
            Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>(
                grad * gp.rotation.matrix().transpose()),
            slot_count,
            slot_at);
        return gp;
    } else if constexpr (std::same_as<KinematicPolicy,
                                      kin::TotalLagrangian>) {
        gp.F =
            compute_shifted_heaviside_deformation_gradient_from_slot_provider<
                dim>(
                grad,
                slot_count,
                slot_at,
                u_e);
        gp.detF = gp.F.determinant();
        gp.strain =
            math::green_lagrange(gp.F).voigt_engineering();
        gp.B = compute_shifted_heaviside_total_lagrangian_B_from_slot_provider<
            dim>(
            grad,
            slot_count,
            slot_at,
            gp.F);
        return gp;
    } else if constexpr (std::same_as<KinematicPolicy,
                                      kin::UpdatedLagrangian>) {
        gp.F =
            compute_shifted_heaviside_deformation_gradient_from_slot_provider<
                dim>(
                grad,
                slot_count,
                slot_at,
                u_e);
        gp.detF = gp.F.determinant();
        const auto grad_x =
            kin::UpdatedLagrangian::spatial_gradients<dim>(
                grad,
                gp.F);
        gp.strain =
            math::almansi(gp.F).voigt_engineering();
        gp.B = compute_shifted_heaviside_B_from_slot_provider<dim>(
            grad_x,
            slot_count,
            slot_at);
        return gp;
    } else {
        static_assert(
            dependent_false_v<KinematicPolicy>,
            "Unsupported shifted-Heaviside XFEM kinematic policy.");
    }
}

}  // namespace fall_n::xfem::detail

namespace fall_n::xfem {

template <typename KinematicPolicy, std::size_t dim>
    requires ShiftedHeavisideKinematicPolicy<KinematicPolicy>
[[nodiscard]] inline kin::Evaluation<dim>
evaluate_shifted_heaviside_kinematics_from_gradients(
    const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad,
    std::span<const ShiftedHeavisideKinematicSlot> slots,
    const Eigen::VectorXd& u_e)
{
    return detail::evaluate_shifted_heaviside_kinematics_from_slot_provider<
        KinematicPolicy,
        dim>(
        grad,
        slots.size(),
        [&](std::size_t i) -> ShiftedHeavisideKinematicSlot {
            return slots[i];
        },
        u_e);
}

} // namespace fall_n::xfem

#endif // FALL_N_XFEM_SHIFTED_HEAVISIDE_KINEMATIC_POLICY_HH
