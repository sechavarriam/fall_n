// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Shifted-Heaviside kinematics of the XFEM solid for each kinematic formulation: xfem::DofSlot
/// (one column of B), the concept xfem::Formulation, and B, F and the kinematic state of the
/// enriched field under small strain, corotational, total and updated Lagrangian kinematics
/// [FriesBelytschko2010_XFEMreview], [BonetWood2008]. The three nonlinear formulations are
/// experimental with the enrichment.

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
#include <vector>

namespace fall_n::xfem {

/// One column of the element vectors: a node, a displacement component and its enrichment factor.
///
/// The enriched field is
///     u_h(X) = Σ_I N_I u_I + Σ_{I∈E} N_I (H(X) − H(X_I)) a_I,
/// so every column contributes scale · N_I to component `component` of u_h, with scale = 1 for
/// a standard DOF u_I and scale = ψ_I(X) = H(X) − H(X_I) at the evaluation point X for an
/// enriched DOF a_I [FriesBelytschko2010_XFEMreview]. The same list of slots feeds every
/// kinematic formulation, so the element class does not depend on the formulation.
struct DofSlot {
    /// I, local index of the node in the cell [-].
    std::size_t node{0};
    /// k, displacement component of the column, 0 ≤ k < dim [-].
    std::size_t component{0};
    /// Factor of N_I in the column [-]: 1 for a standard DOF, ψ_I(X) for an enriched DOF.
    double scale{1.0};
};

/// Kinematic formulation usable by the shifted-Heaviside solid: a kin::Formulation in three
/// dimensions that is one of the four formulations whose enriched kinematics detail::kinematics
/// implements, kin::SmallStrain, kin::detail::Corotational, kin::TotalLagrangian and
/// kin::UpdatedLagrangian.
///
/// The enriched field builds its own B, F and strain for each formulation from the shifted
/// Heaviside columns, so a continuum formulation outside the four is rejected here, even when
/// elem::Continuum accepts it. It refines kin::Formulation, so a model of it can replace a
/// kin::Formulation argument.
template <typename Policy>
concept Formulation =
    kin::Formulation<Policy> &&
    (std::same_as<Policy, kin::SmallStrain> || std::same_as<Policy, kin::detail::Corotational> ||
     std::same_as<Policy, kin::TotalLagrangian> || std::same_as<Policy, kin::UpdatedLagrangian>);

/// False for every type. A static_assert on it fails only in an instantiated branch.
template <typename>
inline constexpr bool dependent_false_v = false;

} // namespace fall_n::xfem

namespace fall_n::xfem::detail {

/// Strain–displacement operator of the columns of a slot provider, with Voigt rows.
///
/// Column j holds the symmetric gradient of scale_j N_I e_k. In 3D, with g = scale ∂N_I/∂X and
/// the rows {11, 22, 33, 23, 13, 12} (engineering shear), component x gives
/// {g_x, 0, 0, 0, g_z, g_y}, y gives {0, g_y, 0, g_z, 0, g_x} and z gives {0, 0, g_z, g_y, g_x, 0}.
/// The gradients chosen by the caller give B₀ (∂N/∂X), the corotated B_R (R ∂N/∂X) or the
/// spatial B_x (∂N/∂x).
///
/// \tparam dim           spatial dimension, 1, 2 or 3
/// \tparam SlotProvider  callable j ↦ DofSlot for 0 ≤ j < slot_count
/// \param grad        shape-function gradients, one row per node [1/L]
/// \param slot_count  number of columns
/// \param slot_at     slot provider
/// \return B, voigt_size(dim) × slot_count [1/L]
/// \pre slot.node < grad.rows() (not checked). A component ≥ dim leaves its column zero.
template <std::size_t dim, typename SlotProvider>
[[nodiscard]] inline auto
strain_operator(const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad,
                std::size_t slot_count,
                SlotProvider&& slot_at)
    -> Eigen::Matrix<double, static_cast<int>(math::voigt_size<dim>()), Eigen::Dynamic>
{
    constexpr auto NV = math::voigt_size<dim>();
    using StrainMatrix = Eigen::Matrix<double, static_cast<int>(NV), Eigen::Dynamic>;

    StrainMatrix B =
        StrainMatrix::Zero(static_cast<Eigen::Index>(NV), static_cast<Eigen::Index>(slot_count));

    for (std::size_t local_col = 0; local_col < slot_count; ++local_col) {
        const auto slot = slot_at(local_col);
        const auto I = static_cast<Eigen::Index>(slot.node);
        const auto col = static_cast<Eigen::Index>(local_col);
        const double scale = slot.scale;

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

/// Total Lagrangian operator B(F), with δE = B(F) δu, of the columns of a slot provider
/// [BonetWood2008].
///
/// With G = scale ∂N_I/∂X, column (I, k) has in 3D the rows F_k1 G_1, F_k2 G_2, F_k3 G_3,
/// F_k2 G_3 + F_k3 G_2, F_k1 G_3 + F_k3 G_1 and F_k1 G_2 + F_k2 G_1, in the Voigt order
/// {11, 22, 33, 23, 13, 12}.
///
/// \tparam SlotProvider  callable j ↦ DofSlot for 0 ≤ j < slot_count
/// \param grad        material gradients ∂N/∂X, one row per node [1/L]
/// \param slot_count  number of columns
/// \param slot_at     slot provider
/// \param F           deformation gradient at the point [-]
/// \return B(F), voigt_size(dim) × slot_count [1/L]
template <std::size_t dim, typename SlotProvider>
[[nodiscard]] inline auto
lagrangian_operator(const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad,
                    std::size_t slot_count,
                    SlotProvider&& slot_at,
                    const math::Tensor2<dim>& F)
    -> Eigen::Matrix<double, static_cast<int>(math::voigt_size<dim>()), Eigen::Dynamic>
{
    constexpr auto NV = math::voigt_size<dim>();
    using StrainMatrix = Eigen::Matrix<double, static_cast<int>(NV), Eigen::Dynamic>;

    StrainMatrix B =
        StrainMatrix::Zero(static_cast<Eigen::Index>(NV), static_cast<Eigen::Index>(slot_count));
    const auto& F_mat = F.matrix();

    for (std::size_t local_col = 0; local_col < slot_count; ++local_col) {
        const auto slot = slot_at(local_col);
        const auto I = static_cast<Eigen::Index>(slot.node);
        const auto k = static_cast<Eigen::Index>(slot.component);
        const auto col = static_cast<Eigen::Index>(local_col);
        const double G0 = slot.scale * grad(I, 0);

        if constexpr (dim == 1) {
            if (slot.component == 0) {
                B(0, col) = F_mat(0, 0) * G0;
            }
        } else if constexpr (dim == 2) {
            const double G1 = slot.scale * grad(I, 1);
            if (slot.component < dim) {
                B(0, col) = F_mat(k, 0) * G0;
                B(1, col) = F_mat(k, 1) * G1;
                B(2, col) = F_mat(k, 0) * G1 + F_mat(k, 1) * G0;
            }
        } else if constexpr (dim == 3) {
            const double G1 = slot.scale * grad(I, 1);
            const double G2 = slot.scale * grad(I, 2);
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

/// Initial-stress stiffness K_σ of the columns of a slot provider [BonetWood2008].
///
/// With g_j = scale_j ∇N_I the gradient row of the node of column j in the variables of grad,
/// scaled like the column,
///     (K_σ)_ab = δ(k_a, k_b) g_aᵀ Σ g_b,
/// with k the displacement component of a column and Σ the stress matrix. Material gradients
/// with S give the total Lagrangian K_σ per unit reference volume, spatial gradients with σ the
/// updated Lagrangian one per unit current volume.
///
/// \tparam dim           spatial dimension, 1, 2 or 3
/// \tparam SlotProvider  callable j ↦ DofSlot for 0 ≤ j < slot_count
/// \param grad        shape-function gradients, one row per node [1/L]
/// \param slot_count  number of columns
/// \param slot_at     slot provider
/// \param stress      symmetric stress matrix Σ [F/L²]
/// \return K_σ, slot_count × slot_count [F/L⁴]; a column of component ≥ dim stays zero
template <std::size_t dim, typename SlotProvider>
[[nodiscard]] inline Eigen::MatrixXd initial_stress_stiffness(
    const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad,
    std::size_t slot_count,
    SlotProvider&& slot_at,
    const Eigen::Matrix<double, static_cast<int>(dim), static_cast<int>(dim)>& stress)
{
    using Gradient = Eigen::Vector<double, static_cast<int>(dim)>;
    const auto n = static_cast<Eigen::Index>(slot_count);
    std::vector<Gradient> stressed(slot_count, Gradient::Zero());
    std::vector<Gradient> gradients(slot_count, Gradient::Zero());
    std::vector<std::size_t> components(slot_count, dim);
    for (std::size_t j = 0; j < slot_count; ++j) {
        const auto slot = slot_at(j);
        if (slot.component >= dim) {
            continue;
        }
        gradients[j] = slot.scale * grad.row(static_cast<Eigen::Index>(slot.node)).transpose();
        stressed[j] = stress * gradients[j];
        components[j] = slot.component;
    }

    Eigen::MatrixXd K = Eigen::MatrixXd::Zero(n, n);
    for (std::size_t a = 0; a < slot_count; ++a) {
        if (components[a] >= dim) {
            continue;
        }
        for (std::size_t b = 0; b < slot_count; ++b) {
            if (components[b] == components[a]) {
                K(static_cast<Eigen::Index>(a), static_cast<Eigen::Index>(b)) =
                    gradients[a].dot(stressed[b]);
            }
        }
    }
    return K;
}

/// Deformation gradient F = I + Σ_j u_j scale_j e_k ⊗ ∂N_I/∂X of the enriched field [-].
///
/// \tparam SlotProvider  callable j ↦ DofSlot for 0 ≤ j < slot_count
/// \param grad        material gradients ∂N/∂X, one row per node [1/L]
/// \param slot_count  number of columns
/// \param slot_at     slot provider
/// \param u_e         element DOFs in slot order [L]
template <std::size_t dim, typename SlotProvider>
[[nodiscard]] inline math::Tensor2<dim>
deformation_gradient(const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad,
                     std::size_t slot_count,
                     SlotProvider&& slot_at,
                     const Eigen::VectorXd& u_e)
{
    using SquareMatrix = Eigen::Matrix<double, static_cast<int>(dim), static_cast<int>(dim)>;
    SquareMatrix F = SquareMatrix::Identity();

    for (std::size_t local_col = 0; local_col < slot_count; ++local_col) {
        const auto slot = slot_at(local_col);
        const auto I = static_cast<Eigen::Index>(slot.node);
        const auto i = static_cast<Eigen::Index>(slot.component);
        const double u = u_e[static_cast<Eigen::Index>(local_col)];
        for (std::size_t j = 0; j < dim; ++j) {
            F(i, static_cast<Eigen::Index>(j)) +=
                u * slot.scale * grad(I, static_cast<Eigen::Index>(j));
        }
    }
    return math::Tensor2<dim>{F};
}

/// Kinematic state of the enriched field at one point under KinematicPolicy.
///
///  - SmallStrain: B₀ from ∂N/∂X, ε = B₀ u_e, F = I, det F = 1.
///  - Corotational: F, det F, the polar rotation R of F, the corotated strain and B_R from
///    R ∂N/∂X.
///  - TotalLagrangian: F, det F, E = ½(C − I) and B(F).
///  - UpdatedLagrangian: F, det F, e = ½(I − b⁻¹) and B_x from ∂N/∂x.
/// The three nonlinear branches are experimental with the enrichment.
///
/// \tparam KinematicPolicy  model of xfem::Formulation
/// \tparam SlotProvider     callable j ↦ DofSlot for 0 ≤ j < slot_count
/// \param grad        material gradients ∂N/∂X, one row per node [1/L]
/// \param slot_count  number of columns
/// \param slot_at     slot provider
/// \param u_e         element DOFs in slot order [L]
template <typename KinematicPolicy, std::size_t dim, typename SlotProvider>
    requires Formulation<KinematicPolicy>
[[nodiscard]] inline kin::Evaluation<dim>
kinematics(const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad,
           std::size_t slot_count,
           SlotProvider&& slot_at,
           const Eigen::VectorXd& u_e)
{
    kin::Evaluation<dim> gp;
    gp.B = strain_operator<dim>(grad, slot_count, slot_at);

    if constexpr (std::same_as<KinematicPolicy, kin::SmallStrain>) {
        gp.strain = gp.B * u_e;
        gp.F = math::Tensor2<dim>::identity();
        gp.detF = 1.0;
        return gp;
    } else if constexpr (std::same_as<KinematicPolicy, kin::detail::Corotational>) {
        gp.F = deformation_gradient<dim>(grad, slot_count, slot_at, u_e);
        gp.detF = gp.F.determinant();
        gp.rotation = kin::detail::Corotational::extract_rotation<dim>(gp.F);
        gp.strain =
            kin::detail::Corotational::corotated_strain<dim>(gp.F, gp.rotation).voigt_engineering();
        // B from the rotated gradients R ∂N/∂X, as in kin::detail::Corotational: with the
        // stress rotated to R σ̂ Rᵀ, Bᵀ gives the frozen-R nodal forces R σ̂ ∂N_I/∂X.
        gp.B = strain_operator<dim>(Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>(
                                        grad * gp.rotation.matrix().transpose()),
                                    slot_count, slot_at);
        return gp;
    } else if constexpr (std::same_as<KinematicPolicy, kin::TotalLagrangian>) {
        gp.F = deformation_gradient<dim>(grad, slot_count, slot_at, u_e);
        gp.detF = gp.F.determinant();
        gp.strain = math::green_lagrange(gp.F).voigt_engineering();
        gp.B = lagrangian_operator<dim>(grad, slot_count, slot_at, gp.F);
        return gp;
    } else if constexpr (std::same_as<KinematicPolicy, kin::UpdatedLagrangian>) {
        gp.F = deformation_gradient<dim>(grad, slot_count, slot_at, u_e);
        gp.detF = gp.F.determinant();
        const auto grad_x = kin::UpdatedLagrangian::spatial_gradients<dim>(grad, gp.F);
        gp.strain = math::almansi(gp.F).voigt_engineering();
        gp.B = strain_operator<dim>(grad_x, slot_count, slot_at);
        return gp;
    } else {
        static_assert(dependent_false_v<KinematicPolicy>,
                      "Unsupported shifted-Heaviside XFEM kinematic policy.");
    }
}

} // namespace fall_n::xfem::detail

namespace fall_n::xfem {

/// detail::kinematics for an explicit list of slots.
template <typename KinematicPolicy, std::size_t dim>
    requires Formulation<KinematicPolicy>
[[nodiscard]] inline kin::Evaluation<dim>
evaluate_kinematics(const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad,
                    std::span<const DofSlot> slots,
                    const Eigen::VectorXd& u_e)
{
    return detail::kinematics<KinematicPolicy, dim>(
        grad, slots.size(), [&](std::size_t i) -> DofSlot { return slots[i]; }, u_e);
}

} // namespace fall_n::xfem
