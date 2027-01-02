// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Total Lagrangian continuum formulation kin::TotalLagrangian: Green–Lagrange strain E with the
/// second Piola–Kirchhoff stress S on Ω₀, the matrix B(F) and the initial-stress stiffness K_σ,
/// and its FormulationTraits record [bathe2014_FiniteElementProcedures],
/// [BonetWood2008].

#include <array>
#include <cstddef>

#include <Eigen/Dense>

#include <fall_n/math/Tensor2.hh>
#include <fall_n/math/SymmetricTensor2.hh>
#include <fall_n/math/strain.hh>
#include <fall_n/kin/StrainMeasure.hh>
#include <fall_n/kin/Formulation.hh>
#include <fall_n/kin/Evaluation.hh>
#include <fall_n/kin/gradients.hh>
#include <fall_n/kin/SmallStrain.hh>

namespace fall_n::kin {

/// Total Lagrangian formulation: Green–Lagrange strain E with second Piola–Kirchhoff S on Ω₀.
///
/// With F = I + ∂u/∂X and E = ½(FᵀF − I), the internal virtual work ∫_Ω₀ S : δE dV gives
///     δE = B(F) δu,   f = ∫_Ω₀ B(F)ᵀ S dV,   K_T = ∫_Ω₀ B(F)ᵀ D B(F) dV + K_σ,
///     K_σ = ∫_Ω₀ Gᵀ Ŝ G dV,
/// where D = ∂S/∂E is the material tangent, G maps δu to the components ∂δu_a/∂X_j of the
/// displacement gradient and Ŝ = diag(S, …, S) holds one copy of S per displacement component
/// [bathe2014_FiniteElementProcedures], [BonetWood2008]. All integrals use the reference volume dV,
/// and the material receives E and returns S and D.
///
/// \ingroup kinematic_policies
struct TotalLagrangian {

    /// False: B(F) and E depend on u_e.
    static constexpr bool is_linear = false;
    /// True: the element adds K_σ from geometric_stiffness() with the stress S.
    static constexpr bool has_geometric_stiffness = true;
    /// False: the integrand is per unit reference volume; the element does not multiply by det F.
    static constexpr bool is_spatial = false;

    /// Deformation gradient F = I + Σ_I u_I ⊗ ∂N_I/∂X from material gradients.
    ///
    /// In components F_aj = δ_aj + Σ_I u_aI ∂N_I/∂X_j, where u_aI = u_e[I·dim + a] (zero-based).
    ///
    /// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
    /// \param grad  num_nodes × dim matrix of ∂N_I/∂X_j [1/L]
    /// \param u_e   element displacements [L], node by node
    /// \return      F [-]
    /// \pre         u_e has at least dim · num_nodes entries (not checked)
    template <std::size_t dim>
    static fall_n::math::Tensor2<dim>
    deformation_gradient(const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad,
                         const Eigen::VectorXd& u_e)
    {
        const auto num_nodes = static_cast<std::size_t>(grad.rows());
        auto F_mat =
            Eigen::Matrix<double, static_cast<int>(dim), static_cast<int>(dim)>::Identity().eval();

        for (std::size_t I = 0; I < num_nodes; ++I) {
            for (std::size_t i = 0; i < dim; ++i) {
                const double u_iI = u_e[static_cast<Eigen::Index>(I * dim + i)];
                for (std::size_t j = 0; j < dim; ++j) {
                    F_mat(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) +=
                        u_iI * grad(static_cast<Eigen::Index>(I), static_cast<Eigen::Index>(j));
                }
            }
        }
        return fall_n::math::Tensor2<dim>(F_mat);
    }

    /// Deformation gradient F = I + Σ_I u_I ⊗ ∂N_I/∂X at a natural point of a cell.
    ///
    /// \tparam dim       spatial dimension, 1 ≤ dim ≤ 3
    /// \param geo        cell of the element; non-owning, not null (not checked)
    /// \param num_nodes  number of nodes of the cell
    /// \param Xi         natural coordinates ξ of the point [-]
    /// \param u_e        element displacements [L], node by node (size not checked)
    /// \return           F [-]
    template <std::size_t dim>
    static fall_n::math::Tensor2<dim> deformation_gradient(fall_n::mesh::Cell<dim>* geo,
                                                           std::size_t num_nodes,
                                                           const std::array<double, dim>& Xi,
                                                           const Eigen::VectorXd& u_e)
    {
        auto grad = material_gradients<dim>(geo, num_nodes, Xi);
        return deformation_gradient<dim>(grad, u_e);
    }

    /// Displacement-independent matrix B₀ = B(I) on Ω₀, the small-strain matrix of SmallStrain.
    ///
    /// elem::Continuum uses it for the initial stiffness ∫_Ω₀ B₀ᵀ D B₀ dV, which needs
    /// no displacement state. The residual and the tangent use evaluate() and b_nl_matrix().
    ///
    /// \tparam dim       spatial dimension, 1 ≤ dim ≤ 3
    /// \param geo        cell of the element; non-owning, not null (not checked)
    /// \param num_nodes  number of nodes of the cell
    /// \param ndof       displacement DOFs per node, equal to dim (not checked)
    /// \param Xi         natural coordinates ξ of the point [-]
    /// \return           N × ndof·num_nodes matrix B₀ [1/L]
    template <std::size_t dim>
    static auto b_matrix(fall_n::mesh::Cell<dim>* geo,
                         std::size_t num_nodes,
                         std::size_t ndof,
                         const std::array<double, dim>& Xi)
        -> Eigen::Matrix<double, static_cast<int>(fall_n::math::voigt_size<dim>()), Eigen::Dynamic>
    {
        return SmallStrain::b_matrix<dim>(geo, num_nodes, ndof, Xi);
    }

    /// The matrix B₀ of b_matrix() from material gradients (SmallStrain::b_matrix).
    ///
    /// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
    /// \param grad  num_nodes × dim matrix of ∂N_I/∂X_j [1/L]
    /// \param ndof  displacement DOFs per node, equal to dim (not checked)
    /// \return      N × ndof·num_nodes matrix B₀ [1/L]
    template <std::size_t dim>
    static auto b_matrix(const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad,
                         std::size_t ndof)
        -> Eigen::Matrix<double, static_cast<int>(fall_n::math::voigt_size<dim>()), Eigen::Dynamic>
    {
        return SmallStrain::b_matrix<dim>(grad, ndof);
    }

    /// Green–Lagrange strain–displacement matrix B(F), with δE = B(F) δu in engineering Voigt form.
    ///
    /// For node I and displacement component a, row E_ii holds F_ai ∂N_I/∂X_i and row 2E_ij
    /// (i ≠ j) holds F_ai ∂N_I/∂X_j + F_aj ∂N_I/∂X_i in the column of u_a of node I, with the rows
    /// in the order of Evaluation [bathe2014_FiniteElementProcedures]. Despite the name, the result
    /// is the whole operator B(F) = B₀ + B_NL(u), where B_NL is linear in u, and B(I) = B₀. The
    /// geometric stiffness does not use it; geometric_stiffness() builds K_σ directly.
    ///
    /// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
    /// \param grad  num_nodes × dim matrix of ∂N_I/∂X_j [1/L]
    /// \param ndof  displacement DOFs per node; the result has ndof · num_nodes columns
    /// \param F     deformation gradient at the point [-]
    /// \return      N × ndof·num_nodes matrix B(F) [1/L]
    /// \pre         ndof == dim, because the column of u_a of node I is I·dim + a (not checked)
    template <std::size_t dim>
    static auto
    b_nl_matrix(const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad,
                std::size_t ndof,
                const fall_n::math::Tensor2<dim>& F)
        -> Eigen::Matrix<double, static_cast<int>(fall_n::math::voigt_size<dim>()), Eigen::Dynamic>
    {
        constexpr auto NV = fall_n::math::voigt_size<dim>();
        using StrainMatrix = Eigen::Matrix<double, static_cast<int>(NV), Eigen::Dynamic>;

        const auto& F_mat = F.matrix();
        const auto num_nodes = static_cast<std::size_t>(grad.rows());
        const auto n_dof = static_cast<Eigen::Index>(ndof * num_nodes);

        StrainMatrix B_NL = StrainMatrix::Zero(NV, n_dof);

        if constexpr (dim == 1) {
            for (std::size_t I = 0; I < num_nodes; ++I) {
                const double G = grad(static_cast<Eigen::Index>(I), 0);
                B_NL(0, static_cast<Eigen::Index>(I)) = F_mat(0, 0) * G;
            }
        } else if constexpr (dim == 2) {
            for (std::size_t I = 0; I < num_nodes; ++I) {
                const auto col = static_cast<Eigen::Index>(I * dim);
                const double G0 = grad(static_cast<Eigen::Index>(I), 0);
                const double G1 = grad(static_cast<Eigen::Index>(I), 1);

                for (std::size_t k = 0; k < dim; ++k) {
                    const auto c = col + static_cast<Eigen::Index>(k);
                    const auto ki = static_cast<Eigen::Index>(k);
                    B_NL(0, c) = F_mat(ki, 0) * G0;
                    B_NL(1, c) = F_mat(ki, 1) * G1;
                    B_NL(2, c) = F_mat(ki, 0) * G1 + F_mat(ki, 1) * G0;
                }
            }
        } else if constexpr (dim == 3) {
            for (std::size_t I = 0; I < num_nodes; ++I) {
                const auto col = static_cast<Eigen::Index>(I * dim);
                const double G0 = grad(static_cast<Eigen::Index>(I), 0);
                const double G1 = grad(static_cast<Eigen::Index>(I), 1);
                const double G2 = grad(static_cast<Eigen::Index>(I), 2);

                for (std::size_t k = 0; k < dim; ++k) {
                    const auto c = col + static_cast<Eigen::Index>(k);
                    const auto ki = static_cast<Eigen::Index>(k);
                    B_NL(0, c) = F_mat(ki, 0) * G0;
                    B_NL(1, c) = F_mat(ki, 1) * G1;
                    B_NL(2, c) = F_mat(ki, 2) * G2;
                    B_NL(3, c) = F_mat(ki, 1) * G2 + F_mat(ki, 2) * G1;
                    B_NL(4, c) = F_mat(ki, 0) * G2 + F_mat(ki, 2) * G0;
                    B_NL(5, c) = F_mat(ki, 0) * G1 + F_mat(ki, 1) * G0;
                }
            }
        }
        return B_NL;
    }

    /// Green–Lagrange strain–displacement matrix B(F) at a natural point of a cell.
    ///
    /// \tparam dim       spatial dimension, 1 ≤ dim ≤ 3
    /// \param geo        cell of the element; non-owning, not null (not checked)
    /// \param num_nodes  number of nodes of the cell
    /// \param ndof       displacement DOFs per node, equal to dim (not checked)
    /// \param Xi         natural coordinates ξ of the point [-]
    /// \param F          deformation gradient at the point [-]
    /// \return           N × ndof·num_nodes matrix B(F) [1/L]
    template <std::size_t dim>
    static auto b_nl_matrix(fall_n::mesh::Cell<dim>* geo,
                            std::size_t num_nodes,
                            std::size_t ndof,
                            const std::array<double, dim>& Xi,
                            const fall_n::math::Tensor2<dim>& F)
        -> Eigen::Matrix<double, static_cast<int>(fall_n::math::voigt_size<dim>()), Eigen::Dynamic>
    {
        auto grad = material_gradients<dim>(geo, num_nodes, Xi);
        return b_nl_matrix<dim>(grad, ndof, F);
    }

    /// Total Lagrangian evaluation from material gradients: F, det F, strain E and B = B(F).
    ///
    /// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
    /// \param grad  num_nodes × dim matrix of ∂N_I/∂X_j [1/L]
    /// \param ndof  displacement DOFs per node, equal to dim (not checked)
    /// \param u_e   element displacements [L], node by node (size not checked)
    /// \return      the point evaluation, strain E = ½(FᵀF − I) in engineering Voigt form
    template <std::size_t dim>
    static Evaluation<dim>
    evaluate(const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad,
             std::size_t ndof,
             const Eigen::VectorXd& u_e)
    {
        Evaluation<dim> gp;
        gp.F = deformation_gradient<dim>(grad, u_e);
        gp.detF = gp.F.determinant();
        auto E = fall_n::math::green_lagrange(gp.F);
        gp.strain = E.voigt_engineering();
        gp.B = b_nl_matrix<dim>(grad, ndof, gp.F);
        return gp;
    }

    /// Total Lagrangian evaluation at a natural point of a cell: F, det F, strain E and B = B(F).
    ///
    /// \tparam dim       spatial dimension, 1 ≤ dim ≤ 3
    /// \param geo        cell of the element; non-owning, not null (not checked)
    /// \param num_nodes  number of nodes of the cell
    /// \param ndof       displacement DOFs per node, equal to dim (not checked)
    /// \param Xi         natural coordinates ξ of the point [-]
    /// \param u_e        element displacements [L], node by node (size not checked)
    /// \return           the point evaluation, strain E in engineering Voigt form
    template <std::size_t dim>
    static Evaluation<dim> evaluate(fall_n::mesh::Cell<dim>* geo,
                                    std::size_t num_nodes,
                                    std::size_t ndof,
                                    const std::array<double, dim>& Xi,
                                    const Eigen::VectorXd& u_e)
    {
        Evaluation<dim> gp;
        gp.F = deformation_gradient<dim>(geo, num_nodes, Xi, u_e);
        gp.detF = gp.F.determinant();
        auto E = fall_n::math::green_lagrange(gp.F);
        gp.strain = E.voigt_engineering();
        gp.B = b_nl_matrix<dim>(geo, num_nodes, ndof, Xi, gp.F);
        return gp;
    }

    /// Initial-stress stiffness integrand at one point, (K_σ)_{Ia,Jb} = δ_ab g_Iᵀ S g_J.
    ///
    /// g_I is row I of grad, transposed. It is the integrand of K_σ = ∫ Gᵀ Ŝ G dV with
    /// Ŝ = diag(S, …, S) [bathe2014_FiniteElementProcedures]; the caller multiplies it by the
    /// weight w · det J. With ∂N/∂X and S it is the total Lagrangian K_σ per unit reference
    /// volume. With ∂N/∂x and σ it is the updated Lagrangian K_σ per unit current volume, which
    /// UpdatedLagrangian reuses.
    ///
    /// \tparam dim       spatial dimension, 1 ≤ dim ≤ 3
    /// \param grad       num_nodes × dim matrix of shape-function gradients [1/L]
    /// \param ndof       displacement DOFs per node; the result is ndof · num_nodes square
    /// \param S_matrix   stress as a dim × dim matrix [F/L²], S or σ to match grad
    /// \return           K_σ integrand [F/L⁴], symmetric when S_matrix is symmetric
    /// \pre              ndof == dim, because the row of u_a of node I is I·dim + a (not checked)
    template <std::size_t dim>
    static Eigen::MatrixXd geometric_stiffness(
        const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad,
        std::size_t ndof,
        const Eigen::Matrix<double, static_cast<int>(dim), static_cast<int>(dim)>& S_matrix)
    {
        const auto num_nodes = static_cast<std::size_t>(grad.rows());
        const auto total_dof = static_cast<Eigen::Index>(ndof * num_nodes);
        Eigen::MatrixXd K_sigma = Eigen::MatrixXd::Zero(total_dof, total_dof);

        for (std::size_t I = 0; I < num_nodes; ++I) {
            for (std::size_t J = 0; J < num_nodes; ++J) {
                const double gSg = (grad.row(static_cast<Eigen::Index>(I)) * S_matrix *
                                    grad.row(static_cast<Eigen::Index>(J)).transpose())(0, 0);

                for (std::size_t a = 0; a < dim; ++a) {
                    const auto row = static_cast<Eigen::Index>(I * dim + a);
                    const auto col = static_cast<Eigen::Index>(J * dim + a);
                    K_sigma(row, col) += gSg;
                }
            }
        }
        return K_sigma;
    }

    /// Integrand of the total Lagrangian K_σ at a natural point of a cell, from ∂N/∂X and S.
    ///
    /// \tparam dim       spatial dimension, 1 ≤ dim ≤ 3
    /// \param geo        cell of the element; non-owning, not null (not checked)
    /// \param num_nodes  number of nodes of the cell
    /// \param ndof       displacement DOFs per node, equal to dim (not checked)
    /// \param Xi         natural coordinates ξ of the point [-]
    /// \param S_matrix   second Piola–Kirchhoff stress S as a dim × dim matrix [F/L²]
    /// \return           K_σ integrand per unit reference volume [F/L⁴]
    template <std::size_t dim>
    static Eigen::MatrixXd geometric_stiffness(
        fall_n::mesh::Cell<dim>* geo,
        std::size_t num_nodes,
        std::size_t ndof,
        const std::array<double, dim>& Xi,
        const Eigen::Matrix<double, static_cast<int>(dim), static_cast<int>(dim)>& S_matrix)
    {
        auto grad = material_gradients<dim>(geo, num_nodes, Xi);
        return geometric_stiffness<dim>(grad, ndof, S_matrix);
    }

    /// Symmetric dim × dim matrix of a stress given as a tensor-shear Voigt vector.
    ///
    /// The input order is {S₁₁, S₂₂, S₃₃, S₂₃, S₁₃, S₁₂} in 3D, {S₁₁, S₂₂, S₁₂} in 2D and
    /// {S₁₁} in 1D, with no factor 2 on shear, the layout of Stress<N>. elem::Continuum uses it
    /// for S and for σ before calling geometric_stiffness().
    ///
    /// \tparam dim     spatial dimension, 1 ≤ dim ≤ 3
    /// \param S_voigt  stress in tensor-shear Voigt form [F/L²]
    /// \return         the symmetric dim × dim matrix [F/L²]
    template <std::size_t dim>
    static Eigen::Matrix<double, static_cast<int>(dim), static_cast<int>(dim)>
    stress_voigt_to_matrix(
        const Eigen::Vector<double, static_cast<int>(fall_n::math::voigt_size<dim>())>& S_voigt)
    {
        Eigen::Matrix<double, static_cast<int>(dim), static_cast<int>(dim)> S;

        if constexpr (dim == 1) {
            S(0, 0) = S_voigt(0);
        } else if constexpr (dim == 2) {
            // Voigt: {S₁₁, S₂₂, S₁₂}
            S(0, 0) = S_voigt(0);
            S(1, 1) = S_voigt(1);
            S(0, 1) = S_voigt(2);
            S(1, 0) = S_voigt(2);
        } else if constexpr (dim == 3) {
            // Voigt: {S₁₁, S₂₂, S₃₃, S₂₃, S₁₃, S₁₂}
            S(0, 0) = S_voigt(0);
            S(1, 1) = S_voigt(1);
            S(2, 2) = S_voigt(2);
            S(1, 2) = S_voigt(3);
            S(2, 1) = S_voigt(3);
            S(0, 2) = S_voigt(4);
            S(2, 0) = S_voigt(4);
            S(0, 1) = S_voigt(5);
            S(1, 0) = S_voigt(5);
        }
        return S;
    }
};

/// Record of TotalLagrangian: pair (E, S) on the reference configuration.
template <>
struct FormulationTraits<TotalLagrangian> {
    /// The formulation recorded: total Lagrangian.
    static constexpr FormulationKind kind = FormulationKind::total;
    /// Kinematics stated in the material description, in the reference coordinates X.
    static constexpr DescriptionKind description_kind = DescriptionKind::material;
    /// The internal virtual work is integrated over the reference configuration Ω₀.
    static constexpr ConfigurationKind work_configuration = ConfigurationKind::reference;
    /// Volume element dV of Ω₀.
    static constexpr VolumeMeasureKind volume_measure = VolumeMeasureKind::reference;
    /// Pair (E, S), both on the reference configuration.
    static constexpr MeasurePair conjugate_pair{
        StrainMeasure::green_lagrange, StressMeasure::second_piola, ConfigurationKind::reference,
        ConfigurationKind::reference};
    /// The internal virtual work ∫_Ω₀ S : δE dV is the exact one of the pair.
    static constexpr CompatibilityKind compatibility = CompatibilityKind::exact;
    /// The members above gathered in one kin::VirtualWorkSemantics.
    static constexpr VirtualWorkSemantics virtual_work_semantics{
        kind, conjugate_pair, work_configuration, volume_measure, compatibility};
};

static_assert(Formulation<TotalLagrangian>);

} // namespace fall_n::kin
