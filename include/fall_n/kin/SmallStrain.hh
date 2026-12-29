// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Small-strain continuum formulation kin::SmallStrain: ε = sym(∇u) with the linear
/// strain–displacement matrix B₀ on the reference domain Ω₀, and its FormulationTraits
/// record. Strain vectors use engineering shear in the Voigt order {11, 22, 33, 23, 13, 12}
/// [bathe2014_FiniteElementProcedures].

#include <array>
#include <cstddef>

#include <Eigen/Dense>

#include <fall_n/math/Tensor2.hh>
#include <fall_n/math/SymmetricTensor2.hh>
#include <fall_n/kin/StrainMeasure.hh>
#include <fall_n/kin/Formulation.hh>
#include <fall_n/kin/Evaluation.hh>
#include <fall_n/kin/gradients.hh>

namespace fall_n::kin {

/// Small-strain formulation: ε = sym(∇u) with the linear matrix B₀ on the reference domain Ω₀.
///
/// The strain is linear in the nodal displacements, ε = B₀ u_e, with B₀ built from ∂N/∂X. The
/// element integrates f = ∫_Ω₀ B₀ᵀ σ dV and K_T = ∫_Ω₀ B₀ᵀ D B₀ dV with no geometric stiffness
/// [bathe2014_FiniteElementProcedures]. Reference and current configurations are identified, so
/// F = I and det F = 1, and σ is the stress of the linearized theory. elem::Continuum uses this
/// formulation when none is given.
///
/// \ingroup kinematic_policies
struct SmallStrain {
    /// The formulation whose B is the symmetric gradient on ∂N/∂X, itself
    /// (kin::NodewiseFormulation).
    using nodewise_type = SmallStrain;

    /// True: B₀ does not depend on u_e and the strain is linear in u_e.
    static constexpr bool is_linear = true;
    /// False: the element adds no initial-stress stiffness K_σ.
    static constexpr bool has_geometric_stiffness = false;
    /// False: the integrand is per unit reference volume; the element does not multiply by det F.
    static constexpr bool is_spatial = false;

    /// Linear strain–displacement matrix B₀ built from shape-function gradients.
    ///
    /// For node I, row ε_ii holds ∂N_I/∂X_i in the column of u_i, and row γ_ij (i ≠ j) holds
    /// ∂N_I/∂X_j in the column of u_i and ∂N_I/∂X_i in the column of u_j, so B₀ u_e is the
    /// engineering Voigt vector of sym(∇u) [bathe2014_FiniteElementProcedures]. The rows are
    /// {ε₁₁, ε₂₂, ε₃₃, γ₂₃, γ₁₃, γ₁₂} in 3D, {ε₁₁, ε₂₂, γ₁₂} in 2D and {ε₁₁} in 1D. Given spatial
    /// gradients ∂N/∂x, the same layout gives the matrix B_x of UpdatedLagrangian.
    ///
    /// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
    /// \param grad  num_nodes × dim matrix, grad(I, j) = ∂N_I/∂X_j (or ∂N_I/∂x_j) [1/L]
    /// \param ndof  displacement DOFs per node; the result has ndof · num_nodes columns
    /// \return      N × ndof·num_nodes matrix [1/L], N = voigt_size<dim>()
    /// \pre         ndof == dim, because the column of u_a of node I is I·dim + a (not checked)
    template <std::size_t dim>
    static auto b_matrix(const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad,
                         std::size_t ndof)
        -> Eigen::Matrix<double, static_cast<int>(fall_n::math::voigt_size<dim>()), Eigen::Dynamic>
    {
        constexpr auto N = fall_n::math::voigt_size<dim>();
        using StrainMatrix = Eigen::Matrix<double, static_cast<int>(N), Eigen::Dynamic>;

        const auto num_nodes = static_cast<std::size_t>(grad.rows());
        StrainMatrix B = StrainMatrix::Zero(N, static_cast<Eigen::Index>(ndof * num_nodes));

        std::size_t I, k = 0;

        if constexpr (dim == 1) {
            for (I = 0; I < num_nodes; ++I)
                B(0, static_cast<Eigen::Index>(I)) = grad(static_cast<Eigen::Index>(I), 0);
        } else if constexpr (dim == 2) {
            for (I = 0; I < num_nodes; ++I) {
                const auto Ii = static_cast<Eigen::Index>(I);
                const auto ki = static_cast<Eigen::Index>(k);
                B(0, ki) = grad(Ii, 0);
                B(1, ki + 1) = grad(Ii, 1);
                B(2, ki) = grad(Ii, 1);
                B(2, ki + 1) = grad(Ii, 0);
                k += dim;
            }
        } else if constexpr (dim == 3) {
            for (I = 0; I < num_nodes; ++I) {
                const auto Ii = static_cast<Eigen::Index>(I);
                const auto ki = static_cast<Eigen::Index>(k);
                B(0, ki) = grad(Ii, 0);
                B(1, ki + 1) = grad(Ii, 1);
                B(2, ki + 2) = grad(Ii, 2);
                B(3, ki + 1) = grad(Ii, 2);
                B(3, ki + 2) = grad(Ii, 1);
                B(4, ki) = grad(Ii, 2);
                B(4, ki + 2) = grad(Ii, 0);
                B(5, ki) = grad(Ii, 1);
                B(5, ki + 1) = grad(Ii, 0);
                k += dim;
            }
        }
        return B;
    }

    /// Linear strain–displacement matrix B₀ at a natural point of a cell.
    ///
    /// Computes material_gradients() and passes them to b_matrix(grad, ndof).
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
        auto grad = material_gradients<dim>(geo, num_nodes, Xi);
        return b_matrix<dim>(grad, ndof);
    }

    /// Small-strain evaluation from material gradients: B = B₀, ε = B₀ u_e, F = I, det F = 1.
    ///
    /// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
    /// \param grad  num_nodes × dim matrix of ∂N_I/∂X_j [1/L]
    /// \param ndof  displacement DOFs per node, equal to dim (not checked)
    /// \param u_e   element displacements [L], node by node, ndof · num_nodes entries (not checked)
    /// \return      the point evaluation; rotation stays I
    template <std::size_t dim>
    static Evaluation<dim>
    evaluate(const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad,
             std::size_t ndof,
             const Eigen::VectorXd& u_e)
    {
        Evaluation<dim> gp = evaluate_strain<dim>(grad, u_e);
        gp.B = b_matrix<dim>(grad, ndof);
        return gp;
    }

    /// Small-strain evaluation without B: ε = sym(∇u), F = I, det F = 1.
    ///
    /// With H = Σ_I u_I ⊗ ∂N_I/∂X the displacement gradient, ε has the normal components H_ii
    /// and the engineering shears H_ij + H_ji. evaluate() gives the same strain together with B.
    ///
    /// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
    /// \param grad  num_nodes × dim matrix of ∂N_I/∂X_j [1/L]
    /// \param u_e   element displacements [L], node by node, dim · num_nodes entries (not checked)
    /// \return      the point evaluation with an empty B
    template <std::size_t dim>
    static Evaluation<dim>
    evaluate_strain(const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad,
                    const Eigen::VectorXd& u_e)
    {
        constexpr auto D = static_cast<int>(dim);
        const Eigen::Map<const Eigen::Matrix<double, D, Eigen::Dynamic>> u{u_e.data(), D,
                                                                           grad.rows()};
        const Eigen::Matrix<double, D, D> H = u * grad;

        Evaluation<dim> gp;
        if constexpr (dim == 1) {
            gp.strain << H(0, 0);
        } else if constexpr (dim == 2) {
            gp.strain << H(0, 0), H(1, 1), H(0, 1) + H(1, 0);
        } else {
            gp.strain << H(0, 0), H(1, 1), H(2, 2), H(1, 2) + H(2, 1), H(0, 2) + H(2, 0),
                H(0, 1) + H(1, 0);
        }
        gp.F = fall_n::math::Tensor2<dim>::identity();
        gp.detF = 1.0;
        return gp;
    }

    /// Small-strain evaluation at a natural point of a cell: B = B₀, ε = B₀ u_e, F = I, det F = 1.
    ///
    /// \tparam dim       spatial dimension, 1 ≤ dim ≤ 3
    /// \param geo        cell of the element; non-owning, not null (not checked)
    /// \param num_nodes  number of nodes of the cell
    /// \param ndof       displacement DOFs per node, equal to dim (not checked)
    /// \param Xi         natural coordinates ξ of the point [-]
    /// \param u_e        element displacements [L], node by node (size not checked)
    /// \return           the point evaluation; rotation stays I
    template <std::size_t dim>
    static Evaluation<dim> evaluate(fall_n::mesh::Cell<dim>* geo,
                                    std::size_t num_nodes,
                                    std::size_t ndof,
                                    const std::array<double, dim>& Xi,
                                    const Eigen::VectorXd& u_e)
    {
        Evaluation<dim> gp;
        gp.B = b_matrix<dim>(geo, num_nodes, ndof, Xi);
        gp.strain = gp.B * u_e;
        gp.F = fall_n::math::Tensor2<dim>::identity();
        gp.detF = 1.0;
        return gp;
    }
};

/// Record of SmallStrain: pair (ε, σ), reference assembly and volume.
template <>
struct FormulationTraits<SmallStrain> {
    /// The formulation recorded: geometrically linear.
    static constexpr FormulationKind kind = FormulationKind::small_strain;
    /// Kinematics stated with the small strain ε.
    static constexpr DescriptionKind description_kind = DescriptionKind::linearized;
    /// The internal virtual work is integrated over the reference configuration Ω₀.
    static constexpr ConfigurationKind work_configuration = ConfigurationKind::reference;
    /// Volume element dV of Ω₀.
    static constexpr VolumeMeasureKind volume_measure = VolumeMeasureKind::reference;
    /// Pair (ε, σ): ε on the reference and σ on the current configuration, equal to first order.
    static constexpr MeasurePair conjugate_pair{StrainMeasure::infinitesimal, StressMeasure::cauchy,
                                                ConfigurationKind::reference,
                                                ConfigurationKind::current};
    /// The internal virtual work is the geometrically linear limit of the exact one.
    static constexpr CompatibilityKind compatibility = CompatibilityKind::linear_limit;
    /// The members above gathered in one kin::VirtualWorkSemantics.
    static constexpr VirtualWorkSemantics virtual_work_semantics{
        kind, conjugate_pair, work_configuration, volume_measure, compatibility};
};

static_assert(Formulation<SmallStrain>);
static_assert(NodewiseFormulation<SmallStrain>);

} // namespace fall_n::kin
