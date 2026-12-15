#ifndef FALL_N_KINEMATIC_POLICY_HH
#define FALL_N_KINEMATIC_POLICY_HH

/// \file
/// Continuum kinematic formulations: point strain, strain–displacement matrix B and stiffness K_σ.
/// Provides kin::Evaluation, kin::material_gradients, the concept kin::Formulation and the
/// formulations kin::SmallStrain, kin::TotalLagrangian (E with S on Ω₀), kin::UpdatedLagrangian
/// (e with σ on Ω) and the experimental kin::Corotational (ε̂ = sym(RᵀF) − I with R σ̂ Rᵀ).
/// Strain vectors use engineering shear in the Voigt order {11, 22, 33, 23, 13, 12}, stress vectors
/// tensor shear [bathe2014_FiniteElementProcedures], [BonetWood2008], [Crisfield1997_Vol2].

#include <cstddef>
#include <concepts>

#include <Eigen/Dense>
#include <Eigen/SVD>

#include <fall_n/math/Tensor2.hh>
#include <fall_n/math/SymmetricTensor2.hh>
#include <fall_n/math/stress.hh>
#include <fall_n/math/strain.hh>
#include <fall_n/kin/StrainMeasure.hh>
#include "FormulationScopeAudit.hh"

namespace fall_n::mesh {

// Forward declaration: the formulations use mesh::Cell only through a pointer.
template <std::size_t dim>
class Cell;

}  // namespace fall_n::mesh

namespace fall_n::kin {


/// Kinematic state of a formulation at one integration point, the result of evaluate().
///
/// Each formulation fills the members with its own measures:
///  - SmallStrain: B = B₀ from ∂N/∂X, strain ε = B₀ u_e, F = I, det F = 1.
///  - TotalLagrangian: B = B(F) with δE = B(F) δu, strain E = ½(FᵀF − I), F and det F.
///  - UpdatedLagrangian: B = B_x from ∂N/∂x, strain e = ½(I − b⁻¹) (Almansi), F and det F.
///  - Corotational: B = B₀ from ∂N/∂X, strain ε̂ = sym(RᵀF) − I, F, det F and R.
/// The strain is an engineering-shear Voigt vector, {ε₁₁, ε₂₂, ε₃₃, γ₂₃, γ₁₃, γ₁₂} with γ = 2ε in
/// 3D, {ε₁₁, ε₂₂, γ₁₂} in 2D and {ε₁₁} in 1D. The rows of B follow the same order. The columns of
/// B follow u_e node by node: entry I·dim + a holds component a of node I (zero-based I, a).
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3 (models Embeddable)
template <std::size_t dim>
    requires fall_n::math::Embeddable<dim>
struct Evaluation {
    /// Number N = voigt_size<dim>() of Voigt components (1, 3 or 6), the number of rows of B.
    static constexpr std::size_t num_components = fall_n::math::voigt_size<dim>();

    /// Eigen type of B, N rows and a run-time number ndof · num_nodes of columns.
    using b_matrix_type  = Eigen::Matrix<double, static_cast<int>(num_components), Eigen::Dynamic>;
    /// Eigen column vector with N Voigt components.
    using voigt_type = Eigen::Vector<double, static_cast<int>(num_components)>;

    /// Strain–displacement matrix of the formulation [1/L]: B₀, B(F) or B_x (see above).
    b_matrix_type    B;
    /// Strain of the formulation [-] in engineering Voigt form: ε, E, e or ε̂ (see above).
    voigt_type   strain;
    /// Deformation gradient F = I + ∂u/∂X [-]. SmallStrain sets F = I whatever u_e is.
    fall_n::math::Tensor2<dim> F;
    /// Rotation R of F = RU [-], set by the corotational formulation; the others leave R = I.
    fall_n::math::Tensor2<dim> rotation = fall_n::math::Tensor2<dim>::identity();
    /// det F, the ratio dv/dV of current to reference volume [-]. SmallStrain sets 1.
    double       detF{1.0};
};


/// Minimal compile-time requirement on a continuum formulation: the traits is_linear and
/// has_geometric_stiffness, both convertible to bool.
///
/// Every formulation of this file also provides is_spatial, b_matrix, evaluate and, when
/// has_geometric_stiffness is true, geometric_stiffness. ContinuumElement calls those members, but
/// the concept does not list them, so a missing one shows up only when the element is instantiated.
///
/// \tparam P  candidate formulation type
template <typename P>
concept Formulation = requires {
    { P::is_linear }   -> std::convertible_to<bool>;
    { P::has_geometric_stiffness } -> std::convertible_to<bool>;
};


/// Material gradients ∂N/∂X of the shape functions of a cell at one natural point.
///
/// The natural derivatives ∂N_I/∂ξ_k are mapped with the inverse Jacobian of the isoparametric map,
/// ∂N_I/∂X_j = Σ_k (∂N_I/∂ξ_k)(J⁻¹)_kj with J = ∂X/∂ξ [bathe2014_FiniteElementProcedures]. The cell
/// holds the reference coordinates X, so every formulation starts from this reference gradient.
///
/// \tparam dim       spatial dimension, 1 ≤ dim ≤ 3
/// \param geo        cell that maps ξ to X; non-owning, not null (not checked)
/// \param num_nodes  number of nodes of the cell, the number of rows of the result
/// \param Xi         natural coordinates ξ of the point [-]
/// \return           num_nodes × dim matrix whose row I is (∂N_I/∂X)ᵀ [1/L]
/// \pre              the cell is full-dimensional and det J ≠ 0 at Xi (not checked)
template <std::size_t dim>
inline Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>
material_gradients(
    fall_n::mesh::Cell<dim>* geo,
    std::size_t num_nodes,
    const std::array<double, dim>& Xi)
{
    constexpr auto D = static_cast<int>(dim);
    const auto N = static_cast<Eigen::Index>(num_nodes);

    // Natural derivatives ∂N/∂ξ, num_nodes × dim.
    Eigen::Matrix<double, Eigen::Dynamic, D> dN_dxi(N, D);
    for (std::size_t I = 0; I < num_nodes; ++I)
        for (std::size_t j = 0; j < dim; ++j)
            dN_dxi(static_cast<Eigen::Index>(I), static_cast<Eigen::Index>(j))
                = geo->shape_derivative(I, j, Xi);

    // J = ∂X/∂ξ, dim × dim for a full-dimensional cell.
    auto J = geo->jacobian(Xi);

    // ∂N/∂X = (∂N/∂ξ) J⁻¹, num_nodes × dim.
    return dN_dxi * J.inverse();
}




/// Small-strain formulation: ε = sym(∇u) with the linear matrix B₀ on the reference domain Ω₀.
///
/// The strain is linear in the nodal displacements, ε = B₀ u_e, with B₀ built from ∂N/∂X. The
/// element integrates f = ∫_Ω₀ B₀ᵀ σ dV and K_T = ∫_Ω₀ B₀ᵀ D B₀ dV with no geometric stiffness
/// [bathe2014_FiniteElementProcedures]. Reference and current configurations are identified, so
/// F = I and det F = 1, and σ is the stress of the linearized theory. ContinuumElement uses this
/// formulation when none is given.
struct SmallStrain {

    /// True: B₀ does not depend on u_e and the strain is linear in u_e.
    static constexpr bool is_linear    = true;
    /// False: the element adds no initial-stress stiffness K_σ.
    static constexpr bool has_geometric_stiffness  = false;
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
    static auto b_matrix(
        const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad,
        std::size_t ndof)
        -> Eigen::Matrix<double, static_cast<int>(fall_n::math::voigt_size<dim>()), Eigen::Dynamic>
    {
        constexpr auto N = fall_n::math::voigt_size<dim>();
        using BMatrixT = Eigen::Matrix<double, static_cast<int>(N), Eigen::Dynamic>;

        const auto num_nodes = static_cast<std::size_t>(grad.rows());
        BMatrixT B = BMatrixT::Zero(N, static_cast<Eigen::Index>(ndof * num_nodes));

        std::size_t I, k = 0;

        if constexpr (dim == 1) {
            for (I = 0; I < num_nodes; ++I)
                B(0, static_cast<Eigen::Index>(I)) = grad(static_cast<Eigen::Index>(I), 0);
        }
        else if constexpr (dim == 2) {
            for (I = 0; I < num_nodes; ++I) {
                const auto Ii = static_cast<Eigen::Index>(I);
                const auto ki = static_cast<Eigen::Index>(k);
                B(0, ki    ) = grad(Ii, 0);
                B(1, ki + 1) = grad(Ii, 1);
                B(2, ki    ) = grad(Ii, 1);
                B(2, ki + 1) = grad(Ii, 0);
                k += dim;
            }
        }
        else if constexpr (dim == 3) {
            for (I = 0; I < num_nodes; ++I) {
                const auto Ii = static_cast<Eigen::Index>(I);
                const auto ki = static_cast<Eigen::Index>(k);
                B(0, ki    ) = grad(Ii, 0);
                B(1, ki + 1) = grad(Ii, 1);
                B(2, ki + 2) = grad(Ii, 2);
                B(3, ki + 1) = grad(Ii, 2);
                B(3, ki + 2) = grad(Ii, 1);
                B(4, ki    ) = grad(Ii, 2);
                B(4, ki + 2) = grad(Ii, 0);
                B(5, ki    ) = grad(Ii, 1);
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
    static auto b_matrix(
        fall_n::mesh::Cell<dim>* geo,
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
    static Evaluation<dim> evaluate(
        const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad,
        std::size_t ndof,
        const Eigen::VectorXd& u_e)
    {
        Evaluation<dim> gp;
        gp.B            = b_matrix<dim>(grad, ndof);
        gp.strain = gp.B * u_e;
        gp.F            = fall_n::math::Tensor2<dim>::identity();
        gp.detF         = 1.0;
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
    static Evaluation<dim> evaluate(
        fall_n::mesh::Cell<dim>* geo,
        std::size_t num_nodes,
        std::size_t ndof,
        const std::array<double, dim>& Xi,
        const Eigen::VectorXd& u_e)
    {
        Evaluation<dim> gp;
        gp.B            = b_matrix<dim>(geo, num_nodes, ndof, Xi);
        gp.strain = gp.B * u_e;
        gp.F            = fall_n::math::Tensor2<dim>::identity();
        gp.detF         = 1.0;
        return gp;
    }
};

static_assert(Formulation<SmallStrain>);


/// Total Lagrangian formulation: Green–Lagrange strain E with second Piola–Kirchhoff S on Ω₀.
///
/// With F = I + ∂u/∂X and E = ½(FᵀF − I), the internal virtual work ∫_Ω₀ S : δE dV gives
///     δE = B(F) δu,   f = ∫_Ω₀ B(F)ᵀ S dV,   K_T = ∫_Ω₀ B(F)ᵀ D B(F) dV + K_σ,
///     K_σ = ∫_Ω₀ Gᵀ Ŝ G dV,
/// where D = ∂S/∂E is the material tangent, G maps δu to the components ∂δu_a/∂X_j of the
/// displacement gradient and Ŝ = diag(S, …, S) holds one copy of S per displacement component
/// [bathe2014_FiniteElementProcedures], [BonetWood2008]. All integrals use the reference volume dV,
/// and the material receives E and returns S and D.
struct TotalLagrangian {

    /// False: B(F) and E depend on u_e.
    static constexpr bool is_linear    = false;
    /// True: the element adds K_σ from geometric_stiffness() with the stress S.
    static constexpr bool has_geometric_stiffness  = true;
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
    static fall_n::math::Tensor2<dim> deformation_gradient(
        const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad,
        const Eigen::VectorXd& u_e)
    {
        const auto num_nodes = static_cast<std::size_t>(grad.rows());
        auto F_mat = Eigen::Matrix<double, static_cast<int>(dim),
                                           static_cast<int>(dim)>::Identity().eval();

        for (std::size_t I = 0; I < num_nodes; ++I) {
            for (std::size_t i = 0; i < dim; ++i) {
                const double u_iI = u_e[static_cast<Eigen::Index>(I * dim + i)];
                for (std::size_t j = 0; j < dim; ++j) {
                    F_mat(static_cast<Eigen::Index>(i),
                          static_cast<Eigen::Index>(j))
                        += u_iI * grad(static_cast<Eigen::Index>(I),
                                       static_cast<Eigen::Index>(j));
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
    static fall_n::math::Tensor2<dim> deformation_gradient(
        fall_n::mesh::Cell<dim>* geo,
        std::size_t num_nodes,
        const std::array<double, dim>& Xi,
        const Eigen::VectorXd& u_e)
    {
        auto grad = material_gradients<dim>(geo, num_nodes, Xi);
        return deformation_gradient<dim>(grad, u_e);
    }

    /// Displacement-independent matrix B₀ = B(I) on Ω₀, the small-strain matrix of SmallStrain.
    ///
    /// ContinuumElement uses it for the initial stiffness ∫_Ω₀ B₀ᵀ D B₀ dV, which needs no
    /// displacement state. The residual and the tangent use evaluate() and b_nl_matrix().
    ///
    /// \tparam dim       spatial dimension, 1 ≤ dim ≤ 3
    /// \param geo        cell of the element; non-owning, not null (not checked)
    /// \param num_nodes  number of nodes of the cell
    /// \param ndof       displacement DOFs per node, equal to dim (not checked)
    /// \param Xi         natural coordinates ξ of the point [-]
    /// \return           N × ndof·num_nodes matrix B₀ [1/L]
    template <std::size_t dim>
    static auto b_matrix(
        fall_n::mesh::Cell<dim>* geo,
        std::size_t num_nodes,
        std::size_t ndof,
        const std::array<double, dim>& Xi)
        -> Eigen::Matrix<double, static_cast<int>(fall_n::math::voigt_size<dim>()), Eigen::Dynamic>
    {
        return SmallStrain::b_matrix<dim>(geo, num_nodes, ndof, Xi);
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
    static auto b_nl_matrix(
        const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad,
        std::size_t ndof,
        const fall_n::math::Tensor2<dim>& F)
        -> Eigen::Matrix<double, static_cast<int>(fall_n::math::voigt_size<dim>()), Eigen::Dynamic>
    {
        constexpr auto NV = fall_n::math::voigt_size<dim>();
        using BMatrixT = Eigen::Matrix<double, static_cast<int>(NV), Eigen::Dynamic>;

        const auto& F_mat = F.matrix();
        const auto num_nodes = static_cast<std::size_t>(grad.rows());
        const auto n_dof = static_cast<Eigen::Index>(ndof * num_nodes);

        BMatrixT B_NL = BMatrixT::Zero(NV, n_dof);

        if constexpr (dim == 1) {
            for (std::size_t I = 0; I < num_nodes; ++I) {
                const double G = grad(static_cast<Eigen::Index>(I), 0);
                B_NL(0, static_cast<Eigen::Index>(I)) = F_mat(0, 0) * G;
            }
        }
        else if constexpr (dim == 2) {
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
        }
        else if constexpr (dim == 3) {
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
    static auto b_nl_matrix(
        fall_n::mesh::Cell<dim>* geo,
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
    static Evaluation<dim> evaluate(
        const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad,
        std::size_t ndof,
        const Eigen::VectorXd& u_e)
    {
        Evaluation<dim> gp;
        gp.F            = deformation_gradient<dim>(grad, u_e);
        gp.detF         = gp.F.determinant();
        auto E          = fall_n::math::green_lagrange(gp.F);
        gp.strain = E.voigt_engineering();
        gp.B            = b_nl_matrix<dim>(grad, ndof, gp.F);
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
    static Evaluation<dim> evaluate(
        fall_n::mesh::Cell<dim>* geo,
        std::size_t num_nodes,
        std::size_t ndof,
        const std::array<double, dim>& Xi,
        const Eigen::VectorXd& u_e)
    {
        Evaluation<dim> gp;
        gp.F    = deformation_gradient<dim>(geo, num_nodes, Xi, u_e);
        gp.detF = gp.F.determinant();
        auto E  = fall_n::math::green_lagrange(gp.F);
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
                const double gSg = (grad.row(static_cast<Eigen::Index>(I))
                    * S_matrix
                    * grad.row(static_cast<Eigen::Index>(J)).transpose())(0, 0);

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
    /// {S₁₁} in 1D, with no factor 2 on shear, the layout of Stress<N>. ContinuumElement uses it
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
        }
        else if constexpr (dim == 2) {
            // Voigt: {S₁₁, S₂₂, S₁₂}
            S(0, 0) = S_voigt(0);
            S(1, 1) = S_voigt(1);
            S(0, 1) = S_voigt(2);
            S(1, 0) = S_voigt(2);
        }
        else if constexpr (dim == 3) {
            // Voigt: {S₁₁, S₂₂, S₃₃, S₂₃, S₁₃, S₁₂}
            S(0, 0) = S_voigt(0);
            S(1, 1) = S_voigt(1);
            S(2, 2) = S_voigt(2);
            S(1, 2) = S_voigt(3);  S(2, 1) = S_voigt(3);
            S(0, 2) = S_voigt(4);  S(2, 0) = S_voigt(4);
            S(0, 1) = S_voigt(5);  S(1, 0) = S_voigt(5);
        }
        return S;
    }
};

static_assert(Formulation<TotalLagrangian>);


/// Updated Lagrangian formulation: Almansi strain e with Cauchy stress σ on the current domain Ω.
///
/// The gradients are pushed to the current configuration, ∂N/∂x = (∂N/∂X) F⁻¹, and the linear
/// matrix B_x built with them gives the engineering Voigt form of the virtual rate of deformation,
/// δd = sym(∂δu/∂x) = B_x δu. With dv = det F dV the element integrates
///     f = ∫_Ω B_xᵀ σ dv,   K_T = ∫_Ω B_xᵀ 𝕔 B_x dv + K_σ,   K_σ = ∫_Ω Gᵀ diag(σ, …, σ) G dv,
/// where 𝕔 = (det F)⁻¹ φ_*(∂S/∂E) is the spatial tangent of math::spatial_tangent and G maps δu
/// to ∂δu_a/∂x_j [BonetWood2008], [Belytschko2014_NonlinearFEM]. The element runs the reference
/// quadrature and multiplies each integrand by det F, as is_spatial requests. The point strain is
/// e = ½(I − b⁻¹), and the material returns σ and 𝕔. Known limitation:
/// KinematicFormulationTraits<UpdatedLagrangian> records the maturity FormulationMaturity::partial.
struct UpdatedLagrangian {
    /// False: B_x and e depend on u_e.
    static constexpr bool is_linear    = false;
    /// True: the element adds the spatial K_σ built from σ and ∂N/∂x.
    static constexpr bool has_geometric_stiffness  = true;
    /// True: the integrand is per unit current volume, so the element multiplies it by det F.
    static constexpr bool is_spatial = true;

    /// Spatial gradients ∂N/∂x = (∂N/∂X) F⁻¹, that is ∂N_I/∂x_j = Σ_J (∂N_I/∂X_J)(F⁻¹)_Jj.
    ///
    /// \tparam dim    spatial dimension, 1 ≤ dim ≤ 3
    /// \param grad_X  num_nodes × dim matrix of ∂N_I/∂X_J [1/L]
    /// \param F       deformation gradient at the point [-]
    /// \return        num_nodes × dim matrix of ∂N_I/∂x_j [1/L]
    /// \pre           det F ≠ 0 (not checked)
    template <std::size_t dim>
    static Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>
    spatial_gradients(
        const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad_X,
        const fall_n::math::Tensor2<dim>& F)
    {
        // grad_x = grad_X · F⁻¹.  Evaluate F⁻¹ into a concrete matrix first:
        // F.matrix() is a temporary, so an `auto` inverse expression would
        // dangle once this statement ends.
        const Eigen::Matrix<double, dim, dim> F_inv = F.matrix().inverse();
        return (grad_X * F_inv).eval();
    }

    /// Spatial strain–displacement matrix B_x, the layout of SmallStrain::b_matrix with ∂N/∂x.
    ///
    /// B_x δu is the engineering Voigt vector of δd = sym(∂δu/∂x).
    ///
    /// \tparam dim    spatial dimension, 1 ≤ dim ≤ 3
    /// \param grad_x  num_nodes × dim matrix of ∂N_I/∂x_j [1/L]
    /// \param ndof    displacement DOFs per node, equal to dim (not checked)
    /// \return        N × ndof·num_nodes matrix B_x [1/L]
    template <std::size_t dim>
    static auto spatial_b_matrix(
        const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad_x,
        std::size_t ndof)
        -> Eigen::Matrix<double, static_cast<int>(fall_n::math::voigt_size<dim>()), Eigen::Dynamic>
    {
        return SmallStrain::b_matrix<dim>(grad_x, ndof);
    }

    /// Integrand of the spatial K_σ, (K_σ)_{Ia,Jb} = δ_ab (∂N_I/∂x)ᵀ σ (∂N_J/∂x).
    ///
    /// It is the integrand per unit current volume of K_σ = ∫_Ω Gᵀ diag(σ, …, σ) G dv
    /// [BonetWood2008], computed by TotalLagrangian::geometric_stiffness() with spatial gradients
    /// and σ. The caller multiplies it by det F · w · det J. ContinuumElement calls this overload
    /// for UpdatedLagrangian.
    ///
    /// \tparam dim        spatial dimension, 1 ≤ dim ≤ 3
    /// \param grad_x      num_nodes × dim matrix of ∂N_I/∂x_j [1/L]
    /// \param ndof        displacement DOFs per node, equal to dim (not checked)
    /// \param sigma_mat   Cauchy stress σ as a dim × dim matrix [F/L²]
    /// \return            K_σ integrand per unit current volume [F/L⁴]
    template <std::size_t dim>
    static Eigen::MatrixXd geometric_stiffness(
        const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad_x,
        std::size_t ndof,
        const Eigen::Matrix<double, static_cast<int>(dim), static_cast<int>(dim)>& sigma_mat)
    {
        return TotalLagrangian::geometric_stiffness<dim>(
            grad_x, ndof, sigma_mat);
    }

    /// Integrand of K_σ in reference form, TotalLagrangian::geometric_stiffness() with ∂N/∂X and S.
    ///
    /// Because ∂N/∂X = Fᵀ ∂N/∂x and F S Fᵀ = det F σ, the result equals det F times the spatial
    /// integrand when S is the pull-back of σ. It keeps the cell signature of the other
    /// formulations; ContinuumElement does not call it for UpdatedLagrangian.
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
        return TotalLagrangian::geometric_stiffness<dim>(
            geo, num_nodes, ndof, Xi, S_matrix);
    }

    /// Displacement-independent matrix B₀ on Ω₀, the small-strain matrix of SmallStrain.
    ///
    /// ContinuumElement uses it for the initial stiffness, which needs no displacement state. It
    /// equals B_x at u = 0. The residual and the tangent use evaluate().
    ///
    /// \tparam dim       spatial dimension, 1 ≤ dim ≤ 3
    /// \param geo        cell of the element; non-owning, not null (not checked)
    /// \param num_nodes  number of nodes of the cell
    /// \param ndof       displacement DOFs per node, equal to dim (not checked)
    /// \param Xi         natural coordinates ξ of the point [-]
    /// \return           N × ndof·num_nodes matrix B₀ [1/L]
    template <std::size_t dim>
    static auto b_matrix(
        fall_n::mesh::Cell<dim>* geo,
        std::size_t num_nodes,
        std::size_t ndof,
        const std::array<double, dim>& Xi)
        -> Eigen::Matrix<double, static_cast<int>(fall_n::math::voigt_size<dim>()), Eigen::Dynamic>
    {
        return SmallStrain::b_matrix<dim>(geo, num_nodes, ndof, Xi);
    }

    /// Updated Lagrangian force and tangent integrands at one point for a hyperelastic model.
    ///
    /// The steps are: F from ∂N/∂X and u_e; E = ½(FᵀF − I), S and ℂ = ∂S/∂E from the model; the
    /// push-forward σ = (det F)⁻¹ F S Fᵀ and 𝕔 = (det F)⁻¹ φ_*(ℂ); ∂N/∂x and B_x; then
    ///     f = det F B_xᵀ σ,   K = det F (B_xᵀ 𝕔 B_x + K_σ(σ))   [BonetWood2008].
    /// Both are per unit reference volume, so the caller multiplies them by w · det J. For the same
    /// F they equal the total Lagrangian integrands B(F)ᵀ S and B(F)ᵀ ℂ B(F) + K_σ(S) up to
    /// round-off. The element does not call this function.
    ///
    /// \tparam dim    spatial dimension, 1 ≤ dim ≤ 3
    /// \tparam Model  hyperelastic model with second_piola_kirchhoff(E) returning S and
    ///                material_tangent(E) returning ℂ (not constrained)
    /// \param grad_X  num_nodes × dim matrix of ∂N_I/∂X_J [1/L]
    /// \param ndof    displacement DOFs per node, equal to dim (not checked)
    /// \param u_e     element displacements [L], node by node (size not checked)
    /// \param model   the hyperelastic model, read only
    /// \return        the pair (f [F/L³], K [F/L⁴]) of integrands per unit reference volume
    /// \pre           det F > 0 (not checked)
    template <std::size_t dim, typename Model>
    static std::pair<Eigen::VectorXd, Eigen::MatrixXd>
    assemble_spatial_from_gradients(
        const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad_X,
        std::size_t ndof,
        const Eigen::VectorXd& u_e,
        const Model& model)
    {
        // 1. Deformation gradient F and det F.
        auto F = TotalLagrangian::deformation_gradient<dim>(grad_X, u_e);
        const double J = F.determinant();

        // 2. Green–Lagrange E, second Piola–Kirchhoff S, material tangent ℂ.
        auto E    = fall_n::math::green_lagrange(F);
        auto S    = model.second_piola_kirchhoff(E);
        auto CC   = model.material_tangent(E);

        // 3. Push-forward: σ = (det F)⁻¹ F S Fᵀ, 𝕔 = (det F)⁻¹ φ_*(ℂ).
        auto sigma = fall_n::math::cauchy_stress(S, F);
        auto cc    = fall_n::math::spatial_tangent(CC, F);

        // 4. Spatial gradients ∂N/∂x = (∂N/∂X) F⁻¹.
        auto grad_x = spatial_gradients<dim>(grad_X, F);

        // 5. Spatial matrix B_x, the small-strain layout with ∂N/∂x.
        auto b = spatial_b_matrix<dim>(grad_x, ndof);

        // 6. σ as a tensor-shear Voigt vector.
        constexpr auto NV = fall_n::math::voigt_size<dim>();
        Eigen::Vector<double, static_cast<int>(NV)> sigma_voigt;
        for (std::size_t k = 0; k < NV; ++k)
            sigma_voigt(static_cast<Eigen::Index>(k)) = sigma[k];

        // 7. Internal force integrand det F B_xᵀ σ.
        Eigen::VectorXd f = J * (b.transpose() * sigma_voigt);

        // 8. Material stiffness integrand det F B_xᵀ 𝕔 B_x.
        Eigen::MatrixXd K_mat = J * (b.transpose() * cc.matrix() * b);

        // 9. Geometric stiffness integrand det F K_σ(σ) with ∂N/∂x.
        auto sigma_mat = TotalLagrangian::stress_voigt_to_matrix<dim>(sigma_voigt);
        Eigen::MatrixXd k_sigma = J *
            geometric_stiffness<dim>(grad_x, ndof, sigma_mat);

        return {f, K_mat + k_sigma};
    }

    /// Updated Lagrangian evaluation from material gradients: F, det F, strain e and B = B_x.
    ///
    /// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
    /// \param grad  num_nodes × dim matrix of ∂N_I/∂X_j [1/L]
    /// \param ndof  displacement DOFs per node, equal to dim (not checked)
    /// \param u_e   element displacements [L], node by node (size not checked)
    /// \return      the point evaluation, strain e = ½(I − b⁻¹) in engineering Voigt form
    /// \pre         det F ≠ 0 (not checked)
    template <std::size_t dim>
    static Evaluation<dim> evaluate(
        const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad,
        std::size_t ndof,
        const Eigen::VectorXd& u_e)
    {
        Evaluation<dim> gp;
        gp.F = TotalLagrangian::deformation_gradient<dim>(grad, u_e);
        gp.detF = gp.F.determinant();
        auto e = fall_n::math::almansi(gp.F);
        auto grad_x = spatial_gradients<dim>(grad, gp.F);
        gp.strain = e.voigt_engineering();
        gp.B = spatial_b_matrix<dim>(grad_x, ndof);
        return gp;
    }

    /// Updated Lagrangian evaluation at a natural point of a cell: F, det F, strain e and B = B_x.
    ///
    /// \tparam dim       spatial dimension, 1 ≤ dim ≤ 3
    /// \param geo        cell of the element; non-owning, not null (not checked)
    /// \param num_nodes  number of nodes of the cell
    /// \param ndof       displacement DOFs per node, equal to dim (not checked)
    /// \param Xi         natural coordinates ξ of the point [-]
    /// \param u_e        element displacements [L], node by node (size not checked)
    /// \return           the point evaluation, strain e in engineering Voigt form
    /// \pre              det F ≠ 0 (not checked)
    template <std::size_t dim>
    static Evaluation<dim> evaluate(
        fall_n::mesh::Cell<dim>* geo,
        std::size_t num_nodes,
        std::size_t ndof,
        const std::array<double, dim>& Xi,
        const Eigen::VectorXd& u_e)
    {
        auto grad_X = material_gradients<dim>(geo, num_nodes, Xi);
        return evaluate<dim>(grad_X, ndof, u_e);
    }
};

static_assert(Formulation<UpdatedLagrangian>);


namespace detail {

/// Corotational formulation: small strain in the polar frame R of F, stresses rotated back by R.
///
/// At each point R is the rotation of F = RU and the corotated strain is ε̂ = sym(RᵀF) − I, which
/// for det F > 0 is the Biot strain U − I [Holzapfel2000]. The material works in the corotated
/// frame with ε̂, σ̂ and D̂. With R held fixed, δε̂ = sym(Rᵀ ∇₀δu) and δε̂ : σ̂ = δF : (R σ̂), so
/// node I receives f_I = ∫_Ω₀ R σ̂ ∂N_I/∂X dV. The element assembles
///     f = ∫_Ω₀ B_Rᵀ (R σ̂ Rᵀ) dV,   K_T = ∫_Ω₀ B_Rᵀ (T_σ D̂ T_ε) B_R dV,
/// where B_R is the small-strain matrix built from the rotated gradients R ∂N_I/∂X, and
/// T_σ = stress_rotation(R) and T_ε = strain_rotation(R) are the Voigt rotations
/// [Crisfield1997_Vol2], [Belytschko2014_NonlinearFEM]. Then B_Rᵀ voigt(R σ̂ Rᵀ) = R σ̂ ∂N_I/∂X
/// node by node, and T_ε B_R δu = δε̂, so f and K_T are consistent at fixed R.
/// Deviation from [Crisfield1997_Vol2]: the tangent freezes R, so it has no ∂R/∂u term and no
/// K_σ. Known limitation T3: the formulation is not verified; its public name is the warning
/// alias kin::Corotational.
struct Corotational {
    /// False: R and ε̂ depend on u_e through F.
    static constexpr bool is_linear    = false;
    /// False: the element adds no initial-stress stiffness K_σ.
    static constexpr bool has_geometric_stiffness  = false;
    /// False: the integrand is per unit reference volume; the element does not multiply by det F.
    static constexpr bool is_spatial = false;

    /// Rotation R of the polar decomposition F = RU, from the singular value decomposition.
    ///
    /// With F = W Σ Vᵀ, R = W Vᵀ. If det(W Vᵀ) < 0, which happens when det F < 0, the column of
    /// W of the smallest singular value is negated, so R is the proper rotation nearest to F and
    /// not a polar factor; the inversion stays visible in det F. In 1D the function returns I.
    ///
    /// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
    /// \param F     deformation gradient [-]
    /// \return      R [-], with RᵀR = I and det R = +1
    template <std::size_t dim>
    static fall_n::math::Tensor2<dim> extract_rotation(const fall_n::math::Tensor2<dim>& F)
    {
        using MatrixT = Eigen::Matrix<double, static_cast<int>(dim),
                                      static_cast<int>(dim)>;

        if constexpr (dim == 1) {
            return fall_n::math::Tensor2<dim>::identity();
        }
        else {
            Eigen::JacobiSVD<MatrixT> svd(
                F.matrix(), Eigen::ComputeFullU | Eigen::ComputeFullV);
            MatrixT U = svd.matrixU();
            const MatrixT V = svd.matrixV();
            MatrixT R = U * V.transpose();

            // Keep R proper: negate the left singular vector of the smallest
            // singular value (the last one, as JacobiSVD sorts them in
            // decreasing order). A negative det F stays visible in gp.detF.
            if (R.determinant() < 0.0) {
                U.col(static_cast<Eigen::Index>(dim - 1)) *= -1.0;
                R = U * V.transpose();
            }
            return fall_n::math::Tensor2<dim>{R};
        }
    }

    /// Corotated strain ε̂ = sym(RᵀF) − I.
    ///
    /// With R the polar rotation of F, RᵀF = U and ε̂ = U − I, the Biot strain [Holzapfel2000]. The
    /// symmetric part matters when R is not the polar factor of F, as for det F < 0 or for an R
    /// that the caller takes from another source.
    ///
    /// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
    /// \param F     deformation gradient [-]
    /// \param R     rotation of the corotated frame [-]
    /// \return      ε̂ [-], tensor shear (no factor 2)
    template <std::size_t dim>
    static fall_n::math::SymmetricTensor2<dim> corotated_strain(
        const fall_n::math::Tensor2<dim>& F,
        const fall_n::math::Tensor2<dim>& R)
    {
        using MatrixT = Eigen::Matrix<double, static_cast<int>(dim),
                                      static_cast<int>(dim)>;
        const MatrixT stretch = (R.matrix().transpose() * F.matrix()).eval();
        const MatrixT e_hat =
            (0.5 * (stretch + stretch.transpose()) - MatrixT::Identity()).eval();
        return fall_n::math::SymmetricTensor2<dim>{fall_n::math::Tensor2<dim>{e_hat}};
    }

    /// Reference small-strain matrix B₀ at a natural point of a cell (SmallStrain::b_matrix).
    ///
    /// \tparam dim       spatial dimension, 1 ≤ dim ≤ 3
    /// \param geo        cell of the element; non-owning, not null (not checked)
    /// \param num_nodes  number of nodes of the cell
    /// \param ndof       displacement DOFs per node, equal to dim (not checked)
    /// \param Xi         natural coordinates ξ of the point [-]
    /// \return           N × ndof·num_nodes matrix B₀ [1/L]
    template <std::size_t dim>
    static auto b_matrix(
        fall_n::mesh::Cell<dim>* geo,
        std::size_t num_nodes,
        std::size_t ndof,
        const std::array<double, dim>& Xi)
        -> Eigen::Matrix<double, static_cast<int>(fall_n::math::voigt_size<dim>()), Eigen::Dynamic>
    {
        return SmallStrain::b_matrix<dim>(geo, num_nodes, ndof, Xi);
    }

    /// Reference small-strain matrix B₀ from material gradients (SmallStrain::b_matrix).
    ///
    /// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
    /// \param grad  num_nodes × dim matrix of ∂N_I/∂X_j [1/L]
    /// \param ndof  displacement DOFs per node, equal to dim (not checked)
    /// \return      N × ndof·num_nodes matrix B₀ [1/L]
    template <std::size_t dim>
    static auto b_matrix(
        const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad,
        std::size_t ndof)
        -> Eigen::Matrix<double, static_cast<int>(fall_n::math::voigt_size<dim>()), Eigen::Dynamic>
    {
        return SmallStrain::b_matrix<dim>(grad, ndof);
    }

    /// Corotational evaluation from material gradients: F, det F, R, strain ε̂ and B = B_R.
    ///
    /// B_R is the small-strain matrix of the rotated gradients R ∂N_I/∂X, so that Bᵀ applied to
    /// the rotated stress R σ̂ Rᵀ gives the nodal forces R σ̂ ∂N_I/∂X of the frozen-R virtual
    /// work; see the struct.
    ///
    /// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
    /// \param grad  num_nodes × dim matrix of ∂N_I/∂X_j [1/L]
    /// \param ndof  displacement DOFs per node, equal to dim (not checked)
    /// \param u_e   element displacements [L], node by node (size not checked)
    /// \return      the point evaluation, strain ε̂ in engineering Voigt form and rotation R
    template <std::size_t dim>
    static Evaluation<dim> evaluate(
        const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad,
        std::size_t ndof,
        const Eigen::VectorXd& u_e)
    {
        Evaluation<dim> gp;
        gp.F = TotalLagrangian::deformation_gradient<dim>(grad, u_e);
        gp.detF = gp.F.determinant();
        gp.rotation = extract_rotation<dim>(gp.F);
        gp.strain =
            corotated_strain<dim>(gp.F, gp.rotation)
                .voigt_engineering();
        const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)> rotated_grad =
            grad * gp.rotation.matrix().transpose();
        gp.B = b_matrix<dim>(rotated_grad, ndof);
        return gp;
    }

    /// Corotational evaluation at a natural point of a cell: F, det F, R, strain ε̂ and B = B_R.
    ///
    /// \tparam dim       spatial dimension, 1 ≤ dim ≤ 3
    /// \param geo        cell of the element; non-owning, not null (not checked)
    /// \param num_nodes  number of nodes of the cell
    /// \param ndof       displacement DOFs per node, equal to dim (not checked)
    /// \param Xi         natural coordinates ξ of the point [-]
    /// \param u_e        element displacements [L], node by node (size not checked)
    /// \return           the point evaluation, strain ε̂ in engineering Voigt form and rotation R
    template <std::size_t dim>
    static Evaluation<dim> evaluate(
        fall_n::mesh::Cell<dim>* geo,
        std::size_t num_nodes,
        std::size_t ndof,
        const std::array<double, dim>& Xi,
        const Eigen::VectorXd& u_e)
    {
        auto grad = material_gradients<dim>(geo, num_nodes, Xi);
        return evaluate<dim>(grad, ndof, u_e);
    }

    /// Stress rotated from the corotated frame to the assembly frame, σ = R σ̂ Rᵀ.
    ///
    /// \tparam dim               spatial dimension, 1 ≤ dim ≤ 3
    /// \tparam Derived           Eigen expression type with voigt_size<dim>() entries
    /// \param stress_hat_voigt   corotated stress σ̂ in tensor-shear Voigt form [F/L²]
    /// \param R                  rotation of the corotated frame [-]
    /// \return                   σ in tensor-shear Voigt form [F/L²]
    template <std::size_t dim, typename Derived>
    static Eigen::Vector<double, static_cast<int>(fall_n::math::voigt_size<dim>())>
    rotate_stress(
        const Eigen::MatrixBase<Derived>& stress_hat_voigt,
        const fall_n::math::Tensor2<dim>& R)
    {
        fall_n::math::SymmetricTensor2<dim> stress_hat;
        for (std::size_t k = 0; k < fall_n::math::voigt_size<dim>(); ++k) {
            stress_hat.voigt()(static_cast<Eigen::Index>(k)) =
                stress_hat_voigt(static_cast<Eigen::Index>(k));
        }

        const fall_n::math::Tensor2<dim> stress_global{
            (R.matrix() * stress_hat.matrix() * R.matrix().transpose()).eval()};
        return fall_n::math::SymmetricTensor2<dim>{stress_global}.voigt();
    }

    /// Strain rotated from the assembly frame to the corotated frame, ε̂ = Rᵀ ε R.
    ///
    /// \tparam dim                  spatial dimension, 1 ≤ dim ≤ 3
    /// \tparam Derived              Eigen expression type with voigt_size<dim>() entries
    /// \param strain_global_voigt   strain ε in the assembly frame, engineering Voigt form [-]
    /// \param R                     rotation of the corotated frame [-]
    /// \return                      ε̂ in engineering Voigt form [-]
    template <std::size_t dim, typename Derived>
    static Eigen::Vector<double, static_cast<int>(fall_n::math::voigt_size<dim>())>
    corotate_strain(
        const Eigen::MatrixBase<Derived>& strain_global_voigt,
        const fall_n::math::Tensor2<dim>& R)
    {
        fall_n::math::SymmetricTensor2<dim> strain_global;
        Eigen::Vector<double, static_cast<int>(fall_n::math::voigt_size<dim>())> v =
            strain_global_voigt;
        strain_global.set_voigt_engineering(v);

        const fall_n::math::Tensor2<dim> strain_hat{
            (R.matrix().transpose() * strain_global.matrix() * R.matrix()).eval()};
        return fall_n::math::SymmetricTensor2<dim>{strain_hat}.voigt_engineering();
    }

    /// Voigt matrix T_σ of rotate_stress(), σ = T_σ σ̂ for tensor-shear vectors.
    ///
    /// Column j is rotate_stress() applied to the j-th unit vector.
    ///
    /// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
    /// \param R     rotation of the corotated frame [-]
    /// \return      N × N matrix T_σ [-]
    template <std::size_t dim>
    static Eigen::Matrix<double,
                         static_cast<int>(fall_n::math::voigt_size<dim>()),
                         static_cast<int>(fall_n::math::voigt_size<dim>())>
    stress_rotation(const fall_n::math::Tensor2<dim>& R)
    {
        constexpr auto NV = fall_n::math::voigt_size<dim>();
        using MatrixT = Eigen::Matrix<double, static_cast<int>(NV),
                                      static_cast<int>(NV)>;
        using VectorT = Eigen::Vector<double, static_cast<int>(NV)>;

        MatrixT T = MatrixT::Zero();
        for (std::size_t j = 0; j < NV; ++j) {
            VectorT basis = VectorT::Zero();
            basis(static_cast<Eigen::Index>(j)) = 1.0;
            T.col(static_cast<Eigen::Index>(j)) =
                rotate_stress<dim>(basis, R);
        }
        return T;
    }

    /// Voigt matrix T_ε of corotate_strain(), ε̂ = T_ε ε for engineering-shear vectors.
    ///
    /// Column j is corotate_strain() applied to the j-th unit vector.
    ///
    /// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
    /// \param R     rotation of the corotated frame [-]
    /// \return      N × N matrix T_ε [-]
    template <std::size_t dim>
    static Eigen::Matrix<double,
                         static_cast<int>(fall_n::math::voigt_size<dim>()),
                         static_cast<int>(fall_n::math::voigt_size<dim>())>
    strain_rotation(const fall_n::math::Tensor2<dim>& R)
    {
        constexpr auto NV = fall_n::math::voigt_size<dim>();
        using MatrixT = Eigen::Matrix<double, static_cast<int>(NV),
                                      static_cast<int>(NV)>;
        using VectorT = Eigen::Vector<double, static_cast<int>(NV)>;

        MatrixT T = MatrixT::Zero();
        for (std::size_t j = 0; j < NV; ++j) {
            VectorT basis = VectorT::Zero();
            basis(static_cast<Eigen::Index>(j)) = 1.0;
            T.col(static_cast<Eigen::Index>(j)) =
                corotate_strain<dim>(basis, R);
        }
        return T;
    }

    /// Material tangent rotated to the assembly frame, D = T_σ D̂ T_ε, at fixed R.
    ///
    /// D̂ maps the corotated engineering strain to the corotated tensor stress, and D maps the
    /// assembly-frame engineering strain to the assembly-frame tensor stress through
    /// ε̂ = Rᵀ ε R and σ = R σ̂ Rᵀ. The variation of R is not included.
    ///
    /// \tparam dim      spatial dimension, 1 ≤ dim ≤ 3
    /// \tparam Derived  Eigen expression type of an N × N matrix
    /// \param C_hat     corotated tangent D̂ [F/L²]
    /// \param R         rotation of the corotated frame [-]
    /// \return          N × N tangent D in the assembly frame [F/L²]
    template <std::size_t dim, typename Derived>
    static Eigen::Matrix<double,
                         static_cast<int>(fall_n::math::voigt_size<dim>()),
                         static_cast<int>(fall_n::math::voigt_size<dim>())>
    rotate_tangent(
        const Eigen::MatrixBase<Derived>& C_hat,
        const fall_n::math::Tensor2<dim>& R)
    {
        const auto T_sigma = stress_rotation<dim>(R);
        const auto T_eps = strain_rotation<dim>(R);
        return (T_sigma * C_hat * T_eps).eval();
    }

};

} // namespace detail

/// Corotational continuum formulation, experimental in fall_n 0.1.
///
/// Known limitation T3: this formulation has no verification against a reference solution, and
/// its tangent freezes the rotation R during the linearization. Every use of this name raises a
/// compile-time warning that points here; the header itself issues no run-time warning. For
/// verified results use kin::SmallStrain, kin::TotalLagrangian or kin::UpdatedLagrangian. The
/// implementation is kin::detail::Corotational, which the library uses internally so that only a
/// request for the formulation warns.
using Corotational [[deprecated(
    "experimental: the continuum corotational formulation is not verified in fall_n 0.1 "
    "(known limitation T3, docs/known-limitations); use kin::SmallStrain, "
    "kin::TotalLagrangian or kin::UpdatedLagrangian for verified results")]] =
    detail::Corotational;


static_assert(Formulation<detail::Corotational>);

/// Stress that the element contracts with B: R σ̂ Rᵀ for the corotational formulation.
///
/// For the other formulations the material stress is already in the assembly frame and is
/// returned unchanged: σ for SmallStrain and UpdatedLagrangian, S for TotalLagrangian.
///
/// \tparam Policy   continuum formulation (not constrained)
/// \tparam dim      spatial dimension, 1 ≤ dim ≤ 3 (models Embeddable)
/// \tparam Derived  Eigen expression type with voigt_size<dim>() entries
/// \param stress_voigt  material stress in tensor-shear Voigt form [F/L²], σ̂ when corotational
/// \param gp            point evaluation; only gp.rotation is read
/// \return              the assembly-frame stress in tensor-shear Voigt form [F/L²]
template <typename Policy, std::size_t dim, typename Derived>
    requires fall_n::math::Embeddable<dim>
[[nodiscard]] inline Eigen::Vector<double, static_cast<int>(fall_n::math::voigt_size<dim>())>
assembly_stress_voigt(
    const Eigen::MatrixBase<Derived>& stress_voigt,
    const Evaluation<dim>& gp)
{
    if constexpr (std::same_as<Policy, detail::Corotational>) {
        return detail::Corotational::rotate_stress<dim>(
            stress_voigt, gp.rotation);
    }
    else {
        return stress_voigt;
    }
}

/// Tangent that the element places between Bᵀ and B: T_σ D̂ T_ε for the corotational formulation.
///
/// For the other formulations the material tangent is returned unchanged: D for SmallStrain,
/// ∂S/∂E for TotalLagrangian and 𝕔 for UpdatedLagrangian.
///
/// \tparam Policy   continuum formulation (not constrained)
/// \tparam dim      spatial dimension, 1 ≤ dim ≤ 3 (models Embeddable)
/// \tparam Derived  Eigen expression type of an N × N matrix
/// \param tangent_matrix  material tangent, engineering strain to tensor stress [F/L²]
/// \param gp              point evaluation; only gp.rotation is read
/// \return                the assembly-frame tangent [F/L²]
template <typename Policy, std::size_t dim, typename Derived>
    requires fall_n::math::Embeddable<dim>
[[nodiscard]] inline Eigen::Matrix<double,
                                   static_cast<int>(fall_n::math::voigt_size<dim>()),
                                   static_cast<int>(fall_n::math::voigt_size<dim>())>
assembly_tangent_matrix(
    const Eigen::MatrixBase<Derived>& tangent_matrix,
    const Evaluation<dim>& gp)
{
    if constexpr (std::same_as<Policy, detail::Corotational>) {
        return detail::Corotational::rotate_tangent<dim>(
            tangent_matrix, gp.rotation);
    }
    else {
        return tangent_matrix;
    }
}


/// Compile-time record of a formulation's measure pair, configurations and maturity.
template <typename Policy>
struct KinematicFormulationTraits;

/// Record of SmallStrain: pair (ε, σ), reference assembly and volume, maturity implemented.
template <>
struct KinematicFormulationTraits<SmallStrain> {
    static constexpr FormulationKind kind = FormulationKind::small_strain;
    static constexpr KinematicDescriptionKind description_kind = KinematicDescriptionKind::linearized;
    static constexpr ConfigurationKind assembly_configuration = ConfigurationKind::reference;
    static constexpr VolumeMeasureKind volume_measure = VolumeMeasureKind::reference;
    static constexpr ConjugateMeasureSemantics conjugate_pair{
        StrainMeasure::infinitesimal,
        StressMeasure::cauchy,
        ConfigurationKind::reference,
        ConfigurationKind::current
    };
    static constexpr FormulationMaturity maturity = FormulationMaturity::implemented;
    static constexpr bool pair_is_normatively_audited = true;
    static constexpr VirtualWorkCompatibilityKind virtual_work_compatibility =
        VirtualWorkCompatibilityKind::linearized_equivalent;
    static constexpr VirtualWorkSemantics virtual_work_semantics{
        kind,
        conjugate_pair,
        assembly_configuration,
        volume_measure,
        virtual_work_compatibility,
        pair_is_normatively_audited
    };
    static constexpr FormulationAuditScope audit_scope =
        canonical_formulation_audit_scope(kind);
    static constexpr FamilyFormulationAuditScope family_audit_scope =
        canonical_family_formulation_audit_scope(ElementFamilyKind::continuum_solid_3d,
                                                 kind);
};

/// Record of TotalLagrangian: pair (E, S) on the reference configuration, maturity implemented.
template <>
struct KinematicFormulationTraits<TotalLagrangian> {
    static constexpr FormulationKind kind = FormulationKind::total;
    static constexpr KinematicDescriptionKind description_kind = KinematicDescriptionKind::material;
    static constexpr ConfigurationKind assembly_configuration = ConfigurationKind::reference;
    static constexpr VolumeMeasureKind volume_measure = VolumeMeasureKind::reference;
    static constexpr ConjugateMeasureSemantics conjugate_pair{
        StrainMeasure::green_lagrange,
        StressMeasure::second_piola,
        ConfigurationKind::reference,
        ConfigurationKind::reference
    };
    static constexpr FormulationMaturity maturity = FormulationMaturity::implemented;
    static constexpr bool pair_is_normatively_audited = true;
    static constexpr VirtualWorkCompatibilityKind virtual_work_compatibility =
        VirtualWorkCompatibilityKind::exact;
    static constexpr VirtualWorkSemantics virtual_work_semantics{
        kind,
        conjugate_pair,
        assembly_configuration,
        volume_measure,
        virtual_work_compatibility,
        pair_is_normatively_audited
    };
    static constexpr FormulationAuditScope audit_scope =
        canonical_formulation_audit_scope(kind);
    static constexpr FamilyFormulationAuditScope family_audit_scope =
        canonical_family_formulation_audit_scope(ElementFamilyKind::continuum_solid_3d,
                                                 kind);
};

/// Record of UpdatedLagrangian: pair (e, σ) on the current configuration, maturity partial.
template <>
struct KinematicFormulationTraits<UpdatedLagrangian> {
    static constexpr FormulationKind kind = FormulationKind::updated;
    static constexpr KinematicDescriptionKind description_kind = KinematicDescriptionKind::spatial;
    static constexpr ConfigurationKind assembly_configuration = ConfigurationKind::current;
    static constexpr VolumeMeasureKind volume_measure = VolumeMeasureKind::current;
    static constexpr ConjugateMeasureSemantics conjugate_pair{
        StrainMeasure::almansi,
        StressMeasure::cauchy,
        ConfigurationKind::current,
        ConfigurationKind::current
    };
    static constexpr FormulationMaturity maturity = FormulationMaturity::partial;
    static constexpr bool pair_is_normatively_audited = true;
    static constexpr VirtualWorkCompatibilityKind virtual_work_compatibility =
        VirtualWorkCompatibilityKind::exact;
    static constexpr VirtualWorkSemantics virtual_work_semantics{
        kind,
        conjugate_pair,
        assembly_configuration,
        volume_measure,
        virtual_work_compatibility,
        pair_is_normatively_audited
    };
    static constexpr FormulationAuditScope audit_scope =
        canonical_formulation_audit_scope(kind);
    static constexpr FamilyFormulationAuditScope family_audit_scope =
        canonical_family_formulation_audit_scope(ElementFamilyKind::continuum_solid_3d,
                                                 kind);
};

/// Record of the corotational formulation: pair (ε̂, σ̂) in the corotated frame, maturity partial.
template <>
struct KinematicFormulationTraits<detail::Corotational> {
    static constexpr FormulationKind kind = FormulationKind::corotational;
    static constexpr KinematicDescriptionKind description_kind = KinematicDescriptionKind::corotated;
    static constexpr ConfigurationKind assembly_configuration = ConfigurationKind::corotated;
    static constexpr VolumeMeasureKind volume_measure = VolumeMeasureKind::corotated;
    static constexpr ConjugateMeasureSemantics conjugate_pair{
        StrainMeasure::infinitesimal,
        StressMeasure::cauchy,
        ConfigurationKind::corotated,
        ConfigurationKind::corotated
    };
    static constexpr FormulationMaturity maturity = FormulationMaturity::partial;
    static constexpr bool pair_is_normatively_audited = false;
    static constexpr VirtualWorkCompatibilityKind virtual_work_compatibility =
        VirtualWorkCompatibilityKind::unaudited_placeholder;
    static constexpr VirtualWorkSemantics virtual_work_semantics{
        kind,
        conjugate_pair,
        assembly_configuration,
        volume_measure,
        virtual_work_compatibility,
        pair_is_normatively_audited
    };
    static constexpr FormulationAuditScope audit_scope =
        canonical_formulation_audit_scope(kind);
    static constexpr FamilyFormulationAuditScope family_audit_scope =
        canonical_family_formulation_audit_scope(ElementFamilyKind::continuum_solid_3d,
                                                 kind);
};

/// Registers SmallStrain as available for the continuum solid family, with its family scope.
template <>
struct FamilyKinematicPolicyAuditTraits<ElementFamilyKind::continuum_solid_3d, SmallStrain> {
    static constexpr bool available = true;
    static constexpr FamilyFormulationAuditScope audit_scope =
        KinematicFormulationTraits<SmallStrain>::family_audit_scope;
};

/// Registers TotalLagrangian as available for the continuum solid family, with its family scope.
template <>
struct FamilyKinematicPolicyAuditTraits<ElementFamilyKind::continuum_solid_3d, TotalLagrangian> {
    static constexpr bool available = true;
    static constexpr FamilyFormulationAuditScope audit_scope =
        KinematicFormulationTraits<TotalLagrangian>::family_audit_scope;
};

/// Registers UpdatedLagrangian as available for the continuum solid family, with its family scope.
template <>
struct FamilyKinematicPolicyAuditTraits<ElementFamilyKind::continuum_solid_3d, UpdatedLagrangian> {
    static constexpr bool available = true;
    static constexpr FamilyFormulationAuditScope audit_scope =
        KinematicFormulationTraits<UpdatedLagrangian>::family_audit_scope;
};

/// Registers the corotational formulation as available for the continuum solid family.
template <>
struct FamilyKinematicPolicyAuditTraits<ElementFamilyKind::continuum_solid_3d, detail::Corotational> {
    static constexpr bool available = true;
    static constexpr FamilyFormulationAuditScope audit_scope =
        KinematicFormulationTraits<detail::Corotational>::family_audit_scope;
};


/// Formulation the continuum solid family supports normatively; the material policy is not checked.
template <typename KinPolicy, typename MatPolicy>
concept CompatibleFormulation =
    Formulation<KinPolicy> &&
    FamilyNormativelySupportedKinematicPolicy<ElementFamilyKind::continuum_solid_3d,
                                              KinPolicy>;


}  // namespace fall_n::kin

#endif // FALL_N_KINEMATIC_POLICY_HH
