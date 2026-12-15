#pragma once

/// \file
/// Experimental corotational continuum formulation: the implementation kin::detail::Corotational
/// (ε̂ = sym(RᵀF) − I with R σ̂ Rᵀ), the deprecated public alias kin::Corotational (known
/// limitation T3), its KinematicFormulationTraits record and its registration for the continuum
/// solid family [Crisfield1997_Vol2], [Holzapfel2000].

#include <array>
#include <cstddef>

#include <Eigen/Dense>
#include <Eigen/SVD>

#include <fall_n/math/Tensor2.hh>
#include <fall_n/math/SymmetricTensor2.hh>
#include <fall_n/kin/StrainMeasure.hh>
#include <fall_n/kin/Formulation.hh>
#include <fall_n/kin/Evaluation.hh>
#include <fall_n/kin/gradients.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/kin/TotalLagrangian.hh>
#include "src/continuum/FormulationScopeAudit.hh"

namespace fall_n::kin {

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

/// Registers the corotational formulation as available for the continuum solid family.
template <>
struct FamilyKinematicPolicyAuditTraits<ElementFamilyKind::continuum_solid_3d, detail::Corotational> {
    static constexpr bool available = true;
    static constexpr FamilyFormulationAuditScope audit_scope =
        KinematicFormulationTraits<detail::Corotational>::family_audit_scope;
};

}  // namespace fall_n::kin
