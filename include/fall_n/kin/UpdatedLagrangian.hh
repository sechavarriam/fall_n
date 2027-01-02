// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Updated Lagrangian continuum formulation kin::UpdatedLagrangian: Almansi strain e with the
/// Cauchy stress σ on the current domain Ω, the spatial matrix B_x and the spatial K_σ, and its
/// FormulationTraits record [BonetWood2008], [Belytschko2014_NonlinearFEM].

#include <array>
#include <cstddef>
#include <utility>

#include <Eigen/Dense>

#include <fall_n/math/Tensor2.hh>
#include <fall_n/math/SymmetricTensor2.hh>
#include <fall_n/math/stress.hh>
#include <fall_n/math/strain.hh>
#include <fall_n/kin/StrainMeasure.hh>
#include <fall_n/kin/Formulation.hh>
#include <fall_n/kin/Evaluation.hh>
#include <fall_n/kin/gradients.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/kin/TotalLagrangian.hh>

namespace fall_n::kin {

/// Updated Lagrangian formulation: Almansi strain e with Cauchy stress σ on the current domain Ω.
///
/// The gradients are pushed to the current configuration, ∂N/∂x = (∂N/∂X) F⁻¹, and the linear
/// matrix B_x built with them gives the engineering Voigt form of the virtual rate of deformation,
/// δd = sym(∂δu/∂x) = B_x δu. With dv = det F dV the element integrates
///     f = ∫_Ω B_xᵀ σ dv,   K_T = ∫_Ω B_xᵀ 𝕔 B_x dv + K_σ,   K_σ = ∫_Ω Gᵀ diag(σ, …, σ) G dv,
/// where 𝕔 = (det F)⁻¹ φ_*(∂S/∂E) is the spatial tangent of math::spatial_tangent and G maps δu
/// to ∂δu_a/∂x_j [BonetWood2008], [Belytschko2014_NonlinearFEM]. The element runs the reference
/// quadrature and multiplies each integrand by det F, as is_spatial requests. The point strain is
/// e = ½(I − b⁻¹), and the material returns σ and 𝕔.
///
/// \ingroup kinematic_policies
struct UpdatedLagrangian {
    /// False: B_x and e depend on u_e.
    static constexpr bool is_linear = false;
    /// True: the element adds the spatial K_σ built from σ and ∂N/∂x.
    static constexpr bool has_geometric_stiffness = true;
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
    spatial_gradients(const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad_X,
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
    static auto
    spatial_b_matrix(const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad_x,
                     std::size_t ndof)
        -> Eigen::Matrix<double, static_cast<int>(fall_n::math::voigt_size<dim>()), Eigen::Dynamic>
    {
        return SmallStrain::b_matrix<dim>(grad_x, ndof);
    }

    /// Integrand of the spatial K_σ, (K_σ)_{Ia,Jb} = δ_ab (∂N_I/∂x)ᵀ σ (∂N_J/∂x).
    ///
    /// It is the integrand per unit current volume of K_σ = ∫_Ω Gᵀ diag(σ, …, σ) G dv
    /// [BonetWood2008], computed by TotalLagrangian::geometric_stiffness() with spatial gradients
    /// and σ. The caller multiplies it by det F · w · det J. elem::Continuum calls this overload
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
        return TotalLagrangian::geometric_stiffness<dim>(grad_x, ndof, sigma_mat);
    }

    /// Integrand of K_σ in reference form, TotalLagrangian::geometric_stiffness() with ∂N/∂X and S.
    ///
    /// Because ∂N/∂X = Fᵀ ∂N/∂x and F S Fᵀ = det F σ, the result equals det F times the spatial
    /// integrand when S is the pull-back of σ. It keeps the cell signature of the other
    /// formulations; elem::Continuum does not call it for UpdatedLagrangian.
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
        return TotalLagrangian::geometric_stiffness<dim>(geo, num_nodes, ndof, Xi, S_matrix);
    }

    /// Displacement-independent matrix B₀ on Ω₀, the small-strain matrix of SmallStrain.
    ///
    /// elem::Continuum uses it for the initial stiffness, which needs no displacement state. It
    /// equals B_x at u = 0. The residual and the tangent use evaluate().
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
    assemble_spatial(const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad_X,
                     std::size_t ndof,
                     const Eigen::VectorXd& u_e,
                     const Model& model)
    {
        // 1. Deformation gradient F and det F.
        auto F = TotalLagrangian::deformation_gradient<dim>(grad_X, u_e);
        const double J = F.determinant();

        // 2. Green–Lagrange E, second Piola–Kirchhoff S, material tangent ℂ.
        auto E = fall_n::math::green_lagrange(F);
        auto S = model.second_piola_kirchhoff(E);
        auto CC = model.material_tangent(E);

        // 3. Push-forward: σ = (det F)⁻¹ F S Fᵀ, 𝕔 = (det F)⁻¹ φ_*(ℂ).
        auto sigma = fall_n::math::cauchy_stress(S, F);
        auto cc = fall_n::math::spatial_tangent(CC, F);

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
        Eigen::MatrixXd k_sigma = J * geometric_stiffness<dim>(grad_x, ndof, sigma_mat);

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
    static Evaluation<dim>
    evaluate(const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& grad,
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
    static Evaluation<dim> evaluate(fall_n::mesh::Cell<dim>* geo,
                                    std::size_t num_nodes,
                                    std::size_t ndof,
                                    const std::array<double, dim>& Xi,
                                    const Eigen::VectorXd& u_e)
    {
        auto grad_X = material_gradients<dim>(geo, num_nodes, Xi);
        return evaluate<dim>(grad_X, ndof, u_e);
    }
};

/// Record of UpdatedLagrangian: pair (e, σ) on the current configuration.
template <>
struct FormulationTraits<UpdatedLagrangian> {
    /// The formulation recorded: updated Lagrangian.
    static constexpr FormulationKind kind = FormulationKind::updated;
    /// Kinematics stated in the spatial description, in the current coordinates x.
    static constexpr DescriptionKind description_kind = DescriptionKind::spatial;
    /// The internal virtual work is integrated over the current configuration Ω.
    static constexpr ConfigurationKind work_configuration = ConfigurationKind::current;
    /// Volume element dv = det F dV of Ω.
    static constexpr VolumeMeasureKind volume_measure = VolumeMeasureKind::current;
    /// Pair (e, σ), both on the current configuration.
    static constexpr MeasurePair conjugate_pair{StrainMeasure::almansi, StressMeasure::cauchy,
                                                ConfigurationKind::current,
                                                ConfigurationKind::current};
    /// The internal virtual work ∫_Ω σ : δd dv is the exact one of the pair.
    static constexpr CompatibilityKind compatibility = CompatibilityKind::exact;
    /// The members above gathered in one kin::VirtualWorkSemantics.
    static constexpr VirtualWorkSemantics virtual_work_semantics{
        kind, conjugate_pair, work_configuration, volume_measure, compatibility};
};

static_assert(Formulation<UpdatedLagrangian>);

} // namespace fall_n::kin
