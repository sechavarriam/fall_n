// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// elem::Continuum, the isoparametric continuum element with one MaterialPoint per integration
/// point and a kinematic policy (small strain, total or updated Lagrangian, corotational) that
/// supplies the strain–displacement matrix, the stress measure and the geometric stiffness
/// [bathe2014_FiniteElementProcedures], [BonetWood2008]; with consistent and row-sum masses
/// and the PointRecord export of its integration points.

#include <algorithm>
#include <memory>
#include <array>
#include <format>
#include <span>
#include <vector>

#ifdef __clang__
#include <format>
#include <print>
#include <concepts>
#include <string>
#endif

#include <Eigen/Dense>
#include <petsc.h>

#include <fall_n/Error.hh>
#include <fall_n/petsc/element_matrix.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/mesh/Cell.hh>

#include <fall_n/elem/MaterialPoint.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/DeformationLaw.hh>
#include <fall_n/kin.hh>
#include <fall_n/elem/PointRecord.hh>

namespace fall_n::elem {

/// Isoparametric continuum element of a dim-dimensional solid; models FiniteElement.
///
/// The cell gives the shape functions N_I(ξ), the Jacobian J and its quadrature rule; every
/// node carries the dim displacement DOFs, and every integration point carries one
/// MaterialPoint. At the integration points the kinematic policy evaluates the deformation
/// and its strain–displacement matrix B_g (B for small strain, B(F) for total Lagrangian, B_x
/// for updated Lagrangian, B_R for corotational), and the element integrates
///     f   = Σ_g w_g det J_g c_g B_gᵀ σ̂_g,
///     K_T = Σ_g w_g det J_g c_g (B_gᵀ D̂_g B_g + K_σ,g),
/// where σ̂ and D̂ are the stress and tangent of the material point in the frame of assembly
/// (rotated by R under the corotational policy, unchanged otherwise), c_g = det F_g for the
/// spatial (updated Lagrangian) policy and 1 otherwise, and K_σ is the initial-stress
/// stiffness of the policies that have one [bathe2014_FiniteElementProcedures], [BonetWood2008].
///
/// \tparam Space            continuum constitutive space of the material points, a
///                          mat::ContinuumSpace such as mat::Solid3D; its dim is the spatial
///                          dimension and the number of displacement DOFs per node
/// \tparam KinematicPolicy  continuum formulation that models kin::Formulation in Space::dim
///                          dimensions (default kin::SmallStrain)
template <typename Space, typename KinematicPolicy = fall_n::kin::SmallStrain>
    requires fall_n::kin::Formulation<KinematicPolicy, Space::dim>
class Continuum {
    // ========================= Types and Static Constant Definitions =================================

public:
    /// Constitutive space of the material points, Space.
    using space_type = Space;
    /// Displacement DOFs per node, one per spatial direction: Space::dim.
    static constexpr std::size_t ndof = Space::dim;
    /// Kinematic formulation of the element, KinematicPolicy.
    using kinematics_type = KinematicPolicy;

private:
    /// Strain that the material points store, in Voigt notation with engineering shear.
    using strain_type = typename Space::strain_type;

    /// Constitutive site of one integration point.
    using point_type = MaterialPoint<Space>;
    /// Owning type-erased material of the constitutive space.
    using material_type = fall_n::Material<Space>;
    /// Natural coordinates ξ of a point of the reference cell [-].
    using coord_type = std::array<double, Space::dim>;

    /// Spatial dimension of the constitutive space and of the cell.
    static constexpr auto dim = Space::dim;
    /// Topological dimension of the cell, equal to dim for a continuum element.
    static constexpr auto topological_dim = dim;

    /// Number of Voigt strain components.
    static constexpr auto num_components = Space::strain_type::num_components;

    /// Strain–displacement matrix, num_components × ndof·num_nodes.
    using strain_matrix_type = Eigen::Matrix<double, num_components, Eigen::Dynamic>;
    /// Interpolation matrix N, dim × ndof·num_nodes.
    using interpolation_type = Eigen::Matrix<double, dim, Eigen::Dynamic>;

    // =================================================================================================

    /// Cell of the element: nodes, DOFs, shape functions and quadrature rule. Non-owning.
    fall_n::mesh::Cell<dim>* geometry_;
    /// One material point per integration point of the cell, in rule order.
    std::vector<point_type> material_points_{};

    /// Mass density ρ [F·T²/L⁴]; zero means that the element has no mass.
    double density_{0.0};

    // DOF index cache, filled on first use; mutable so that const queries such as
    // reported_stress can read element displacements.

    /// Global indices of the displacement DOFs of the element in node order.
    mutable std::vector<PetscInt> dof_indices_;
    /// True when dof_indices_ is filled.
    mutable bool dofs_cached_{false};

    /// Fills dof_indices_ when it is not filled yet.
    void ensure_dof_cache() const
    {
        if (dofs_cached_)
            return;
        collect_dof_indices();
    }

    /// Fills dof_indices_ with the first ndof DOF indices of every node, in node order.
    ///
    /// \throws fall_n::Error of kind usage when a node has fewer than ndof DOFs
    void collect_dof_indices() const
    {
        const auto total = ndof * num_nodes();
        dof_indices_.clear();
        dof_indices_.reserve(total);
        for (std::size_t i = 0; i < num_nodes(); ++i) {
            const auto node_dofs = geometry_->node(i).dofs();
            if (node_dofs.size() < ndof) {
                throw Error{
                    ErrorKind::usage,
                    "fall_n::elem::Continuum: found a node with fewer standard displacement DOFs "
                    "than required."};
            }

            // A node may carry extra family-specific unknowns, e.g. shifted
            // Heaviside XFEM coefficients appended after the standard
            // displacement block.  The ordinary continuum kernel must assemble
            // only its own ndof block; enriched kernels add their contribution
            // through their own PETSc mappings.
            for (std::size_t c = 0; c < ndof; ++c) {
                dof_indices_.push_back(node_dofs[c]);
            }
        }
        dofs_cached_ = true;
    }

    /// Marks dof_indices_ stale so that the next use refills it; no member calls it.
    void invalidate_dof_cache() noexcept { dofs_cached_ = false; }

public:
    /// Element displacement DOFs u_e [L] read from a local PETSc vector, in node order.
    ///
    /// The vector is only read. The first call fills the DOF cache, so concurrent first calls
    /// on one element race; later calls only read.
    ///
    /// \param u_local  local (ghosted) PETSc vector of the model DOFs, not owned
    Eigen::VectorXd gather(Vec u_local) const
    {
        ensure_dof_cache();
        const auto n = static_cast<PetscInt>(dof_indices_.size());
        Eigen::VectorXd u_e(n);
        FALL_N_PETSC_CHECK(VecGetValues(u_local, n, dof_indices_.data(), u_e.data()));
        return u_e;
    }

private:
public:
    /// Material points, one per integration point in rule order.
    constexpr const auto& material_points() const noexcept { return material_points_; };
    /// Material points, one per integration point in rule order.
    constexpr auto& material_points() noexcept { return material_points_; };

    /// Material point of integration point i. \pre i < num_points() (not checked).
    constexpr const auto& material_point(std::size_t i) const noexcept
    {
        return material_points_[i];
    };
    /// Material point of integration point i. \pre i < num_points() (not checked).
    constexpr auto& material_point(std::size_t i) noexcept { return material_points_[i]; };

    /// Cell of the element, not owned.
    constexpr auto cell() const noexcept { return geometry_; };

    /// DMPlex point id of the cell.
    constexpr auto plex_id() const noexcept { return geometry_->plex_id(); };

    /// Name of the physical group of the cell; empty when it belongs to none.
    const std::string& group() const noexcept { return geometry_->group(); }
    /// True when the cell belongs to a physical group.
    bool has_group() const noexcept { return geometry_->has_group(); }

    // ── Output of the integration points ────────────────────────────

    /// Stress reported at integration point `gp` for the element displacements `u_e`.
    ///
    /// The reported stress pairs with the stored strain in the same description: (ε, σ) for
    /// small strain, (E, S) for the total Lagrangian policy, and the corotated (ε, σ) for the
    /// corotational policy, all from the law at the stored strain. The updated Lagrangian
    /// policy stores the Almansi strain e, which the law does not take as its argument, so the
    /// stress is the Cauchy stress σ = (det F)⁻¹ F S Fᵀ at the current configuration, the stress
    /// the element assembles with [BonetWood2008]. `u_e` is read only by that
    /// policy (see needs_displacement); the others accept an empty vector.
    [[nodiscard]] auto reported_stress(std::size_t gp, const Eigen::VectorXd& u_e) const
    {
        const auto& mp = material_points_[gp];
        if constexpr (std::same_as<KinematicPolicy, fall_n::kin::UpdatedLagrangian>) {
            const auto ref_pt = geometry_->xi(gp);
            coord_type Xi{};
            for (std::size_t k = 0; k < dim; ++k)
                Xi[k] = ref_pt[k];
            const auto kin =
                KinematicPolicy::template evaluate<dim>(geometry_, num_nodes(), ndof, Xi, u_e);
            return mp.stress(fall_n::kin::make_measures<KinematicPolicy>(kin));
        } else {
            return mp.stress(mp.strain());
        }
    }

    /// True when reported_stress reads the element displacements, that is, under the
    /// updated Lagrangian policy. Callers extract `u_e` only in that case, so a query
    /// made without a displacement vector stays valid for the other policies.
    static constexpr bool needs_displacement =
        std::same_as<KinematicPolicy, fall_n::kin::UpdatedLagrangian>;

    /// Element displacements for reported_stress: extracted from `u_local` when the policy
    /// reads them, empty otherwise.
    ///
    /// \throws fall_n::Error of kind usage when the policy needs them and `u_local` is null
    [[nodiscard]] Eigen::VectorXd reported_stress_input(Vec u_local) const
    {
        if constexpr (needs_displacement) {
            if (u_local == nullptr)
                throw Error{
                    ErrorKind::usage,
                    "fall_n::elem::Continuum::reported_stress_input: the updated Lagrangian stress "
                    "needs the displacement vector"};
            return gather(u_local);
        } else {
            return {};
        }
    }

    /// One PointRecord per integration point, in rule order: the stored strain, the
    /// reported_stress and the internal fields of the material point.
    ///
    /// The plastic strain is copied into the record and fields.plastic_strain views that copy,
    /// so the records are valid after the element changes or is destroyed.
    ///
    /// \param u_local  local PETSc vector of the model DOFs, not owned; read only under the
    ///                 updated Lagrangian policy, and may be null otherwise
    std::vector<PointRecord> fields(Vec u_local) const
    {
        std::vector<PointRecord> records;
        records.reserve(material_points_.size());
        const Eigen::VectorXd u_e = reported_stress_input(u_local);
        for (std::size_t gp = 0; gp < material_points_.size(); ++gp) {
            const auto& mp = material_points_[gp];
            PointRecord rec;

            const auto& state = mp.strain();
            rec.strain.assign(state.data(), state.data() + num_components);

            auto sigma = reported_stress(gp, u_e);
            rec.stress.assign(sigma.data(), sigma.data() + num_components);

            auto snap = mp.snapshot();

            // Deep copy of the plastic strain, so the record is self-contained.
            if (snap.has_plastic_strain()) {
                auto sp = snap.plastic_strain.value();
                rec.plastic_strain.assign(sp.begin(), sp.end());
                snap.plastic_strain =
                    std::span<const double>{rec.plastic_strain.data(), rec.plastic_strain.size()};
            }

            rec.fields = std::move(snap);
            records.push_back(std::move(rec));
        }
        return records;
    }

    /// Declares dim DOFs at every node of the cell, before the model numbers the DOFs.
    constexpr void declare_dofs() noexcept
    {
        for (std::size_t i = 0; i < num_nodes(); ++i)
            geometry_->node(i).set_num_dof(dim);
    };

    /// Number of integration points of the cell's rule.
    constexpr inline auto num_points() const noexcept { return geometry_->num_points(); };

    /// Binds material point g to integration point g of the cell, for every g; the constructor
    /// with a material calls it.
    ///
    /// \throws fall_n::Error of kind usage when the element has more material points than the cell
    ///         has integration points, as before the cell places them (Domain::build or
    ///         Domain::setup_integration_points)
    constexpr inline auto bind_points()
    {
        auto& points = geometry_->integration_points();
        if (material_points_.size() > points.size()) {
            throw Error{
                ErrorKind::usage,
                std::format(
                    "fall_n::elem::Continuum::bind_points: the cell has {} integration points for {} "
                    "material points; place them first with Domain::build() or "
                    "Domain::setup_integration_points()",
                    points.size(), material_points_.size())};
        }
        std::size_t count{0};
        for (auto& point : material_points_) {
            point.bind(points[count++]);
        }
    };

    /// Number of nodes of the cell.
    constexpr auto num_nodes() const noexcept { return geometry_->num_nodes(); };

    /// Interpolation matrix N(ξ), dim × ndof·num_nodes, with N_I(ξ) on the diagonal of the
    /// block of node I, so that u(ξ) = N(ξ) u_e.
    inline interpolation_type shape(const coord_type& X)
    {
        std::size_t i, k = 0;
        interpolation_type shape = interpolation_type::Zero(dim, ndof * num_nodes());

        if constexpr (dim == 1) {
            for (i = 0; i < num_nodes(); ++i)
                shape(0, i) = geometry_->shape(i, X);
        } else if constexpr (dim == 2) {
            for (i = 0; i < num_nodes(); ++i) {
                shape(0, k) = geometry_->shape(i, X);
                shape(1, k + 1) = geometry_->shape(i, X);
                k += dim;
            }
        } else if constexpr (dim == 3) {
            for (i = 0; i < num_nodes(); ++i) {
                shape(0, k) = geometry_->shape(i, X);
                shape(1, k + 1) = geometry_->shape(i, X);
                shape(2, k + 2) = geometry_->shape(i, X);
                k += dim;
            }
        }
        return shape;
    };

    /// Linear strain–displacement matrix B₀(ξ) of the reference configuration, from
    /// KinematicPolicy::b_matrix.
    ///
    /// Every continuum policy returns the small-strain operator, the symmetric gradient with
    /// ∂N/∂X in engineering Voigt form. The displacement-dependent matrices of the nonlinear
    /// policies come from KinematicPolicy::evaluate, not from this member.
    inline strain_matrix_type B(const coord_type& X)
    {
        return KinematicPolicy::template b_matrix<dim>(geometry_, num_nodes(), ndof, X);
    }

    /// B₀ᵀ D₀ B₀ at integration point gp and natural coordinates X, with the tangent D₀ of the
    /// virgin material point.
    inline Eigen::MatrixXd BtDB(std::size_t gp, const coord_type& X)
    {
        auto B_x = B(X);
        return B_x.transpose() * material_points_[gp].tangent() * B_x;
    };

    /// Linear element stiffness K = Σ_g w_g det J_g B₀ᵀ D₀ B₀, with the tangent D₀ of the
    /// virgin material points; the committed history does not enter.
    Eigen::MatrixXd K()
    {
        const auto n = ndof * num_nodes();
        Eigen::MatrixXd K_e = Eigen::MatrixXd::Zero(n, n);

        for (std::size_t gp = 0; gp < num_points(); ++gp) {
            auto ref_pt = geometry_->xi(gp);
            double w = geometry_->weight(gp);
            double Jdet = geometry_->measure_density(ref_pt);

            coord_type Xi{};
            for (std::size_t k = 0; k < dim; ++k)
                Xi[k] = ref_pt[k];

            K_e += w * Jdet * BtDB(gp, Xi);
        }
        return K_e;
    };

    /// Adds K() into the global matrix model_K at the DOFs of the element.
    ///
    /// \param model_K  assembled PETSc matrix, not owned
    void add_K(Mat& model_K)
    {
        ensure_dof_cache();
        auto K_e = K();
        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(model_K, dof_indices_, K_e));
    };

    // ========================== Nonlinear element operations ================================

    // Element vectors and matrices without PETSc writes. They take the element DOFs u_e and
    // return Eigen objects; they change neither PETSc objects nor the material state, so
    // different elements can be evaluated concurrently.

    /// Internal force f = Σ_g w_g det J_g c_g B_gᵀ σ̂_g for the element DOFs u_e [F].
    ///
    /// At each point the policy evaluates the kinematics, the material point returns its stress
    /// with the committed internal variables, kin::assembly_stress_voigt brings it to the frame
    /// of assembly, and c_g = det F_g for a spatial policy and 1 otherwise.
    Eigen::VectorXd internal_force(const Eigen::VectorXd& u_e)
    {
        Eigen::VectorXd f_e = Eigen::VectorXd::Zero(dim * num_nodes());

        for (std::size_t gp = 0; gp < num_points(); ++gp) {
            auto ref_pt = geometry_->xi(gp);
            double w = geometry_->weight(gp);
            double Jdet = geometry_->measure_density(ref_pt);

            coord_type Xi{};
            for (std::size_t k = 0; k < dim; ++k)
                Xi[k] = ref_pt[k];

            auto kin =
                KinematicPolicy::template evaluate<dim>(geometry_, num_nodes(), ndof, Xi, u_e);
            auto constitutive_kin = fall_n::kin::make_measures<KinematicPolicy>(kin);
            auto sigma = material_points_[gp].stress(constitutive_kin);
            auto sigma_assembly =
                fall_n::kin::assembly_stress_voigt<KinematicPolicy, dim>(sigma.components(), kin);
            const double volume_factor = KinematicPolicy::is_spatial ? kin.detF : 1.0;
            f_e += w * Jdet * volume_factor * (kin.B.transpose() * sigma_assembly);
        }
        return f_e;
    }

    /// Tangent K_T = Σ_g w_g det J_g c_g (B_gᵀ D̂_g B_g + K_σ,g) for the element DOFs u_e.
    ///
    /// D̂ is the material tangent in the frame of assembly. K_σ enters only for policies with
    /// has_geometric_stiffness: the spatial K_σ from σ and ∂N/∂x under the updated Lagrangian
    /// policy, and the policy's K_σ from S otherwise.
    Eigen::MatrixXd K_T(const Eigen::VectorXd& u_e)
    {
        Eigen::MatrixXd K_e = Eigen::MatrixXd::Zero(dim * num_nodes(), dim * num_nodes());

        for (std::size_t gp = 0; gp < num_points(); ++gp) {
            auto ref_pt = geometry_->xi(gp);
            double w = geometry_->weight(gp);
            double Jdet = geometry_->measure_density(ref_pt);

            coord_type Xi{};
            for (std::size_t k = 0; k < dim; ++k)
                Xi[k] = ref_pt[k];

            auto kin =
                KinematicPolicy::template evaluate<dim>(geometry_, num_nodes(), ndof, Xi, u_e);
            auto constitutive_kin = fall_n::kin::make_measures<KinematicPolicy>(kin);
            auto C_t = material_points_[gp].tangent(constitutive_kin);
            auto C_frame = fall_n::kin::assembly_tangent_matrix<KinematicPolicy, dim>(C_t, kin);
            const double volume_factor = KinematicPolicy::is_spatial ? kin.detF : 1.0;

            // Material part Bᵀ D̂ B. noalias() is valid because K_e does not appear on the
            // right-hand side.
            K_e.noalias() += w * Jdet * volume_factor * (kin.B.transpose() * C_frame * kin.B);

            // Initial-stress stiffness K_σ of the nonlinear policies.
            if constexpr (KinematicPolicy::has_geometric_stiffness) {
                auto sigma = material_points_[gp].stress(constitutive_kin);

                constexpr auto NV = fall_n::math::voigt_size<dim>();
                Eigen::Vector<double, static_cast<int>(NV)> S_voigt;
                for (std::size_t i = 0; i < NV; ++i)
                    S_voigt(static_cast<Eigen::Index>(i)) = sigma[i];

                Eigen::MatrixXd K_sigma;
                if constexpr (std::same_as<KinematicPolicy, fall_n::kin::UpdatedLagrangian>) {
                    auto sigma_mat =
                        fall_n::kin::TotalLagrangian::stress_voigt_to_matrix<dim>(S_voigt);
                    auto grad_X = fall_n::kin::material_gradients<dim>(geometry_, num_nodes(), Xi);
                    auto grad_x =
                        fall_n::kin::UpdatedLagrangian::spatial_gradients<dim>(grad_X, kin.F);
                    K_sigma = fall_n::kin::UpdatedLagrangian::geometric_stiffness<dim>(grad_x, ndof,
                                                                                       sigma_mat);
                } else {
                    auto S_mat = fall_n::kin::TotalLagrangian::stress_voigt_to_matrix<dim>(S_voigt);
                    K_sigma = KinematicPolicy::template geometric_stiffness<dim>(
                        geometry_, num_nodes(), ndof, Xi, S_mat);
                }

                K_e += w * Jdet * volume_factor * K_sigma;
            }
        }
        return K_e;
    }

    /// Global DOF indices of the element in node order, for callers that assemble the results
    /// of internal_force and K_T themselves.
    const std::vector<PetscInt>& dofs()
    {
        ensure_dof_cache();
        return dof_indices_;
    }

    // ========================== Mass matrix (for dynamics) ================================

    /// Sets the mass density ρ [F·T²/L⁴].
    void set_density(double rho) noexcept { density_ = rho; }

    /// Mass density ρ [F·T²/L⁴].
    [[nodiscard]] double density() const noexcept { return density_; }

    /// Consistent mass matrix M = ρ Σ_g w_g det J_g N_gᵀ N_g, with N the interpolation matrix
    /// of shape(); zero when ρ ≤ 0.
    Eigen::MatrixXd consistent_mass()
    {
        const auto n = ndof * num_nodes();
        Eigen::MatrixXd M_e = Eigen::MatrixXd::Zero(n, n);

        if (density_ <= 0.0)
            return M_e; // no mass if density not set

        for (std::size_t gp = 0; gp < num_points(); ++gp) {
            auto ref_pt = geometry_->xi(gp);
            double w = geometry_->weight(gp);
            double Jdet = geometry_->measure_density(ref_pt);

            coord_type Xi{};
            for (std::size_t k = 0; k < dim; ++k)
                Xi[k] = ref_pt[k];

            auto N = shape(Xi); // dim × (ndof * num_nodes)
            M_e += density_ * w * Jdet * (N.transpose() * N);
        }
        return M_e;
    }

    /// Row-sum lumped mass: entry i is Σ_j M_ij of consistent_mass(), the diagonal mass of
    /// DOF i.
    ///
    /// Row sums can be zero or negative at the corner nodes of some higher-order elements (for
    /// example serendipity elements) [Hughes2000_FEMlinearStaticDynamic].
    Eigen::VectorXd lumped_mass()
    {
        auto M_c = consistent_mass();
        return M_c.rowwise().sum();
    }

    /// Adds consistent_mass() into the global mass matrix M; nothing when it is zero.
    ///
    /// \param M  assembled PETSc mass matrix, not owned
    void add_mass(Mat M)
    {
        ensure_dof_cache();
        auto M_e = consistent_mass();
        if (M_e.isZero())
            return; // skip if no density
        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(M, dof_indices_, M_e));
    }

    // ── Nonlinear element operations (FiniteElement interface) ────────────

    /// Adds internal_force(u_e) into f_local at the DOFs of the element.
    ///
    /// \param u_local  local PETSc vector of the model DOFs, not owned
    /// \param f_local  local PETSc vector of the internal forces, not owned
    void add_internal_force(Vec u_local, Vec f_local)
    {
        Eigen::VectorXd u_e = gather(u_local);
        Eigen::VectorXd f_e = internal_force(u_e);

        ensure_dof_cache();
        FALL_N_PETSC_CHECK(VecSetValues(f_local, static_cast<PetscInt>(dof_indices_.size()),
                                        dof_indices_.data(), f_e.data(), ADD_VALUES));
    }

    /// Adds K_T(u_e) into J_mat at the DOFs of the element.
    ///
    /// Small strain: K_T = ∫ Bᵀ D B dV, without K_σ. Total Lagrangian:
    /// K_T = ∫ B(F)ᵀ D B(F) dV + K_σ with K_σ = ∫ Gᵀ Ŝ G dV over the reference volume, where G
    /// maps δu to ∂δu/∂X and Ŝ holds one copy of S per displacement component
    /// [bathe2014_FiniteElementProcedures].
    ///
    /// \param u_local  local PETSc vector of the model DOFs, not owned
    /// \param J_mat    assembled tangent (Jacobian) matrix, not owned
    void add_K_T(Vec u_local, Mat J_mat)
    {
        Eigen::VectorXd u_e = gather(u_local);
        Eigen::MatrixXd K_e = K_T(u_e);

        ensure_dof_cache();
        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(J_mat, dof_indices_, K_e));
    }

    /// Commits the converged configuration in u_local: at every integration point the material
    /// commits at the kinematic measures of the policy, and the point stores the strain of the
    /// formulation (ε, E, e or the corotated ε).
    void commit(Vec u_local)
    {
        Eigen::VectorXd u_e = gather(u_local);

        for (std::size_t gp = 0; gp < num_points(); ++gp) {
            auto ref_pt = geometry_->xi(gp);
            coord_type Xi{};
            for (std::size_t k = 0; k < dim; ++k)
                Xi[k] = ref_pt[k];

            // Kinematics of the policy at the point.
            auto kin =
                KinematicPolicy::template evaluate<dim>(geometry_, num_nodes(), ndof, Xi, u_e);
            auto constitutive_kin = fall_n::kin::make_measures<KinematicPolicy>(kin);
            material_points_[gp].commit(constitutive_kin);
            auto strain = fall_n::mat::make_strain<strain_type>(constitutive_kin);
            material_points_[gp].set_strain(std::move(strain));
        }
    }

    /// Restores the last committed state of every material point, after a failed iteration or
    /// before a step is subdivided.
    void revert()
    {
        for (auto& mp : material_points_) {
            mp.revert();
        }
    }

    /// Replaces the internal variables of the material point at integration point gp, for the
    /// transfer of state between scales (FE²).
    ///
    /// \param gp     integration point index, 0-based; gp < num_points() (not checked)
    /// \param state  reference to an object of the law's state_type, not owned
    /// \throws fall_n::Error of kind unsupported when the law has no injection route
    void set_state(std::size_t gp, fall_n::mat::StateRef state)
    {
        material_points_[gp].set_state(state);
    }

    /// Replaces the internal variables of every material point g with states[g].
    ///
    /// \param states  one state reference per integration point, in rule order, not owned;
    ///                states.size() ≥ num_points() (not checked)
    /// \throws fall_n::Error of kind unsupported when a law has no injection route
    void set_state(const std::vector<fall_n::mat::StateRef>& states)
    {
        for (std::size_t gp = 0; gp < material_points_.size(); ++gp) {
            material_points_[gp].set_state(states[gp]);
        }
    }

    /// True when the element has material points and every one accepts set_state.
    [[nodiscard]] bool can_set_state() const noexcept
    {
        return !material_points_.empty() &&
               std::ranges::all_of(material_points_,
                                   [](const point_type& mp) { return mp.can_set_state(); });
    }

    // =================================== Solution manipulation =====================================

    /// Element DOFs read from model.displacement() through the DOF cache.
    ///
    /// \param model  object whose displacement() returns a PETSc vector in the layout that
    ///               the DOF indices address
    auto dof_values(const auto& model)
    {
        ensure_dof_cache();
        std::vector<PetscScalar> u(dof_indices_.size());
        FALL_N_PETSC_CHECK(VecGetValues(model.displacement(),
                                        static_cast<PetscInt>(dof_indices_.size()),
                                        dof_indices_.data(), u.data()));
        return u;
    };

    /// Strain of the formulation at natural coordinates X for the displacement of model,
    /// from the kinematics of the policy (linear or nonlinear).
    ///
    /// \param X      natural coordinates ξ [-]
    /// \param model  object whose displacement() returns a PETSc vector in the layout that
    ///               the DOF indices address
    auto compute_strain(const coord_type& X, const auto& model)
    {
        typename Space::strain_type e_h;
        using EigenMap = Eigen::Map<Eigen::Vector<double, Eigen::Dynamic>>;

        std::ranges::contiguous_range auto u = dof_values(model);
        EigenMap u_h(u.data(), static_cast<Eigen::Index>(u.size()));

        // Kinematics of the policy, linear or nonlinear.
        auto kin = KinematicPolicy::template evaluate<dim>(geometry_, num_nodes(), ndof, X, u_h);
        auto constitutive_kin = fall_n::kin::make_measures<KinematicPolicy>(kin);
        e_h = fall_n::mat::make_strain<strain_type>(constitutive_kin);

        return e_h;
    };

    /// Stores in every material point the strain of the formulation for the displacement of
    /// model, without a stress update or a commit.
    ///
    /// \param model  object whose displacement() returns a PETSc vector in the layout that
    ///               the DOF indices address
    void update_strains(const auto& model)
    {
        // Element DOFs read once, as commit reads them.
        Eigen::VectorXd u_e = gather(model.displacement());

        for (std::size_t gp = 0; gp < num_points(); ++gp) {
            auto ref_pt = geometry_->xi(gp);
            coord_type Xi{};
            for (std::size_t k = 0; k < dim; ++k)
                Xi[k] = ref_pt[k];

            auto kin =
                KinematicPolicy::template evaluate<dim>(geometry_, num_nodes(), ndof, Xi, u_e);
            auto constitutive_kin = fall_n::kin::make_measures<KinematicPolicy>(kin);
            auto strain = fall_n::mat::make_strain<strain_type>(constitutive_kin);
            material_points_[gp].set_strain(std::move(strain));
        }
    };

    // ================================= Constructors and Destructor =================================

    /// An element needs a cell.
    Continuum() = delete;
    /// Element without material points. The caller adds them through material_points() and
    /// binds them with bind_points() before the element is used.
    ///
    /// \param geometry  cell of the element, not owned; it must outlive the element
    Continuum(fall_n::mesh::Cell<dim>* geometry) : geometry_{geometry} {};

    /// Element with one copy of material per integration point, bound to the integration
    /// points of the cell.
    ///
    /// \param geometry  cell of the element, not owned; it must outlive the element
    /// \param material  material copied into every material point
    /// \throws fall_n::Error of kind usage when the cell has not placed its integration points
    ///         (bind_points)
    Continuum(fall_n::mesh::Cell<dim>* geometry, material_type material) : geometry_{geometry}
    {
        const auto n_gp = geometry_->num_points();
        material_points_.reserve(n_gp);
        for (std::size_t i = 0; i < n_gp; ++i) {
            material_points_.emplace_back(point_type{material});
        }
        bind_points();
    };

    /// Destroys the material points; the cell is not touched.
    ~Continuum() = default;
};

} // namespace fall_n::elem
