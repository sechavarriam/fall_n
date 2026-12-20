#pragma once

/// \file
/// elem::Truss, the 2- or 3-node bar element in 2D or 3D with one uniaxial law per integration
/// point, axial small strain or Green–Lagrange strain with its initial-stress stiffness
/// [Crisfield1991_NLFEA_Vol1], consistent mass and PointRecord export; with the per-point
/// kinematic record Truss::PointState.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>
#include <string>

#include <Eigen/Dense>
#include <petsc.h>

#include <fall_n/Error.hh>
#include <fall_n/petsc/element_matrix.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/FiniteElement.hh>
#include <fall_n/mesh/Cell.hh>

#include <fall_n/mat/FieldSnapshot.hh>
#include <fall_n/elem/PointRecord.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/ConstitutiveSpace.hh>
#include <fall_n/mat/Strain.hh>

namespace fall_n::elem {

/// Bar element of constant cross-section area A on an isoparametric line cell; models
/// FiniteElement.
///
/// Every node carries Dim translational DOFs. At an integration point, with the unit tangent
/// t = J/‖J‖ of the reference axis, dN_I/ds = (dN_I/dξ)/‖J‖ and the axial derivative of the
/// displacement g = Σ_I (dN_I/ds) u_I, the axial strain and the row of B of node I are
///     small strain:    ε = t · g,             B_I = (dN_I/ds) tᵀ
///     Green–Lagrange:  ε = t · g + ½ g · g,   B_I = (dN_I/ds) (t + g)ᵀ
/// where the second form is the Green–Lagrange strain E₁₁ of the axis, total Lagrangian on the
/// reference length [Crisfield1991_NLFEA_Vol1]. With dV_g = w_g ‖J(ξ_g)‖ (a length) and the
/// uniaxial law returning σ and E_t = dσ/dε at ε,
///     f   = Σ_g A σ_g dV_g Bᵀ,
///     K_T = Σ_g A E_t,g dV_g BᵀB + K_σ,   K_σ,IJ = Σ_g A σ_g dV_g (dN_I/ds)(dN_J/ds) I,
/// with K_σ only under Green–Lagrange strain. Its law works in mat::Uniaxial (space_type),
/// whose dimension is not the spatial dimension Dim of the element (dim), so a Model of trusses
/// takes its dimension from dim.
///
/// \tparam Dim     spatial dimension, 2 or 3 (checked at compile time)
/// \tparam NNodes  number of nodes of the line cell, 2 or 3 (checked at compile time)
template <std::size_t Dim = 3, std::size_t NNodes = 2>
class Truss {
    // The element supports planar and spatial models with linear or quadratic lines.
    static_assert(Dim == 2 || Dim == 3, "TrussElement supports 2D or 3D space");
    static_assert(
        NNodes == 2 || NNodes == 3,
        "TrussElement currently supports 2-node and 3-node interpolation");

public:
    /// Constitutive space of the law of the bar, mat::Uniaxial.
    using space_type = fall_n::mat::Uniaxial;
    /// Spatial dimension Dim of the cell and of the model.
    static constexpr std::size_t dim = Dim;
    /// Translational DOFs per node, one per spatial direction: Dim.
    static constexpr std::size_t ndof = Dim;

private:

    /// Number of nodes NNodes.
    static constexpr std::size_t num_nodes_ = NNodes;
    /// DOFs of the element, Dim translations per node.
    static constexpr std::size_t num_dofs = num_nodes_ * Dim;
    /// num_dofs as an int, for the fixed sizes of Eigen.
    static constexpr int num_dofs_int = static_cast<int>(num_dofs);

    /// Strain–displacement row B, 1 × num_dofs [1/L].
    using strain_matrix_type = Eigen::Matrix<double, 1, num_dofs_int>;
    /// Element stiffness or mass matrix, num_dofs × num_dofs.
    using matrix_type = Eigen::Matrix<double, num_dofs_int, num_dofs_int>;
    /// Element displacement or force vector, num_dofs entries.
    using vector_type = Eigen::Matrix<double, num_dofs_int, 1>;

    /// Kinematic state of one integration point for given element displacements.
    struct PointState {
        /// Strain–displacement row B of the selected axial strain [1/L].
        strain_matrix_type B = strain_matrix_type::Zero();
        /// Derivatives dN_I/ds of the shape functions along the reference axis [1/L].
        std::array<double, num_nodes_> dN_ds{};
        /// Axial strain ε, small or Green–Lagrange [-].
        double eps = 0.0;
        /// Length density det J = ‖J(ξ)‖ = ds/dξ of the reference axis [L].
        double detJ = 0.0;
        /// Weight w of the quadrature rule [-].
        double w = 0.0;
        /// Length element w det J of the point [L].
        double dV = 0.0;
    };

    /// Line cell of the element: nodes, DOFs, shape functions and quadrature rule. Non-owning.
    fall_n::mesh::Cell<Dim>* geometry_{};
    /// One uniaxial law per integration point, in rule order.
    std::vector<fall_n::Material<fall_n::mat::Uniaxial>> materials_{};
    /// Cross-section area A [L²].
    double area_{0.0};
    /// Reference length L = Σ_g w_g ‖J(ξ_g)‖ [L].
    double reference_length_{0.0};
    /// Mass density ρ [F·T²/L⁴]; zero means that the element has no mass.
    double density_{0.0};
    /// True for Green–Lagrange strain with K_σ, false for small strain.
    bool green_lagrange_{false};

    /// Global indices of the translational DOFs of the element in node order.
    std::vector<PetscInt> dof_indices_{};
    /// True when dof_indices_ is filled.
    bool dofs_cached_{false};

    /// Checks the cell: present, of topological dimension 1, with NNodes nodes and at least
    /// one integration point.
    ///
    /// \throws fall_n::Error of kind usage when a check fails
    void check_cell() const
    {
        if (geometry_ == nullptr) {
            throw Error{ErrorKind::usage, "fall_n::elem::Truss: requires a valid geometry."};
        }
        if (geometry_->tdim() != 1) {
            throw Error{ErrorKind::usage,
                "fall_n::elem::Truss: requires a one-dimensional geometry."};
        }
        if (geometry_->num_nodes() != num_nodes_) {
            throw Error{ErrorKind::usage,
                "fall_n::elem::Truss: geometry/node-count mismatch."};
        }
        if (geometry_->num_points() == 0) {
            throw Error{ErrorKind::usage,
                "fall_n::elem::Truss: requires at least one integration point."};
        }
    }

    /// Fills materials_ with one copy of prototype per integration point.
    void init_materials(fall_n::Material<fall_n::mat::Uniaxial> prototype)
    {
        materials_.clear();
        materials_.reserve(geometry_->num_points());
        for (std::size_t gp = 0; gp < geometry_->num_points(); ++gp) {
            materials_.push_back(prototype);
        }
    }

    /// Sets reference_length_ to Σ_g w_g ‖J(ξ_g)‖, the length of the axis by the rule of the
    /// cell.
    void measure_length()
    {
        reference_length_ = 0.0;
        for (std::size_t gp = 0; gp < geometry_->num_points(); ++gp) {
            const auto xi = geometry_->xi(gp);
            reference_length_ +=
                geometry_->weight(gp) * geometry_->measure_density(xi);
        }
    }

    /// Fills dof_indices_, when it is not filled yet, with the first Dim DOF indices of every
    /// node in node order.
    ///
    /// \throws fall_n::Error of kind usage when a node has fewer than Dim DOFs
    void ensure_dof_cache()
    {
        if (dofs_cached_) {
            return;
        }
        dof_indices_.clear();
        dof_indices_.reserve(num_dofs);
        for (std::size_t node = 0; node < num_nodes_; ++node) {
            const auto node_dofs = geometry_->node(node).dofs();
            if (node_dofs.size() < Dim) {
                throw Error{ErrorKind::usage,
                    "fall_n::elem::Truss: found a node with fewer translational DOFs than "
                    "required."};
            }

            // Mixed continuum/XFEM models may append enriched solid DOFs to
            // an otherwise ordinary displacement node.  A truss bar owns only
            // the translational block; any bond/slip/enrichment coupling must
            // be assembled by a dedicated coupling policy.
            for (std::size_t c = 0; c < Dim; ++c) {
                dof_indices_.push_back(node_dofs[c]);
            }
        }
        dofs_cached_ = true;
    }

    /// Element displacements u_e [L] read from a local PETSc vector, as a fixed-size vector.
    ///
    /// \param u_local  local (ghosted) PETSc vector of the model DOFs, not owned
    [[nodiscard]] vector_type gather_fixed(Vec u_local)
    {
        ensure_dof_cache();
        vector_type u_e = vector_type::Zero();
        VecGetValues(
            u_local,
            static_cast<PetscInt>(num_dofs),
            dof_indices_.data(),
            u_e.data());
        return u_e;
    }

    /// Kinematic state of integration point gp for the element displacements u_e: weight,
    /// det J, dV, dN/ds, the axial strain ε and its row B (see the class comment).
    ///
    /// \throws fall_n::Error of kind usage when the Jacobian has no column, and of kind input
    ///         when ‖J‖ ≤ 1e-14 [L], an absolute threshold below which the axis is degenerate
    [[nodiscard]] PointState evaluate_point(
        std::size_t gp,
        const vector_type& u_e) const
    {
        PointState state{};
        const auto xi = geometry_->xi(gp);
        state.w = geometry_->weight(gp);
        state.detJ = geometry_->measure_density(xi);
        state.dV = state.w * state.detJ;

        const auto jacobian = geometry_->jacobian(xi);
        if (jacobian.cols() < 1) {
            throw Error{ErrorKind::usage,
                "fall_n::elem::Truss: Jacobian does not expose a line tangent."};
        }

        Eigen::Matrix<double, static_cast<int>(Dim), 1> tangent =
            jacobian.col(0);
        const double tangent_norm = tangent.norm();
        if (tangent_norm <= 1.0e-14) {
            throw Error{ErrorKind::input,
                "fall_n::elem::Truss: encountered a degenerate line geometry."};
        }
        tangent /= tangent_norm;

        // g = Σ_I (dN_I/ds) u_I, the derivative of the displacement along the axis.
        Eigen::Matrix<double, static_cast<int>(Dim), 1> displacement_gradient =
            Eigen::Matrix<double, static_cast<int>(Dim), 1>::Zero();

        for (std::size_t node = 0; node < num_nodes_; ++node) {
            const double dN_ds = geometry_->shape_derivative(node, 0, xi) / tangent_norm;
            state.dN_ds[node] = dN_ds;
            for (std::size_t c = 0; c < Dim; ++c) {
                displacement_gradient[static_cast<Eigen::Index>(c)] +=
                    dN_ds * u_e[static_cast<Eigen::Index>(node * Dim + c)];
            }
        }

        // ∂ε/∂u_I = (dN_I/ds) (t + g) under Green–Lagrange strain and (dN_I/ds) t otherwise.
        const auto strain_gradient =
            green_lagrange_
                ? tangent + displacement_gradient
                : tangent;

        for (std::size_t node = 0; node < num_nodes_; ++node) {
            const double dN_ds = state.dN_ds[node];
            for (std::size_t c = 0; c < Dim; ++c) {
                state.B[static_cast<Eigen::Index>(node * Dim + c)] =
                    dN_ds *
                    strain_gradient[static_cast<Eigen::Index>(c)];
            }
        }

        state.eps = tangent.dot(displacement_gradient);
        if (green_lagrange_) {
            state.eps += 0.5 * displacement_gradient.squaredNorm();
        }
        return state;
    }

    /// Adds the initial-stress stiffness of one point under Green–Lagrange strain,
    /// K_σ,IJ = A σ dV (dN_I/ds)(dN_J/ds) I; nothing under small strain.
    ///
    /// \param K_e           element matrix that receives the contribution
    /// \param state         kinematic state of the point
    /// \param axial_stress  axial stress σ of the law at the point [F/L²]
    void add_geometric(
        matrix_type& K_e,
        const PointState& state,
        double axial_stress) const
    {
        if (!green_lagrange_) {
            return;
        }

        for (std::size_t a = 0; a < num_nodes_; ++a) {
            for (std::size_t b = 0; b < num_nodes_; ++b) {
                const double coeff =
                    area_ * state.dV * axial_stress *
                    state.dN_ds[a] * state.dN_ds[b];
                for (std::size_t c = 0; c < Dim; ++c) {
                    K_e(
                        static_cast<Eigen::Index>(a * Dim + c),
                        static_cast<Eigen::Index>(b * Dim + c)) += coeff;
                }
            }
        }
    }

    /// Commits every law at the axial strain of u_e and stores that strain.
    void commit_fixed(const vector_type& u_e)
    {
        for (std::size_t gp = 0; gp < materials_.size(); ++gp) {
            const auto state = evaluate_point(gp, u_e);
            fall_n::mat::Strain<1> strain(state.eps);
            materials_[gp].commit(strain);
            materials_[gp].set_strain(std::move(strain));
        }
    }

    /// One PointRecord per integration point for u_e: six strain and six stress components
    /// with the axial value first and zeros after it, and the internal fields of the law.
    ///
    /// The stress is the law's response at the strain of u_e with the committed internal
    /// variables. The plastic strain is not copied into the record: a span in the fields
    /// keeps viewing the state of the law.
    [[nodiscard]] std::vector<PointRecord> fields_fixed(
        const vector_type& u_e) const
    {
        std::vector<PointRecord> records;
        records.reserve(materials_.size());
        for (std::size_t gp = 0; gp < materials_.size(); ++gp) {
            const auto state = evaluate_point(gp, u_e);
            const auto sigma =
                materials_[gp].stress(fall_n::mat::Strain<1>{state.eps});

            PointRecord rec;
            rec.strain = {state.eps, 0.0, 0.0, 0.0, 0.0, 0.0};
            rec.stress = {sigma.components(), 0.0, 0.0, 0.0, 0.0, 0.0};
            rec.fields = materials_[gp].field_snapshot();
            records.push_back(std::move(rec));
        }
        return records;
    }

public:
    /// Builds the bar on a line cell with one copy of material per integration point.
    ///
    /// \param geometry  line cell with NNodes nodes, not owned; it must outlive the element
    /// \param material  uniaxial law copied into every integration point
    /// \param area      cross-section area A [L²]
    /// \throws fall_n::Error of kind usage when the cell is null, not a line, has another node
    ///         count or no integration point
    Truss(
        fall_n::mesh::Cell<Dim>* geometry,
        fall_n::Material<fall_n::mat::Uniaxial> material,
        double area)
        : geometry_{geometry}
        , area_{area}
    {
        check_cell();
        init_materials(std::move(material));
        measure_length();
    }

    /// A bar needs a cell, a law and an area.
    Truss() = delete;
    /// Destroys the laws; the cell is not touched.
    ~Truss() = default;

    /// Number of nodes, NNodes.
    [[nodiscard]] constexpr std::size_t num_nodes() const noexcept
    {
        return num_nodes_;
    }

    /// Number of integration points of the cell's rule.
    [[nodiscard]] std::size_t num_points() const noexcept
    {
        return geometry_->num_points();
    }

    /// DMPlex point id of the cell.
    [[nodiscard]] PetscInt plex_id() const noexcept { return geometry_->plex_id(); }

    /// Line cell of the element.
    [[nodiscard]] const auto& geometry() const noexcept { return *geometry_; }
    /// Cross-section area A [L²].
    [[nodiscard]] double area() const noexcept { return area_; }
    /// Reference length L of the axis [L].
    [[nodiscard]] double length() const noexcept { return reference_length_; }

    /// Selects Green–Lagrange strain with K_σ (true) or small strain (false, the default).
    void set_green_lagrange_strain(bool enabled) noexcept
    {
        green_lagrange_ = enabled;
    }

    /// True when the element uses Green–Lagrange strain with K_σ.
    [[nodiscard]] bool green_lagrange_strain_enabled() const noexcept
    {
        return green_lagrange_;
    }

    /// Law of the first integration point.
    [[nodiscard]] const fall_n::Material<fall_n::mat::Uniaxial>& material() const noexcept
    {
        return materials_.front();
    }

    /// Law of the first integration point; a change through it reaches only that point.
    [[nodiscard]] fall_n::Material<fall_n::mat::Uniaxial>& material() noexcept
    {
        return materials_.front();
    }

    /// Laws of all integration points, in rule order.
    [[nodiscard]] const std::vector<fall_n::Material<fall_n::mat::Uniaxial>>& materials() const
        noexcept
    {
        return materials_;
    }

    /// Laws of all integration points, in rule order.
    [[nodiscard]] std::vector<fall_n::Material<fall_n::mat::Uniaxial>>& materials() noexcept
    {
        return materials_;
    }

    /// Name of the physical group of the cell; empty when it belongs to none.
    [[nodiscard]] const std::string& group() const noexcept
    {
        return geometry_->group();
    }

    /// True when the cell belongs to a physical group.
    [[nodiscard]] bool has_group() const noexcept
    {
        return geometry_->has_group();
    }

    /// Element displacements u_e [L] read from a local PETSc vector, in node order.
    ///
    /// \param u_local  local (ghosted) PETSc vector of the model DOFs, not owned
    [[nodiscard]] Eigen::VectorXd gather(Vec u_local)
    {
        const auto u_e_fixed = gather_fixed(u_local);
        Eigen::VectorXd u_e(num_dofs);
        u_e = u_e_fixed;
        return u_e;
    }

    /// Declares Dim DOFs at every node of the cell, before the model numbers the DOFs.
    void declare_dofs() noexcept
    {
        for (std::size_t node = 0; node < num_nodes_; ++node) {
            geometry_->node(node).set_num_dof(Dim);
        }
    }

    /// Adds the linear stiffness K = Σ_g A E₀ dV_g BᵀB at u = 0 into K, with the tangent E₀
    /// of the virgin law; no K_σ.
    ///
    /// \param K  assembled PETSc matrix, not owned
    void add_K(Mat K)
    {
        ensure_dof_cache();
        matrix_type K_e = matrix_type::Zero();

        for (std::size_t gp = 0; gp < materials_.size(); ++gp) {
            const auto state =
                evaluate_point(gp, vector_type::Zero());
            const double E = materials_[gp].tangent()(0, 0);
            K_e += (area_ * state.dV * E) *
                   (state.B.transpose() * state.B);
        }

        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(K, dof_indices_, K_e));
    }

    /// Adds the internal force f = Σ_g A σ_g dV_g Bᵀ of the displacements in u_local into
    /// f_local, with the committed internal variables of the laws.
    ///
    /// \param u_local  local PETSc vector of the model DOFs, not owned
    /// \param f_local  local PETSc vector of the internal forces, not owned
    void add_internal_force(Vec u_local, Vec f_local)
    {
        const vector_type u_e = gather_fixed(u_local);
        vector_type f_e = vector_type::Zero();

        for (std::size_t gp = 0; gp < materials_.size(); ++gp) {
            const auto state = evaluate_point(gp, u_e);
            const auto sigma =
                materials_[gp].stress(fall_n::mat::Strain<1>{state.eps});
            f_e += (area_ * state.dV * sigma.components()) *
                   state.B.transpose();
        }

        ensure_dof_cache();
        VecSetValues(
            f_local,
            static_cast<PetscInt>(num_dofs),
            dof_indices_.data(),
            f_e.data(),
            ADD_VALUES);
    }

    /// Internal force f = Σ_g A σ_g dV_g Bᵀ for the element displacements u_e_dyn [F].
    ///
    /// \return  f, or an empty vector when u_e_dyn does not have num_dofs entries
    [[nodiscard]] Eigen::VectorXd
    internal_force(const Eigen::VectorXd& u_e_dyn)
    {
        if (u_e_dyn.size() != num_dofs_int) {
            return {};
        }

        const vector_type u_e = u_e_dyn;
        vector_type f_e = vector_type::Zero();
        for (std::size_t gp = 0; gp < materials_.size(); ++gp) {
            const auto state = evaluate_point(gp, u_e);
            const auto sigma =
                materials_[gp].stress(fall_n::mat::Strain<1>{state.eps});
            f_e += (area_ * state.dV * sigma.components()) *
                   state.B.transpose();
        }

        Eigen::VectorXd out(num_dofs);
        out = f_e;
        return out;
    }

    /// Adds the tangent K_T = Σ_g A E_t,g dV_g BᵀB + K_σ of the displacements in u_local into
    /// K.
    ///
    /// \param u_local  local PETSc vector of the model DOFs, not owned
    /// \param K        assembled tangent (Jacobian) matrix, not owned
    void add_K_T(Vec u_local, Mat K)
    {
        const vector_type u_e = gather_fixed(u_local);
        matrix_type K_e = matrix_type::Zero();

        for (std::size_t gp = 0; gp < materials_.size(); ++gp) {
            const auto state = evaluate_point(gp, u_e);
            const double Et =
                materials_[gp].tangent(fall_n::mat::Strain<1>{state.eps})(0, 0);
            K_e += (area_ * state.dV * Et) *
                   (state.B.transpose() * state.B);
            const auto sigma =
                materials_[gp].stress(fall_n::mat::Strain<1>{state.eps});
            add_geometric(
                K_e, state, sigma.components());
        }

        ensure_dof_cache();
        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(K, dof_indices_, K_e));
    }

    /// Tangent K_T = Σ_g A E_t,g dV_g BᵀB + K_σ for the element displacements u_e_dyn.
    ///
    /// \return  K_T, or an empty matrix when u_e_dyn does not have num_dofs entries
    [[nodiscard]] Eigen::MatrixXd
    K_T(const Eigen::VectorXd& u_e_dyn)
    {
        if (u_e_dyn.size() != num_dofs_int) {
            return {};
        }

        const vector_type u_e = u_e_dyn;
        matrix_type K_e = matrix_type::Zero();
        for (std::size_t gp = 0; gp < materials_.size(); ++gp) {
            const auto state = evaluate_point(gp, u_e);
            const double Et =
                materials_[gp].tangent(fall_n::mat::Strain<1>{state.eps})(0, 0);
            K_e += (area_ * state.dV * Et) *
                   (state.B.transpose() * state.B);
            const auto sigma =
                materials_[gp].stress(fall_n::mat::Strain<1>{state.eps});
            add_geometric(
                K_e, state, sigma.components());
        }

        Eigen::MatrixXd out(num_dofs, num_dofs);
        out = K_e;
        return out;
    }

    /// Global DOF indices of the element in node order, for callers that assemble the results
    /// of internal_force and K_T themselves.
    [[nodiscard]] const std::vector<PetscInt>& dofs()
    {
        ensure_dof_cache();
        return dof_indices_;
    }

    /// Commits every law at the axial strain of the converged displacements in u_local.
    ///
    /// \param u_local  local PETSc vector of the model DOFs, not owned
    void commit(Vec u_local)
    {
        const vector_type u_e = gather_fixed(u_local);
        commit_fixed(u_e);
    }

    /// Commits every law at the axial strain of the element displacements u_e_dyn.
    ///
    /// \throws fall_n::Error of kind usage when u_e_dyn does not have num_dofs entries
    void commit(const Eigen::VectorXd& u_e_dyn)
    {
        if (u_e_dyn.size() != num_dofs_int) {
            throw Error{ErrorKind::usage,
                "fall_n::elem::Truss::commit: requires an element vector with the exact truss DOF "
                "count."};
        }
        const vector_type u_e = u_e_dyn;
        commit_fixed(u_e);
    }

    /// Restores the last committed state of every law.
    void revert()
    {
        for (auto& material : materials_) {
            material.revert();
        }
    }

    /// Replaces the internal variables of every law with the object that state refers to,
    /// the same state at every integration point (FE² state transfer).
    ///
    /// \param state  reference to an object of the law's state_type, not owned
    /// \throws fall_n::Error of kind unsupported when a law has no injection route
    void set_state(fall_n::mat::StateRef state)
    {
        for (auto& material : materials_) {
            material.set_state(state);
        }
    }

    /// True when the element has laws and every law accepts set_state.
    [[nodiscard]] bool can_set_state() const noexcept
    {
        return !materials_.empty() &&
               std::ranges::all_of(
                   materials_,
                   [](const auto& material) {
                       return material.can_set_state();
                   });
    }

    /// One PointRecord per integration point for the displacements in u_local, see
    /// fields_fixed.
    ///
    /// The member is const for its callers but fills the DOF cache on first use.
    ///
    /// \param u_local  local PETSc vector of the model DOFs, not owned
    [[nodiscard]] std::vector<PointRecord> fields(Vec u_local) const
    {
        auto& self = const_cast<Truss&>(*this);
        const vector_type u_e = self.gather_fixed(u_local);
        return fields_fixed(u_e);
    }

    /// One PointRecord per integration point for the element displacements u_e_dyn, see
    /// fields_fixed.
    ///
    /// \throws fall_n::Error of kind usage when u_e_dyn does not have num_dofs entries
    [[nodiscard]] std::vector<PointRecord> fields(
        const Eigen::VectorXd& u_e_dyn) const
    {
        if (u_e_dyn.size() != num_dofs_int) {
            throw Error{ErrorKind::usage,
                "fall_n::elem::Truss::fields: requires an element vector with the exact truss DOF "
                "count."};
        }
        const vector_type u_e = u_e_dyn;
        return fields_fixed(u_e);
    }

    /// Sets the mass density ρ [F·T²/L⁴].
    void set_density(double rho) noexcept { density_ = rho; }
    /// Mass density ρ [F·T²/L⁴].
    [[nodiscard]] double density() const noexcept { return density_; }

    /// Adds the consistent mass M_IJ = ρ A Σ_g w_g ‖J(ξ_g)‖ N_I N_J I into M; nothing when
    /// ρ ≤ 0.
    ///
    /// The sum uses the rule of the cell; a Gauss–Legendre rule integrates N_I N_J of a
    /// straight bar exactly with NNodes or more points, and fewer points give a singular
    /// matrix.
    ///
    /// \param M  assembled PETSc mass matrix, not owned
    void add_mass(Mat M)
    {
        if (density_ <= 0.0) {
            return;
        }
        ensure_dof_cache();

        matrix_type M_e = matrix_type::Zero();
        for (std::size_t gp = 0; gp < geometry_->num_points(); ++gp) {
            const auto xi = geometry_->xi(gp);
            const double weight_measure =
                geometry_->weight(gp) * geometry_->measure_density(xi);
            for (std::size_t a = 0; a < num_nodes_; ++a) {
                const double Na = geometry_->shape(a, xi);
                for (std::size_t b = 0; b < num_nodes_; ++b) {
                    const double Nb = geometry_->shape(b, xi);
                    const double coeff = density_ * area_ * weight_measure * Na * Nb;
                    for (std::size_t c = 0; c < Dim; ++c) {
                        const auto row =
                            static_cast<Eigen::Index>(a * Dim + c);
                        const auto col =
                            static_cast<Eigen::Index>(b * Dim + c);
                        M_e(row, col) += coeff;
                    }
                }
            }
        }

        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(M, dof_indices_, M_e));
    }
};

// Two- and three-node bars in 3D and the two-node bar in 2D model FiniteElement.
static_assert(
    FiniteElement<Truss<3>>,
    "TrussElement<3> must satisfy the FiniteElement concept");
static_assert(
    FiniteElement<Truss<2>>,
    "TrussElement<2> must satisfy the FiniteElement concept");
static_assert(
    FiniteElement<Truss<3, 3>>,
    "TrussElement<3,3> must satisfy the FiniteElement concept");

}  // namespace fall_n::elem
