#pragma once

/// \file
/// fall_n::fe2::detail::ReactionHomogenizer, the boundary-reaction homogenization of a continuum
/// local block driven by rigid motions of its end faces: section resultants from the internal
/// forces at the face-B nodes, and the 6 × 6 section tangent by static condensation of the
/// assembled stiffness onto the rigid motions of face B or by finite differences of the
/// resultants, optionally checked against each other (TangentReport)
/// [Kouznetsova2001_MicroMacroHeterogeneous] [GolubVanLoan2013_MatrixComputations].

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseLU>
#include <petsc.h>

#include <fall_n/fe2/tangent_floor.hh>
#include <fall_n/rc/BondSlip.hh>
#include <fall_n/fe2/SectionResponse.hh>
#include <fall_n/math/SchurWorkspace.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/fe2/detail/FaceWriter.hh>
#include <fall_n/fe2/detail/StateOps.hh>
#include <fall_n/fe2/GapScales.hh>

namespace fall_n::fe2::detail {

/// Homogenizer that reads the section resultants and the section tangent of a continuum local
/// block from the boundary reactions of its face B.
///
/// The block is driven by rigid motions of its end faces A and B (FaceWriter). Resultants and
/// tangent are those of face B, ordered s_B = [N, M_y, M_z, V_y, V_z, M_x] with moments about the
/// centroid of face B, and the tangent D_B = ∂s_B/∂e_B is taken with respect to the face-B DOFs
/// per unit length e_B = (q_B − q_A) / L with face A held fixed (q ordered as
/// [u_x, θ_y, θ_z, u_y, u_z, θ_x], L the distance between the face centroids).
///
/// - resultants(): s_B from the internal nodal forces of the face-B nodes, s_B = Tᵀ r_B.
/// - Condensed route: D_B = L Tᵀ (K_cc − K_cf K_ff⁻¹ K_fc) T, with T the transfer of the six
///   rigid motions of face B to the constrained DOFs [Kouznetsova2001_MicroMacroHeterogeneous].
/// - Finite-difference route: central differences of s_B under perturbations ±h_j L of the
///   face-B DOFs, one-sided where only one perturbed solve converges.
///
/// TangentMode chooses the route and whether the condensed tangent is checked against the
/// finite-difference one. Every tangent is symmetrized and corrected as the Correction says
/// (finalize_tangent_). The object is a light view: it owns none of the pointers and PETSc
/// handles it holds, and ContinuumLocal builds one per request.
///
/// \tparam ModelT     assembled local model: dm(), displacement() and prescribed() (local PETSc
///                    vectors), elements() with gather, K_T, dofs, add_internal_force, revert,
///                    and is_constrained(node, dof)
/// \tparam SubModelT  local domain (LocalDomain): face_a and face_b (SectionKinematics), the
///                    face-B node list nodes_b and imposed values bc_b, domain, and grid with
///                    width and height
template <typename ModelT, typename SubModelT>
class ReactionHomogenizer {
public:
    /// Sparse matrix type of the assembled local stiffness and of its blocks.
    using sparse_type = Eigen::SparseMatrix<double>;

    /// Section tangent produced by one of the routes, with its diagnostics.
    ///
    /// The tangent entries are in [F], [F·L] and [F·L²]; finite-difference steps are in
    /// generalized strain ([-] for ε and γ, [1/L] for κ and φ').
    struct TangentReport {
        /// Section tangent D_B after symmetrization and correction.
        Eigen::Matrix<double, 6, 6> tangent{
            Eigen::Matrix<double, 6, 6>::Zero()};
        /// Finite-difference steps h_j; zero for the condensed route.
        std::array<double, 6> perturbation_sizes{};
        /// Column j was formed (condensed: transfer column nonzero and the column finite;
        /// finite differences: at least one perturbed solve converged).
        std::array<bool, 6> column_valid{};
        /// Condensed: same as column_valid. Finite differences: column j used central
        /// differences.
        std::array<bool, 6> column_central{};
        /// Column gaps between the condensed and the finite-difference tangent [-].
        std::array<double, 6> validation_column_gaps{};
        /// Row weights of the gap norm (GapScales).
        std::array<double, 6> validation_row_scales{
            {1.0, 1.0, 1.0, 1.0, 1.0, 1.0}};
        /// Column weights of the gap norm (GapScales).
        std::array<double, 6> validation_column_scales{
            {1.0, 1.0, 1.0, 1.0, 1.0, 1.0}};
        /// ‖D − Dᵀ‖_F before symmetrization, in the units of D.
        double asymmetry{0.0};
        /// Relative residual of the K_ff solve of the condensed route [-].
        double condensed_solve_residual{0.0};
        /// The symbolic factorization of K_ff was reused from the workspace.
        bool condensed_pattern_reused{false};
        /// Symbolic factorizations counted by the workspace.
        std::size_t condensed_symbolic_factorizations{0};
        /// Tolerance of the relative gap applied by the check [-].
        double validation_relative_tolerance{0.0};
        /// Tolerance of the largest column gap applied by the check [-].
        double validation_max_column_tolerance{0.0};
        /// Relative gap between the condensed and the finite-difference tangent [-].
        double validation_relative_gap{0.0};
        /// Largest column gap between the condensed and the finite-difference tangent [-].
        double validation_max_column_gap{0.0};
        /// Perturbed solves that did not converge.
        int num_failed{0};
        /// The correction changed the symmetric tangent by more than 10⁻¹² in Frobenius norm.
        bool regularized{false};
        /// Route that produced `tangent`.
        TangentScheme scheme{
            TangentScheme::unknown};
        /// Tangent mode that was requested.
        TangentMode mode{
            TangentMode::condensed};
        /// Outcome of the condensed route (forced_fd when it was skipped, rejected when the
        /// check replaced it).
        CondensationStatus condensed_status{
            CondensationStatus::not_attempted};
        /// Outcome of the check (TangentMode::checked only).
        CheckStatus validation_status{
            CheckStatus::not_requested};
        /// Norm of the check.
        Norm validation_norm{
            Norm::state_weighted};
    };

private:
    /// Outcome of the condensed route: the report when it succeeded, the status and the
    /// residual of the K_ff solve.
    struct CondensedAttemptResult {
        std::optional<TangentReport> diagnostics{};   ///< report; empty when the route failed
        CondensationStatus status{
            CondensationStatus::not_attempted};       ///< outcome of the route
        double solve_residual{0.0};                   ///< relative residual of the K_ff solve
    };

    /// Outcome of the assembly of the local stiffness K.
    struct LocalAssemblyResult {
        std::optional<sparse_type> tangent{};         ///< K; empty when the assembly failed
        CondensationStatus status{
            CondensationStatus::not_attempted};       ///< outcome of the assembly
    };

    ModelT* model_{nullptr};      ///< assembled local model (not owned)
    SubModelT* sub_{nullptr};     ///< local domain with the face data (not owned)
    /// Solution vector of the local nonlinear solver, global layout without the imposed values
    /// (PETSc handle, not owned).
    Vec displacement_{nullptr};
    Vec displacement_work_{nullptr};   ///< scratch copy of displacement_ (not owned, overwritten)
    /// Scratch copy of the imposed values of the model (not owned, overwritten).
    Vec imposed_work_{nullptr};
    SNES snes_{nullptr};          ///< nonlinear solver of the block, used for the perturbed solves
    /// Correction applied to every symmetrized tangent (finalize_tangent_).
    Correction regularization_policy_{
        Correction::diagonal_floor};
    /// Floor of the correction, in the units of the tangent entries it is compared with.
    double diagonal_floor_{1.0};
    /// Route of the tangent (condensed, checked or finite differences only).
    TangentMode tangent_mode_{
        TangentMode::condensed};
    /// Largest accepted relative gap of the check [-].
    double tangent_validation_relative_tolerance_{1.0e-1};
    /// Largest accepted column gap of the check [-].
    double tangent_validation_max_column_tolerance_{5.0e-1};
    /// Norm of the check (GapScales).
    Norm tangent_validation_norm_{
        Norm::state_weighted};
    double section_width_{0.0};    ///< section width for the gap weights [L]; 0 uses the grid
    double section_height_{0.0};   ///< section height for the gap weights [L]; 0 uses the grid
    /// Rebar–host ties of the block (not owned, may be null).
    const std::vector<rc::Tie>* penalty_couplings_{nullptr};
    double alpha_penalty_{0.0};    ///< penalty stiffness α of the ties [F/L]
    rc::BondSlip penalty_coupling_law_{};   ///< bond law of the ties
    FaceWriter<ModelT, SubModelT> bc_applicator_{};   ///< writes the face motions as imposed values
    StateOps<ModelT> state_ops_{};   ///< revert and synchronization of the model state
    /// Workspace that keeps the factorization pattern of K_ff (not owned, may be null).
    math::SchurWorkspace<sparse_type>*
        condensed_workspace_{nullptr};

    /// Relative face DOFs q_B − q_A, ordered [u_x, θ_y, θ_z, u_y, u_z, θ_x] ([L], [rad]).
    [[nodiscard]] static Eigen::Vector<double, 6>
    relative_generalized_dofs_(const SectionKinematics& kin_A,
                               const SectionKinematics& kin_B)
    {
        Eigen::Vector<double, 6> q = Eigen::Vector<double, 6>::Zero();
        q << kin_B.u_local[0] - kin_A.u_local[0],
             kin_B.theta_local[1] - kin_A.theta_local[1],
             kin_B.theta_local[2] - kin_A.theta_local[2],
             kin_B.u_local[1] - kin_A.u_local[1],
             kin_B.u_local[2] - kin_A.u_local[2],
             kin_B.theta_local[0] - kin_A.theta_local[0];
        return q;
    }

    /// Span length L = max(|c_B − c_A|, ε) between the face centroids [L], ε the machine
    /// epsilon, so that dividing by L stays finite.
    [[nodiscard]] static double characteristic_length_(
        const SectionKinematics& kin_A,
        const SectionKinematics& kin_B)
    {
        return std::max(
            (kin_B.centroid - kin_A.centroid).norm(),
            std::numeric_limits<double>::epsilon());
    }

    /// Finite-difference step h_j of face-B DOF j, as a generalized strain.
    ///
    /// The face DOF moves by Δq_j = h_j L = max(Δ₀, 10⁻³ max(|q_B,j − q_A,j|, Δ₀)) with
    /// Δ₀ = max(h_pert L, 10⁻⁹ max(1, L)): at least h_pert L, and at least 10⁻³ of the current
    /// relative face DOF. In the units of the strain, h_j = h_pert for a small state. Δ₀ is a
    /// length and is applied to the rotations as radians, so the rotational steps, and the
    /// curvature and twist steps h_j = Δθ / L, depend on the unit of length.
    ///
    /// \param component              DOF index j, ordered as q
    /// \param reference_dofs         relative face DOFs q_B − q_A ([L], [rad])
    /// \param characteristic_length  span length L [L]
    /// \param requested_h_pert       base step h_pert [-]
    /// \return h_j ([-] or [1/L])
    [[nodiscard]] static double adaptive_generalized_step_(
        int component,
        const Eigen::Vector<double, 6>& reference_dofs,
        double characteristic_length,
        double requested_h_pert)
    {
        const double base_physical =
            std::max(requested_h_pert * characteristic_length,
                     1.0e-9 * std::max(1.0, characteristic_length));
        const double scaled_physical =
            1.0e-3 * std::max(std::abs(reference_dofs[component]),
                              base_physical);
        return std::max(base_physical, scaled_physical)
             / characteristic_length;
    }

    /// Adds `delta_dof` to DOF `component` of face B (ordered as q: u_x, θ_y, θ_z, u_y, u_z,
    /// θ_x; [L] or [rad]). An index outside 0..5 is ignored.
    static void apply_generalized_perturbation_(SectionKinematics& kin_B,
                                                int component,
                                                double delta_dof)
    {
        switch (component) {
            case 0: kin_B.u_local[0] += delta_dof; break;
            case 1: kin_B.theta_local[1] += delta_dof; break;
            case 2: kin_B.theta_local[2] += delta_dof; break;
            case 3: kin_B.u_local[1] += delta_dof; break;
            case 4: kin_B.u_local[2] += delta_dof; break;
            case 5: kin_B.theta_local[0] += delta_dof; break;
            default: break;
        }
    }

    /// Relative gap ‖a − b‖ / max(1, ‖a‖, ‖b‖) of two resultant vectors [-].
    [[nodiscard]] static double relative_vector_gap_(
        const Eigen::Vector<double, 6>& lhs,
        const Eigen::Vector<double, 6>& rhs)
    {
        const double denom = std::max({1.0, lhs.norm(), rhs.norm()});
        return (lhs - rhs).norm() / denom;
    }

    /// Section width for the gap weights [L]: section_width_ when positive and finite, else the
    /// width of the block grid, else 0.
    [[nodiscard]] double validation_width_() const
    {
        if (std::isfinite(section_width_) && section_width_ > 0.0) {
            return section_width_;
        }
        if (sub_ && std::isfinite(sub_->grid.width) && sub_->grid.width > 0.0) {
            return sub_->grid.width;
        }
        return 0.0;
    }

    /// Section height for the gap weights [L], chosen like validation_width_().
    [[nodiscard]] double validation_height_() const
    {
        if (std::isfinite(section_height_) && section_height_ > 0.0) {
            return section_height_;
        }
        if (sub_ && std::isfinite(sub_->grid.height) && sub_->grid.height > 0.0) {
            return sub_->grid.height;
        }
        return 0.0;
    }

    /// Row and column weights of the check (make_scales) for the configured norm, the section
    /// size and a reference state: the relative face DOFs per unit length and the resultants of
    /// the base state.
    [[nodiscard]] GapScales validation_scales_(
        const Eigen::Vector<double, 6>& reference_generalized_state =
            Eigen::Vector<double, 6>::Zero(),
        const Eigen::Vector<double, 6>& reference_generalized_force =
            Eigen::Vector<double, 6>::Zero()) const
    {
        return make_scales(
            tangent_validation_norm_,
            validation_width_(),
            validation_height_(),
            reference_generalized_state,
            reference_generalized_force);
    }

    /// Returns the block to the base state after a perturbed solve.
    ///
    /// Reverts the material state of every element to its last committed state, copies the
    /// saved solution and imposed values back and synchronizes the model displacement. The next
    /// evaluation computes the trial state again from the restored displacement.
    void restore_tangent_baseline_state_() const
    {
        if (!model_) {
            return;
        }

        state_ops_.revert();
        VecCopy(displacement_work_, displacement_);
        VecCopy(imposed_work_, model_->prescribed());
        state_ops_.sync();
    }

    /// Split of the local DOFs of the block into free and constrained ones.
    struct ConstraintPartition {
        std::vector<Eigen::Index> free_dofs{};          ///< local indices of the free DOFs
        std::vector<Eigen::Index> constrained_dofs{};   ///< local indices of the constrained DOFs
        std::vector<int> local_to_free{};          ///< local index → free position, or −1
        std::vector<int> local_to_constrained{};   ///< local index → constrained position, or −1
    };

    /// Whether the index range [offset, offset + width) lies inside [0, size).
    [[nodiscard]] static bool valid_local_range_(PetscInt offset,
                                                 PetscInt width,
                                                 Eigen::Index size)
    {
        return offset >= 0
            && width >= 0
            && static_cast<Eigen::Index>(offset + width) <= size;
    }

    /// Splits the local DOFs of the domain nodes into free and constrained ones by
    /// Model::is_constrained, in node order. Empty when there is no model or no local DOF.
    [[nodiscard]] ConstraintPartition build_constraint_partition_() const
    {
        ConstraintPartition partition;
        if (!model_) {
            return partition;
        }

        PetscInt n_local = 0;
        VecGetLocalSize(model_->displacement(), &n_local);
        if (n_local <= 0) {
            return partition;
        }

        partition.local_to_constrained.assign(
            static_cast<std::size_t>(n_local), -1);
        partition.local_to_free.assign(
            static_cast<std::size_t>(n_local), -1);

        for (const auto& node : sub_->domain.nodes()) {
            const auto dofs = node.dofs();
            for (std::size_t local_dof = 0;
                 local_dof < dofs.size() && local_dof < node.num_dofs();
                 ++local_dof)
            {
                const auto idx =
                    static_cast<Eigen::Index>(dofs[local_dof]);
                if (idx < 0 || idx >= static_cast<Eigen::Index>(n_local)) {
                    continue;
                }

                if (model_->is_constrained(node.id(), local_dof)) {
                    partition.local_to_constrained[static_cast<std::size_t>(idx)] =
                        static_cast<int>(partition.constrained_dofs.size());
                    partition.constrained_dofs.push_back(idx);
                } else {
                    partition.local_to_free[static_cast<std::size_t>(idx)] =
                        static_cast<int>(partition.free_dofs.size());
                    partition.free_dofs.push_back(idx);
                }
            }
        }

        return partition;
    }

    /// Transfer T (n_c × 6) of the six rigid motions of face B, the z_max face of the block, to
    /// the constrained DOFs.
    ///
    /// A face-B node at offset (y, z) from the face-B centroid, in the face frame, moves under a
    /// unit face DOF by the linearized rigid motion
    ///
    ///     u_x: (1, 0, 0),  θ_y: (z, 0, 0),  θ_z: (−y, 0, 0),
    ///     u_y: (0, 1, 0),  u_z: (0, 0, 1),  θ_x: (0, −z, y),
    ///
    /// rotated to the global frame by Rᵀ. Row k of T holds the component of that motion at
    /// constrained DOF k; the rows of the other constrained DOFs (face A and any further
    /// constraint) are zero, so face A stays fixed. The same lever arms give s_B = Tᵀ r_B for the
    /// reactions r_B of resultants().
    [[nodiscard]] Eigen::MatrixXd
    build_max_face_transfer_(const ConstraintPartition& partition) const
    {
        Eigen::MatrixXd T = Eigen::MatrixXd::Zero(
            static_cast<Eigen::Index>(partition.constrained_dofs.size()), 6);

        if (!sub_) {
            return T;
        }

        const Eigen::Matrix3d rotation_T = sub_->face_b.R.transpose();
        const Eigen::Vector3d& centroid = sub_->face_b.centroid;

        for (const auto nid_raw : sub_->nodes_b) {
            const auto nid = static_cast<std::size_t>(nid_raw);
            const auto& node = sub_->domain.node(nid);
            if (node.num_dofs() == 0) {
                continue;
            }

            const Eigen::Vector3d pos{
                node.coord(0), node.coord(1), node.coord(2)};
            const Eigen::Vector3d offset_local =
                sub_->face_b.R * (pos - centroid);
            const double y = offset_local[1];
            const double z = offset_local[2];

            const std::array<Eigen::Vector3d, 6> delta_local{{
                Eigen::Vector3d{1.0, 0.0, 0.0},
                Eigen::Vector3d{z,   0.0, 0.0},
                Eigen::Vector3d{-y,  0.0, 0.0},
                Eigen::Vector3d{0.0, 1.0, 0.0},
                Eigen::Vector3d{0.0, 0.0, 1.0},
                Eigen::Vector3d{0.0, -z,   y  },
            }};

            const auto dofs = node.dofs();
            for (std::size_t local_dof = 0;
                 local_dof < dofs.size() && local_dof < 3;
                 ++local_dof)
            {
                if (!model_->is_constrained(nid, local_dof)) {
                    continue;
                }

                const auto idx =
                    static_cast<Eigen::Index>(dofs[local_dof]);
                if (idx < 0 || idx >= static_cast<Eigen::Index>(
                        partition.local_to_constrained.size()))
                {
                    continue;
                }

                const int constrained_pos =
                    partition.local_to_constrained[static_cast<std::size_t>(idx)];
                if (constrained_pos < 0) {
                    continue;
                }

                for (int j = 0; j < 6; ++j) {
                    const Eigen::Vector3d delta_global =
                        rotation_T * delta_local[static_cast<std::size_t>(j)];
                    T(constrained_pos, j) =
                        delta_global[static_cast<Eigen::Index>(local_dof)];
                }
            }
        }

        return T;
    }

    /// Appends (row, col, value) to `triplets` when the value is not zero.
    static void append_triplet_(std::vector<Eigen::Triplet<double>>& triplets,
                                Eigen::Index row,
                                Eigen::Index col,
                                double value)
    {
        if (std::abs(value) > 0.0) {
            triplets.emplace_back(row, col, value);
        }
    }

    /// Adds the stiffness of the rebar–host ties to `triplets`.
    ///
    /// A tie couples a bar point r to host points h_i with weights N_i. Each direction d takes
    /// the tangent k_d of the bond law at its current gap, as the Jacobian of the nonlinear
    /// solver does, so the condensed operator linearizes the same residual; without bond slip
    /// k_d = α. The contributions are K_rr += k_d, K_rh_i = K_h_ir −= k_d N_i and
    /// K_h_ih_j += k_d N_i N_j. Points without DOFs or outside the local range are skipped.
    ///
    /// \param triplets    triplet list of the local stiffness (appended to)
    /// \param local_size  number of local DOFs
    /// \param u_local     total local displacement at which the gaps are read
    void append_penalty_coupling_triplets_(
        std::vector<Eigen::Triplet<double>>& triplets,
        Eigen::Index local_size,
        Vec u_local) const
    {
        if (!model_ || !penalty_couplings_ || penalty_couplings_->empty()) {
            return;
        }

        PetscSection section;
        FALL_N_PETSC_CHECK(DMGetLocalSection(model_->dm(), &section));

        const PetscScalar* u_arr = nullptr;
        FALL_N_PETSC_CHECK(VecGetArrayRead(u_local, &u_arr));

        for (const auto& pc : *penalty_couplings_) {
            const auto gap = rc::penalty_coupling_gap(pc, section, u_arr);
            std::array<double, 3> k{};
            for (int d = 0; d < 3; ++d) {
                k[static_cast<std::size_t>(d)] = penalty_coupling_law_
                    .evaluate(gap[static_cast<std::size_t>(d)], alpha_penalty_)
                    .tangent;
            }

            PetscInt r_dof = 0;
            PetscSectionGetDof(section, pc.bar_id, &r_dof);
            if (r_dof <= 0) {
                continue;
            }

            PetscInt r_off = 0;
            PetscSectionGetOffset(section, pc.bar_id, &r_off);
            if (!valid_local_range_(r_off, 3, local_size)) {
                continue;
            }

            for (int d = 0; d < 3; ++d) {
                append_triplet_(triplets, r_off + d, r_off + d,
                                k[static_cast<std::size_t>(d)]);
            }

            for (const auto& [sp, Ni] : pc.weights) {
                PetscInt h_dof = 0;
                PetscSectionGetDof(section, sp, &h_dof);
                if (h_dof <= 0) {
                    continue;
                }

                PetscInt h_off = 0;
                PetscSectionGetOffset(section, sp, &h_off);
                if (!valid_local_range_(h_off, 3, local_size)) {
                    continue;
                }

                for (int d = 0; d < 3; ++d) {
                    const double v = -k[static_cast<std::size_t>(d)] * Ni;
                    append_triplet_(triplets, r_off + d, h_off + d, v);
                    append_triplet_(triplets, h_off + d, r_off + d, v);
                }
            }

            for (const auto& [si, Ni] : pc.weights) {
                PetscInt gi_dof = 0;
                PetscSectionGetDof(section, si, &gi_dof);
                if (gi_dof <= 0) {
                    continue;
                }

                PetscInt gi_off = 0;
                PetscSectionGetOffset(section, si, &gi_off);
                if (!valid_local_range_(gi_off, 3, local_size)) {
                    continue;
                }

                for (const auto& [sj, Nj] : pc.weights) {
                    PetscInt gj_dof = 0;
                    PetscSectionGetDof(section, sj, &gj_dof);
                    if (gj_dof <= 0) {
                        continue;
                    }

                    PetscInt gj_off = 0;
                    PetscSectionGetOffset(section, sj, &gj_off);
                    if (!valid_local_range_(gj_off, 3, local_size)) {
                        continue;
                    }

                    for (int d = 0; d < 3; ++d) {
                        append_triplet_(
                            triplets,
                            gi_off + d,
                            gj_off + d,
                            k[static_cast<std::size_t>(d)] * Ni * Nj);
                    }
                }
            }
        }

        FALL_N_PETSC_CHECK(VecRestoreArrayRead(u_local, &u_arr));
    }

    /// Assembles the local stiffness K = Σ_e K_T,e(u_e) + K_ties at the current displacement.
    ///
    /// Synchronizes the model displacement first and sums duplicate entries. Fails with
    /// missing_model, assembly_failed (no local DOF), missing_tangent (an empty element
    /// stiffness), size_mismatch (element stiffness and DOF list disagree) or bad_index (a DOF
    /// outside the local range).
    [[nodiscard]] LocalAssemblyResult
    assemble_sparse_local_tangent_() const
    {
        LocalAssemblyResult result;
        if (!model_) {
            result.status = CondensationStatus::missing_model;
            return result;
        }

        state_ops_.sync();

        PetscInt n_local = 0;
        VecGetLocalSize(model_->displacement(), &n_local);
        if (n_local <= 0) {
            result.status = CondensationStatus::assembly_failed;
            return result;
        }

        std::vector<Eigen::Triplet<double>> triplets;
        Vec u_local = model_->displacement();

        for (auto& elem : model_->elements()) {
            auto u_e = elem.gather(u_local);
            auto K_e = elem.K_T(u_e);
            const auto& dofs = elem.dofs();

            if (u_e.size() == 0 || K_e.rows() == 0 || K_e.cols() == 0) {
                result.status = CondensationStatus::missing_tangent;
                return result;
            }
            if (dofs.empty()
                || K_e.rows() != static_cast<Eigen::Index>(dofs.size())
                || K_e.cols() != static_cast<Eigen::Index>(dofs.size()))
            {
                result.status =
                    CondensationStatus::size_mismatch;
                return result;
            }

            for (Eigen::Index i = 0; i < K_e.rows(); ++i) {
                const auto row = static_cast<Eigen::Index>(
                    dofs[static_cast<std::size_t>(i)]);
                if (row < 0 || row >= static_cast<Eigen::Index>(n_local)) {
                    result.status = CondensationStatus::bad_index;
                    return result;
                }
                for (Eigen::Index j = 0; j < K_e.cols(); ++j) {
                    const auto col = static_cast<Eigen::Index>(
                        dofs[static_cast<std::size_t>(j)]);
                    if (col < 0 || col >= static_cast<Eigen::Index>(n_local)) {
                        result.status =
                            CondensationStatus::bad_index;
                        return result;
                    }
                    append_triplet_(triplets, row, col, K_e(i, j));
                }
            }
        }

        append_penalty_coupling_triplets_(triplets, n_local, u_local);

        sparse_type tangent(n_local, n_local);
        tangent.setFromTriplets(
            triplets.begin(), triplets.end(), std::plus<double>{});
        tangent.makeCompressed();
        result.tangent = std::move(tangent);
        result.status = CondensationStatus::success;
        return result;
    }

    /// Symmetrizes the tangent of `diagnostics` and applies the configured correction.
    ///
    /// Records asymmetry = ‖D − Dᵀ‖_F, then D ← ½(D + Dᵀ). Correction::spd_projection raises the
    /// eigenvalues of D below diagonal_floor_ to it; Correction::diagonal_floor raises the
    /// diagonal entries below diagonal_floor_ to it; any other value leaves D as it is. The floor
    /// is one number compared with eigenvalues or entries of mixed units ([F], [F·L²]), so its
    /// effect depends on the unit system. regularized records whether D changed by more than
    /// 10⁻¹² in Frobenius norm.
    void finalize_tangent_(TangentReport& diagnostics) const
    {
        diagnostics.asymmetry =
            (diagnostics.tangent - diagnostics.tangent.transpose()).norm();

        diagnostics.tangent = symmetric_part(diagnostics.tangent);

        const auto tangent_before_regularization = diagnostics.tangent;

        if (regularization_policy_ == Correction::spd_projection) {
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> eig{
                diagnostics.tangent};
            if (eig.info() == Eigen::Success) {
                auto evals = eig.eigenvalues();
                for (int i = 0; i < evals.size(); ++i) {
                    evals[i] = std::max(evals[i], diagonal_floor_);
                }
                diagnostics.tangent =
                    eig.eigenvectors() * evals.asDiagonal()
                    * eig.eigenvectors().transpose();
            }
        } else if (regularization_policy_
                   == Correction::diagonal_floor)
        {
            for (int j = 0; j < 6; ++j) {
                if (diagnostics.tangent(j, j) < diagonal_floor_) {
                    diagnostics.tangent(j, j) = diagonal_floor_;
                }
            }
        }

        diagnostics.regularized =
            (diagnostics.tangent - tangent_before_regularization).norm()
            > 1.0e-12;
    }

    /// Status of the condensed route for an outcome of math::apply_condensed_operator;
    /// invalid_input maps to assembly_failed.
    [[nodiscard]] static CondensationStatus
    condensed_status_from_sparse_schur_(
        math::SchurStatus status)
    {
        switch (status) {
            case math::SchurStatus::success:
                return CondensationStatus::success;
            case math::SchurStatus::factor_failed:
                return CondensationStatus::factor_failed;
            case math::SchurStatus::solve_failed:
                return CondensationStatus::solve_failed;
            case math::SchurStatus::large_residual:
                return CondensationStatus::large_residual;
            case math::SchurStatus::invalid_input:
                return CondensationStatus::assembly_failed;
        }
        return CondensationStatus::assembly_failed;
    }

    /// Condensed route: D_B = L Tᵀ (K_cc − K_cf K_ff⁻¹ K_fc) T at the current state.
    ///
    /// Assembles K (assemble_sparse_local_tangent_), splits it into free (f) and constrained (c)
    /// blocks, builds T (build_max_face_transfer_) and forms S T = K_cc T − K_cf K_ff⁻¹ K_fc T by
    /// a sparse LU solve with K_ff (math::apply_condensed_operator, relative residual tolerance
    /// 10⁻⁸) [GolubVanLoan2013_MatrixComputations]; without free DOFs S T = K_cc T. The factor
    /// L turns the stiffness with respect to q into the derivative with respect to e_B = q / L
    /// [Kouznetsova2001_MicroMacroHeterogeneous]. A column is valid when its transfer column
    /// has norm above 10⁻¹⁴ and the tangent column is finite. The tangent is then finalized
    /// (finalize_tangent_).
    ///
    /// \return the report on success; otherwise the status (missing_model, the assembly
    ///         statuses, no_constraints, zero_transfer or the outcome of the K_ff solve)
    [[nodiscard]] CondensedAttemptResult
    compute_linearized_condensed_tangent_() const
    {
        CondensedAttemptResult attempt;
        if (!model_ || !sub_ || !displacement_) {
            attempt.status = CondensationStatus::missing_model;
            return attempt;
        }

        auto assembly = assemble_sparse_local_tangent_();
        attempt.status = assembly.status;
        if (!assembly.tangent) {
            return attempt;
        }

        const auto partition = build_constraint_partition_();
        if (partition.constrained_dofs.empty()) {
            attempt.status = CondensationStatus::no_constraints;
            return attempt;
        }

        const Eigen::MatrixXd transfer = build_max_face_transfer_(partition);
        if (transfer.rows() == 0 || transfer.norm() == 0.0) {
            attempt.status = CondensationStatus::zero_transfer;
            return attempt;
        }

        Eigen::MatrixXd k_cc_times_t = Eigen::MatrixXd::Zero(
            static_cast<Eigen::Index>(partition.constrained_dofs.size()), 6);
        Eigen::MatrixXd k_fc_times_t = Eigen::MatrixXd::Zero(
            static_cast<Eigen::Index>(partition.free_dofs.size()), 6);
        std::vector<Eigen::Triplet<double>> ff_triplets;
        std::vector<Eigen::Triplet<double>> cf_triplets;

        for (Eigen::Index outer = 0; outer < assembly.tangent->outerSize(); ++outer) {
            for (typename sparse_type::InnerIterator it(*assembly.tangent, outer);
                 it; ++it)
            {
                const auto row = it.row();
                const auto col = it.col();
                const double value = it.value();

                const int row_free =
                    partition.local_to_free[static_cast<std::size_t>(row)];
                const int row_constrained =
                    partition.local_to_constrained[static_cast<std::size_t>(row)];
                const int col_free =
                    partition.local_to_free[static_cast<std::size_t>(col)];
                const int col_constrained =
                    partition.local_to_constrained[static_cast<std::size_t>(col)];

                if (row_free >= 0 && col_free >= 0) {
                    append_triplet_(ff_triplets, row_free, col_free, value);
                }

                if (col_constrained >= 0) {
                    if (row_free >= 0) {
                        k_fc_times_t.row(row_free).noalias() +=
                            value * transfer.row(col_constrained);
                    } else if (row_constrained >= 0) {
                        k_cc_times_t.row(row_constrained).noalias() +=
                            value * transfer.row(col_constrained);
                    }
                }

                if (row_constrained >= 0 && col_free >= 0) {
                    append_triplet_(cf_triplets, row_constrained, col_free, value);
                }
            }
        }

        Eigen::MatrixXd condensed_boundary = k_cc_times_t;
        if (!partition.free_dofs.empty()) {
            sparse_type K_ff(
                static_cast<Eigen::Index>(partition.free_dofs.size()),
                static_cast<Eigen::Index>(partition.free_dofs.size()));
            K_ff.setFromTriplets(
                ff_triplets.begin(), ff_triplets.end(), std::plus<double>{});
            K_ff.makeCompressed();
            sparse_type K_cf(
                static_cast<Eigen::Index>(partition.constrained_dofs.size()),
                static_cast<Eigen::Index>(partition.free_dofs.size()));
            K_cf.setFromTriplets(
                cf_triplets.begin(), cf_triplets.end(), std::plus<double>{});
            K_cf.makeCompressed();

            const auto condensed =
                math::apply_condensed_operator(
                    K_ff,
                    K_cf,
                    k_fc_times_t,
                    k_cc_times_t,
                    1.0e-8,
                    condensed_workspace_);
            attempt.solve_residual = condensed.solve_residual;
            if (condensed.status != math::SchurStatus::success) {
                attempt.status =
                    condensed_status_from_sparse_schur_(condensed.status);
                return attempt;
            }

            condensed_boundary = std::move(condensed.S_T);
            attempt.solve_residual = condensed.solve_residual;
            attempt.diagnostics.emplace();
            attempt.diagnostics->condensed_pattern_reused =
                condensed.pattern_reused;
            attempt.diagnostics->condensed_symbolic_factorizations =
                condensed.num_symbolic;
        }

        TangentReport diagnostics;
        if (attempt.diagnostics) {
            diagnostics.condensed_pattern_reused =
                attempt.diagnostics->condensed_pattern_reused;
            diagnostics.condensed_symbolic_factorizations =
                attempt.diagnostics->condensed_symbolic_factorizations;
        } else if (condensed_workspace_) {
            diagnostics.condensed_symbolic_factorizations =
                condensed_workspace_->num_symbolic();
        }
        diagnostics.scheme =
            TangentScheme::condensed;
        diagnostics.mode = tangent_mode_;
        diagnostics.validation_norm = tangent_validation_norm_;
        diagnostics.validation_max_column_tolerance =
            tangent_validation_max_column_tolerance_;
        diagnostics.condensed_status = CondensationStatus::success;
        diagnostics.condensed_solve_residual = attempt.solve_residual;
        // Tᵀ S T is the stiffness with respect to the face DOFs q (unit displacement and unit
        // rotation). The section tangent is the derivative with respect to the generalized
        // strain e = q / L, as in the finite-difference route, which perturbs q by h L and
        // divides by h. Without the factor L the two routes agree only for a unit span.
        const double beam_length =
            sub_ ? characteristic_length_(sub_->face_a, sub_->face_b) : 1.0;
        diagnostics.tangent =
            beam_length * (transfer.transpose() * condensed_boundary);

        for (int j = 0; j < 6; ++j) {
            const bool column_nontrivial =
                transfer.col(j).norm() > 1.0e-14
                && diagnostics.tangent.col(j).allFinite();
            diagnostics.column_valid[static_cast<std::size_t>(j)] =
                column_nontrivial;
            diagnostics.column_central[static_cast<std::size_t>(j)] =
                column_nontrivial;
        }

        finalize_tangent_(diagnostics);
        attempt.status = CondensationStatus::success;
        attempt.diagnostics = diagnostics;
        return attempt;
    }

    /// Finite-difference route: D_B by perturbed solves of the block.
    ///
    /// Reads the base resultants s_0, saves the solution and the imposed values, and for each
    /// face-B DOF j moves face B by +h_j L and by −h_j L (h_j of adaptive_generalized_step_),
    /// with face A fixed. Each perturbed state is solved by the nonlinear solver from the base
    /// solution; a converged solve gives s_± = resultants(), and every solve is followed by
    /// restore_tangent_baseline_state_(). Column j is
    ///
    ///     (s_+ − s_−) / (2 h_j)   when both solves converge (central),
    ///     (s_+ − s_0) / h_j       or   (s_0 − s_−) / h_j   when only one does,
    ///
    /// and stays zero and invalid when neither does; each failed solve counts in num_failed.
    /// The faces, the solution and the imposed values of the base state are written back at
    /// the end, and the tangent is finalized (finalize_tangent_).
    ///
    /// \param h_pert  base step [-] (adaptive_generalized_step_)
    /// \return the report; a zero tangent with every column invalid and status missing_model
    ///         when the model, the domain, a vector or the solver is missing
    [[nodiscard]] TangentReport
    compute_adaptive_fd_tangent_(double h_pert) const
    {
        TangentReport diagnostics;
        diagnostics.scheme =
            TangentScheme::adaptive_fd;
        diagnostics.mode = tangent_mode_;
        diagnostics.validation_norm = tangent_validation_norm_;

        if (!model_ || !sub_ || !displacement_ || !displacement_work_
            || !imposed_work_ || !snes_)
        {
            diagnostics.condensed_status =
                CondensationStatus::missing_model;
            return diagnostics;
        }

        const Eigen::Vector<double, 6> s0_vec = resultants();

        VecCopy(displacement_, displacement_work_);
        VecCopy(model_->prescribed(), imposed_work_);

        const SectionKinematics kin_A_orig = sub_->face_a;
        const SectionKinematics kin_B_orig = sub_->face_b;
        const double beam_length = characteristic_length_(kin_A_orig, kin_B_orig);
        const Eigen::Vector<double, 6> reference_dofs =
            relative_generalized_dofs_(kin_A_orig, kin_B_orig);

        for (int j = 0; j < 6; ++j) {
            const double h_j =
                adaptive_generalized_step_(j, reference_dofs, beam_length, h_pert);
            const double delta_q = h_j * beam_length;
            diagnostics.perturbation_sizes[static_cast<std::size_t>(j)] = h_j;

            bool plus_ok = false;
            bool minus_ok = false;
            Eigen::Vector<double, 6> s_plus = Eigen::Vector<double, 6>::Zero();
            Eigen::Vector<double, 6> s_minus = Eigen::Vector<double, 6>::Zero();

            for (int sign : {+1, -1}) {
                SectionKinematics kin_B_p = kin_B_orig;
                apply_generalized_perturbation_(
                    kin_B_p, j, static_cast<double>(sign) * delta_q);

                bc_applicator_.update_kinematics(kin_A_orig, kin_B_p);
                bc_applicator_.write_values();

                FALL_N_PETSC_CHECK(SNESSolve(snes_, nullptr, displacement_));

                SNESConvergedReason reason;
                FALL_N_PETSC_CHECK(SNESGetConvergedReason(snes_, &reason));

                if (reason > 0) {
                    if (sign > 0) {
                        s_plus = resultants();
                        plus_ok = true;
                    } else {
                        s_minus = resultants();
                        minus_ok = true;
                    }
                } else {
                    ++diagnostics.num_failed;
                }

                restore_tangent_baseline_state_();
            }

            if (plus_ok && minus_ok) {
                diagnostics.tangent.col(j) = (s_plus - s_minus) / (2.0 * h_j);
                diagnostics.column_valid[static_cast<std::size_t>(j)] = true;
                diagnostics.column_central[static_cast<std::size_t>(j)] = true;
            } else if (plus_ok) {
                diagnostics.tangent.col(j) = (s_plus - s0_vec) / h_j;
                diagnostics.column_valid[static_cast<std::size_t>(j)] = true;
            } else if (minus_ok) {
                diagnostics.tangent.col(j) = (s0_vec - s_minus) / h_j;
                diagnostics.column_valid[static_cast<std::size_t>(j)] = true;
            }
        }

        bc_applicator_.update_kinematics(kin_A_orig, kin_B_orig);
        VecCopy(displacement_work_, displacement_);
        bc_applicator_.write_values();
        state_ops_.sync();

        finalize_tangent_(diagnostics);
        return diagnostics;
    }

    /// Whether a finite-difference report can serve as the reference of the check: every
    /// column valid and central and the tangent finite.
    [[nodiscard]] static bool fd_validation_reference_available_(
        const TangentReport& diagnostics)
    {
        const bool all_columns_valid = std::all_of(
            diagnostics.column_valid.begin(),
            diagnostics.column_valid.end(),
            [](bool valid) { return valid; });
        const bool all_columns_central = std::all_of(
            diagnostics.column_central.begin(),
            diagnostics.column_central.end(),
            [](bool central) { return central; });
        return diagnostics.scheme
                   == TangentScheme::adaptive_fd
            && all_columns_valid
            && all_columns_central
            && diagnostics.tangent.allFinite();
    }

    /// TangentMode::checked: condensed tangent checked against the finite-difference tangent.
    ///
    /// If the condensed route fails, returns the finite-difference report with the failure
    /// status and the check left not_requested. Otherwise measures the weighted gaps between
    /// the two tangents (measure_gap with the weights of validation_scales_()) and returns the
    /// condensed report with CheckStatus::no_reference when the finite-difference tangent is
    /// not a full central reference, CheckStatus::accepted when the relative gap and the largest
    /// column gap are within their tolerances, and CheckStatus::no_reference again when the
    /// resultants after the perturbed solves differ from the base ones by more than 10⁻¹⁰
    /// (relative_vector_gap_). In the remaining case it returns the finite-difference report
    /// with CheckStatus::rejected, condensed_status rejected and the gaps of the check.
    ///
    /// \param h_pert  base step of the finite-difference route [-]
    /// \return the report chosen by the check
    [[nodiscard]] TangentReport
    compute_validated_condensed_tangent_(double h_pert) const
    {
        const SectionKinematics kin_A_orig =
            sub_ ? sub_->face_a : SectionKinematics{};
        const SectionKinematics kin_B_orig =
            sub_ ? sub_->face_b : SectionKinematics{};
        const double beam_length = characteristic_length_(kin_A_orig, kin_B_orig);
        const Eigen::Vector<double, 6> reference_generalized_state =
            relative_generalized_dofs_(kin_A_orig, kin_B_orig)
            / std::max(beam_length, std::numeric_limits<double>::epsilon());
        const Eigen::Vector<double, 6> base_forces =
            resultants();

        const auto condensed = compute_linearized_condensed_tangent_();
        if (!condensed.diagnostics) {
            auto diagnostics = compute_adaptive_fd_tangent_(h_pert);
            diagnostics.condensed_status = condensed.status;
            diagnostics.condensed_solve_residual = condensed.solve_residual;
            diagnostics.validation_relative_tolerance =
                tangent_validation_relative_tolerance_;
            diagnostics.validation_max_column_tolerance =
                tangent_validation_max_column_tolerance_;
            diagnostics.validation_norm = tangent_validation_norm_;
            const auto scales =
                validation_scales_(
                    reference_generalized_state, base_forces);
            diagnostics.validation_row_scales = scales.row;
            diagnostics.validation_column_scales = scales.column;
            return diagnostics;
        }

        TangentReport accepted = *condensed.diagnostics;
        accepted.validation_relative_tolerance =
            tangent_validation_relative_tolerance_;
        accepted.validation_max_column_tolerance =
            tangent_validation_max_column_tolerance_;
        accepted.validation_norm = tangent_validation_norm_;

        const auto scales = validation_scales_(
            reference_generalized_state, base_forces);
        accepted.validation_row_scales = scales.row;
        accepted.validation_column_scales = scales.column;

        const auto fd_reference = compute_adaptive_fd_tangent_(h_pert);
        const auto metrics = measure_gap(
            accepted.tangent,
            fd_reference.tangent,
            scales);
        accepted.validation_column_gaps = metrics.column_gaps;
        accepted.validation_relative_gap = metrics.gap;
        accepted.validation_max_column_gap = metrics.max_gap;

        if (!fd_validation_reference_available_(fd_reference)) {
            accepted.validation_status =
                CheckStatus::no_reference;
            return accepted;
        }

        const bool accepted_by_tolerance =
            accepted.validation_relative_gap
                <= tangent_validation_relative_tolerance_
            && accepted.validation_max_column_gap
                <= tangent_validation_max_column_tolerance_;
        if (accepted_by_tolerance) {
            accepted.validation_status = CheckStatus::accepted;
            return accepted;
        }

        const Eigen::Vector<double, 6> restored_forces =
            resultants();
        if (relative_vector_gap_(base_forces, restored_forces) > 1.0e-10) {
            accepted.validation_status =
                CheckStatus::no_reference;
            return accepted;
        }

        auto rejected = fd_reference;
        rejected.mode = tangent_mode_;
        rejected.condensed_status = CondensationStatus::rejected;
        rejected.condensed_solve_residual = condensed.solve_residual;
        rejected.condensed_pattern_reused =
            accepted.condensed_pattern_reused;
        rejected.condensed_symbolic_factorizations =
            accepted.condensed_symbolic_factorizations;
        rejected.validation_status = CheckStatus::rejected;
        rejected.validation_relative_tolerance =
            tangent_validation_relative_tolerance_;
        rejected.validation_max_column_tolerance =
            tangent_validation_max_column_tolerance_;
        rejected.validation_norm = tangent_validation_norm_;
        rejected.validation_relative_gap = accepted.validation_relative_gap;
        rejected.validation_max_column_gap =
            accepted.validation_max_column_gap;
        rejected.validation_column_gaps = accepted.validation_column_gaps;
        rejected.validation_row_scales = accepted.validation_row_scales;
        rejected.validation_column_scales =
            accepted.validation_column_scales;
        return rejected;
    }

public:
    /// Empty homogenizer: resultants() returns zero and response() reports not_ready.
    ReactionHomogenizer() = default;

    /// Homogenizer of one block in its current state.
    ///
    /// \param model                                    assembled local model (not owned)
    /// \param sub                                      local domain with the face data (not
    ///                                                 owned); its faces are moved and restored
    ///                                                 by the finite-difference route
    /// \param displacement                             solution vector of the block's solver
    ///                                                 (PETSc handle, not owned)
    /// \param displacement_work                        scratch vector of the same layout (not
    ///                                                 owned, overwritten)
    /// \param imposed_work                             scratch vector of the imposed-value layout
    ///                                                 (not owned, overwritten)
    /// \param snes                                     nonlinear solver of the block (not owned)
    /// \param regularization_policy                    correction of every tangent
    /// \param diagonal_floor                           floor of the correction, in the units of
    ///                                                 the tangent entries
    /// \param tangent_mode                             route of the tangent
    /// \param tangent_validation_relative_tolerance    largest accepted relative gap [-]
    /// \param tangent_validation_max_column_tolerance  largest accepted column gap [-]
    /// \param tangent_validation_norm                  norm of the check
    /// \param section_width                            section width for the gap weights [L];
    ///                                                 0 uses the grid width
    /// \param section_height                           section height for the gap weights [L];
    ///                                                 0 uses the grid height
    /// \param penalty_couplings                        rebar–host ties (not owned, may be null)
    /// \param alpha_penalty                            penalty stiffness α of the ties [F/L]
    /// \param penalty_coupling_law                     bond law of the ties
    /// \param bc_applicator                            writer of the face motions (copied)
    /// \param state_ops                                revert and synchronization (copied)
    /// \param condensed_workspace                      workspace of the K_ff factorization (not
    ///                                                 owned, may be null)
    ReactionHomogenizer(
        ModelT* model,
        SubModelT* sub,
        Vec displacement,
        Vec displacement_work,
        Vec imposed_work,
        SNES snes,
        Correction regularization_policy,
        double diagonal_floor,
        TangentMode tangent_mode,
        double tangent_validation_relative_tolerance,
        double tangent_validation_max_column_tolerance,
        Norm tangent_validation_norm,
        double section_width,
        double section_height,
        const std::vector<rc::Tie>* penalty_couplings,
        double alpha_penalty,
        rc::BondSlip penalty_coupling_law,
        FaceWriter<ModelT, SubModelT> bc_applicator,
        StateOps<ModelT> state_ops,
        math::SchurWorkspace<sparse_type>*
            condensed_workspace) noexcept
        : model_{model}
        , sub_{sub}
        , displacement_{displacement}
        , displacement_work_{displacement_work}
        , imposed_work_{imposed_work}
        , snes_{snes}
        , regularization_policy_{regularization_policy}
        , diagonal_floor_{diagonal_floor}
        , tangent_mode_{tangent_mode}
        , tangent_validation_relative_tolerance_{
              tangent_validation_relative_tolerance}
        , tangent_validation_max_column_tolerance_{
              tangent_validation_max_column_tolerance}
        , tangent_validation_norm_{tangent_validation_norm}
        , section_width_{section_width}
        , section_height_{section_height}
        , penalty_couplings_{penalty_couplings}
        , alpha_penalty_{alpha_penalty}
        , penalty_coupling_law_{penalty_coupling_law}
        , bc_applicator_{bc_applicator}
        , state_ops_{state_ops}
        , condensed_workspace_{condensed_workspace}
    {}

    /// Section resultants of face B from the internal forces of the block.
    ///
    /// With the total displacement u = solution + imposed values, f = Σ_e f_int,e(u) and the
    /// face-B nodes n of the imposed list:
    ///
    ///     F = Σ_n f_n,      M = Σ_n (X_n − c_B) × f_n,
    ///
    /// with X_n the reference coordinates and c_B the reference centroid of face B (small-
    /// displacement lever arms). With F' = R F and M' = R M in the face frame,
    /// s_B = [F'_x, M'_y, M'_z, F'_y, F'_z, M'_x]. The forces of the rebar–host ties are not
    /// added. Return codes of the PETSc calls are not checked here.
    ///
    /// \return s_B = [N, M_y, M_z, V_y, V_z, M_x] ([F], [F·L]); zero when the model, the domain or
    ///         the solution vector is missing
    [[nodiscard]] Eigen::Vector<double, 6> resultants() const
    {
        if (!model_ || !sub_ || !displacement_) {
            return Eigen::Vector<double, 6>::Zero();
        }

        DM dm = model_->dm();

        Vec u_loc;
        DMGetLocalVector(dm, &u_loc);
        VecSet(u_loc, 0.0);
        DMGlobalToLocal(dm, displacement_, INSERT_VALUES, u_loc);
        VecAXPY(u_loc, 1.0, model_->prescribed());

        Vec f_loc;
        DMGetLocalVector(dm, &f_loc);
        VecSet(f_loc, 0.0);
        for (auto& elem : model_->elements()) {
            elem.add_internal_force(u_loc, f_loc);
        }

        DMRestoreLocalVector(dm, &u_loc);

        PetscSection sec;
        DMGetLocalSection(dm, &sec);

        const Eigen::Matrix3d& rotation = sub_->face_b.R;
        const Eigen::Vector3d& centroid = sub_->face_b.centroid;

        Eigen::Vector3d F_sum = Eigen::Vector3d::Zero();
        Eigen::Vector3d M_sum = Eigen::Vector3d::Zero();

        const PetscScalar* f_arr;
        VecGetArrayRead(f_loc, &f_arr);

        for (const auto& [nid, ignored_u] : sub_->bc_b) {
            (void)ignored_u;
            const PetscInt plex_pt = sub_->domain.node(nid).plex_id.value();
            PetscInt off;
            PetscSectionGetOffset(sec, plex_pt, &off);

            const Eigen::Vector3d f_g{f_arr[off], f_arr[off + 1], f_arr[off + 2]};

            const auto& nd = sub_->domain.node(nid);
            const Eigen::Vector3d pos{nd.coord(0), nd.coord(1), nd.coord(2)};
            const Eigen::Vector3d r = pos - centroid;

            F_sum += f_g;
            M_sum += r.cross(f_g);
        }

        VecRestoreArrayRead(f_loc, &f_arr);
        DMRestoreLocalVector(dm, &f_loc);

        const Eigen::Vector3d F_local = rotation * F_sum;
        const Eigen::Vector3d M_local = rotation * M_sum;

        Eigen::Vector<double, 6> section_forces;
        section_forces << F_local[0], M_local[1], M_local[2],
            F_local[1], F_local[2], M_local[0];
        return section_forces;
    }

    /// Section tangent D_B by the route of the tangent mode.
    ///
    /// TangentMode::fd_only: the finite-difference route, with condensed_status forced_fd.
    /// TangentMode::checked: compute_validated_condensed_tangent_. TangentMode::condensed: the
    /// condensed route, or the finite-difference route with the failure status of the
    /// condensed one when it fails.
    ///
    /// \param h_pert  base step of the finite-difference route [-]
    /// \return the report of the route used
    [[nodiscard]] TangentReport compute_tangent(double h_pert) const
    {
        if (tangent_mode_
            == TangentMode::fd_only)
        {
            auto diagnostics = compute_adaptive_fd_tangent_(h_pert);
            diagnostics.condensed_status =
                CondensationStatus::forced_fd;
            return diagnostics;
        }

        if (tangent_mode_
            == TangentMode::
                checked)
        {
            return compute_validated_condensed_tangent_(h_pert);
        }

        const auto condensed = compute_linearized_condensed_tangent_();
        if (condensed.diagnostics) {
            return *condensed.diagnostics;
        }

        auto diagnostics = compute_adaptive_fd_tangent_(h_pert);
        diagnostics.condensed_status = condensed.status;
        diagnostics.condensed_solve_residual = condensed.solve_residual;
        diagnostics.validation_relative_tolerance =
            tangent_validation_relative_tolerance_;
        diagnostics.validation_max_column_tolerance =
            tangent_validation_max_column_tolerance_;
        return diagnostics;
    }

    /// Section tangent D_B of compute_tangent() without its diagnostics.
    ///
    /// \param h_pert  base step of the finite-difference route [-]
    /// \return D_B ([F], [F·L], [F·L²])
    [[nodiscard]] Eigen::Matrix<double, 6, 6>
    compute_homogenized_tangent(double h_pert = 1.0e-6) const
    {
        return compute_tangent(h_pert).tangent;
    }

    /// Section resultants s_B; the same as resultants().
    [[nodiscard]] Eigen::Vector<double, 6> compute_homogenized_forces() const
    {
        return resultants();
    }

    /// Section response of the block: s_B, D_B and the diagnostics of the tangent.
    ///
    /// Reads the resultants before the tangent. consistent is true when every column is valid,
    /// the correction changed nothing and the tangent is condensed or fully central. status is
    /// not_ready without model, domain or solution vector; solve_failed when the tangent and the
    /// forces are both exactly zero; invalid_operator when a column is invalid; degraded when
    /// the check had no reference; ok for a condensed tangent that the correction did not
    /// change; degraded otherwise. strain_ref and the spectral diagnostics are not set.
    ///
    /// \param h_pert  base step of the finite-difference route [-]
    /// \return the response with homogenization reaction
    [[nodiscard]] SectionResponse
    response(double h_pert = 1.0e-6) const
    {
        SectionResponse response;
        response.homogenization = Homogenization::reaction;
        response.correction = regularization_policy_;
        response.diagonal_floor = diagonal_floor_;

        if (!model_ || !sub_ || !displacement_) {
            response.status = ResponseStatus::not_ready;
            return response;
        }

        response.forces = compute_homogenized_forces();
        const auto diagnostics = compute_tangent(h_pert);
        response.tangent = diagnostics.tangent;
        response.asymmetry =
            diagnostics.asymmetry;
        response.regularized = diagnostics.regularized;
        response.scheme = diagnostics.scheme;
        response.requested = diagnostics.mode;
        response.condensed_tangent_status = diagnostics.condensed_status;
        response.condensed_solve_residual =
            diagnostics.condensed_solve_residual;
        response.condensed_pattern_reused =
            diagnostics.condensed_pattern_reused;
        response.condensed_symbolic_factorizations =
            diagnostics.condensed_symbolic_factorizations;
        response.tangent_validation_status =
            diagnostics.validation_status;
        response.tangent_validation_norm =
            diagnostics.validation_norm;
        response.tangent_validation_relative_tolerance =
            diagnostics.validation_relative_tolerance;
        response.tangent_validation_max_column_tolerance =
            diagnostics.validation_max_column_tolerance;
        response.tangent_validation_relative_gap =
            diagnostics.validation_relative_gap;
        response.tangent_validation_max_column_gap =
            diagnostics.validation_max_column_gap;
        response.tangent_validation_column_gaps =
            diagnostics.validation_column_gaps;
        response.tangent_validation_row_scales =
            diagnostics.validation_row_scales;
        response.tangent_validation_column_scales =
            diagnostics.validation_column_scales;
        response.perturbation_sizes = diagnostics.perturbation_sizes;
        response.tangent_column_valid = diagnostics.column_valid;
        response.tangent_column_central = diagnostics.column_central;
        response.failed_perturbations = diagnostics.num_failed;

        const bool all_columns_valid = std::all_of(
            diagnostics.column_valid.begin(),
            diagnostics.column_valid.end(),
            [](bool valid) { return valid; });
        const bool all_columns_central = std::all_of(
            diagnostics.column_central.begin(),
            diagnostics.column_central.end(),
            [](bool central) { return central; });

        response.consistent =
            all_columns_valid
            && !diagnostics.regularized
            && (diagnostics.scheme
                    == TangentScheme::condensed
                || all_columns_central);

        if (response.tangent.norm() == 0.0 && response.forces.norm() == 0.0) {
            response.status = ResponseStatus::solve_failed;
        } else if (!all_columns_valid) {
            response.status = ResponseStatus::invalid_operator;
        } else if (diagnostics.validation_status
                       == CheckStatus::no_reference)
        {
            response.status = ResponseStatus::degraded;
        } else if (diagnostics.scheme
                       == TangentScheme::condensed
                   && !diagnostics.regularized)
        {
            response.status = ResponseStatus::ok;
        } else {
            response.status = ResponseStatus::degraded;
        }

        return response;
    }
};

}  // namespace fall_n::fe2::detail
