#ifndef FALL_N_SRC_RECONSTRUCTION_NONLINEAR_SUB_MODEL_EVOLVER_HH
#define FALL_N_SRC_RECONSTRUCTION_NONLINEAR_SUB_MODEL_EVOLVER_HH

/// \file
/// fe2::ContinuumLocal, the persistent continuum local model of FE² [FeyelChaboche2000_FE2]: a 3D
/// reinforced-concrete block (Ko–Bathe concrete [Ko-Bathe2026_NewConcreteMaterialModel], embedded
/// Menegotto–Pinto bars [MenegottoPinto1973_SteelHysteresis]) driven by the section kinematics of
/// a macro beam, with its nonlinear solve, checkpoint and homogenized section forces and tangent D.
/// fe2::LocalEngine selects the driver [Levenberg1944_LeastSquares] [Marquardt1963_Algorithm].

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include <fall_n/fe2/Coordinator.hh>
#include <fall_n/fe2/SectionResponse.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/rc/BondSlip.hh>
#include <fall_n/solve/RegularizedNewton.hh>
#include <fall_n/solve/EnergyMinimizer.hh>
#include <fall_n/petsc/DMLocalVector.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/util/Log.hh>

#include <fall_n/mat/ConstitutiveSpace.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/FieldSnapshot.hh>
#include <fall_n/rc/detail/LocalMaterialFactory.hh>
#include <fall_n/rc/detail/LocalMaterialDefaults.hh>

#include <fall_n/fe2/detail/ReactionHomogenizer.hh>
#include <fall_n/fe2/detail/average.hh>
#include <fall_n/fe2/detail/FaceWriter.hh>
#include <fall_n/mat/CrackRecord.hh>
#include <fall_n/fe2/detail/cracks.hh>
#include <fall_n/fe2/LocalModel.hh>
#include <fall_n/fe2/VtkReport.hh>
#include <fall_n/fe2/detail/VtkWriter.hh>
#include <fall_n/fe2/detail/StateOps.hh>
#include <fall_n/solve/ArcLength.hh>

#include <fall_n/Model.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/kin.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/Truss.hh>
#include <fall_n/Element.hh>
#include <fall_n/elem/detail/ElementPolicy.hh>

#include <fall_n/io/vtk/ModelExporter.hh>
#include <fall_n/io/vtk/PvdWriter.hh>


namespace fall_n::fe2 {


/// Nonlinear driver of each sub-increment of the local solve of ContinuumLocal.
///
/// Both drivers solve the same residual R(u) = f_int(u) + f_tie(u) − f_ext, bar ties included,
/// to the tolerances of ContinuumLocal::set_snes_params. Acceptance, commit and rollback stay in
/// ContinuumLocal and do not depend on the driver. The finite-difference columns of the section
/// tangent are always solved with the SNES driver.
enum class LocalEngine {
    /// Newton by PETSc SNES with an L2 line search and a direct LU solve (the default).
    snes,
    /// Regularized Newton (Levenberg–Marquardt) with a secant predictor and an energy line search
    /// [Levenberg1944_LeastSquares] [Marquardt1963_Algorithm]; it selects the local branch by
    /// energy descent where the fixed-crack law admits several equilibria.
    regularized
};

/// Persistent 3D reinforced-concrete local model of FE², driven by two macro beam sections.
///
/// The block is the LocalDomain it references: hexahedral cells of concrete and, when the domain
/// has rebar, embedded 2- or 3-node truss bars. The first solve_step builds the model, its
/// materials and the PETSc solver; they then persist for the life of the object, so the Ko–Bathe
/// crack, plastic and damage history accumulates across macro steps
/// [Ko-Bathe2026_NewConcreteMaterialModel] and every solve starts from the last solution instead
/// of from zero. In each macro step the caller drives the end faces (drive or drive_profile),
/// calls solve_step once per staggered iteration, reads response(), and calls finish_step once
/// the macro step is accepted.
///
/// Boundary conditions. face_a, at z_min, and face_b, at z_max, carry full Dirichlet values: every
/// node of a face, bar end nodes included, takes the plane-section displacement of its
/// SectionKinematics (boundary_values). The interior is free unless the layers mode
/// (set_interior_kinematics) also clamps every element level to the macro section sampled there;
/// that removes the free interior modes where the fixed-crack law admits several equilibria and
/// makes D stiffer, because condensation and perturbations keep those planes at their values.
///
/// Rebar. Each interior bar node b is tied to its host cell by a penalty tie with the gap
/// g = u_b − Σ_a N_a u_a per Cartesian component and the force f(g) of rc::BondSlip, a linear
/// α g by default. The local residual is R(u) = f_int(u) + f_tie(u) − f_ext with f_ext = 0 and u
/// the free solution plus the imposed values.
///
/// Response. s = [N, M_y, M_z, V_y, V_z, M_t] are the face_b reactions in the beam frame and D =
/// ∂s/∂e their tangent with respect to the chord measures e = q/L of the block
/// (compute_homogenized_tangent states how D is formed).
///
/// Units. The defaults assume lengths in m and stresses in MPa, so forces are in MN: f'c and the
/// Ko–Bathe fits take MPa and band_length_mm converts the grid size to mm. With the default
/// factory the concrete modulus is the Ko–Bathe initial E = 9K_e·G_e/(3K_e + G_e) of
/// mat::KoBatheParameters, with K_e and G_e fitted from f'c
/// [Ko-Bathe2026_NewConcreteMaterialModel]. This class uses neither 4700·√f'c nor 1000·f'c
/// anywhere, and its tie stiffness α is set explicitly, not derived from a concrete modulus.
///
/// The object is movable (nothrow) and not copyable; it owns its PETSc objects.
///
/// \tparam KinematicPolicyT  kinematic formulation of the concrete cells, a model of
///                           kin::Formulation (kin::SmallStrain, kin::TotalLagrangian,
///                           kin::UpdatedLagrangian or kin::detail::Corotational); not checked
///                           here, elem::Continuum uses it
template <typename KinematicPolicyT = kin::SmallStrain>
class ContinuumLocal {

    /// Material policy of the concrete cells: 3D solid, six Voigt components.
    using Policy = mat::Solid3D;
    /// Kinematic formulation of the concrete cells.
    using KinematicPolicy = KinematicPolicyT;
    /// Displacement DOFs per node.
    static constexpr std::size_t NDOF = 3;
    /// Concrete cell element type.
    using ContElem   = elem::Continuum<Policy, NDOF, KinematicPolicy>;
    /// Model of the block, holding concrete cells and truss bars in one element list.
    using MixedModel = Model<Policy, KinematicPolicy, NDOF, MultiElementPolicy>;
    /// Commit, revert and synchronization of the element states at the current solution.
    using StateOps = detail::StateOps<MixedModel>;
    /// Writer of the face (and layer) Dirichlet values into the imposed vector.
    using BoundaryConditionApplicator =
        detail::FaceWriter<MixedModel, LocalDomain>;
    /// Operator that returns s and D from the face_b reactions.
    using LocalHomogenizer =
        detail::ReactionHomogenizer<MixedModel, LocalDomain>;
    /// Sparse LU workspace of the condensation, kept across tangent evaluations.
    using CondensationWorkspace =
        math::SchurWorkspace<Eigen::SparseMatrix<double>>;
    /// Material and state checkpoint of the model.
    using ModelCheckpointT = typename MixedModel::checkpoint_type;

    /// Local domain: mesh, faces, Dirichlet lists and bar embedding (not owned; must outlive this).
    LocalDomain* sub_;
    /// f'c, concrete compressive strength [F/L²] in MPa, as given to the constructor.
    double              fc_;
    /// Beam local axes e_x, e_y, e_z in global components [-], used only for the VTK output.
    std::array<double,3> local_ex_{1,0,0}, local_ey_{0,1,0}, local_ez_{0,0,1};

    /// Rebar modulus [F/L²] stored by set_rebar_material; no member reads it.
    double rebar_E_{200000.0};
    /// Rebar yield stress [F/L²] stored by set_rebar_material; no member reads it.
    double rebar_fy_{420.0};
    /// Rebar hardening ratio [-] stored by set_rebar_material; no member reads it.
    double rebar_b_{0.01};

    /// Factory of the concrete material of every cell (owned).
    std::unique_ptr<ConcreteMaterialFactory> concrete_factory_;
    /// Factory of the steel material of every bar (owned).
    std::unique_ptr<RebarMaterialFactory>    rebar_factory_;

    /// Model of the block, built by the first solve_step (owned).
    std::unique_ptr<MixedModel> model_;
    /// True once the first solve_step has built the model, whether or not that solve converged.
    bool model_ready_{false};

    /// Context of the SNES callbacks FormResidual and FormJacobian.
    ///
    /// SNES keeps the raw pointer it received in setup_snes(). The object is a value type that
    /// std::vector and std::variant relocate, so the context sits on the heap: a move hands over
    /// the unique_ptr, the address SNES holds stays valid, and the move re-points
    /// penalty_couplings to the destination. alpha_penalty and penalty_coupling_law are copies
    /// taken by setup_snes(), so later calls of set_penalty_alpha or
    /// set_penalty_bond_slip_regularization do not reach the SNES residual and Jacobian.
    struct Context {
        MixedModel* model;  ///< model whose residual and Jacobian SNES evaluates (not owned)
        Vec         f_ext;  ///< external force vector, zero for the local model (not owned)
        /// Bar ties of the model (not owned; points to penalty_couplings_).
        const std::vector<rc::Tie>* penalty_couplings{nullptr};
        double alpha_penalty{0.0};  ///< tie stiffness α [F/L]
        rc::BondSlip penalty_coupling_law{};  ///< force law of the ties
    };
    /// Heap context handed to SNES (owned).
    std::unique_ptr<Context> ctx_{};

    /// Persistent SNES of the local solve (owned).
    SNES snes_{nullptr};
    Vec  U_{nullptr};            ///< free-DOF solution [L], kept between steps as the next guess
    Vec  R_{nullptr};            ///< residual vector of SNES [F]
    Vec  f_ext_{nullptr};        ///< external forces, zero for the local model [F]
    Mat  J_{nullptr};            ///< SNES Jacobian matrix, the local K_T [F/L]
    /// Copy of U_ taken before a full-step attempt or a finite-difference tangent [L].
    Vec  U_work_{nullptr};
    /// Copy of the imposed vector taken before a full-step attempt or a finite-difference
    /// tangent [L].
    Vec  imp_work_{nullptr};
    /// Copy of U_ at the last accepted sub-step of solve_ramp_adaptive_ [L]; allocated once.
    Vec  U_checkpoint_{nullptr};
    /// Copy of the imposed vector at the last accepted sub-step of solve_ramp_adaptive_ [L].
    Vec  imp_checkpoint_{nullptr};

    /// Writer of the mesh, point and crack VTK files.
    detail::VtkWriter output_writer_{};
    /// finish_step writes VTK every vtk_interval_ calls; a value ≤ 0 writes none.
    int          vtk_interval_;
    /// Number of finish_step calls so far.
    int          step_count_{0};
    /// True commits the material after a converged full step; false only synchronizes it.
    bool         auto_commit_{true};
    /// True logs one line per full-step solve (util::Level::info).
    bool         trace_solves_{false};

    /// Crack records of the last detailed collection (finish_step with VTK, or write_vtk).
    std::vector<mat::CrackRecord> latest_cracks_;
    /// Crack summary of the last finish_step or write_vtk.
    mat::CrackReport latest_crack_summary_{};
    /// Crack summary after the last solve_step, converged or not.
    mat::CrackReport last_attempted_crack_summary_{};
    /// Report of the last solve_step.
    SolveReport last_solve_result_{};

    /// Number N of increments of the first ramp, the fraction 1/N of its first sub-step.
    int first_step_increments_{15};
    /// Bisections allowed in the first ramp; a value > 0 selects the adaptive first ramp.
    int first_step_bisect_{6};

    /// True solves every later step by sub-steps (is_substepping); no arc-length constraint is
    /// involved, the imposed displacement is sub-stepped and bisected.
    bool   use_arc_length_{false};
    /// Consecutive full steps that failed without any accepted sub-step.
    int    consecutive_divergences_{0};
    /// True retries a failed full step by sub-steps.
    bool   adaptive_subsequent_steps_{false};
    /// True skips the full-step attempt when adaptive_subsequent_steps_ is set.
    bool   adaptive_subsequent_skip_full_step_{false};
    /// First sub-step fraction of the next sub-stepped solve [-], in (0, 1].
    double last_good_frac_{1.0};
    /// Factor that enlarges the sub-step after an easy sub-step [-], in [1, 16].
    double adaptive_growth_factor_{2.0};
    /// A sub-step converged in at most this many iterations is easy.
    int    adaptive_easy_iteration_threshold_{8};
    /// A sub-step converged in at least this many iterations is hard.
    int    adaptive_hard_iteration_threshold_{18};
    /// Factor that shrinks the sub-step after a hard sub-step [-], in [10⁻³, 1].
    double adaptive_hard_iteration_shrink_factor_{0.5};
    /// Consecutive full-step failures that switch the sub-stepped path on for good.
    int    arc_length_threshold_{3};
    /// Accepted sub-steps allowed in one sub-stepped solve.
    int    adaptive_max_substeps_{30};
    /// Halvings of the first sub-step fraction allowed in one sub-stepped solve.
    int    adaptive_max_bisections_{10};
    /// Tail rescue attempts allowed per ramp; 0 disables the rescue.
    int    adaptive_tail_rescue_attempts_{0};
    /// Share of its span a ramp must have reached for a tail rescue [-], in [0, 1].
    double adaptive_tail_rescue_progress_threshold_{0.75};
    /// Extra sub-steps granted per rescue attempt.
    int    adaptive_tail_rescue_substep_bonus_{12};
    /// Extra halvings granted per rescue attempt.
    int    adaptive_tail_rescue_bisection_bonus_{4};
    /// First sub-step fraction of a rescue, relative to the remaining span [-].
    double adaptive_tail_rescue_initial_fraction_{0.5};

    /// Smallest crack opening counted by the crack summaries and drawn in the crack VTK files,
    /// in the strain units of the material [-]; 0.5·10⁻³ is about 0.5 mm per meter of band.
    double min_crack_opening_{0.5e-3};

    /// Tie stiffness α [F/L]. It should be large compared with the stiffness of the bars and cells
    /// it ties (E_s·A/ℓ of a bar element, E_c·h of a host cell of size h, both [F/L]).
    double alpha_penalty_{1.0e6};
    /// Force law of the ties: linear α g by default, or the bond-slip law.
    rc::BondSlip penalty_coupling_law_{};
    /// Iteration cap of a local solve.
    int    snes_max_it_{50};
    /// Absolute residual tolerance ‖R‖₂ ≤ atol [F].
    double snes_atol_{1e-6};
    /// Relative residual tolerance ‖R‖₂ ≤ rtol·‖R₀‖₂ [-].
    double snes_rtol_{1e-2};
    /// Correction applied to D after symmetrization.
    Correction regularization_policy_{
        Correction::diagonal_floor};
    /// Floor of the correction, in the units of the diagonal entry of D it bounds.
    double diagonal_floor_{1.0};
    /// Route that forms D: condensation with a finite-difference fallback by default.
    TangentMode tangent_mode_{
        TangentMode::condensed};
    /// Largest relative gap between condensed and finite-difference D in checked mode [-].
    double tangent_validation_relative_tolerance_{1.0e-1};
    /// Largest column gap between condensed and finite-difference D in checked mode [-].
    double tangent_validation_max_column_tolerance_{5.0e-1};
    /// Scaling of the gaps measured in checked mode.
    Norm tangent_validation_norm_{
        Norm::state_weighted};
    /// Operator that gives the forces of response(): the face_b reactions (the default, consistent
    /// with D) or the volume-average estimate of average_resultants; D is always the reaction one.
    Homogenization homogenization_operator_{
        Homogenization::reaction};
    /// Ties of the interior bar nodes to their host cells, built by the first solve_step.
    std::vector<rc::Tie> penalty_couplings_;
    /// Workspace of the condensation (owned; never null).
    std::unique_ptr<CondensationWorkspace> condensed_workspace_{
        std::make_unique<CondensationWorkspace>()};

    /// Callback that injects macro material history into the elements before the first ramp.
    std::function<void(typename MixedModel::container_type&)>
        state_transfer_callback_;

    /// True when the layers mode clamps every element level.
    bool use_interior_kinematics_{false};
    /// Node ids of element level k = 0..nz (grid index iz = step·k); 0 and nz are the faces.
    std::vector<std::vector<PetscInt>> layer_node_ids_{};
    /// Dirichlet values (node id, u [L]) of the interior levels k = 1..nz−1.
    std::vector<std::vector<std::pair<std::size_t, Eigen::Vector3d>>>
        interior_layer_bcs_{};
    /// Section kinematics of the levels k = 0..nz, as the last drive_profile gave them.
    std::vector<SectionKinematics> layer_kins_{};

    /// Nonlinear analysis that hosts the regularized driver.
    using LocalNL = NonlinearAnalysis<Policy, KinematicPolicy, NDOF,
                                        MultiElementPolicy>;
    /// Regularized Newton driver over the energy adapter of LocalNL.
    using LocalEnergyEngine =
        solve::RegularizedNewton<solve::EnergyAdapter<LocalNL>>;
    static_assert(!std::is_move_constructible_v<LocalNL>,
        "NonlinearAnalysis is pinned to its address; keep it behind unique_ptr");
    /// Selected driver of the local solve.
    LocalEngine local_solve_engine_{LocalEngine::snes};
    /// Analysis of the regularized driver, built lazily once the model exists; its hooks capture
    /// this, so it is never moved to another object (owned).
    std::unique_ptr<LocalNL> engine_nl_{};
    /// Regularized driver, built with engine_nl_ (owned).
    std::unique_ptr<LocalEnergyEngine> engine_lm_{};
    /// True makes the next regularized solve restart from U_ with a fresh secant history.
    bool engine_reseed_needed_{true};

    /// State operations on the model at the solution U_.
    [[nodiscard]] StateOps make_state_ops_() noexcept
    {
        return StateOps{model_.get(), U_};
    }

    /// Face writer that, in layers mode, also writes the interior level values.
    [[nodiscard]] BoundaryConditionApplicator make_bc_applicator_() noexcept
    {
        BoundaryConditionApplicator applicator{model_.get(), sub_};
        if (use_interior_kinematics_) {
            //  Every write of the imposed vector, the tangent perturbations included, carries
            //  the interior planes, so they stay at their current values instead of zero.
            applicator.set_layers(&interior_layer_bcs_);
        }
        return applicator;
    }

    /// Caches the node ids of every element level once (grid index iz = step·k, k = 0..nz).
    ///
    /// Only element edges are listed; the quadratic mid-levels stay free, so the strain can still
    /// localize inside a layer.
    void cache_layer_nodes_()
    {
        if (!layer_node_ids_.empty()) {
            return;
        }
        const auto& grid = sub_->grid;
        layer_node_ids_.resize(static_cast<std::size_t>(grid.num_cells_z) + 1u);
        for (int k = 0; k <= grid.num_cells_z; ++k) {
            auto& ids = layer_node_ids_[static_cast<std::size_t>(k)];
            const int iz = grid.step * k;
            ids.reserve(static_cast<std::size_t>(
                grid.num_nodes_x() * grid.num_nodes_y()));
            for (int iy = 0; iy < grid.num_nodes_y(); ++iy) {
                for (int ix = 0; ix < grid.num_nodes_x(); ++ix) {
                    if (grid.is_active(ix, iy, iz)) {
                        ids.push_back(grid.node_id(ix, iy, iz));
                    }
                }
            }
        }
    }

    /// Reaction operator over the current model, solution and tangent settings.
    ///
    /// \param section_width   section width b [L]; scales the gaps of checked mode only
    /// \param section_height  section height h [L]; scales the gaps of checked mode only
    [[nodiscard]] LocalHomogenizer make_local_homogenizer_(
        double section_width = 0.0,
        double section_height = 0.0) noexcept
    {
        return LocalHomogenizer{
            model_.get(),
            sub_,
            U_,
            U_work_,
            imp_work_,
            snes_,
            regularization_policy_,
            diagonal_floor_,
            tangent_mode_,
            tangent_validation_relative_tolerance_,
            tangent_validation_max_column_tolerance_,
            tangent_validation_norm_,
            section_width,
            section_height,
            &penalty_couplings_,
            alpha_penalty_,
            penalty_coupling_law_,
            make_bc_applicator_(),
            make_state_ops_(),
            condensed_workspace_.get()};
    }

    /// Adds the tie forces of the bars to a local internal-force vector.
    ///
    /// For each tie and Cartesian component d the gap is g_d = u_b,d − Σ_a N_a u_a,d; the bar
    /// node b receives +f(g_d) and each host node a receives −N_a f(g_d), with f from
    /// law.evaluate(g_d, α). The SNES residual and the regularized driver both call it, so the
    /// two drivers solve the same equations.
    ///
    /// \param couplings    ties of the interior bar nodes
    /// \param alpha        tie stiffness α [F/L]
    /// \param law          force law of the ties
    /// \param u_local      local total displacement, free plus imposed [L]
    /// \param f_int_local  local internal-force vector, incremented [F]
    /// \param dm           DM of the model, whose local section gives the DOF offsets
    static void add_penalty_forces_to_local_residual_(
        const std::vector<rc::Tie>& couplings,
        double alpha,
        const rc::BondSlip& law,
        Vec u_local,
        Vec f_int_local,
        DM dm)
    {
        if (couplings.empty()) {
            return;
        }

        PetscSection sec;
        DMGetLocalSection(dm, &sec);

        const PetscScalar* u_arr;
        VecGetArrayRead(u_local, &u_arr);
        PetscScalar* f_arr;
        VecGetArray(f_int_local, &f_arr);

        for (const auto& pc : couplings) {
            PetscInt r_off;
            PetscSectionGetOffset(sec, pc.bar_id, &r_off);

            double u_interp[3] = {0.0, 0.0, 0.0};
            for (const auto& [sp, Ni] : pc.weights) {
                PetscInt h_off;
                PetscSectionGetOffset(sec, sp, &h_off);
                for (int d = 0; d < 3; ++d)
                    u_interp[d] += Ni * u_arr[h_off + d];
            }

            for (int d = 0; d < 3; ++d) {
                const double gap = u_arr[r_off + d] - u_interp[d];
                const auto response = law.evaluate(gap, alpha);
                f_arr[r_off + d] += response.force;
                for (const auto& [sp, Ni] : pc.weights) {
                    PetscInt h_off;
                    PetscSectionGetOffset(sec, sp, &h_off);
                    f_arr[h_off + d] -= Ni * response.force;
                }
            }
        }

        VecRestoreArrayRead(u_local, &u_arr);
        VecRestoreArray(f_int_local, &f_arr);
    }

    /// Options of the regularized driver, with the iteration cap and tolerances of the SNES one.
    ///
    /// accept_atol = atol, so a step that stops at its iteration cap or stalls is accepted only
    /// when ‖R‖₂ ≤ atol; the secant predictor and the energy line search are on.
    [[nodiscard]] solve::RegularizedOptions make_engine_config_() const noexcept
    {
        solve::RegularizedOptions cfg{};
        cfg.max_iter = snes_max_it_;
        cfg.atol = snes_atol_;
        cfg.rtol = snes_rtol_;
        cfg.accept_atol = snes_atol_;
        cfg.secant = true;
        cfg.energy_search = true;
        return cfg;
    }

    /// Builds the regularized driver once, when it is selected and the model exists.
    ///
    /// The inner analysis does not commit, so the driver only solves the imposed state and the
    /// ramps of this class keep commit, revert and checkpoint. Its hooks add the tie forces and
    /// stiffness with the current α and tie law, and its control law only zeroes f_ext.
    void ensure_local_engine_()
    {
        if (engine_lm_ || local_solve_engine_ != LocalEngine::regularized
            || !model_)
        {
            return;
        }

        engine_nl_ = std::make_unique<LocalNL>(model_.get());
        engine_nl_->set_log(false);
        engine_nl_->set_commit_rule(false);
        engine_nl_->set_residual_hook(
            [this](Vec u_local, Vec f_int_local, DM dm) {
                add_penalty_forces_to_local_residual_(
                    penalty_couplings_, alpha_penalty_,
                    penalty_coupling_law_, u_local, f_int_local, dm);
            });
        engine_nl_->set_jacobian_hook(
            [this](Vec u_local, Mat J_mat, DM dm) {
                if (!penalty_couplings_.empty()) {
                    rc::detail::add_stiffness(
                        penalty_couplings_, alpha_penalty_,
                        penalty_coupling_law_, u_local, J_mat, dm);
                }
            });
        //  This class writes the imposed vector itself; the control law of the inner analysis
        //  only zeroes the external forces.
        engine_nl_->begin_incremental(
            1, 0,
            solve::make_control([](double, Vec, Vec f_ext, MixedModel*) {
                VecSet(f_ext, 0.0);
            }));

        engine_lm_ = std::make_unique<LocalEnergyEngine>(
            solve::EnergyAdapter<LocalNL>{*engine_nl_},
            make_engine_config_());
        engine_reseed_needed_ = true;
    }

    /// Destroys the regularized driver; the next regularized solve rebuilds it.
    void reset_local_engine_()
    {
        engine_lm_.reset();
        engine_nl_.reset();
        engine_reseed_needed_ = true;
    }

    /// Outcome of one local solve, in SNES terms for both drivers.
    struct LocalEngineSolveOutcome {
        /// SNES reason; positive means converged. The regularized driver maps to
        /// SNES_CONVERGED_FNORM_ABS, SNES_DIVERGED_FUNCTION_DOMAIN or SNES_DIVERGED_MAX_IT.
        SNESConvergedReason reason{SNES_DIVERGED_MAX_IT};
        PetscInt iterations{0};  ///< Newton iterations of the solve
        PetscReal function_norm{0.0};  ///< final residual norm ‖R‖₂ [F]
    };

    /// Solves the imposed state already written into the model with the selected driver.
    ///
    /// U_ is the guess and ends at the last iterate, converged or not, as SNESSolve leaves it; the
    /// caller decides whether to accept it. A regularized solve that does not converge, by
    /// iteration cap, stall or domain error, sets engine_reseed_needed_.
    ///
    /// \param t_sub  global ramp fraction of the sub-increment [-], the parameter of the secant
    ///               predictor of the regularized driver
    /// \return reason, iterations and final residual norm
    /// \throws petsc::Error when an SNES call returns an error code
    [[nodiscard]] LocalEngineSolveOutcome solve_imposed_state_(double t_sub)
    {
        if (local_solve_engine_ == LocalEngine::regularized) {
            ensure_local_engine_();
        }
        if (local_solve_engine_ == LocalEngine::regularized && engine_lm_) {
            if (engine_reseed_needed_) {
                engine_lm_->set_solution(U_);
                engine_lm_->set_options(make_engine_config_());
                engine_reseed_needed_ = false;
            }
            const auto step = engine_lm_->advance_to(t_sub);
            // U_ takes the iterate the solve ended at, as SNESSolve leaves it.
            VecCopy(engine_lm_->last_iterate(), U_);

            LocalEngineSolveOutcome outcome;
            outcome.reason = step.converged ? SNES_CONVERGED_FNORM_ABS
                           : step.domain_error ? SNES_DIVERGED_FUNCTION_DOMAIN
                                               : SNES_DIVERGED_MAX_IT;
            outcome.iterations = static_cast<PetscInt>(step.num_iter);
            outcome.function_norm = static_cast<PetscReal>(step.residual);
            if (!step.converged) {
                engine_reseed_needed_ = true;
            }
            return outcome;
        }

        FALL_N_PETSC_CHECK(SNESSolve(snes_, nullptr, U_));
        LocalEngineSolveOutcome outcome;
        FALL_N_PETSC_CHECK(SNESGetConvergedReason(snes_, &outcome.reason));
        FALL_N_PETSC_CHECK(SNESGetIterationNumber(snes_, &outcome.iterations));
        FALL_N_PETSC_CHECK(SNESGetFunctionNorm(snes_, &outcome.function_norm));
        return outcome;
    }

    /// Crack counts of the stored material state, with no opening threshold.
    struct MaterialSolveDiagnostics {
        int active_cracked_points{0};  ///< material points with at least one crack
        int max_num_cracks_at_point{0};  ///< largest number of cracks at one point, 0 to 3
    };

    /// Outcome of one sub-stepped ramp (solve_ramp_adaptive_, solve_ramp_with_tail_rescue_).
    ///
    /// Fractions are global: a ramp over the span [b, b + w] of the macro increment reports
    /// b + w·p for its local progress p.
    struct AdaptiveRampSolveStats {
        bool converged{false};  ///< true when the ramp reached the end of its span
        int last_reason{0};  ///< SNES reason of the last attempted sub-step
        PetscInt last_snes_iterations{0};  ///< iterations of the last attempted sub-step
        double last_function_norm{0.0};  ///< ‖R‖₂ at the end of the last attempted sub-step [F]
        int total_substeps{0};  ///< accepted, and committed, sub-steps
        int total_bisections{0};  ///< failed sub-steps, each followed by a halving
        int total_tail_rescue_attempts{0};  ///< tail rescues started
        double achieved_fraction{0.0};  ///< fraction reached by the accepted sub-steps [-]
        /// Fraction where the first rescue began, 0 if none [-].
        double tail_rescue_trigger_fraction{0.0};
        double failed_target_fraction{0.0};  ///< target fraction of the last attempted sub-step [-]
        double failed_step_fraction{0.0};  ///< size of the last attempted sub-step [-]
        double minimum_step_fraction{0.0};  ///< smallest sub-step the halvings allow [-]
        int failed_substep_index{0};  ///< 1-based index of the sub-step that failed, 0 if none
        FailureCause failure_cause{FailureCause::none};  ///< why the ramp stopped short
    };

    /// Failure cause of a negative SNES reason.
    ///
    /// A domain error gives function_domain, a failed linear or inner solve gives linear_solve,
    /// and every other reason, the iteration cap SNES_DIVERGED_MAX_IT included, gives
    /// newton_diverged.
    [[nodiscard]] static FailureCause
    classify_snes_failure_(SNESConvergedReason reason) noexcept
    {
        switch (reason) {
        case SNES_DIVERGED_FUNCTION_DOMAIN:
            return FailureCause::function_domain;
        case SNES_DIVERGED_LINEAR_SOLVE:
        case SNES_DIVERGED_INNER:
            return FailureCause::linear_solve;
        default:
            return FailureCause::newton_diverged;
        }
    }

    /// Copies the crack counts into a solve report.
    static void apply_material_diagnostics_(
        SolveReport& result,
        const MaterialSolveDiagnostics& diagnostics) noexcept
    {
        result.num_cracked =
            diagnostics.active_cracked_points;
        result.max_cracks =
            diagnostics.max_num_cracks_at_point;
    }

    /// Counts the cracked points of every element from its stored material state.
    [[nodiscard]] MaterialSolveDiagnostics collect_material_diagnostics_() const
    {
        MaterialSolveDiagnostics diagnostics;
        if (!model_) {
            return diagnostics;
        }

        for (const auto& elem : model_->elements()) {
            const auto snapshots = elem.field_snapshots();
            for (const auto& snap : snapshots) {
                if (snap.num_cracks.value_or(0) > 0) {
                    ++diagnostics.active_cracked_points;
                }
                diagnostics.max_num_cracks_at_point = std::max(
                    diagnostics.max_num_cracks_at_point,
                    snap.num_cracks.value_or(0));
            }
        }

        return diagnostics;
    }

    /// Whether a ramp that stopped short earns another tail rescue.
    ///
    /// It does when rescues are enabled and left, the ramp stopped at its smallest sub-step
    /// (min_fraction) or at its sub-step cap (max_steps), it covered at least the progress
    /// threshold of its span, and some of the span remains.
    ///
    /// \param stats                 outcome of the ramp so far
    /// \param global_base_fraction  start b of the span [-]
    /// \param global_span_fraction  width w of the span [-]
    /// \param rescue_attempts_done  rescues already started
    [[nodiscard]] bool should_attempt_tail_rescue_(
        const AdaptiveRampSolveStats& stats,
        double global_base_fraction,
        double global_span_fraction,
        int rescue_attempts_done) const noexcept
    {
        if (adaptive_tail_rescue_attempts_ <= 0
            || rescue_attempts_done >= adaptive_tail_rescue_attempts_
            || stats.converged)
        {
            return false;
        }

        if (stats.failure_cause != FailureCause::min_fraction
            && stats.failure_cause
                   != FailureCause::max_steps)
        {
            return false;
        }

        if (global_span_fraction <= 1.0e-12) {
            return false;
        }

        const double local_progress =
            (stats.achieved_fraction - global_base_fraction)
            / global_span_fraction;
        const double segment_end = global_base_fraction + global_span_fraction;
        const double remaining = segment_end - stats.achieved_fraction;
        return local_progress >= adaptive_tail_rescue_progress_threshold_
            && remaining > 1.0e-12;
    }

    /// Ramps the imposed values from imp_prev to imp_target by adaptive sub-steps.
    ///
    /// The imposed vector at local progress p ∈ [0, 1] is (1 − p)·imp_prev + p·imp_target. A
    /// sub-step from p to p' = min(p + Δp, 1) is solved with solve_imposed_state_. If it
    /// converges, the material is committed whatever commit_rule() says, U_ and the imposed vector
    /// are saved as the rollback point, and Δp is multiplied by the growth factor after an easy
    /// sub-step or by the shrink factor after a hard one. If it fails, U_, the imposed vector and
    /// the material go back to the last accepted sub-step and Δp is halved. The ramp stops with
    /// max_steps after max_substeps accepted sub-steps short of p = 1, and with min_fraction when
    /// Δp falls below Δp₀·2^(−max_bisections). A ramp that stops short keeps its accepted
    /// sub-steps committed.
    ///
    /// \param imp_prev                  imposed vector at p = 0 [L]
    /// \param imp_target                imposed vector at p = 1 [L]
    /// \param initial_step_fraction     first Δp₀ [-], clamped to [10⁻¹², 1]
    /// \param max_bisections            halvings of Δp₀ allowed (negative counts as 0)
    /// \param max_substeps              accepted sub-steps allowed (at least 1)
    /// \param track_last_good_fraction  true stores each next Δp as the first sub-step of the
    ///                                  next sub-stepped solve
    /// \param global_base_fraction      start b of the span in the macro increment [-]
    /// \param global_span_fraction      width w of the span [-]
    /// \return the ramp outcome, with global fractions
    /// \pre the model and the PETSc objects exist (not checked)
    [[nodiscard]] AdaptiveRampSolveStats solve_ramp_adaptive_(
        Vec imp_prev,
        Vec imp_target,
        double initial_step_fraction,
        int max_bisections,
        int max_substeps,
        bool track_last_good_fraction,
        double global_base_fraction = 0.0,
        double global_span_fraction = 1.0)
    {
        AdaptiveRampSolveStats stats;
        stats.achieved_fraction = global_base_fraction;
        stats.failed_target_fraction = global_base_fraction;

        const double clamped_initial_step =
            std::clamp(initial_step_fraction, 1.0e-12, 1.0);
        const int clamped_bisections = std::max(0, max_bisections);
        const int clamped_substeps = std::max(1, max_substeps);
        const double min_frac_local =
            std::ldexp(clamped_initial_step, -clamped_bisections);
        stats.minimum_step_fraction = global_span_fraction * min_frac_local;

        auto restore_imposed_at_progress = [&](double progress_fraction) {
            VecCopy(imp_prev, model_->prescribed());
            VecScale(model_->prescribed(), 1.0 - progress_fraction);
            VecAXPY(model_->prescribed(), progress_fraction, imp_target);
        };

        double progress = 0.0;
        double step_frac = clamped_initial_step;

        // Rollback point of the ramp, in the member vectors allocated by setup_snes().
        Vec U_checkpoint = U_checkpoint_;
        Vec imp_checkpoint = imp_checkpoint_;
        VecCopy(U_, U_checkpoint);
        restore_imposed_at_progress(progress);
        VecCopy(model_->prescribed(), imp_checkpoint);

        while (progress < 1.0 - 1.0e-12) {
            const double target_p = std::min(progress + step_frac, 1.0);
            const double global_target_p =
                global_base_fraction + global_span_fraction * target_p;
            const double global_step_frac =
                global_span_fraction * step_frac;
            restore_imposed_at_progress(target_p);

            const auto engine_outcome = solve_imposed_state_(global_target_p);
            const SNESConvergedReason reason = engine_outcome.reason;
            const PetscInt snes_iters = engine_outcome.iterations;
            const PetscReal fnorm = engine_outcome.function_norm;

            stats.last_reason = static_cast<int>(reason);
            stats.last_snes_iterations = snes_iters;
            stats.last_function_norm = static_cast<double>(fnorm);
            stats.failed_target_fraction = global_target_p;
            stats.failed_step_fraction = global_step_frac;
            stats.failed_substep_index = stats.total_substeps + 1;

            if (reason > 0) {
                commit();
                VecCopy(U_, U_checkpoint);
                VecCopy(model_->prescribed(), imp_checkpoint);
                progress = target_p;
                stats.achieved_fraction =
                    global_base_fraction + global_span_fraction * progress;
                ++stats.total_substeps;
                double next_step_frac = step_frac;
                if (snes_iters <= adaptive_easy_iteration_threshold_) {
                    next_step_frac *= adaptive_growth_factor_;
                } else if (snes_iters >= adaptive_hard_iteration_threshold_) {
                    next_step_frac *= adaptive_hard_iteration_shrink_factor_;
                }
                next_step_frac = std::clamp(
                    next_step_frac, 1.0e-12, 1.0);
                if (track_last_good_fraction) {
                    last_good_frac_ = next_step_frac;
                }

                if (stats.total_substeps >= clamped_substeps
                    && progress < 1.0 - 1.0e-12)
                {
                    stats.failure_cause =
                        FailureCause::max_steps;
                    break;
                }

                util::debug("fe2::ContinuumLocal",
                    "[SubModel {:2d}] sub-step {:2d}: "
                    "p={:.1f}→{:.1f}%  SNES={:2d} iters  reason={}  frac={:.3e}",
                    sub_->element_id,
                    stats.total_substeps,
                    (global_target_p - global_step_frac) * 100.0,
                    global_target_p * 100.0,
                    static_cast<int>(snes_iters),
                    static_cast<int>(reason),
                    global_step_frac);

                step_frac = std::min(next_step_frac, 1.0 - progress);
                if (step_frac <= 0.0) {
                    break;
                }
                continue;
            }

            VecCopy(U_checkpoint, U_);
            VecCopy(imp_checkpoint, model_->prescribed());
            revert();
            engine_reseed_needed_ = true;   // U_ rolled back: restart the regularized driver
            ++stats.total_bisections;
            stats.failure_cause = classify_snes_failure_(reason);

            util::debug("fe2::ContinuumLocal",
                "[SubModel {:2d}] BISECT at p={:.1f}%  "
                "SNES diverged (reason={})  frac {:.3e}→{:.3e}",
                sub_->element_id,
                global_target_p * 100.0,
                static_cast<int>(reason),
                global_step_frac,
                global_span_fraction * step_frac * 0.5);

            step_frac *= 0.5;
            if (step_frac < min_frac_local) {
                stats.failure_cause =
                    FailureCause::min_fraction;
                break;
            }
        }

        stats.converged = (progress >= 1.0 - 1.0e-12);
        stats.achieved_fraction =
            global_base_fraction + global_span_fraction * progress;
        if (stats.converged) {
            stats.failure_cause = FailureCause::none;
        } else if (stats.total_substeps >= clamped_substeps
                   && progress < 1.0 - 1.0e-12)
        {
            stats.failure_cause =
                FailureCause::max_steps;
        }

        if (stats.converged) {
            util::info("fe2::ContinuumLocal",
                "[SubModel {}] Adaptive ramp: {} sub-steps, {} bisections "
                "to reach target",
                sub_->element_id,
                stats.total_substeps,
                stats.total_bisections);
        } else if (stats.total_substeps > 0) {
            util::warning("fe2::ContinuumLocal",
                "[SubModel {}] Adaptive ramp PARTIAL: {} sub-steps reached "
                "{:.1f}% ({} bisections)",
                sub_->element_id,
                stats.total_substeps,
                progress * 100.0,
                stats.total_bisections);
        } else {
            util::warning("fe2::ContinuumLocal",
                "[SubModel {}] Adaptive ramp FAILED after {} bisections "
                "(min frac {:.1e})",
                sub_->element_id,
                stats.total_bisections,
                stats.minimum_step_fraction);
        }

        // U_checkpoint_ and imp_checkpoint_ are members; nothing to destroy here.
        return stats;
    }

    /// Runs solve_ramp_adaptive_ and, when it stops short, restarts it from where it stopped.
    ///
    /// While should_attempt_tail_rescue_ holds, rescue k (1-based) ramps from the reached imposed
    /// vector to the same target with the first fraction adaptive_tail_rescue_initial_fraction_
    /// of the remaining span, max_substeps + k·substep bonus sub-steps and max_bisections +
    /// k·bisection bonus halvings. It stops at the first rescue that converges or makes no
    /// progress. Counts accumulate; the last rescue sets the failure fields. Parameters as in
    /// solve_ramp_adaptive_.
    ///
    /// \return the combined ramp outcome, with global fractions
    [[nodiscard]] AdaptiveRampSolveStats solve_ramp_with_tail_rescue_(
        Vec imp_prev,
        Vec imp_target,
        double initial_step_fraction,
        int max_bisections,
        int max_substeps,
        bool track_last_good_fraction,
        double global_base_fraction = 0.0,
        double global_span_fraction = 1.0)
    {
        auto stats = solve_ramp_adaptive_(
            imp_prev,
            imp_target,
            initial_step_fraction,
            max_bisections,
            max_substeps,
            track_last_good_fraction,
            global_base_fraction,
            global_span_fraction);

        const double segment_end = global_base_fraction + global_span_fraction;
        while (should_attempt_tail_rescue_(
            stats,
            global_base_fraction,
            global_span_fraction,
            stats.total_tail_rescue_attempts))
        {
            ++stats.total_tail_rescue_attempts;
            if (stats.tail_rescue_trigger_fraction <= 0.0) {
                stats.tail_rescue_trigger_fraction = stats.achieved_fraction;
            }

            const double rescue_base = stats.achieved_fraction;
            const double rescue_span = segment_end - rescue_base;
            const int rescue_substeps =
                std::max(1,
                         max_substeps
                             + stats.total_tail_rescue_attempts
                                   * adaptive_tail_rescue_substep_bonus_);
            const int rescue_bisections =
                std::max(0,
                         max_bisections
                             + stats.total_tail_rescue_attempts
                                   * adaptive_tail_rescue_bisection_bonus_);
            const int accepted_before = stats.total_substeps;

            Vec rescue_prev{nullptr};
            VecDuplicate(model_->prescribed(), &rescue_prev);
            VecCopy(model_->prescribed(), rescue_prev);

            util::info("fe2::ContinuumLocal",
                "[SubModel {}] Tail rescue {}/{} from {:.1f}% "
                "(remaining {:.3e}, substeps {}, bisections {})",
                sub_->element_id,
                stats.total_tail_rescue_attempts,
                adaptive_tail_rescue_attempts_,
                rescue_base * 100.0,
                rescue_span,
                rescue_substeps,
                rescue_bisections);

            auto rescue_stats = solve_ramp_adaptive_(
                rescue_prev,
                imp_target,
                adaptive_tail_rescue_initial_fraction_,
                rescue_bisections,
                rescue_substeps,
                track_last_good_fraction,
                rescue_base,
                rescue_span);
            VecDestroy(&rescue_prev);

            stats.last_reason = rescue_stats.last_reason;
            stats.last_snes_iterations = rescue_stats.last_snes_iterations;
            stats.last_function_norm = rescue_stats.last_function_norm;
            stats.total_substeps += rescue_stats.total_substeps;
            stats.total_bisections += rescue_stats.total_bisections;
            stats.achieved_fraction = rescue_stats.achieved_fraction;
            stats.failed_target_fraction =
                rescue_stats.failed_target_fraction;
            stats.failed_step_fraction = rescue_stats.failed_step_fraction;
            stats.minimum_step_fraction = std::min(
                stats.minimum_step_fraction,
                rescue_stats.minimum_step_fraction);
            stats.failure_cause = rescue_stats.failure_cause;
            stats.converged = rescue_stats.converged;
            stats.failed_substep_index = rescue_stats.converged
                ? 0
                : accepted_before + rescue_stats.failed_substep_index;

            if (rescue_stats.converged) {
                stats.failure_cause = FailureCause::none;
                break;
            }

            if (rescue_stats.achieved_fraction <= rescue_base + 1.0e-12) {
                break;
            }
        }

        return stats;
    }

    /// Band length l_b of the concrete tension softening, l_b = 10³·max(dx, dy, dz) [mm].
    ///
    /// The crack band takes the largest nominal side of a cell, not the cube root of its volume
    /// [BazantOh1983_CrackBandConcrete] [Ko-Bathe2026_NewConcreteMaterialModel]. The factor 10³
    /// assumes the grid in m; the Ko–Bathe factory takes l_b in mm.
    ///
    /// \param sub  local domain whose grid gives the nominal cell sides dx, dy, dz [L]
    /// \return l_b [mm]
    [[nodiscard]] static double default_local_length_scale_mm_(
        const LocalDomain& sub) noexcept
    {
        return 1.0e3 * std::max({sub.grid.dx, sub.grid.dy, sub.grid.dz});
    }

    /// Discards the model, the solver, the ties and the crack data; the next solve_step rebuilds
    /// the model from zero.
    void reset_transient_model_()
    {
        reset_local_engine_();
        destroy_petsc_objects();
        model_.reset();
        model_ready_ = false;
        penalty_couplings_.clear();
        condensed_workspace_->reset();
        latest_cracks_.clear();
        latest_crack_summary_ = {};
        last_attempted_crack_summary_ = {};
    }


    /// SNES residual callback: R(u) = f_int(u) + f_tie(u) − f_ext, with u the free part plus the
    /// imposed values.
    ///
    /// A trial state outside a material's domain (util::DomainError) is reported to SNES as a
    /// domain error through petsc::guard, and the local vectors go back to the DM.
    ///
    /// \param snes     solver that calls back
    /// \param u_global free-DOF iterate [L]
    /// \param R_out    residual [F], overwritten
    /// \param ctx_ptr  the Context of this object (not owned)
    /// \return PETSC_SUCCESS, or PETSC_ERR_LIB when another exception is kept by petsc::guard
    static PetscErrorCode FormResidual(
        SNES snes, Vec u_global, Vec R_out, void* ctx_ptr)
    {
        PetscFunctionBeginUser;
        const PetscErrorCode status = petsc::guard(snes, [&] {
            assemble_residual_(static_cast<Context*>(ctx_ptr), u_global, R_out);
        });
        PetscFunctionReturn(status);
    }

    /// Assembles the residual of FormResidual: element internal forces, tie forces, minus f_ext.
    static void assemble_residual_(Context* ctx, Vec u_global, Vec R_out)
    {
        auto* m   = ctx->model;
        DM    dm  = m->dm();

        petsc::DMLocalVector u_local_lease{dm};
        Vec u_local = u_local_lease;
        FALL_N_PETSC_CHECK(VecSet(u_local, 0.0));
        FALL_N_PETSC_CHECK(DMGlobalToLocal(dm, u_global, INSERT_VALUES, u_local));
        FALL_N_PETSC_CHECK(VecAXPY(u_local, 1.0, m->prescribed()));

        petsc::DMLocalVector f_int_local_lease{dm};
        Vec f_int_local = f_int_local_lease;
        FALL_N_PETSC_CHECK(VecSet(f_int_local, 0.0));

        for (auto& elem : m->elements())
            elem.add_internal_force(u_local, f_int_local);

        // Tie forces of the bars, with the same helper as the regularized driver's hook.
        if (ctx->penalty_couplings && !ctx->penalty_couplings->empty()) {
            add_penalty_forces_to_local_residual_(
                *ctx->penalty_couplings,
                ctx->alpha_penalty,
                ctx->penalty_coupling_law,
                u_local,
                f_int_local,
                dm);
        }

        FALL_N_PETSC_CHECK(VecSet(R_out, 0.0));
        FALL_N_PETSC_CHECK(DMLocalToGlobal(dm, f_int_local, ADD_VALUES, R_out));
        FALL_N_PETSC_CHECK(VecAXPY(R_out, -1.0, ctx->f_ext));
    }

    /// SNES Jacobian callback: K_T(u) = Σ_e K_T,e(u) plus the tie stiffness, each tie component
    /// with the tangent of its force law at the current gap.
    ///
    /// \param snes     solver that calls back
    /// \param u_global free-DOF iterate [L]
    /// \param J_mat    Jacobian [F/L], overwritten
    /// \param P_mat    preconditioning matrix, the same matrix as J_mat here
    /// \param ctx_ptr  the Context of this object (not owned)
    /// \return PETSC_SUCCESS, or PETSC_ERR_LIB when petsc::guard keeps an exception
    static PetscErrorCode FormJacobian(
        SNES snes, Vec u_global, Mat J_mat, Mat P_mat, void* ctx_ptr)
    {
        PetscFunctionBeginUser;
        const PetscErrorCode status = petsc::guard(snes, J_mat, P_mat, [&] {
            assemble_jacobian_(static_cast<Context*>(ctx_ptr), u_global, J_mat);
        });
        PetscFunctionReturn(status);
    }

    /// Assembles the Jacobian of FormJacobian.
    static void assemble_jacobian_(Context* ctx, Vec u_global, Mat J_mat)
    {
        auto* m   = ctx->model;
        DM    dm  = m->dm();

        FALL_N_PETSC_CHECK(MatZeroEntries(J_mat));

        petsc::DMLocalVector u_local_lease{dm};
        Vec u_local = u_local_lease;
        FALL_N_PETSC_CHECK(VecSet(u_local, 0.0));
        FALL_N_PETSC_CHECK(DMGlobalToLocal(dm, u_global, INSERT_VALUES, u_local));
        FALL_N_PETSC_CHECK(VecAXPY(u_local, 1.0, m->prescribed()));

        for (auto& elem : m->elements())
            elem.add_K_T(u_local, J_mat);

        // Tie stiffness of the bars.
        if (ctx->penalty_couplings && !ctx->penalty_couplings->empty()) {
            rc::detail::add_stiffness(
                *ctx->penalty_couplings,
                ctx->alpha_penalty,
                ctx->penalty_coupling_law,
                u_local,
                J_mat,
                dm);
        }

        FALL_N_PETSC_CHECK(MatAssemblyBegin(J_mat, MAT_FINAL_ASSEMBLY));
        FALL_N_PETSC_CHECK(MatAssemblyEnd(J_mat, MAT_FINAL_ASSEMBLY));
    }


public:

    /// Band length l_b = 10³·max(dx, dy, dz) [mm] that the default concrete factory receives.
    ///
    /// \param sub  local domain, with its grid in m
    /// \return l_b [mm]
    [[nodiscard]] static double band_length_mm(
        const LocalDomain& sub) noexcept
    {
        return default_local_length_scale_mm_(sub);
    }

    /// Local model with the default materials: Ko–Bathe concrete and Menegotto–Pinto bars.
    ///
    /// The concrete factory gets f'c and l_b = band_length_mm(sub) and builds the stabilized
    /// Ko–Bathe law with its secant material tangent [Ko-Bathe2026_NewConcreteMaterialModel]; its
    /// initial modulus is the Ko–Bathe E, not 4700·√f'c nor 1000·f'c. The bar factory uses
    /// E_s = 200000 MPa, f_y = 420 MPa and b = 0.01 [MenegottoPinto1973_SteelHysteresis]. Nothing
    /// is built until the first solve_step.
    ///
    /// \param sub           local domain (not owned; must outlive this object and stay at its
    ///                      address)
    /// \param fc_MPa        f'c, concrete compressive strength [F/L²] in MPa
    /// \param output_dir    directory of the VTK files
    /// \param vtk_interval  finish_step writes VTK every vtk_interval calls; ≤ 0 writes none
    ContinuumLocal(LocalDomain& sub, double fc_MPa,
                                  std::string output_dir,
                                  int vtk_interval = 1)
        : sub_{&sub}
        , fc_{fc_MPa}
        , concrete_factory_{make_default_submodel_concrete_factory(
              fc_MPa, default_local_length_scale_mm_(sub))}
        , rebar_factory_{make_default_submodel_rebar_factory()}
        , output_writer_{std::move(output_dir),
                         sub.element_id,
                         io::vtk::OutputLevel::full,
                         sub.output_id()}
        , vtk_interval_{vtk_interval}
    {}

    /// Local model with injected material factories.
    ///
    /// \param sub               local domain (not owned; must outlive this object)
    /// \param fc_MPa            f'c [F/L²] in MPa; stored only, the factory sets the concrete
    /// \param concrete_factory  factory of the concrete of every cell (ownership taken)
    /// \param rebar_factory     factory of the steel of every bar (ownership taken)
    /// \param output_dir        directory of the VTK files
    /// \param vtk_interval      finish_step writes VTK every vtk_interval calls; ≤ 0 writes none
    /// \pre concrete_factory is not null, and rebar_factory is not null when the domain has rebar
    ///      (not checked; the first solve_step dereferences them)
    ContinuumLocal(
        LocalDomain& sub,
        double fc_MPa,
        std::unique_ptr<ConcreteMaterialFactory> concrete_factory,
        std::unique_ptr<RebarMaterialFactory> rebar_factory,
        std::string output_dir,
        int vtk_interval = 1)
        : sub_{&sub}
        , fc_{fc_MPa}
        , concrete_factory_{std::move(concrete_factory)}
        , rebar_factory_{std::move(rebar_factory)}
        , output_writer_{std::move(output_dir),
                         sub.element_id,
                         io::vtk::OutputLevel::full,
                         sub.output_id()}
        , vtk_interval_{vtk_interval}
    {}

    /// Destroys the PETSc objects; the model and the regularized driver go with their owners.
    ~ContinuumLocal() {
        destroy_petsc_objects();
    }

    /// Sets how often finish_step writes VTK.
    ///
    /// \param vtk_interval  finish_step writes when its call count is a multiple of it; ≤ 0 writes
    ///                      none, while write_vtk still writes on demand
    void set_vtk_interval(int vtk_interval) noexcept {
        vtk_interval_ = vtk_interval;
    }

    /// Interval of the VTK writes of finish_step; ≤ 0 means none.
    [[nodiscard]] int vtk_interval() const noexcept { return vtk_interval_; }

    /// Sets which VTK files are written (mesh only, padded or full).
    ///
    /// \param profile  output level; minimal writes no point or crack files
    void set_vtk_level(io::vtk::OutputLevel profile) noexcept
    {
        output_writer_.set_profile(profile);
    }

    /// Sets which crack files are written: all cracks, the visible ones, or both.
    ///
    /// \param mode  crack file selection
    void set_crack_filter(io::vtk::CrackFilter mode) noexcept
    {
        output_writer_.set_crack_filter(mode);
    }

    /// Sets the set of integration-point arrays written to VTK.
    ///
    /// \param profile  field set
    void set_point_fields(
        io::vtk::FieldSet profile) noexcept
    {
        output_writer_.set_point_fields(profile);
    }

    /// Sets the configuration of the VTK geometry: reference, current or both.
    ///
    /// \param frame  placement of the written coordinates
    void set_placement(io::vtk::Placement frame) noexcept
    {
        output_writer_.set_placement(frame);
    }

    /// Turns the volume fields (continuum and integration-point data) of the VTK output on or off.
    ///
    /// \param value  false writes only the geometry, the crack planes and the bars
    void set_vtk_emit_volume_fields(bool value) noexcept
    {
        output_writer_.set_emit_volume_fields(value);
    }

    /// Output level of the VTK writer.
    [[nodiscard]] io::vtk::OutputLevel vtk_level() const noexcept
    {
        return output_writer_.profile();
    }

    /// Integration-point field set of the VTK writer.
    [[nodiscard]] io::vtk::FieldSet
    point_fields() const noexcept
    {
        return output_writer_.point_fields();
    }

    /// Placement of the VTK geometry.
    [[nodiscard]] io::vtk::Placement placement() const noexcept
    {
        return output_writer_.placement();
    }

    /// Not copyable: the object owns PETSc objects and a model.
    ContinuumLocal(
        const ContinuumLocal&) = delete;
    /// Not copy-assignable.
    ContinuumLocal& operator=(
        const ContinuumLocal&) = delete;

    /// Moves the model, the PETSc objects and the settings; the source keeps no solver.
    ///
    /// SNES still holds the heap Context, so only its pointer to the ties is re-pointed, and a
    /// moved object solves like an unmoved one. The regularized driver is not moved, since its
    /// hooks capture the source; the destination rebuilds it when needed.
    ContinuumLocal(
        ContinuumLocal&& o) noexcept
        : sub_{o.sub_}, fc_{o.fc_}
        , local_ex_{o.local_ex_}, local_ey_{o.local_ey_}, local_ez_{o.local_ez_}
        , concrete_factory_{std::move(o.concrete_factory_)}
        , rebar_factory_{std::move(o.rebar_factory_)}
        , model_{std::move(o.model_)}, model_ready_{o.model_ready_}
        , ctx_{std::move(o.ctx_)}
        , snes_{std::exchange(o.snes_, nullptr)}
        , U_{std::exchange(o.U_, nullptr)}
        , R_{std::exchange(o.R_, nullptr)}
        , f_ext_{std::exchange(o.f_ext_, nullptr)}
        , J_{std::exchange(o.J_, nullptr)}
        , U_work_{std::exchange(o.U_work_, nullptr)}
        , imp_work_{std::exchange(o.imp_work_, nullptr)}
        , U_checkpoint_{std::exchange(o.U_checkpoint_, nullptr)}
        , imp_checkpoint_{std::exchange(o.imp_checkpoint_, nullptr)}
        , output_writer_{std::move(o.output_writer_)}
        , vtk_interval_{o.vtk_interval_}
        , step_count_{o.step_count_}
        , auto_commit_{o.auto_commit_}
        , trace_solves_{o.trace_solves_}
        , latest_cracks_{std::move(o.latest_cracks_)}
        , latest_crack_summary_{o.latest_crack_summary_}
        , last_attempted_crack_summary_{o.last_attempted_crack_summary_}
        , last_solve_result_{o.last_solve_result_}
        , first_step_increments_{o.first_step_increments_}
        , first_step_bisect_{o.first_step_bisect_}
        , use_arc_length_{o.use_arc_length_}
        , consecutive_divergences_{o.consecutive_divergences_}
        , adaptive_subsequent_steps_{o.adaptive_subsequent_steps_}
        , adaptive_subsequent_skip_full_step_{
              o.adaptive_subsequent_skip_full_step_}
        , last_good_frac_{o.last_good_frac_}
        , adaptive_growth_factor_{o.adaptive_growth_factor_}
        , adaptive_easy_iteration_threshold_{
              o.adaptive_easy_iteration_threshold_}
        , adaptive_hard_iteration_threshold_{
              o.adaptive_hard_iteration_threshold_}
        , adaptive_hard_iteration_shrink_factor_{
              o.adaptive_hard_iteration_shrink_factor_}
        , arc_length_threshold_{o.arc_length_threshold_}
        , adaptive_max_substeps_{o.adaptive_max_substeps_}
        , adaptive_max_bisections_{o.adaptive_max_bisections_}
        , adaptive_tail_rescue_attempts_{o.adaptive_tail_rescue_attempts_}
        , adaptive_tail_rescue_progress_threshold_{
              o.adaptive_tail_rescue_progress_threshold_}
        , adaptive_tail_rescue_substep_bonus_{
              o.adaptive_tail_rescue_substep_bonus_}
        , adaptive_tail_rescue_bisection_bonus_{
              o.adaptive_tail_rescue_bisection_bonus_}
        , adaptive_tail_rescue_initial_fraction_{
              o.adaptive_tail_rescue_initial_fraction_}
        , min_crack_opening_{o.min_crack_opening_}
        , alpha_penalty_{o.alpha_penalty_}
        , penalty_coupling_law_{o.penalty_coupling_law_}
        , snes_max_it_{o.snes_max_it_}
        , snes_atol_{o.snes_atol_}
        , snes_rtol_{o.snes_rtol_}
        , regularization_policy_{o.regularization_policy_}
        , diagonal_floor_{o.diagonal_floor_}
        , tangent_mode_{o.tangent_mode_}
        , tangent_validation_relative_tolerance_{
              o.tangent_validation_relative_tolerance_}
        , tangent_validation_max_column_tolerance_{
              o.tangent_validation_max_column_tolerance_}
        , tangent_validation_norm_{o.tangent_validation_norm_}
        , homogenization_operator_{o.homogenization_operator_}
        , penalty_couplings_{std::move(o.penalty_couplings_)}
        , condensed_workspace_{std::move(o.condensed_workspace_)}
        , state_transfer_callback_{std::move(o.state_transfer_callback_)}
        , use_interior_kinematics_{o.use_interior_kinematics_}
        , layer_node_ids_{std::move(o.layer_node_ids_)}
        , interior_layer_bcs_{std::move(o.interior_layer_bcs_)}
        , layer_kins_{std::move(o.layer_kins_)}
        , local_solve_engine_{o.local_solve_engine_}
    {
        if (!condensed_workspace_) {
            condensed_workspace_ = std::make_unique<CondensationWorkspace>();
        }
        //  SNES still holds ctx_.get(): only the pointer back into this object changes. The
        //  model, f_ext and tie values stay as setup_snes() left them.
        repoint_snes_context_();
        //  The regularized driver's hooks capture the source; the destination rebuilds its own.
        o.reset_local_engine_();
    }

    /// Move assignment: releases this object's solver and model, then takes those of the source.
    ///
    /// The members rebar_E_, rebar_fy_ and rebar_b_ are not transferred; no member reads them.
    ContinuumLocal& operator=(
        ContinuumLocal&& o) noexcept {
        if (this != &o) {
            //  Drop this object's regularized driver before replacing the model it references.
            reset_local_engine_();
            destroy_petsc_objects();
            sub_ = o.sub_; fc_ = o.fc_;
            local_ex_ = o.local_ex_; local_ey_ = o.local_ey_; local_ez_ = o.local_ez_;
            concrete_factory_ = std::move(o.concrete_factory_);
            rebar_factory_    = std::move(o.rebar_factory_);
            model_      = std::move(o.model_);
            model_ready_ = o.model_ready_;
            //  This object's SNES is gone (destroy_petsc_objects above), so its Context can go
            //  with it; take the source's together with the SNES that points at it.
            ctx_   = std::move(o.ctx_);
            snes_  = std::exchange(o.snes_, nullptr);
            U_     = std::exchange(o.U_, nullptr);
            R_     = std::exchange(o.R_, nullptr);
            f_ext_ = std::exchange(o.f_ext_, nullptr);
            J_     = std::exchange(o.J_, nullptr);
            U_work_         = std::exchange(o.U_work_, nullptr);
            imp_work_       = std::exchange(o.imp_work_, nullptr);
            U_checkpoint_   = std::exchange(o.U_checkpoint_, nullptr);
            imp_checkpoint_ = std::exchange(o.imp_checkpoint_, nullptr);
            output_writer_ = std::move(o.output_writer_);
            vtk_interval_ = o.vtk_interval_;
            step_count_    = o.step_count_;
            auto_commit_   = o.auto_commit_;
            trace_solves_  = o.trace_solves_;
            latest_cracks_ = std::move(o.latest_cracks_);
            latest_crack_summary_ = o.latest_crack_summary_;
            last_attempted_crack_summary_ = o.last_attempted_crack_summary_;
            last_solve_result_ = o.last_solve_result_;
            first_step_increments_ = o.first_step_increments_;
            first_step_bisect_     = o.first_step_bisect_;
            use_arc_length_          = o.use_arc_length_;
            consecutive_divergences_ = o.consecutive_divergences_;
            adaptive_subsequent_steps_ = o.adaptive_subsequent_steps_;
            adaptive_subsequent_skip_full_step_ =
                o.adaptive_subsequent_skip_full_step_;
            last_good_frac_          = o.last_good_frac_;
            adaptive_growth_factor_  = o.adaptive_growth_factor_;
            adaptive_easy_iteration_threshold_ =
                o.adaptive_easy_iteration_threshold_;
            adaptive_hard_iteration_threshold_ =
                o.adaptive_hard_iteration_threshold_;
            adaptive_hard_iteration_shrink_factor_ =
                o.adaptive_hard_iteration_shrink_factor_;
            arc_length_threshold_    = o.arc_length_threshold_;
            adaptive_max_substeps_   = o.adaptive_max_substeps_;
            adaptive_max_bisections_ = o.adaptive_max_bisections_;
            adaptive_tail_rescue_attempts_ =
                o.adaptive_tail_rescue_attempts_;
            adaptive_tail_rescue_progress_threshold_ =
                o.adaptive_tail_rescue_progress_threshold_;
            adaptive_tail_rescue_substep_bonus_ =
                o.adaptive_tail_rescue_substep_bonus_;
            adaptive_tail_rescue_bisection_bonus_ =
                o.adaptive_tail_rescue_bisection_bonus_;
            adaptive_tail_rescue_initial_fraction_ =
                o.adaptive_tail_rescue_initial_fraction_;
            min_crack_opening_       = o.min_crack_opening_;
            alpha_penalty_           = o.alpha_penalty_;
            penalty_coupling_law_    = o.penalty_coupling_law_;
            snes_max_it_             = o.snes_max_it_;
            snes_atol_               = o.snes_atol_;
            snes_rtol_               = o.snes_rtol_;
            regularization_policy_   = o.regularization_policy_;
            diagonal_floor_          = o.diagonal_floor_;
            tangent_mode_            = o.tangent_mode_;
            tangent_validation_relative_tolerance_ =
                o.tangent_validation_relative_tolerance_;
            tangent_validation_max_column_tolerance_ =
                o.tangent_validation_max_column_tolerance_;
            tangent_validation_norm_ = o.tangent_validation_norm_;
            homogenization_operator_ = o.homogenization_operator_;
            penalty_couplings_       = std::move(o.penalty_couplings_);
            condensed_workspace_     = std::move(o.condensed_workspace_);
            if (!condensed_workspace_) {
                condensed_workspace_ =
                    std::make_unique<CondensationWorkspace>();
            }
            use_interior_kinematics_ = o.use_interior_kinematics_;
            layer_node_ids_          = std::move(o.layer_node_ids_);
            interior_layer_bcs_      = std::move(o.interior_layer_bcs_);
            layer_kins_              = std::move(o.layer_kins_);
            local_solve_engine_      = o.local_solve_engine_;
            //  The source's engine captured the source `this`: drop it.
            o.reset_local_engine_();
            repoint_snes_context_();
        }
        return *this;
    }

    /// Saved state of the local model, enough to undo the steps solved after it (see checkpoint).
    ///
    /// It holds the face kinematics, the solver path settings and, once the model exists, the
    /// material state and copies of the solution and imposed vectors. It does not hold the
    /// interior planes of the layers mode, the step count or the crack data.
    struct Checkpoint {
        petsc::OwnedVec u{};  ///< copy of the free-DOF solution U_ [L]; empty before the model
        petsc::OwnedVec prescribed{};  ///< copy of the imposed vector [L]; empty before the model
        std::optional<ModelCheckpointT> model{};  ///< material and state checkpoint of the model
        SectionKinematics face_a{};  ///< kinematics imposed on face_a
        SectionKinematics face_b{};  ///< kinematics imposed on face_b
        bool has_model{false};  ///< true when the model had been built
        bool substep{false};  ///< whether every step was solved by sub-steps (is_substepping)
        bool adaptive_subsequent_steps{false};  ///< whether failed full steps were retried
        bool adaptive_subsequent_skip_full_step{false};  ///< whether full steps were skipped
        int num_failures{0};  ///< consecutive full-step failures
        double next_fraction{1.0};  ///< first sub-step fraction of the next sub-stepped solve [-]
        double grow_factor{2.0};  ///< sub-step growth factor [-]
    };

    /// Checkpoint type that the LocalModel concept requires.
    using checkpoint_type = Checkpoint;


    /// Sets the first ramp, which loads the block from zero to the first imposed values.
    ///
    /// With max_bisect > 0, or with sub-stepping on, the first ramp is adaptive: first fraction
    /// 1/N, max_bisect halvings and max(adaptive sub-step cap, N·(max_bisect + 1)) sub-steps.
    /// Otherwise it takes N equal increments and stops at the first one that fails.
    ///
    /// \param num_steps   N, the number of increments [-]
    /// \param max_bisect  halvings allowed; 0 selects the fixed increments
    /// \pre num_steps ≥ 1 (not checked; with 0 and no bisection the first ramp solves nothing)
    void set_incremental_params(int num_steps, int max_bisect) {
        first_step_increments_ = num_steps;
        first_step_bisect_     = max_bisect;
    }

    /// Sets the beam local axes that orient the VTK output; the solve does not use them.
    ///
    /// \param ex  axis e_x in global components [-]
    /// \param ey  axis e_y in global components [-]
    /// \param ez  axis e_z in global components [-]
    void set_local_axes(const std::array<double,3>& ex,
                        const std::array<double,3>& ey,
                        const std::array<double,3>& ez) {
        local_ex_ = ex; local_ey_ = ey; local_ez_ = ez;
    }

    /// Stores rebar steel parameters that no member reads.
    ///
    /// It has no effect on the model: the bars take their material from the rebar factory given
    /// to the constructor (by default E_s = 200000 MPa, f_y = 420 MPa, b = 0.01).
    ///
    /// \param E   steel modulus [F/L²]
    /// \param fy  yield stress [F/L²]
    /// \param b   hardening ratio [-]
    void set_rebar_material(double E, double fy, double b) {
        rebar_E_ = E; rebar_fy_ = fy; rebar_b_ = b;
    }

    /// Solves every later step, and the first ramp, by adaptive sub-steps.
    ///
    /// The imposed displacement is ramped in sub-steps that grow and are bisected; no arc-length
    /// constraint is involved.
    ///
    /// \param flag  true turns the sub-stepped path on, false back to the full step
    void enable_arc_length(bool flag = true) { use_arc_length_ = flag; }
    /// Sets how many consecutive full-step failures switch the sub-stepped path on for good.
    ///
    /// The count applies only while failed full steps are not retried by sub-steps.
    ///
    /// \param t  number of consecutive failures (default 3)
    void set_arc_length_threshold(int t) { arc_length_threshold_ = t; }
    /// Retries a failed full step by sub-steps from the last accepted state.
    ///
    /// \param flag  true enables the retry; it also clamps the next first fraction to [10⁻¹², 1]
    void enable_adaptive_subsequent_steps(bool flag = true) noexcept {
        adaptive_subsequent_steps_ = flag;
        if (flag) {
            last_good_frac_ = std::clamp(last_good_frac_, 1.0e-12, 1.0);
        }
    }
    /// Goes straight to sub-steps, without a full-step attempt, when the retry is enabled.
    ///
    /// \param flag  true skips the full step
    void skip_subsequent_full_step_when_adaptive(bool flag = true) noexcept {
        adaptive_subsequent_skip_full_step_ = flag;
    }
    /// Sets the factor that enlarges the next sub-step after an easy one.
    ///
    /// \param factor  growth factor [-], clamped to [1, 16]; NaN counts as 1
    void set_adaptive_growth_factor(double factor) noexcept {
        if (!(factor >= 1.0)) {
            factor = 1.0;
        }
        adaptive_growth_factor_ = std::min(factor, 16.0);
    }
    /// Sets the iteration counts that grow or shrink the next sub-step.
    ///
    /// A sub-step that converges in at most easy_iterations grows the next one by the growth
    /// factor; one that needs at least hard_iterations shrinks it by hard_shrink_factor.
    ///
    /// \param easy_iterations     easy limit, at least 0
    /// \param hard_iterations     hard limit, raised to easy_iterations + 1 if smaller
    /// \param hard_shrink_factor  shrink factor [-], clamped to [10⁻³, 1]
    void set_adaptive_iteration_controller(
        int easy_iterations,
        int hard_iterations,
        double hard_shrink_factor = 0.5) noexcept
    {
        adaptive_easy_iteration_threshold_ = std::max(0, easy_iterations);
        adaptive_hard_iteration_threshold_ =
            std::max(adaptive_easy_iteration_threshold_ + 1,
                     hard_iterations);
        adaptive_hard_iteration_shrink_factor_ =
            std::clamp(hard_shrink_factor, 1.0e-3, 1.0);
    }
    /// Sets the first sub-step fraction of the next sub-stepped solve; later solves start from
    /// the fraction the previous one reached.
    ///
    /// \param fraction  fraction of the macro increment [-], clamped to [10⁻¹², 1]
    void set_adaptive_initial_step_fraction(double fraction) noexcept {
        last_good_frac_ = std::clamp(fraction, 1.0e-12, 1.0);
    }
    /// Sets the limits of a sub-stepped solve of a later step.
    ///
    /// \param max_substeps    accepted sub-steps allowed, at least 1
    /// \param max_bisections  halvings of the first fraction allowed, at least 1
    void set_adaptive_substepping_limits(int max_substeps,
                                         int max_bisections) noexcept
    {
        adaptive_max_substeps_ = std::max(1, max_substeps);
        adaptive_max_bisections_ = std::max(1, max_bisections);
    }

    /// Sets the tail rescue of a sub-stepped ramp that stops short (solve_ramp_with_tail_rescue_).
    ///
    /// \param max_attempts        rescues allowed per ramp, at least 0; 0 disables them
    /// \param progress_threshold  share of the span the ramp must have reached [-], in [0, 1]
    /// \param substep_bonus       extra sub-steps per attempt, at least 0
    /// \param bisection_bonus     extra halvings per attempt, at least 0
    /// \param initial_fraction    first sub-step of a rescue, as a fraction of the remaining span
    ///                            [-], clamped to [10⁻¹², 1]
    void set_adaptive_tail_rescue_policy(int max_attempts,
                                         double progress_threshold,
                                         int substep_bonus,
                                         int bisection_bonus,
                                         double initial_fraction = 0.5) noexcept
    {
        adaptive_tail_rescue_attempts_ = std::max(0, max_attempts);
        adaptive_tail_rescue_progress_threshold_ =
            std::clamp(progress_threshold, 0.0, 1.0);
        adaptive_tail_rescue_substep_bonus_ = std::max(0, substep_bonus);
        adaptive_tail_rescue_bisection_bonus_ = std::max(0, bisection_bonus);
        adaptive_tail_rescue_initial_fraction_ =
            std::clamp(initial_fraction, 1.0e-12, 1.0);
    }
    /// Whether every step is solved by sub-steps, set by enable_arc_length or by the automatic
    /// switch after repeated full-step failures.
    [[nodiscard]] bool is_substepping() const noexcept { return use_arc_length_; }

    /// Sets the smallest crack opening that the crack summaries count and the VTK crack files show.
    ///
    /// The detailed records of cracks() are not filtered.
    ///
    /// \param thr  opening threshold, in the strain units of the material [-] (default 0.5·10⁻³)
    void set_min_crack_opening(double thr) noexcept { min_crack_opening_ = thr; }

    /// Sets the tie stiffness α of the bar ties.
    ///
    /// \param alpha  α [F/L]; large compared with the bar and cell stiffness (default 10⁶)
    /// \pre called before the first solve_step (not checked): the SNES residual and Jacobian keep
    ///      the α they had when the model was built, while the regularized driver and D read the
    ///      current one
    void set_penalty_alpha(double alpha) noexcept { alpha_penalty_ = alpha; }

    /// Selects the force law of the bar ties: linear penalty or bond slip (rc::BondSlip).
    ///
    /// With bond slip each tie component carries f(g) = α[r g + (1 − r) s tanh(g/s)], linear
    /// with stiffness α at small slip and r α at large slip; the adaptive variant lets s grow and r
    /// fall with |g|. The law has no history. The SNES Jacobian and the condensed section tangent
    /// D both use its tangent k(g) = df/dg at the current gap, as rc::BondSlip::evaluate returns
    /// it (clamped at zero), so D includes the bond law.
    ///
    /// \param enabled                                  true selects bond slip, false the linear α g
    /// \param slip_reference_m                         reference slip s₀ [L] in m; |s₀| floored at
    ///                                                 10⁻¹²
    /// \param residual_stiffness_ratio                 r₀ [-], clamped to [0, 1]
    /// \param adaptive_slip_reference_max_factor       limit s(∞)/s₀ [-]; > 1 enables adaptation
    /// \param adaptive_residual_stiffness_ratio_floor  limit r(∞) [-]; ≥ 0 enables adaptation,
    ///                                                 negative keeps r = r₀
    /// \pre called before the first solve_step (not checked), for the same reason as
    ///      set_penalty_alpha
    void set_penalty_bond_slip_regularization(
        bool enabled,
        double slip_reference_m = 5.0e-4,
        double residual_stiffness_ratio = 0.2,
        double adaptive_slip_reference_max_factor = 1.0,
        double adaptive_residual_stiffness_ratio_floor = -1.0) noexcept
    {
        penalty_coupling_law_.bond_slip_regularization = enabled;
        penalty_coupling_law_.slip_scale =
            std::max(std::abs(slip_reference_m), 1.0e-12);
        penalty_coupling_law_.residual_ratio =
            std::clamp(residual_stiffness_ratio, 0.0, 1.0);
        penalty_coupling_law_.adaptive_slip_regularization =
            adaptive_slip_reference_max_factor > 1.0 ||
            adaptive_residual_stiffness_ratio_floor >= 0.0;
        penalty_coupling_law_.adaptive_slip_reference_max_factor =
            std::max(1.0, adaptive_slip_reference_max_factor);
        penalty_coupling_law_.adaptive_residual_stiffness_ratio_floor =
            adaptive_residual_stiffness_ratio_floor;
    }

    /// Sets the iteration cap and the residual tolerances of a local solve.
    ///
    /// A solve converges when ‖R‖₂ ≤ atol or ‖R‖₂ ≤ rtol·‖R₀‖₂; SNES also accepts a step that
    /// meets its default step-size test. A solve that reaches max_it without converging fails and
    /// is not accepted (solve_step says how a failed step is reported).
    ///
    /// \param max_it  iteration cap (default 50)
    /// \param atol    absolute tolerance [F] (default 10⁻⁶)
    /// \param rtol    relative tolerance [-] (default 10⁻²)
    /// \pre called before the first solve_step for the SNES driver (not checked): SNES receives
    ///      the tolerances once, when it is created; the regularized driver reads them again at
    ///      every restart
    void set_snes_params(int max_it, double atol, double rtol) noexcept {
        snes_max_it_ = max_it;
        snes_atol_   = atol;
        snes_rtol_   = rtol;
    }

    /// Sets whether a converged full step commits the material history.
    ///
    /// With false, a converged full step only synchronizes the displacement and the caller
    /// commits (commit). Sub-stepped solves and the first ramp commit every accepted sub-step
    /// whatever this flag says.
    ///
    /// \param enabled  true commits (the default)
    void set_auto_commit(bool enabled) noexcept { auto_commit_ = enabled; }
    /// Whether a converged full step commits the material history.
    [[nodiscard]] bool commit_rule() const noexcept { return auto_commit_; }

    /// Logs one line per full-step solve (residual norm, iterations, SNES reason) at
    /// util::Level::info, under the source "fe2::ContinuumLocal".
    ///
    /// \param enabled  true logs the line, which util::Log still filters by level; the trace
    ///                 changes no result (default false)
    void set_solve_trace(bool enabled) noexcept { trace_solves_ = enabled; }

    /// Turns the layers mode on or off: Dirichlet planes at every element level, not only at the
    /// two faces.
    ///
    /// Each level k = 0..nz takes the full plane-section values of the macro section sampled at
    /// stations()[k]; the quadratic mid-levels stay free. The macro side must then drive the block
    /// with drive_profile before the first solve_step.
    ///
    /// \param enabled  true clamps the element levels
    /// \pre called before the first solve_step (not checked): the set of constrained DOFs is fixed
    ///      when the model is built
    void set_interior_kinematics(bool enabled)
    {
        use_interior_kinematics_ = enabled;
        if (enabled) {
            cache_layer_nodes_();
        }
    }

    /// Whether the layers mode is on.
    [[nodiscard]] bool has_layers() const noexcept
    {
        return use_interior_kinematics_;
    }

    /// Stations ξ_k ∈ [−1, 1] of the element levels, k = 0..nz, where drive_profile expects one
    /// section each.
    ///
    /// ξ_k = 2 z_k/L − 1, with z_k the axial coordinate of grid index step·k and L the block
    /// length; a biased grid gives uneven stations. With quadratic cells only the element edges
    /// are listed, not the mid-levels.
    ///
    /// \return nz + 1 stations [-], from −1 to 1
    [[nodiscard]] std::vector<double> stations() const
    {
        std::vector<double> stations;
        const auto& grid = sub_->grid;
        const double length = std::max(grid.length, 1.0e-30);
        stations.reserve(static_cast<std::size_t>(grid.num_cells_z) + 1u);
        for (int k = 0; k <= grid.num_cells_z; ++k) {
            stations.push_back(
                2.0 * grid.z(grid.step * k) / length - 1.0);
        }
        return stations;
    }

    /// Drives the block with one macro section per element level.
    ///
    /// In layers mode the first and last sections drive face_a and face_b as drive() does, and
    /// each interior level k gets the plane-section Dirichlet values of kins[k]. Otherwise only
    /// the first and last sections are used, through drive(). The imposed vector is written by
    /// the next solve_step.
    ///
    /// \param kins  sections in the order of stations(): nz + 1 of them in layers mode, at least
    ///              2 otherwise
    /// \throws std::invalid_argument when kins has fewer than 2 sections, or, in layers mode, not
    ///         one per element level
    /// \throws std::runtime_error when a face or level node list does not match the domain
    void drive_profile(std::span<const SectionKinematics> kins)
    {
        if (kins.size() < 2) {
            throw std::invalid_argument(
                "BasicNonlinearSubModelEvolver::update_kinematics_profile "
                "needs at least the two extreme sections.");
        }
        if (!use_interior_kinematics_) {
            drive(kins.front(), kins.back());
            return;
        }

        cache_layer_nodes_();
        if (kins.size() != layer_node_ids_.size()) {
            throw std::invalid_argument(
                "BasicNonlinearSubModelEvolver::update_kinematics_profile: "
                "expected one SectionKinematics per element-layer level "
                "(kinematic_sample_stations().size()).");
        }

        layer_kins_.assign(kins.begin(), kins.end());
        interior_layer_bcs_.clear();
        interior_layer_bcs_.reserve(layer_node_ids_.size() - 2u);
        for (std::size_t k = 1; k + 1 < layer_node_ids_.size(); ++k) {
            interior_layer_bcs_.push_back(boundary_values(
                kins[k], sub_->domain, layer_node_ids_[k]));
        }
        make_bc_applicator_().update_kinematics(kins.front(), kins.back());
    }

    /// Selects the nonlinear driver of every local solve (see LocalEngine).
    ///
    /// Changing the driver destroys the regularized one; it is rebuilt when first needed. Its
    /// tolerances follow set_snes_params, and acceptance, commit and rollback do not change.
    ///
    /// \param engine  driver
    void set_local_solve_engine(LocalEngine engine) noexcept
    {
        if (engine != local_solve_engine_) {
            local_solve_engine_ = engine;
            reset_local_engine_();
        }
    }

    /// Selected driver of the local solves.
    [[nodiscard]] LocalEngine local_solve_engine() const noexcept
    {
        return local_solve_engine_;
    }

    /// Sets the correction applied to D after it is symmetrized.
    ///
    /// Correction::diagonal_floor (the default) raises every diagonal entry of D below the floor
    /// to the floor; Correction::spd_projection raises every eigenvalue of D below it; every other
    /// Correction leaves D as it is in this local model. A corrected D is reported as regularized
    /// and not consistent. The floor is one number for entries of different dimensions.
    ///
    /// \param policy          correction
    /// \param diagonal_floor  floor, in the units of the diagonal entries of D (default 1)
    void set_regularization_policy(
        Correction policy,
        double diagonal_floor = 1.0) noexcept
    {
        regularization_policy_ = policy;
        diagonal_floor_ = diagonal_floor;
    }

    /// Sets the route that forms D (compute_homogenized_tangent).
    ///
    /// \param mode  condensed (the default; finite differences when the condensation fails),
    ///              checked (condensed, replaced by finite differences when they disagree) or
    ///              fd_only
    void set_tangent_mode(
        TangentMode mode) noexcept
    {
        tangent_mode_ = mode;
    }

    /// Sets the largest relative gap between condensed and finite-difference D in checked mode.
    ///
    /// The gap is ‖Ŝ(D_c − D_fd)‖ / max(1, ‖Ŝ D_c‖, ‖Ŝ D_fd‖), Frobenius norm, with Ŝ the row and
    /// column scaling of the validation norm.
    ///
    /// \param tolerance  tolerance [-], at least 0 (default 0.1)
    void set_tangent_validation_relative_tolerance(
        double tolerance) noexcept
    {
        tangent_validation_relative_tolerance_ = std::max(0.0, tolerance);
    }

    /// Sets the largest gap of a single column between condensed and finite-difference D in
    /// checked mode.
    ///
    /// \param tolerance  tolerance [-], at least 0 (default 0.5)
    void set_tangent_validation_max_column_tolerance(
        double tolerance) noexcept
    {
        tangent_validation_max_column_tolerance_ = std::max(0.0, tolerance);
    }

    /// Sets the scaling of the gaps measured in checked mode.
    ///
    /// \param norm  validation norm (default Norm::state_weighted)
    void set_tangent_validation_norm(
        Norm norm) noexcept
    {
        tangent_validation_norm_ = norm;
    }

    /// Selects the forces that response() returns.
    ///
    /// Homogenization::reaction (the default) returns the face_b reactions, consistent with D.
    /// Homogenization::volume_average returns the estimate of average_resultants instead; D stays
    /// the reaction one, so such responses are flagged as not consistent.
    ///
    /// \param op  force operator
    void set_homogenization_operator(Homogenization op) noexcept
    {
        homogenization_operator_ = op;
    }

    /// Force operator of response().
    [[nodiscard]] Homogenization homogenization_operator()
        const noexcept
    {
        return homogenization_operator_;
    }

    /// Route that forms D.
    [[nodiscard]] TangentMode tangent_mode()
        const noexcept
    {
        return tangent_mode_;
    }

    /// Largest relative gap of checked mode [-].
    [[nodiscard]] double tangent_validation_relative_tolerance()
        const noexcept
    {
        return tangent_validation_relative_tolerance_;
    }

    /// Largest column gap of checked mode [-].
    [[nodiscard]] double tangent_validation_max_column_tolerance()
        const noexcept
    {
        return tangent_validation_max_column_tolerance_;
    }

    /// Scaling of the gaps of checked mode.
    [[nodiscard]] Norm tangent_validation_norm()
        const noexcept
    {
        return tangent_validation_norm_;
    }

    /// Callback that receives the element container of the model, concrete cells first and then
    /// the truss bars, to inject macro material history (for example inject_material_state).
    using StateTransferCallback =
        std::function<void(typename MixedModel::container_type&)>;

    /// Registers the callback that the first solve_step calls once, after the model and the
    /// solver are built and before the first ramp.
    ///
    /// \param cb  callback; an empty one disables the transfer
    void set_state_transfer(StateTransferCallback cb) {
        state_transfer_callback_ = std::move(cb);
    }

    /// Commits the material history at the current solution; the same as commit().
    void commit_trial_state() {
        commit();
    }

    /// Saves the state needed to undo the steps solved after this call.
    ///
    /// Once the model exists the checkpoint copies the solution and imposed vectors and the
    /// model's material state; before that it holds only the face kinematics and the settings.
    ///
    /// \return a checkpoint that owns its PETSc vectors
    /// \throws petsc::Error when a vector copy fails
    [[nodiscard]] checkpoint_type checkpoint() const {
        checkpoint_type checkpoint;
        checkpoint.face_a = sub_->face_a;
        checkpoint.face_b = sub_->face_b;
        checkpoint.has_model = model_ready_;
        checkpoint.substep = use_arc_length_;
        checkpoint.adaptive_subsequent_steps = adaptive_subsequent_steps_;
        checkpoint.adaptive_subsequent_skip_full_step =
            adaptive_subsequent_skip_full_step_;
        checkpoint.num_failures = consecutive_divergences_;
        checkpoint.next_fraction = last_good_frac_;
        checkpoint.grow_factor = adaptive_growth_factor_;

        if (model_ready_ && U_ && model_) {
            checkpoint.model.emplace(model_->checkpoint());
            FALL_N_PETSC_CHECK(VecDuplicate(U_,
                                            checkpoint.u.ptr()));
            FALL_N_PETSC_CHECK(VecCopy(U_,
                                       checkpoint.u.get()));
            FALL_N_PETSC_CHECK(VecDuplicate(model_->prescribed(),
                                            checkpoint.prescribed.ptr()));
            FALL_N_PETSC_CHECK(VecCopy(model_->prescribed(),
                                       checkpoint.prescribed.get()));
        }

        return checkpoint;
    }

    /// Returns the local model to a checkpoint.
    ///
    /// The face kinematics and the solver path settings always come back. A checkpoint taken
    /// before the model existed discards the model, so the next solve_step rebuilds it from zero.
    /// Otherwise the material state, U_ and the imposed vector are restored (U_ set to zero and
    /// the imposed vector rewritten from the faces when the checkpoint lacks them) and the model's
    /// displacement is synchronized. The interior planes of the layers mode are not restored.
    ///
    /// \param checkpoint  a checkpoint of this object
    /// \pre if the checkpoint holds a model, this object still has its model (not checked; without
    ///      one, only the kinematics and the settings are restored)
    /// \throws petsc::Error when a vector copy fails
    void restore(const checkpoint_type& checkpoint) {
        make_bc_applicator_().update_kinematics(
            checkpoint.face_a, checkpoint.face_b);
        engine_reseed_needed_ = true;   // U_ will change: restart the regularized driver
        use_arc_length_ = checkpoint.substep;
        adaptive_subsequent_steps_ = checkpoint.adaptive_subsequent_steps;
        adaptive_subsequent_skip_full_step_ =
            checkpoint.adaptive_subsequent_skip_full_step;
        consecutive_divergences_ = checkpoint.num_failures;
        last_good_frac_ = checkpoint.next_fraction;
        adaptive_growth_factor_ = checkpoint.grow_factor;

        if (!checkpoint.has_model) {
            reset_transient_model_();
            return;
        }

        if (!model_ || !U_) {
            return;
        }

        if (checkpoint.model) {
            model_->restore(*checkpoint.model);
        } else {
            make_state_ops_().revert();
        }

        if (checkpoint.u) {
            FALL_N_PETSC_CHECK(VecCopy(checkpoint.u.get(), U_));
        } else {
            FALL_N_PETSC_CHECK(VecSet(U_, 0.0));
        }

        if (checkpoint.prescribed) {
            FALL_N_PETSC_CHECK(VecCopy(checkpoint.prescribed.get(),
                                       model_->prescribed()));
        } else {
            make_bc_applicator_().write_values();
        }

        make_state_ops_().sync();
        model_ready_ = true;
    }


    /// Drives the two end faces with macro section kinematics.
    ///
    /// Stores kin_A as face_a and kin_B as face_b and rebuilds their Dirichlet lists: every face
    /// node takes the plane-section displacement of its section at its position
    /// (boundary_values). The imposed vector is written by the next solve_step; in layers mode the
    /// interior planes keep their values (drive_profile updates them).
    ///
    /// \param kin_A  kinematics of face_a, the z_min end
    /// \param kin_B  kinematics of face_b, the z_max end
    /// \throws std::runtime_error when the face node lists are empty or do not match the domain
    void drive(const SectionKinematics& kin_A,
                           const SectionKinematics& kin_B)
    {
        make_bc_applicator_().update_kinematics(kin_A, kin_B);
    }


    /// Solves the block for the face kinematics last given; call it once per staggered iteration.
    ///
    /// The first call builds the model and ramps it from zero to the imposed values (first ramp,
    /// set_incremental_params). Later calls solve the step from the last solution: a full step
    /// first, then sub-steps when it fails and the retry is on, or sub-steps only when
    /// is_substepping(). The call does not write VTK nor advance the step count (finish_step
    /// does); it stores the report and the crack summary of the reached state (trial_cracks).
    ///
    /// A local solve converges when the driver returns a positive SNES reason (‖R‖₂ ≤ atol,
    /// ‖R‖₂ ≤ rtol·‖R₀‖₂, or the SNES step-size test). A solve that reaches the iteration cap
    /// fails (SNES_DIVERGED_MAX_IT, cause newton_diverged) and is never committed as converged:
    ///  - a failed full step is rolled back: U_, the imposed vector and the material return to
    ///    the start of the step, while the faces keep the target kinematics for the next attempt;
    ///  - a sub-stepped solve keeps its accepted sub-steps committed and rolls back only the
    ///    failed remainder;
    ///  - the first ramp keeps its converged increments and the model counts as built.
    /// The failure is reported, not thrown: SolveReport::converged is false, ::progress is the
    /// fraction of the step reached (0 for a failed full step), ::failure and ::reason give the
    /// cause, and the caller may restore a checkpoint.
    ///
    /// \return report of the solve: route, convergence, iterations, residual, sub-steps, cuts,
    ///         rescues, reached fraction, failure data, averages and crack counts
    /// \throws std::runtime_error from the first call when the layers mode is on and
    ///         drive_profile was never called
    /// \throws petsc::Error when a PETSc call fails
    SolveReport solve_step(double /*time*/) {

        SolveReport result;

        if (!model_ready_)
            result = first_solve();
        else
            result = subsequent_solve();

        last_solve_result_ = result;
        if (model_ready_ && model_ && U_) {
            last_attempted_crack_summary_ =
                CrackReport<MixedModel>::collect(
                    *model_, *sub_, U_, min_crack_opening_, false)
                    .report;
        } else {
            last_attempted_crack_summary_ = {};
        }

        // The detailed crack data, the VTK output and the step count wait for finish_step, so
        // the staggered iterations of one macro step neither repeat them nor advance the count.

        return result;
    }

    /// Closes an accepted macro step: collects the crack data, writes VTK when scheduled and
    /// advances the step count.
    ///
    /// VTK is written, and the detailed crack records kept, when vtk_interval() > 0 and the step
    /// count is a multiple of it; the crack summary is refreshed every call.
    ///
    /// \param time  time of the macro step, as the analysis counts it, written in the VTK series
    void finish_step(double time) {
        const bool scheduled_vtk =
            vtk_interval_ > 0 && step_count_ % vtk_interval_ == 0;
        collect_crack_data(scheduled_vtk);

        if (scheduled_vtk)
            write_vtk_snapshot_(time, step_count_);

        ++step_count_;
    }

    /// Writes the VTK files of the current state at once, whatever the interval, with the detailed
    /// crack records.
    ///
    /// The step count does not change.
    ///
    /// \param time  time written in the VTK series
    /// \param step  index that names the files
    /// \return status "written" with the paths of the files and the number of crack records, or
    ///         status "not_initialized" before the first solve_step
    [[nodiscard]] fe2::VtkReport write_vtk(
        double time,
        int step,
        double /*visual_scale*/ = 0.0)
    {
        fe2::VtkReport snapshot{};
        if (!model_ready_ || !model_ || !U_) {
            snapshot.status = "not_initialized";
            return snapshot;
        }

        collect_crack_data(/*retain_detail=*/true);
        write_vtk_snapshot_(time, step);
        snapshot.written = true;
        snapshot.mesh_path = output_writer_.mesh_path(step);
        snapshot.gauss_path =
            output_writer_.profile() != io::vtk::OutputLevel::minimal
                ? output_writer_.gauss_path(step)
                : std::string{};
        if (output_writer_.profile() != io::vtk::OutputLevel::minimal) {
            const auto mode = output_writer_.crack_filter();
            if (mode == io::vtk::CrackFilter::all ||
                mode == io::vtk::CrackFilter::both)
            {
                snapshot.cracks_path = output_writer_.cracks_path(step);
            }
            if (mode == io::vtk::CrackFilter::visible ||
                mode == io::vtk::CrackFilter::both)
            {
                snapshot.cracks_visible_path =
                    output_writer_.visible_cracks_path(step);
            }
        }
        snapshot.num_cracks = latest_cracks_.size();
        snapshot.status = "written";
        return snapshot;
    }

    /// Closes the VTK series files of the writer.
    void finalize() {
        output_writer_.finalize();
    }

    /// Id of the macro element this block belongs to.
    [[nodiscard]] std::size_t element_id() const noexcept {
        return sub_->element_id;
    }
    /// Number of finish_step calls so far.
    [[nodiscard]] int num_steps() const noexcept { return step_count_; }
    /// Local domain of the block.
    [[nodiscard]] const LocalDomain& domain() const noexcept {
        return *sub_;
    }
    /// Local domain of the block, mutable.
    [[nodiscard]] LocalDomain& domain() noexcept { return *sub_; }
    /// Crack records of the last detailed collection (a finish_step that wrote VTK, or
    /// write_vtk), not filtered by opening; empty after a finish_step without VTK.
    [[nodiscard]] const std::vector<mat::CrackRecord>& cracks() const noexcept {
        return latest_cracks_;
    }
    /// Report of the last solve_step.
    [[nodiscard]] const SolveReport& last_report() const noexcept {
        return last_solve_result_;
    }

    /// Crack summary of the last finish_step or write_vtk, counting openings above the threshold.
    [[nodiscard]] mat::CrackReport crack_summary() const noexcept {
        return latest_crack_summary_;
    }

    /// Crack summary of the state the last solve_step reached, converged or not.
    [[nodiscard]] mat::CrackReport trial_cracks() const noexcept {
        return last_attempted_crack_summary_;
    }


    /// Section tangent D = ∂s/∂e of the face_b reactions at the current state, a 6×6 matrix.
    ///
    /// s = [N, M_y, M_z, V_y, V_z, M_t] are the face_b reactions in the beam frame and
    /// q = [Δu_x, Δθ_y, Δθ_z, Δu_y, Δu_z, Δθ_x] the motion of face_b relative to face_a in that
    /// frame; D is the derivative with respect to e = q/L, with L = ‖x_b − x_a‖ the distance
    /// between the face centroids [L]. The route is the one set_tangent_mode selects.
    ///
    /// Condensation (condensed, checked). K is the local K_T at the current state: the element
    /// K_T plus the tie stiffness, each tie component with the bond-law tangent at its current
    /// gap. It is split into free DOFs f and constrained DOFs c (both faces and, in layers mode,
    /// the interior planes). T (n_c × 6) is the motion of the constrained DOFs for a unit q_j: on
    /// a face_b node at offsets (y, z) from the centroid in the beam frame, R_bᵀ times [1, 0, 0],
    /// [z, 0, 0], [−y, 0, 0], [0, 1, 0], [0, 0, 1] or [0, −z, y]; the face_a and interior rows of T
    /// are zero, so those DOFs stay fixed. Then
    ///
    ///     D = L · Tᵀ (K_cc − K_cf K_ff⁻¹ K_fc) T,
    ///
    /// with K_ff factored by sparse LU. Tᵀ(K_cc − K_cf K_ff⁻¹ K_fc)T = ∂s/∂q is the stiffness per
    /// unit face motion; the factor L turns it into the derivative per unit e = q/L, which is what
    /// the finite-difference route measures.
    ///
    /// Finite differences (fd_only, the fallback of condensed when condensation fails, and the
    /// reference of checked). face_b alone is moved by ±h_j·L in q_j, each state is solved with
    /// the SNES driver from the current solution, and the state is restored after each solve:
    ///
    ///     D ê_j = [s(q + h_j L ê_j) − s(q − h_j L ê_j)] / (2 h_j),
    ///
    /// with h_j = max(β, 10⁻³·max(|q_j|, β))/L and β = max(h·L, 10⁻⁹·max(1, L)). A one-sided
    /// quotient replaces it when one solve fails; the column is invalid when both fail.
    ///
    /// Checked mode forms both (finite differences alone when condensation fails). If the
    /// finite-difference reference has a one-sided or invalid column, it keeps the condensed D
    /// flagged no_reference. Otherwise it keeps the condensed D when the scaled gaps are within
    /// the validation tolerances and returns the finite-difference D when they are not, unless
    /// the perturbations moved the base forces, where it keeps the condensed D flagged
    /// no_reference.
    ///
    /// Every route then records ‖D − Dᵀ‖, symmetrizes D ← ½(D + Dᵀ) and applies the correction
    /// of set_regularization_policy. D inherits the material tangent the elements assemble; the
    /// default Ko–Bathe factory gives the secant one. Entries pairing N or V with an axial or
    /// shear chord strain are [F], those pairing a moment with a rotation measure [F·L²], and the
    /// mixed ones [F·L].
    ///
    /// \param width   section width b [L]; it only scales the gaps of checked mode
    /// \param height  section height h [L]; it only scales the gaps of checked mode
    /// \param h_pert  relative perturbation h [-]; the face motion is about h·L (default 10⁻⁶)
    /// \return D; zero before the first solve_step and in invalid columns
    [[nodiscard]] Eigen::Matrix<double, 6, 6>
    compute_homogenized_tangent([[maybe_unused]] double width,
                                [[maybe_unused]] double height,
                                double h_pert = 1.0e-6)
    {
        return make_local_homogenizer_(width, height)
            .compute_homogenized_tangent(h_pert);
    }


    /// Section forces s = [N, M_y, M_z, V_y, V_z, M_t] at the current state, from the face_b
    /// reactions; the forces D is the tangent of.
    ///
    /// The element internal forces are assembled at the current solution, and the forces f_n on
    /// the face_b Dirichlet nodes are reduced to the face_b centroid x_b and rotated into the
    /// beam frame: F = R_b Σ f_n and M = R_b Σ (x_n − x_b) × f_n. They come from the solved
    /// field, not from stored integration-point state.
    ///
    /// \param width   not used by the reaction operator [L]
    /// \param height  not used by the reaction operator [L]
    /// \return s, forces [F] and moments [F·L]; zero before the first solve_step
    [[nodiscard]] Eigen::Vector<double, 6>
    compute_homogenized_forces([[maybe_unused]] double width,
                               [[maybe_unused]] double height) {
        if (!model_ready_) return Eigen::Vector<double, 6>::Zero();
        return make_local_homogenizer_(width, height)
            .compute_homogenized_forces();
    }

    /// Volume-average estimate of s, a comparison operator that is not consistent with D.
    ///
    /// With σ̄ the unweighted mean stress over every integration point of the model, bars
    /// included, rotated into the beam frame of face_a, and A = b·h: N = A·σ̄₁₁, V_y = A·σ̄₁₂,
    /// V_z = A·σ̄₁₃. The moments are M_y = E_eff·I_y·κ_y and M_z = E_eff·I_z·κ_z, with the
    /// curvatures of face_a, I_y = b h³/12, I_z = h b³/12 and E_eff = σ̄_xx/ε̄_xx in global axes
    /// (moments zero when E_eff ≤ 0); M_t = 0.
    ///
    /// \param width   section width b [L]
    /// \param height  section height h [L]
    /// \return the estimate of s; zero before the first solve_step
    [[nodiscard]] Eigen::Vector<double, 6>
    average_resultants(double width, double height) {
        if (!model_ready_) return Eigen::Vector<double, 6>::Zero();

        SolveReport result = extract_results(true);
        detail::HomogenizedSection hs = detail::average_section(result, *sub_, width, height);

        Eigen::Vector<double, 6> f_hom;
        f_hom << hs.N, hs.My, hs.Mz, hs.Vy, hs.Vz, 0.0;
        return f_hom;
    }


    /// Section tangent D, as the LocalModel concept names it; see compute_homogenized_tangent.
    ///
    /// \param width   section width b [L]
    /// \param height  section height h [L]
    /// \param h_pert  relative perturbation h [-]
    /// \return D
    [[nodiscard]] Eigen::Matrix<double, 6, 6>
    tangent(double width, double height, double h_pert = 1.0e-6) {
        return compute_homogenized_tangent(width, height, h_pert);
    }

    /// Section forces s, as the LocalModel concept names them; see compute_homogenized_forces.
    ///
    /// \param width   section width b [L]
    /// \param height  section height h [L]
    /// \return s
    [[nodiscard]] Eigen::Vector<double, 6>
    resultants(double width, double height) {
        return compute_homogenized_forces(width, height);
    }

    /// Section forces s, tangent D and their diagnostics, the effective operator of the
    /// LocalModel concept.
    ///
    /// s and D are formed as compute_homogenized_forces and compute_homogenized_tangent state.
    /// The status is not_ready before the first solve_step, solve_failed when s and D are both
    /// zero, invalid_operator when a column of D is invalid, ok for an uncorrected condensed D,
    /// and degraded otherwise (finite-difference or corrected D, or no validation reference). With
    /// the volume-average force operator and a usable status, s is replaced by
    /// average_resultants and the response is flagged as not consistent.
    ///
    /// \param width   section width b [L]
    /// \param height  section height h [L]
    /// \param h_pert  relative perturbation h [-] of the finite-difference columns
    /// \return the section response with its tangent diagnostics
    [[nodiscard]] SectionResponse
    response(double width, double height, double h_pert = 1.0e-6) {
        auto response =
            make_local_homogenizer_(width, height).response(h_pert);
        //  Comparison operator: the volume-average estimate replaces the face_b reaction forces,
        //  while D stays the reaction one.
        if (homogenization_operator_ == Homogenization::volume_average
            && model_ready_
            && response.status != ResponseStatus::not_ready
            && response.status != ResponseStatus::solve_failed)
        {
            response.forces = average_resultants(width, height);
            response.homogenization = Homogenization::volume_average;
            response.consistent = false;
        }
        return response;
    }

    /// Copies the current total displacement (U_ plus the imposed values) into the model's
    /// displacement vector without committing the material history.
    void sync() {
        make_state_ops_().sync();
    }

    /// Commits the material history of every element at the current total displacement and
    /// synchronizes the model's displacement vector.
    void commit() {
        make_state_ops_().commit_state();
    }

    /// Returns the material state of every element to its last commit; the displacement vectors
    /// are not touched.
    void revert() {
        make_state_ops_().revert();
    }


private:

    /// Destroys the PETSc vectors, matrix and SNES that exist and nulls their handles.
    void destroy_petsc_objects() {
        if (U_)             { VecDestroy(&U_);             U_             = nullptr; }
        if (R_)             { VecDestroy(&R_);             R_             = nullptr; }
        if (f_ext_)         { VecDestroy(&f_ext_);         f_ext_         = nullptr; }
        if (U_work_)        { VecDestroy(&U_work_);        U_work_        = nullptr; }
        if (imp_work_)      { VecDestroy(&imp_work_);      imp_work_      = nullptr; }
        if (U_checkpoint_)  { VecDestroy(&U_checkpoint_);  U_checkpoint_  = nullptr; }
        if (imp_checkpoint_){ VecDestroy(&imp_checkpoint_);imp_checkpoint_= nullptr; }
        if (J_)     { MatDestroy(&J_);     J_     = nullptr; }
        if (snes_)  { SNESDestroy(&snes_); snes_  = nullptr; }
    }

    /// Re-points the SNES context to this object's ties after a move; the heap Context and its
    /// SNES came along, but its tie pointer still named the source member.
    void repoint_snes_context_() noexcept {
        if (ctx_) {
            ctx_->penalty_couplings = &penalty_couplings_;
        }
    }


    /// Writes the face Dirichlet values, and in layers mode the interior plane values, into the
    /// imposed vector of the model; every other entry becomes zero.
    void write_imposed_values() {
        make_bc_applicator_().write_values();
    }


    /// 1D Lagrange shape function on [−1, 1]: linear for n = 2, quadratic for n = 3.
    ///
    /// n = 2: N₀ = (1 − t)/2, N₁ = (1 + t)/2. n = 3, nodes at −1, 0, 1: N₀ = t(t − 1)/2,
    /// N₁ = (1 − t)(1 + t), N₂ = t(t + 1)/2.
    ///
    /// \param n  number of nodes, 2 or 3; any other value is treated as 3
    /// \param i  local node index; out of range gives 0 for n = 3
    /// \param t  natural coordinate [-]
    /// \return N_i(t) [-]
    static double shape_value_1d(int n, int i, double t) noexcept {
        if (n == 2)
            return (i == 0) ? (1.0 - t) * 0.5 : (1.0 + t) * 0.5;
        switch (i) {
            case 0: return t * (t - 1.0) * 0.5;
            case 1: return (1.0 - t) * (1.0 + t);
            case 2: return t * (t + 1.0) * 0.5;
            default: return 0.0;
        }
    }


    /// Builds the ties of the interior bar nodes to their host cells.
    ///
    /// For every bar node except the two end nodes, which carry the face Dirichlet values, the
    /// tie stores the bar node point and the pairs (host node point, N_a) with
    /// N_a = N_i(ξ) N_j(η) N_k(ζ) at the parent coordinates of the bar node in its host cell,
    /// keeping |N_a| > 10⁻¹⁵. The 1D functions are linear for a step-1 grid and quadratic for a
    /// step-2 grid, so a step-2 host is interpolated with the 27-node tensor product, hex20 cells
    /// included, whose face-centre and body-centre grid nodes belong to no cell. It logs one
    /// summary line at util::Level::info.
    void compute_penalty_couplings() {
        penalty_couplings_.clear();

        if (!sub_->has_rebar() || sub_->rebar_embeddings.empty())
            return;

        const auto& grid = sub_->grid;
        const int step   = grid.step;
        const int nz     = grid.num_cells_z;
        const int n_per  = (step == 1) ? 2 : 3;  // nodes per element dir

        const std::size_t num_bars = sub_->rebar_diameters.size();
        const std::size_t rpb =
            static_cast<std::size_t>(step * nz + 1);

        auto& domain = sub_->domain;

        for (std::size_t b = 0; b < num_bars; ++b) {
            for (std::size_t iz_sub = 0; iz_sub < rpb; ++iz_sub) {
                // The end nodes carry the face Dirichlet values.
                if (iz_sub == 0 || iz_sub == rpb - 1)
                    continue;

                const std::size_t idx = b * rpb + iz_sub;
                const auto& emb = sub_->rebar_embeddings[idx];

                PetscInt rebar_sieve =
                    domain.node(static_cast<std::size_t>(
                        emb.node)).plex_id.value();

                rc::Tie pc;
                pc.bar_id = rebar_sieve;

                for (int i2 = 0; i2 < n_per; ++i2) {
                    for (int i1 = 0; i1 < n_per; ++i1) {
                        for (int i0 = 0; i0 < n_per; ++i0) {
                            int gix = step * emb.host_elem_ix + i0;
                            int giy = step * emb.host_elem_iy + i1;
                            int giz = step * emb.host_elem_iz + i2;

                            PetscInt hnid = grid.node_id(gix, giy, giz);
                            PetscInt hsieve =
                                domain.node(static_cast<std::size_t>(hnid))
                                      .plex_id.value();

                            double Ni =
                                shape_value_1d(n_per, i0, emb.xi)
                              * shape_value_1d(n_per, i1, emb.eta)
                              * shape_value_1d(n_per, i2, emb.zeta);

                            if (std::abs(Ni) > 1e-15)
                                pc.weights.emplace_back(hsieve, Ni);
                        }
                    }
                }

                penalty_couplings_.push_back(std::move(pc));
            }
        }

        if (penalty_coupling_law_.bond_slip_regularization) {
            util::info("fe2::ContinuumLocal",
                "[SubModel {}] Bond-slip coupling: {} interior rebar "
                "nodes, α0 = {:.1e}, αr/α0 = {:.2f}, s_ref = {:.3e} m",
                sub_->element_id,
                penalty_couplings_.size(),
                alpha_penalty_,
                penalty_coupling_law_.residual_ratio,
                penalty_coupling_law_.slip_scale);
            if (penalty_coupling_law_.adaptive_slip_regularization) {
                util::info("fe2::ContinuumLocal",
                    "[SubModel {}] Adaptive bond-slip: s_ref_max/s_ref = "
                    "{:.2f}, αr_floor/α0 = {:.2f}",
                    sub_->element_id,
                    penalty_coupling_law_
                        .adaptive_slip_reference_max_factor,
                    penalty_coupling_law_
                        .adaptive_residual_stiffness_ratio_floor);
            }
        } else {
            util::info("fe2::ContinuumLocal",
                "[SubModel {}] Penalty coupling: {} interior "
                "rebar nodes, α = {:.1e}",
                sub_->element_id,
                penalty_couplings_.size(),
                alpha_penalty_);
        }
    }


    /// Creates the persistent solver: U_ (zero), the work and rollback vectors, the Jacobian
    /// matrix, the heap Context and the SNES with its callbacks.
    ///
    /// The Context takes copies of α and the tie law, and SNES takes the tolerances and the
    /// iteration cap, at this call only. The settings below are applied after SNESSetFromOptions,
    /// so they override the same options given on the command line without changing PETSc's
    /// global options database; the other options still apply.
    void setup_snes() {
        DM dm = model_->dm();

        DMCreateGlobalVector(dm, &U_);
        VecDuplicate(U_, &R_);
        VecDuplicate(U_, &f_ext_);
        VecDuplicate(U_, &U_work_);
        VecDuplicate(U_, &U_checkpoint_);
        VecDuplicate(model_->prescribed(), &imp_work_);
        VecDuplicate(model_->prescribed(), &imp_checkpoint_);
        DMCreateMatrix(dm, &J_);
        MatSetOption(J_, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE);

        VecSet(U_, 0.0);
        VecSet(f_ext_, 0.0);

        if (!ctx_) {
            ctx_ = std::make_unique<Context>();
        }
        *ctx_ = Context{model_.get(), f_ext_,
                        &penalty_couplings_, alpha_penalty_,
                        penalty_coupling_law_};

        SNESCreate(PETSC_COMM_SELF, &snes_);
        SNESSetFunction(snes_, R_, FormResidual, ctx_.get());
        SNESSetJacobian(snes_, J_, J_, FormJacobian, ctx_.get());
        SNESSetFromOptions(snes_);

        // Settings of this solver only, applied after SNESSetFromOptions so that they win.
        //
        // The L2 line search minimizes ‖F(x + λΔx)‖₂² along the Newton direction. Backtracking
        // (bt) rejects many steps when the material tangent is secant, and the full step
        // (basic) can overshoot into states outside the material domain
        // (SNES_DIVERGED_FUNCTION_DOMAIN). The step-size tolerance and the function-evaluation
        // cap keep the PETSc defaults.
        {
            SNESSetTolerances(snes_, snes_atol_, snes_rtol_, PETSC_DEFAULT,
                              snes_max_it_, PETSC_DEFAULT);
            SNESLineSearch linesearch;
            SNESGetLineSearch(snes_, &linesearch);
            SNESLineSearchSetType(linesearch, SNESLINESEARCHL2);

            //  Direct LU on the local system, with the fill-reducing ordering of PETSc's PCLU
            //  default (nested dissection). PCFactorSetReuseOrdering keeps the ordering across
            //  factorizations, since the sparsity pattern does not change between steps.
            KSP ksp;
            SNESGetKSP(snes_, &ksp);
            KSPSetType(ksp, KSPPREONLY);
            PC pc;
            KSPGetPC(ksp, &pc);
            PCSetType(pc, PCLU);
            PCFactorSetReuseOrdering(pc, PETSC_TRUE);
        }
    }


    /// Builds the model and loads it from zero to the imposed values: the first solve_step.
    ///
    /// Every concrete cell gets a copy of the factory's concrete and every bar cell (2- or 3-node
    /// truss) the factory's steel and its bar area; the face values, and in layers mode the
    /// interior plane values, are prescribed before setup. Then the ties, the SNES and the
    /// optional state transfer, and the first ramp from a zero imposed vector to the target:
    /// adaptive (solve_ramp_with_tail_rescue_) when sub-stepping is on or bisections are allowed,
    /// otherwise N fixed increments that stop at the first failure, which rolls back the material
    /// but leaves U_ and the imposed vector at the failed increment. Converged increments are
    /// committed, and the model counts as built whether or not the ramp converged.
    ///
    /// \return report with route first_ramp
    /// \throws std::runtime_error when the layers mode is on with more than one element layer and
    ///         no interior planes were given
    SolveReport first_solve() {
        // 1. Materials from the factories.
        Material<Policy> mat = concrete_factory_->create();

        // Element list: elem::Continuum cells for the concrete, elem::Truss cells for the bars.
        std::vector<elem::FEM_Element> elems;

        const std::size_t rebar_first = sub_->has_rebar()
            ? sub_->rebar_range.first : sub_->domain.num_cells();

        {
            std::size_t idx = 0;
            for (auto& geom : sub_->domain.cells()) {
                if (idx >= rebar_first) break;
                elems.emplace_back(ContElem{&geom, mat});
                ++idx;
            }
        }

        // Bar cells, num_cells_z per bar, each with the area of its bar.
        if (sub_->has_rebar()) {
            Material<mat::Uniaxial> steel_mat = rebar_factory_->create();

            const int nz = sub_->grid.num_cells_z;
            std::size_t bar_idx = 0;
            for (std::size_t i = sub_->rebar_range.first;
                 i < sub_->rebar_range.end; ++i)
            {
                auto& geom = sub_->domain.cells()[i];
                double area = sub_->rebar_areas[bar_idx / static_cast<std::size_t>(nz)];
                if (sub_->num_bar_nodes == 3) {
                    elems.emplace_back(
                        elem::Truss<3, 3>{&geom, steel_mat, area});
                } else {
                    elems.emplace_back(
                        elem::Truss<3>{&geom, steel_mat, area});
                }
                ++bar_idx;
            }
        }

        model_ = std::make_unique<MixedModel>(sub_->domain, std::move(elems));

        // 2. Dirichlet values; prescribe must precede setup.
        for (const auto& [nid, u] : sub_->bc_a)
            model_->prescribe(nid, {u[0], u[1], u[2]});
        for (const auto& [nid, u] : sub_->bc_b)
            model_->prescribe(nid, {u[0], u[1], u[2]});

        //  Layers mode: the interior element levels are Dirichlet planes too; drive_profile must
        //  have filled their lists.
        if (use_interior_kinematics_) {
            if (interior_layer_bcs_.empty() && sub_->grid.num_cells_z > 1) {
                throw std::runtime_error(
                    "BasicNonlinearSubModelEvolver: interior kinematics "
                    "enabled but update_kinematics_profile() was never "
                    "called before the first solve.");
            }
            for (const auto& bc_list : interior_layer_bcs_)
                for (const auto& [nid, u] : bc_list)
                    model_->prescribe(nid, {u[0], u[1], u[2]});
        }

        model_->setup();

        // 3. Bar ties, then a fresh condensation workspace.
        compute_penalty_couplings();
        condensed_workspace_->reset();

        // 4. Persistent solver and, when selected, the regularized driver.
        setup_snes();
        ensure_local_engine_();
        engine_reseed_needed_ = true;

        // 5. Macro material history into the elements before the ramp, so that the bars start
        //    with their cyclic history and the cells with their initial state.
        if (state_transfer_callback_) {
            state_transfer_callback_(model_->elements());
        }

        // 6. Keep the target imposed vector and ramp to it from zero.
        Vec target;
        VecDuplicate(model_->prescribed(), &target);
        VecCopy(model_->prescribed(), target);
        const int N = first_step_increments_;

        // Size of the target and ramp settings, logged once at debug level.
        {
            PetscReal tnorm;
            VecNorm(target, NORM_INFINITY, &tnorm);
            util::debug("fe2::ContinuumLocal",
                "[first_solve] target ||imposed||_inf = {:.6e}", tnorm);
            util::debug("fe2::ContinuumLocal",
                "[first_solve] N={} increments, snes_max_it={}, atol={:.2e}, rtol={:.2e}",
                N, snes_max_it_, snes_atol_, snes_rtol_);
        }

        Vec imp_zero;
        VecDuplicate(model_->prescribed(), &imp_zero);
        VecSet(imp_zero, 0.0);
        VecCopy(imp_zero, model_->prescribed());

        const bool use_adaptive_first_ramp =
            use_arc_length_ || first_step_bisect_ > 0;
        AdaptiveRampSolveStats adaptive_stats{};
        bool converged = true;
        int completed_substeps = 0;
        int last_reason = 0;
        PetscInt last_nits = 0;
        double last_fnorm = 0.0;
        int total_bisections = 0;
        double minimum_step_fraction =
            (N > 0) ? 1.0 / static_cast<double>(N) : 0.0;
        double failed_target_fraction = 0.0;
        double failed_step_fraction = minimum_step_fraction;
        int failed_substep_index = 0;
        FailureCause failure_cause = FailureCause::none;

        if (use_adaptive_first_ramp) {
            const int max_substeps = std::max(
                adaptive_max_substeps_,
                std::max(1, N) * (std::max(0, first_step_bisect_) + 1));
            adaptive_stats = solve_ramp_with_tail_rescue_(
                imp_zero,
                target,
                (N > 0) ? 1.0 / static_cast<double>(N) : 1.0,
                first_step_bisect_,
                max_substeps,
                false);
            converged = adaptive_stats.converged;
            completed_substeps = adaptive_stats.total_substeps;
            last_reason = adaptive_stats.last_reason;
            last_nits = adaptive_stats.last_snes_iterations;
            last_fnorm = adaptive_stats.last_function_norm;
            total_bisections = adaptive_stats.total_bisections;
            minimum_step_fraction = adaptive_stats.minimum_step_fraction;
            failed_target_fraction = adaptive_stats.failed_target_fraction;
            failed_step_fraction = adaptive_stats.failed_step_fraction;
            failed_substep_index = adaptive_stats.failed_substep_index;
            failure_cause = adaptive_stats.failure_cause;
        } else {
            for (int k = 1; k <= N; ++k) {
                const double p =
                    static_cast<double>(k) / static_cast<double>(N);

                VecCopy(target, model_->prescribed());
                VecScale(model_->prescribed(), p);

                const auto engine_outcome = solve_imposed_state_(p);
                const SNESConvergedReason reason = engine_outcome.reason;
                const PetscInt nits = engine_outcome.iterations;
                const PetscReal fnorm = engine_outcome.function_norm;
                last_reason = static_cast<int>(reason);
                last_nits = nits;
                last_fnorm = static_cast<double>(fnorm);

                util::debug("fe2::ContinuumLocal",
                    "[first_solve] k={}/{} p={:.4f} reason={} iters={} ||F||={:.4e}",
                    k,
                    N,
                    p,
                    static_cast<int>(reason),
                    nits,
                    fnorm);

                if (reason > 0) {
                    commit();
                    completed_substeps = k;
                } else {
                    revert();
                    converged = false;
                    failed_substep_index = completed_substeps + 1;
                    failed_target_fraction =
                        (N > 0)
                            ? static_cast<double>(failed_substep_index)
                                  / static_cast<double>(N)
                            : 0.0;
                    failure_cause = classify_snes_failure_(reason);
                    break;
                }
            }
        }

        VecDestroy(&target);
        VecDestroy(&imp_zero);
        model_ready_ = true;

        const auto material_diagnostics = collect_material_diagnostics_();
        auto result = extract_results(converged);
        result.route = SolveRoute::first_ramp;
        result.failure = converged
            ? FailureCause::none
            : failure_cause;
        result.reason = last_reason;
        result.num_iter = last_nits;
        result.residual_norm = last_fnorm;
        result.num_substeps = completed_substeps;
        result.num_cuts = total_bisections;
        result.num_rescues =
            adaptive_stats.total_tail_rescue_attempts;
        result.progress =
            use_adaptive_first_ramp
                ? adaptive_stats.achieved_fraction
                : ((N > 0)
                       ? static_cast<double>(completed_substeps)
                             / static_cast<double>(N)
                       : 0.0);
        result.rescue_from =
            adaptive_stats.tail_rescue_trigger_fraction;
        result.substepped = use_arc_length_;
        result.failed_index =
            converged ? 0 : failed_substep_index;
        result.failed_target =
            converged
                ? result.progress
                : failed_target_fraction;
        result.failed_step = failed_step_fraction;
        result.min_step = minimum_step_fraction;
        apply_material_diagnostics_(result, material_diagnostics);
        return result;
    }


    /// Solves a later step from the current solution: every solve_step after the first.
    ///
    /// With sub-stepping on, or with the retry on and the full step skipped, it goes to
    /// subsequent_solve_adaptive. Otherwise it writes the imposed values and solves the whole
    /// increment at once from U_. A converged full step commits the material (or only
    /// synchronizes it when commit_rule() is false) and clears the failure count. A failed one
    /// restores U_, the imposed vector and the material to the start of the step; then it retries
    /// by sub-steps when the retry is on, or counts the failure and, at arc_length_threshold_
    /// consecutive failures, turns sub-stepping on for good and retries by sub-steps; otherwise it
    /// returns a report with converged = false and progress 0.
    ///
    /// \return report with route full_step, or the report of the sub-stepped solve
    SolveReport subsequent_solve() {
        if (use_arc_length_)
            return subsequent_solve_adaptive();

        if (adaptive_subsequent_steps_
            && adaptive_subsequent_skip_full_step_)
        {
            util::debug("fe2::ContinuumLocal",
                "[SubModel {}] Skipping full-step SNES; using adaptive "
                "sub-stepping",
                sub_->element_id);
            return subsequent_solve_adaptive();
        }

        // Full step.

        // The regularized driver restarts from U_ with a fresh secant history at every call.
        engine_reseed_needed_ = true;

        // Keep the imposed vector of the start of the step, then write the target one.
        VecCopy(model_->prescribed(), imp_work_);

        write_imposed_values();

        // Keep U_ of the start of the step for the rollback.
        VecCopy(U_, U_work_);

        // The solve starts from the current U_, not from zero.
        const auto engine_outcome = solve_imposed_state_(1.0);
        const SNESConvergedReason reason = engine_outcome.reason;
        const PetscInt nits = engine_outcome.iterations;
        const PetscReal fnorm = engine_outcome.function_norm;

        if (trace_solves_) {
            util::info("fe2::ContinuumLocal",
                "[local-solve] sub={} fnorm={:.3e} iters={} reason={}",
                sub_->element_id,
                static_cast<double>(fnorm),
                static_cast<int>(nits),
                static_cast<int>(reason));
        }

        bool converged = (reason > 0);
        if (converged) {
            if (auto_commit_)
                commit();
            else
                sync();
            consecutive_divergences_ = 0;
        } else {
            VecCopy(U_work_, U_);                          // solution of the start of the step
            VecCopy(imp_work_, model_->prescribed()); // imposed vector of the start of the step
            revert();
            engine_reseed_needed_ = true;   // U_ rolled back: restart the regularized driver

            if (adaptive_subsequent_steps_) {
                util::info("fe2::ContinuumLocal",
                    "[SubModel {}] Full-step SNES diverged; retrying with "
                    "adaptive sub-stepping",
                    sub_->element_id);
                return subsequent_solve_adaptive();
            }

            // Repeated failures turn sub-stepping on for every later step.
            ++consecutive_divergences_;
            if (consecutive_divergences_ >= arc_length_threshold_) {
                use_arc_length_ = true;
                adaptive_subsequent_steps_ = true;
                util::warning("fe2::ContinuumLocal",
                    "[SubModel {}] Auto-enabling adaptive sub-stepping "
                    "after {} consecutive SNES divergences",
                    sub_->element_id,
                    consecutive_divergences_);
                return subsequent_solve_adaptive();
            }
        }

        const auto material_diagnostics = collect_material_diagnostics_();
        auto result = extract_results(converged);
        result.route = SolveRoute::full_step;
        result.failure = converged
            ? FailureCause::none
            : classify_snes_failure_(reason);
        result.reason = static_cast<int>(reason);
        result.num_iter = nits;
        result.residual_norm = static_cast<double>(fnorm);
        result.progress = converged ? 1.0 : 0.0;
        result.substepped = false;
        result.failed_index = converged ? 0 : 1;
        result.failed_target = 1.0;
        result.failed_step = 1.0;
        result.min_step = 1.0;
        apply_material_diagnostics_(result, material_diagnostics);
        return result;
    }


    /// Solves a later step by adaptive sub-steps of the imposed displacement.
    ///
    /// The imposed values are ramped from those of the start of the step to the target
    /// (solve_ramp_with_tail_rescue_), starting from the first fraction the previous sub-stepped
    /// solve left, with the sub-step and halving limits of set_adaptive_substepping_limits; no
    /// arc-length constraint is involved. Accepted sub-steps stay committed even when the ramp
    /// stops short. The failure count is cleared when the ramp converges or accepts at least one
    /// sub-step, and grows otherwise.
    ///
    /// \return report with route substepped and the reached fraction as progress
    SolveReport subsequent_solve_adaptive() {
        // The regularized driver restarts from U_ with a fresh secant history at every call.
        engine_reseed_needed_ = true;

        // 1. Imposed values of the start of the step.
        Vec imp_prev;
        VecDuplicate(model_->prescribed(), &imp_prev);
        VecCopy(model_->prescribed(), imp_prev);

        // 2. Imposed values of the target.
        write_imposed_values();

        Vec imp_target;
        VecDuplicate(model_->prescribed(), &imp_target);
        VecCopy(model_->prescribed(), imp_target);
        const auto stats = solve_ramp_with_tail_rescue_(
            imp_prev,
            imp_target,
            std::clamp(last_good_frac_, 1.0e-12, 1.0),
            adaptive_max_bisections_,
            adaptive_max_substeps_,
            true);

        // 3. Failure count; the ramp already stored the next first fraction.
        if (stats.converged) {
            consecutive_divergences_ = 0;
        } else {
            if (stats.total_substeps > 0) {
                // Partial progress: the accepted sub-steps stay committed.
                consecutive_divergences_ = 0;
            } else {
                ++consecutive_divergences_;
            }
        }

        VecDestroy(&imp_prev);
        VecDestroy(&imp_target);

        const auto material_diagnostics = collect_material_diagnostics_();
        auto result = extract_results(stats.converged);
        result.route = SolveRoute::substepped;
        result.failure = stats.converged
            ? FailureCause::none
            : stats.failure_cause;
        result.reason = stats.last_reason;
        result.num_iter = stats.last_snes_iterations;
        result.residual_norm = stats.last_function_norm;
        result.num_substeps = stats.total_substeps;
        result.num_cuts = stats.total_bisections;
        result.num_rescues =
            stats.total_tail_rescue_attempts;
        result.progress = stats.achieved_fraction;
        result.rescue_from =
            stats.tail_rescue_trigger_fraction;
        result.substepped = true;
        result.failed_target = stats.failed_target_fraction;
        result.failed_step = stats.failed_step_fraction;
        result.min_step = stats.minimum_step_fraction;
        result.failed_index =
            stats.converged ? 0 : stats.failed_substep_index;
        apply_material_diagnostics_(result, material_diagnostics);
        return result;
    }


    /// Field summary of the current state for a solve report.
    ///
    /// It fills the largest |u| of the model's displacement vector, the unweighted means σ̄ and ε̄
    /// of the stress and strain over every integration point at the current solution (concrete
    /// and bar points alike; a bar point adds its axial stress and strain to the xx component),
    /// the largest von Mises stress, the number of points, and E_eff = σ̄_xx/ε̄_xx and
    /// G_eff = σ̄_xy/γ̄_xy in global axes (left at zero when the strain is below 10⁻¹⁵).
    ///
    /// \param converged  value stored as SolveReport::converged
    /// \return the report, without route, iteration or failure data
    SolveReport extract_results(bool converged) {
        SolveReport result;
        result.converged = converged;

        // Largest |u| of the model's displacement vector.
        const PetscScalar* arr;
        PetscInt n;
        VecGetLocalSize(model_->displacement(), &n);
        VecGetArrayRead(model_->displacement(), &arr);
        for (PetscInt i = 0; i < n; ++i)
            result.max_displacement = std::max(result.max_displacement,
                                               std::abs(arr[i]));
        VecRestoreArrayRead(model_->displacement(), &arr);

        // Unweighted point means of stress and strain, and the largest von Mises stress.
        Eigen::Vector<double, 6> sum_stress = Eigen::Vector<double, 6>::Zero();
        Eigen::Vector<double, 6> sum_strain = Eigen::Vector<double, 6>::Zero();
        double max_vm = 0.0;

        {
            DM dm = model_->dm();
            Vec u_local;
            DMGetLocalVector(dm, &u_local);
            VecSet(u_local, 0.0);
            DMGlobalToLocal(dm, U_, INSERT_VALUES, u_local);
            VecAXPY(u_local, 1.0, model_->prescribed());

            for (auto& elem : model_->elements()) {
                for (const auto& snap : elem.point_snapshots(u_local)) {
                    sum_stress += snap.stress;
                    sum_strain += snap.strain;

                    const auto& sv = snap.stress;
                    const double vm = std::sqrt(std::max(0.0,
                        sv[0]*sv[0] + sv[1]*sv[1] + sv[2]*sv[2]
                      - sv[0]*sv[1] - sv[1]*sv[2] - sv[0]*sv[2]
                      + 3.0*(sv[3]*sv[3] + sv[4]*sv[4] + sv[5]*sv[5])));
                    max_vm = std::max(max_vm, vm);
                    ++result.num_points;
                }
            }

            DMRestoreLocalVector(dm, &u_local);
        }

        if (result.num_points > 0) {
            const double inv = 1.0 / static_cast<double>(result.num_points);
            result.avg_stress = sum_stress * inv;
            result.avg_strain = sum_strain * inv;
        }
        result.max_von_mises = max_vm;

        constexpr double eps_tol = 1e-15;
        if (std::abs(result.avg_strain[0]) > eps_tol)
            result.E_eff = result.avg_stress[0] / result.avg_strain[0];
        if (std::abs(result.avg_strain[5]) > eps_tol)
            result.G_eff = result.avg_stress[5] / result.avg_strain[5];

        return result;
    }


    /// Collects the crack summary of the current state into both summaries and, with detail, the
    /// crack records with their positions.
    ///
    /// \param retain_detail  true keeps the records of every cracked concrete point in cracks();
    ///                       false leaves cracks() empty
    void collect_crack_data(bool retain_detail = false) {
        if (!model_) {
            latest_cracks_.clear();
            latest_crack_summary_ = {};
            last_attempted_crack_summary_ = {};
            return;
        }
        const auto crack_state =
            CrackReport<MixedModel>::collect(
                *model_, *sub_, U_, min_crack_opening_, retain_detail);
        latest_cracks_ = crack_state.cracks;
        latest_crack_summary_ = crack_state.report;
        last_attempted_crack_summary_ = crack_state.report;
    }


    /// Writes the VTK files of the current state: mesh, points, cracks above the opening
    /// threshold, and the bars with their tie data.
    ///
    /// \param time  time written in the VTK series
    /// \param step  index that names the files
    void write_vtk_snapshot_(double time, int step) {
        output_writer_.write_snapshot(
            time,
            step,
            *model_,
            U_,
            *sub_,
            local_ex_,
            local_ey_,
            local_ez_,
            latest_cracks_,
            min_crack_opening_,
            &penalty_couplings_,
            alpha_penalty_,
            penalty_coupling_law_);
    }

public:

    /// Mean axial strain of every bar at the current solution.
    ///
    /// For bar b, the mean over its num_cells_z bar cells of the axial strain at the first
    /// integration point of each cell.
    ///
    /// \return one strain per bar [-], in the order of the bars of the domain; empty without
    ///         rebar or before the first solve_step
    [[nodiscard]] std::vector<double> rebar_strains() const {
        if (!sub_->has_rebar() || !model_) return {};

        DM dm = model_->dm();
        Vec u_local;
        DMGetLocalVector(dm, &u_local);
        VecSet(u_local, 0.0);
        DMGlobalToLocal(dm, U_, INSERT_VALUES, u_local);
        VecAXPY(u_local, 1.0, model_->prescribed());

        const int nz = sub_->grid.num_cells_z;
        const std::size_t num_bars = sub_->rebar_diameters.size();
        std::vector<double> bar_strains(num_bars, 0.0);

        std::size_t bar_idx = 0;
        for (std::size_t i = sub_->rebar_range.first;
             i < sub_->rebar_range.end; ++i, ++bar_idx)
        {
            auto& elem = model_->elements()[i];
            auto gf = elem.fields(u_local);
            if (!gf.empty() && !gf[0].strain.empty()) {
                std::size_t bar = bar_idx / static_cast<std::size_t>(nz);
                if (bar < num_bars)
                    bar_strains[bar] += gf[0].strain[0]
                                      / static_cast<double>(nz);
            }
        }

        DMRestoreLocalVector(dm, &u_local);
        return bar_strains;
    }
};

/// Continuum local model with small-strain concrete cells.
using NonlinearSubModelEvolver =
    ContinuumLocal<kin::SmallStrain>;
/// Continuum local model with total Lagrangian concrete cells.
using TotalLagrangianNonlinearSubModelEvolver =
    ContinuumLocal<kin::TotalLagrangian>;
/// Continuum local model with updated Lagrangian concrete cells.
using UpdatedLagrangianNonlinearSubModelEvolver =
    ContinuumLocal<kin::UpdatedLagrangian>;
/// Continuum local model with corotational concrete cells.
using CorotationalNonlinearSubModelEvolver =
    ContinuumLocal<kin::detail::Corotational>;

static_assert(LocalModel<NonlinearSubModelEvolver>,
    "NonlinearSubModelEvolver must satisfy the LocalModelAdapter concept");
static_assert(LocalModel<TotalLagrangianNonlinearSubModelEvolver>,
    "TotalLagrangianNonlinearSubModelEvolver must satisfy the LocalModelAdapter concept");
static_assert(LocalModel<UpdatedLagrangianNonlinearSubModelEvolver>,
    "UpdatedLagrangianNonlinearSubModelEvolver must satisfy the LocalModelAdapter concept");
static_assert(LocalModel<CorotationalNonlinearSubModelEvolver>,
    "CorotationalNonlinearSubModelEvolver must satisfy the LocalModelAdapter concept");

//  Value semantics: the local models live in std::vector and std::variant, whose growth
//  relocates them. The SNES context sits behind ctx_ (unique_ptr), so relocation is safe;
//  nothrow keeps std::vector on the move path.
static_assert(std::is_nothrow_move_constructible_v<NonlinearSubModelEvolver>
              && std::is_nothrow_move_assignable_v<NonlinearSubModelEvolver>,
    "NonlinearSubModelEvolver must stay nothrow-movable");
static_assert(!std::is_copy_constructible_v<NonlinearSubModelEvolver>,
    "NonlinearSubModelEvolver owns PETSc objects and must not be copied");


}  // namespace fall_n::fe2

#endif // FALL_N_SRC_RECONSTRUCTION_NONLINEAR_SUB_MODEL_EVOLVER_HH
