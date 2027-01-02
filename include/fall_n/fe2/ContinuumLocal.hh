// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// fe2::ContinuumLocal, the persistent continuum local model of FE² [FeyelChaboche2000_FE2]: a 3D
/// reinforced-concrete block (Ko–Bathe concrete [Ko-Bathe2026_NewConcreteMaterialModel], embedded
/// Menegotto–Pinto bars [MenegottoPinto1973_SteelHysteresis]) driven by the section kinematics of
/// a macro beam, with its nonlinear solve, checkpoint and homogenized section forces and tangent D.
/// fe2::LocalEngine selects the driver [Levenberg1944_LeastSquares] [Marquardt1963_Algorithm].

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include <fall_n/Error.hh>
#include <fall_n/fe2/ContinuumLocalOptions.hh>
#include <fall_n/fe2/Coordinator.hh>
#include <fall_n/fe2/SectionResponse.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/rc/BondSlip.hh>
#include <fall_n/solve/Profile.hh>
#include <fall_n/solve/RegularizedNewton.hh>
#include <fall_n/solve/EnergyMinimizer.hh>
#include <fall_n/petsc/DMLocalVector.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/detail/vec_bytes.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/mat/archive.hh>
#include <fall_n/util/bytes.hh>
#include <fall_n/util/log.hh>

#include <fall_n/mat/spaces.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/FieldSnapshot.hh>
#include <fall_n/rc/detail/KoBatheConcrete.hh>

#include <fall_n/fe2/detail/ReactionHomogenizer.hh>
#include <fall_n/fe2/detail/average.hh>
#include <fall_n/fe2/detail/FaceWriter.hh>
#include <fall_n/mat/CrackRecord.hh>
#include <fall_n/fe2/detail/cracks.hh>
#include <fall_n/fe2/LocalModel.hh>
#include <fall_n/fe2/VtkReport.hh>
#include <fall_n/fe2/detail/VtkWriter.hh>
#include <fall_n/fe2/detail/StateOps.hh>

#include <fall_n/Model.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/kin.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/Truss.hh>
#include <fall_n/Element.hh>

#include <fall_n/io/vtk/ModelExporter.hh>
#include <fall_n/io/vtk/PvdWriter.hh>

namespace fall_n::fe2 {

/// Materials of a continuum local model, prototypes that every element copies.
///
/// The first solve_step gives every concrete cell a copy of `concrete` and every bar cell a
/// copy of `steel`, and a copy of a Material is deep, so the elements start from the virgin
/// state of the prototypes and keep their own history. The prototypes are never evaluated.
/// The fields follow the order of use.
struct Materials {
    /// Concrete of every hexahedral cell, mat::Solid3D. No default: the caller gives it, or
    /// uses the constructor of ContinuumLocal that builds the Ko–Bathe concrete from f'c.
    Material<mat::Solid3D> concrete;
    /// Steel of every bar cell, mat::Uniaxial; Menegotto–Pinto steel with
    /// rc::detail::local_steel (E_s = 200000 MPa, f_y = 420 MPa, b = 0.01) by default. Not
    /// read when the domain has no bars.
    Material<mat::Uniaxial> steel{rc::detail::make_steel()};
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
/// Boundary conditions. face_a, at z_min, and face_b, at z_max, carry Dirichlet values: by
/// default every node of a face, bar end nodes included, takes the plane-section displacement of
/// its SectionKinematics (boundary_values), so each face is a rigid plane. FaceRestraint releases
/// the transverse components of the concrete nodes along one or both section axes, away from
/// the centroidal lines, so that the faces stay plane without restraining the lateral expansion
/// of the block; the forces and D are then those of the components left prescribed. The
/// interior is free unless the layers mode
/// (Interior::layers) also clamps every element level to the macro section sampled there;
/// that removes the free interior modes where the fixed-crack law admits several equilibria and
/// makes D stiffer, because condensation and perturbations keep those planes at their values.
///
/// Rebar. Each interior bar node b is tied to its host cell by a penalty tie with the gap
/// g = u_b − Σ_a N_a u_a per Cartesian component and the force f(g) of rc::BondSlip, a linear
/// α g by default. The local residual is R(u) = f_int(u) + f_tie(u), without external force, and u
/// the free solution plus the imposed values.
///
/// Response. s = [N, M_y, M_z, V_y, V_z, M_t] are the face_b reactions in the beam frame and D =
/// ∂s/∂e their tangent with respect to the chord measures e = q/L of the block
/// (tangent() states how D is formed).
///
/// Station of the response. The moments of s are taken about the centroid of face B. A
/// two-node macro element with one section point reads its section at mid-span, where
/// M_y = M_y,B − V_z L/2 and M_z = M_z,B + V_y L/2 for a span of length L. Under shear the
/// face-B moments therefore differ from the mid-span ones by V L/2, and the fixed point of a
/// two-way coupling that hands s and D up unchanged is not that of the macro section.
/// fe2::ConjugateLocal with Station::midspan hands up s = Jᵀ s_B and D = Jᵀ D_B J at mid-span
/// (fe2::midspan_transport). This class alone, and ConjugateLocal with its default
/// Station::face_b, hand up the face-B response.
///
/// Units. The defaults assume lengths in m and stresses in MPa, so forces are in MN: f'c and the
/// Ko–Bathe fits take MPa and band_length_mm converts the grid size to mm. With the default
/// materials the concrete modulus is the Ko–Bathe initial E = 9K_e·G_e/(3K_e + G_e) of
/// mat::KoBatheParameters, with K_e and G_e fitted from f'c
/// [Ko-Bathe2026_NewConcreteMaterialModel]. This class uses neither 4700·√f'c nor 1000·f'c
/// anywhere, and its tie stiffness α is set explicitly, not derived from a concrete modulus.
///
/// Every knob is a field of ContinuumLocalOptions, given to the constructor, read through
/// options() and replaced through set_options. The object is movable (nothrow) and not copyable;
/// it owns its PETSc objects.
///
/// \tparam KinematicPolicy  kinematic formulation of the concrete cells, a model of
///                           kin::Formulation (kin::SmallStrain, kin::TotalLagrangian,
///                           kin::UpdatedLagrangian or kin::detail::Corotational); not checked
///                           here, elem::Continuum uses it
template <typename KinematicPolicy = kin::SmallStrain>
class ContinuumLocal {

    /// Material policy of the concrete cells: 3D solid, six Voigt components.
    using Policy = mat::Solid3D;
    /// Displacement DOFs per node.
    static constexpr std::size_t ndof = 3;
    /// Concrete cell element type.
    using ConcreteElement = elem::Continuum<Policy, KinematicPolicy>;
    /// Model of the block, holding concrete cells and truss bars in one element list of
    /// type-erased fall_n::Element handles.
    using MixedModel = Model<Element<3>>;
    /// Commit, revert and synchronization of the element states at the current solution.
    using StateOps = detail::StateOps<MixedModel>;
    /// Writer of the face (and layer) Dirichlet values into the imposed vector.
    using DirichletWriter = detail::FaceWriter<MixedModel, LocalDomain>;
    /// Operator that returns s and D from the face_b reactions.
    using LocalHomogenizer = detail::ReactionHomogenizer<MixedModel, LocalDomain>;
    /// Sparse LU workspace of the condensation, kept across tangent evaluations.
    using Workspace = math::SchurWorkspace<Eigen::SparseMatrix<double>>;
    /// Material and state checkpoint of the model.
    using MixedCheckpoint = typename MixedModel::checkpoint_type;

    /// Local domain: mesh, faces, Dirichlet lists and bar embedding (not owned; must outlive this).
    LocalDomain* sub_;
    /// Material prototypes of the cells and the bars.
    Materials materials_;
    /// Options, normalized (detail::normalize).
    ContinuumLocalOptions options_{};

    /// Model of the block, built by the first solve_step (owned).
    std::unique_ptr<MixedModel> model_;
    /// True once the first solve_step has built the model, whether or not that solve converged.
    bool model_ready_{false};

    /// Context of the SNES callbacks FormResidual and FormJacobian.
    ///
    /// SNES keeps the raw pointer it received in setup_solver(). The object is a value type that
    /// std::vector and std::variant relocate, so the context sits on the heap: a move hands over
    /// the unique_ptr, the address SNES holds stays valid, and the move re-points
    /// penalty_couplings and options to the destination.
    struct Context {
        MixedModel* model; ///< model whose residual and Jacobian SNES evaluates (not owned)
        /// Bar ties of the model (not owned; points to penalty_couplings_).
        const std::vector<rc::Tie>* penalty_couplings{nullptr};
        /// Options of the local model (not owned; points to options_). TieTerm reads the tie
        /// stiffness and law from it at every evaluation.
        const ContinuumLocalOptions* options{nullptr};
    };
    /// Heap context handed to SNES (owned).
    std::unique_ptr<Context> ctx_{};

    /// Persistent SNES of the local solve (owned).
    SNES snes_{nullptr};
    Vec U_{nullptr}; ///< free-DOF solution [L], kept between steps as the next guess
    Vec R_{nullptr}; ///< residual vector of SNES [F]
    Mat J_{nullptr}; ///< SNES Jacobian matrix, the local K_T [F/L]
    /// Copy of U_ taken before a full-step attempt or a finite-difference tangent [L].
    Vec U_work_{nullptr};
    /// Copy of the imposed vector taken before a full-step attempt or a finite-difference
    /// tangent [L].
    Vec imp_work_{nullptr};
    /// Copy of U_ at the last accepted sub-step of solve_ramp_adaptive_ [L]; allocated once.
    Vec U_saved_{nullptr};
    /// Copy of the imposed vector at the last accepted sub-step of solve_ramp_adaptive_ [L].
    Vec imp_checkpoint_{nullptr};
    /// Start of the next full step (set_guess) [L]; empty when the step starts from U_.
    petsc::OwnedUnknowns guess_{};

    /// Writer of the mesh, point and crack VTK files.
    detail::VtkWriter output_writer_{};
    /// Number of finish_step calls so far.
    int step_count_{0};
    /// Who commits the material after a converged full step: automatic commits it, manual only
    /// synchronizes it.
    solve::CommitRule commit_rule_{solve::CommitRule::automatic};

    /// Crack records of the last detailed collection (finish_step with VTK, or write_output).
    std::vector<mat::CrackRecord> latest_cracks_;
    /// Crack summary of the last finish_step or write_output.
    mat::CrackReport crack_report_{};
    /// Crack summary after the last solve_step, converged or not.
    mat::CrackReport trial_cracks_{};
    /// Report of the last solve_step.
    SolveReport last_solve_result_{};

    /// Current sub-step rule of the later steps: SubstepOptions::when, or Substep::always once
    /// SubstepOptions::auto_after consecutive full steps have failed.
    Substep substep_{Substep::never};
    /// Consecutive full steps that failed without any accepted sub-step.
    int failure_streak_{0};
    /// First sub-step fraction of the next sub-stepped solve [-], in (0, 1].
    double last_good_frac_{1.0};

    /// Ties of the interior bar nodes to their host cells, built by the first solve_step.
    std::vector<rc::Tie> penalty_couplings_;
    /// Workspace of the condensation (owned; never null).
    std::unique_ptr<Workspace> condensed_workspace_{std::make_unique<Workspace>()};

    /// Callback that injects macro material history into the elements before the first ramp.
    std::function<void(typename MixedModel::container_type&)> state_transfer_callback_;

    /// Node ids of element level k = 0..nz (grid index iz = step·k); 0 and nz are the faces.
    std::vector<std::vector<PetscInt>> layer_node_ids_{};
    /// Dirichlet values (node id, u [L]) of the interior levels k = 1..nz−1.
    std::vector<std::vector<std::pair<std::size_t, Eigen::Vector3d>>> interior_layer_bcs_{};
    /// Section kinematics of the levels k = 0..nz, as the last drive_profile gave them.
    std::vector<SectionKinematics> layer_kins_{};

    /// Nonlinear analysis that hosts the regularized driver.
    using LocalNL = NonlinearAnalysis<MixedModel>;
    /// Regularized Newton driver over the energy adapter of LocalNL.
    using LocalEnergyEngine = solve::RegularizedNewton<solve::EnergyAdapter<LocalNL>>;
    static_assert(!std::is_move_constructible_v<LocalNL>,
                  "NonlinearAnalysis is pinned to its address; keep it behind unique_ptr");
    /// Analysis of the regularized driver, built lazily once the model exists with the options
    /// prefix solve::local_options_prefix. It is pinned to its address and is never moved to
    /// another object (owned).
    std::unique_ptr<LocalNL> engine_nl_{};
    /// Regularized driver, built with engine_nl_ (owned).
    std::unique_ptr<LocalEnergyEngine> engine_lm_{};
    /// True makes the next regularized solve restart from U_ with a fresh secant history.
    bool reseed_engine_{true};

    /// State operations on the model at the solution U_.
    [[nodiscard]] StateOps make_state_ops_() noexcept
    {
        return StateOps{model_.get(), petsc::Unknowns{U_}};
    }

    /// Face writer that, in layers mode, also writes the interior level values.
    [[nodiscard]] DirichletWriter make_bc_applicator_() noexcept
    {
        DirichletWriter applicator{model_.get(), sub_};
        if (has_layers()) {
            //  Every write of the imposed vector, the tangent perturbations included, carries
            //  the interior planes, so they stay at their current values instead of zero.
            applicator.set_layers(&interior_layer_bcs_);
        }
        return applicator;
    }

    /// Dirichlet values of a face: pairs (node id, u [L] in global components).
    using NodeValues = std::vector<std::pair<std::size_t, Eigen::Vector3d>>;

    /// Rejects options that the model cannot combine.
    ///
    /// \param options  options about to be adopted
    /// \throws fall_n::Error of kind unsupported for Interior::layers with a FaceRestraint other
    ///         than rigid: the interior planes of the layers mode are rigid
    static void check_options_(const ContinuumLocalOptions& options)
    {
        if (options.interior == Interior::layers && options.restraint != FaceRestraint::rigid) {
            throw Error{ErrorKind::unsupported,
                        "fall_n::fe2::ContinuumLocal: Interior::layers clamps rigid interior "
                        "planes and needs FaceRestraint::rigid."};
        }
    }

    /// Section axis (0 axial, 1 y, 2 z) that each global component is aligned with at a face.
    ///
    /// \param face  kinematics of the face; column g of its R is the global unit vector g in
    ///              section components
    /// \return the section axis of the global components 0, 1 and 2
    /// \throws fall_n::Error of kind unsupported when a column of R is not a signed unit vector
    ///         to 10⁻⁹: the transverse components of a face can be released only along global
    ///         axes
    [[nodiscard]] static std::array<std::size_t, 3> section_axes_(const SectionKinematics& face)
    {
        std::array<std::size_t, 3> axes{};
        for (Eigen::Index g = 0; g < 3; ++g) {
            Eigen::Index axis = 0;
            const double largest = face.R.col(g).cwiseAbs().maxCoeff(&axis);
            if (!(std::abs(largest - 1.0) <= 1.0e-9)) {
                throw Error{ErrorKind::unsupported,
                            "fall_n::fe2::ContinuumLocal: a FaceRestraint other than rigid needs "
                            "the section axes of both faces along the global axes."};
            }
            axes[static_cast<std::size_t>(g)] = static_cast<std::size_t>(axis);
        }
        return axes;
    }

    /// Components of the nodes of a face that stay prescribed under the face restraint.
    ///
    /// Entry k belongs to node k of `values` and holds one flag per global component. The axial
    /// component is always prescribed. A transverse component along a released section axis is
    /// prescribed only where the coordinate of the node along that axis vanishes, to 10⁻⁹ of the
    /// largest transverse offset of the concrete nodes of the face. The bar end nodes, listed
    /// after the concrete nodes, keep their three components.
    ///
    /// \param values  Dirichlet values of the face, concrete nodes first
    /// \param face    kinematics of the face
    /// \return one mask per node; empty with FaceRestraint::rigid, where every component is
    ///         prescribed
    /// \throws fall_n::Error of kind unsupported as section_axes_, and when a released axis has
    ///         no concrete node on its centroidal line, which would leave the face free to
    ///         translate along it
    [[nodiscard]] std::vector<std::array<bool, 3>> face_masks_(const NodeValues& values,
                                                               const SectionKinematics& face) const
    {
        if (options_.restraint == FaceRestraint::rigid) {
            return {};
        }
        const auto axes = section_axes_(face);
        const std::array<bool, 3> released{false,
                                           options_.restraint == FaceRestraint::rigid_z ||
                                               options_.restraint == FaceRestraint::plane,
                                           options_.restraint == FaceRestraint::rigid_y ||
                                               options_.restraint == FaceRestraint::plane};

        const std::size_t num_bars = (sub_->has_rebar() && !sub_->rebar_embeddings.empty())
                                         ? sub_->rebar_diameters.size()
                                         : std::size_t{0};
        const std::size_t num_concrete =
            values.size() >= num_bars ? values.size() - num_bars : values.size();

        std::vector<Eigen::Vector3d> offsets;
        offsets.reserve(num_concrete);
        double extent = 0.0;
        for (std::size_t k = 0; k < num_concrete; ++k) {
            const auto& node = sub_->domain.vertex(values[k].first);
            const Eigen::Vector3d position{node.coord(0), node.coord(1), node.coord(2)};
            offsets.push_back(face.R * (position - face.centroid));
            extent = std::max({extent, std::abs(offsets.back()[1]), std::abs(offsets.back()[2])});
        }
        const double tolerance = 1.0e-9 * extent;

        std::vector<std::array<bool, 3>> masks(values.size(),
                                               std::array<bool, 3>{true, true, true});
        std::array<std::size_t, 3> num_on_line{};
        for (std::size_t k = 0; k < num_concrete; ++k) {
            for (std::size_t g = 0; g < 3; ++g) {
                const std::size_t axis = axes[g];
                if (!released[axis]) {
                    continue;
                }
                const bool on_line =
                    std::abs(offsets[k][static_cast<Eigen::Index>(axis)]) <= tolerance;
                masks[k][g] = on_line;
                if (on_line) {
                    ++num_on_line[axis];
                }
            }
        }
        for (std::size_t axis = 1; axis < 3; ++axis) {
            if (released[axis] && num_on_line[axis] == 0) {
                throw Error{ErrorKind::unsupported,
                            "fall_n::fe2::ContinuumLocal: a released face axis needs a concrete "
                            "face node on its centroidal line (an even number of linear cells, or "
                            "quadratic cells, across that axis)."};
            }
        }
        return masks;
    }

    /// Prescribes the Dirichlet values of a face on the model; call it before Model::setup.
    ///
    /// \param values  Dirichlet values of the face
    /// \param masks   prescribed components per node (face_masks_); empty prescribes the three
    ///                components of every node
    void prescribe_face_(const NodeValues& values, const std::vector<std::array<bool, 3>>& masks)
    {
        if (masks.empty()) {
            for (const auto& [nid, u] : values) {
                model_->prescribe(nid, {u[0], u[1], u[2]});
            }
            return;
        }
        for (std::size_t k = 0; k < values.size(); ++k) {
            const auto& [nid, u] = values[k];
            for (std::size_t g = 0; g < 3; ++g) {
                if (masks[k][g]) {
                    model_->prescribe(nid, g, u[static_cast<Eigen::Index>(g)]);
                }
            }
        }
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
            ids.reserve(static_cast<std::size_t>(grid.num_nodes_x() * grid.num_nodes_y()));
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
    [[nodiscard]] LocalHomogenizer make_local_homogenizer_(double section_width = 0.0,
                                                           double section_height = 0.0) noexcept
    {
        return LocalHomogenizer{{.model = model_.get(),
                                 .domain = sub_,
                                 .u = petsc::Unknowns{U_},
                                 .u_work = petsc::Unknowns{U_work_},
                                 .imposed_work = petsc::DofField{imp_work_},
                                 .snes = snes_,
                                 .bonds = &penalty_couplings_,
                                 .penalty = options_.bond.penalty,
                                 .law = options_.bond.law,
                                 .faces = make_bc_applicator_(),
                                 .state = make_state_ops_(),
                                 .schur = condensed_workspace_.get()},
                                options_.tangent,
                                SectionRequest{.width = section_width, .height = section_height}};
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
    static void add_tie_forces_(const std::vector<rc::Tie>& couplings,
                                double alpha,
                                const rc::BondSlip& law,
                                petsc::DofField u_local,
                                petsc::DofField f_int_local,
                                DM dm)
    {
        if (couplings.empty()) {
            return;
        }

        PetscSection sec;
        FALL_N_PETSC_CHECK(DMGetLocalSection(dm, &sec));

        const PetscScalar* u_arr;
        FALL_N_PETSC_CHECK(VecGetArrayRead(u_local, &u_arr));
        PetscScalar* f_arr;
        FALL_N_PETSC_CHECK(VecGetArray(f_int_local, &f_arr));

        for (const auto& pc : couplings) {
            PetscInt r_off;
            FALL_N_PETSC_CHECK(PetscSectionGetOffset(sec, pc.bar_id, &r_off));

            double u_interp[3] = {0.0, 0.0, 0.0};
            for (const auto& [sp, Ni] : pc.weights) {
                PetscInt h_off;
                FALL_N_PETSC_CHECK(PetscSectionGetOffset(sec, sp, &h_off));
                for (int d = 0; d < 3; ++d)
                    u_interp[d] += Ni * u_arr[h_off + d];
            }

            for (int d = 0; d < 3; ++d) {
                const double gap = u_arr[r_off + d] - u_interp[d];
                const auto response = law.evaluate(gap, alpha);
                f_arr[r_off + d] += response.force;
                for (const auto& [sp, Ni] : pc.weights) {
                    PetscInt h_off;
                    FALL_N_PETSC_CHECK(PetscSectionGetOffset(sec, sp, &h_off));
                    f_arr[h_off + d] -= Ni * response.force;
                }
            }
        }

        FALL_N_PETSC_CHECK(VecRestoreArrayRead(u_local, &u_arr));
        FALL_N_PETSC_CHECK(VecRestoreArray(f_int_local, &f_arr));
    }

    /// Options of the regularized driver, with the iteration cap and tolerances of the SNES one.
    ///
    /// accept_atol = atol, so a step that stops at its iteration cap or stalls is accepted only
    /// when ‖R‖₂ ≤ atol; the secant predictor and the energy line search are on.
    [[nodiscard]] solve::RegularizedOptions make_engine_options_() const noexcept
    {
        solve::RegularizedOptions cfg{};
        cfg.max_iter = options_.newton.max_iter;
        cfg.atol = options_.newton.atol;
        cfg.rtol = options_.newton.rtol;
        cfg.accept_atol = options_.newton.atol;
        cfg.secant = true;
        cfg.energy_search = true;
        return cfg;
    }

    /// The ties of the bars to their host as a residual term of the model (elem::ResidualTerm).
    ///
    /// Both drivers evaluate the model, which sums its elements and its terms (the SNES driver
    /// in FormResidual and FormJacobian, the regularized one through NonlinearAnalysis). This
    /// term adds the tie forces and their stiffness
    /// after the elements, with the tie stiffness and the law that the options hold at each
    /// evaluation. It reads them through the heap Context, whose address survives a move of the
    /// local model. The ties keep no history, so commit and revert do nothing.
    class TieTerm {
        const Context* ctx_; ///< context of the local model; not owned

    public:
        /// Term of the ties that ctx names.
        explicit TieTerm(const Context* ctx) noexcept : ctx_{ctx} {}

        /// Adds the initial stiffness of the ties, the linear penalty α.
        void add_K(Mat K) const
        {
            if (!ctx_->penalty_couplings->empty()) {
                rc::detail::add_stiffness(*ctx_->penalty_couplings, ctx_->options->bond.penalty, K,
                                          ctx_->model->dm());
            }
        }
        /// Adds the tie forces at u_local into f_local.
        void add_internal_force(petsc::DofField u_local, petsc::DofField f_local) const
        {
            add_tie_forces_(*ctx_->penalty_couplings, ctx_->options->bond.penalty,
                            ctx_->options->bond.law, u_local, f_local, ctx_->model->dm());
        }
        /// Adds the tie stiffness at u_local into K.
        void add_K_T(petsc::DofField u_local, Mat K) const
        {
            if (!ctx_->penalty_couplings->empty()) {
                rc::detail::add_stiffness(*ctx_->penalty_couplings, ctx_->options->bond.penalty,
                                          ctx_->options->bond.law, u_local, K, ctx_->model->dm());
            }
        }
        /// The ties keep no history.
        void commit(petsc::DofField /*u_local*/) const noexcept {}
        /// The ties keep no history.
        void revert() const noexcept {}
        /// The ties keep no history, so the list is empty (elem::StateListing).
        template <class Visitor>
        void each_variable(Visitor&& /*visit*/) const noexcept
        {
        }
    };

    /// Builds the regularized driver once, when it is selected and the model exists.
    ///
    /// The inner analysis does not commit, so the driver only solves the imposed state and the
    /// ramps of this class keep commit, revert and checkpoint. The tie forces and their
    /// stiffness, with the current α and tie law, are a term of the model (TieTerm), and the
    /// control law of the analysis only holds the load factor at zero.
    void ensure_local_engine_()
    {
        if (engine_lm_ || options_.engine != LocalEngine::regularized || !model_) {
            return;
        }

        engine_nl_ = std::make_unique<LocalNL>(*model_, solve::local_options_prefix);
        engine_nl_->set_log(solve::Trace::off);
        engine_nl_->set_commit_rule(solve::CommitRule::manual);
        //  This class writes the imposed vector itself; the control law of the inner analysis
        //  only zeroes the external forces.
        engine_nl_->begin_incremental(
            {.count = 1, .max_bisections = 0},
            solve::make_control([](double, MixedModel* model) { model->set_load_factor(0.0); }));

        engine_lm_ = std::make_unique<LocalEnergyEngine>(solve::EnergyAdapter<LocalNL>{*engine_nl_},
                                                         make_engine_options_());
        reseed_engine_ = true;
    }

    /// Destroys the regularized driver; the next regularized solve rebuilds it.
    void reset_local_engine_()
    {
        engine_lm_.reset();
        engine_nl_.reset();
        reseed_engine_ = true;
    }

    /// Outcome of one local solve, in SNES terms for both drivers.
    struct EngineResult {
        /// SNES reason, read with solve::detail::met_tolerance. The regularized driver maps to
        /// SNES_CONVERGED_FNORM_ABS, SNES_DIVERGED_FUNCTION_DOMAIN or SNES_DIVERGED_MAX_IT.
        SNESConvergedReason reason{SNES_DIVERGED_MAX_IT};
        PetscInt iterations{0};       ///< Newton iterations of the solve
        PetscReal function_norm{0.0}; ///< final residual norm ‖R‖₂ [F]
    };

    /// Solves the imposed state already written into the model with the selected driver.
    ///
    /// U_ is the guess and ends at the last iterate, converged or not, as SNESSolve leaves it; the
    /// caller decides whether to accept it. A regularized solve that does not converge, by
    /// iteration cap, stall or domain error, sets reseed_engine_.
    ///
    /// \param t_sub  global ramp fraction of the sub-increment [-], the parameter of the secant
    ///               predictor of the regularized driver
    /// \return reason, iterations and final residual norm
    /// \throws petsc::Error when an SNES call returns an error code
    [[nodiscard]] EngineResult solve_imposed_state_(double t_sub)
    {
        if (options_.engine == LocalEngine::regularized) {
            ensure_local_engine_();
        }
        if (options_.engine == LocalEngine::regularized && engine_lm_) {
            if (reseed_engine_) {
                engine_lm_->set_solution(petsc::Unknowns{U_});
                engine_lm_->set_options(make_engine_options_());
                reseed_engine_ = false;
            }
            const auto step = engine_lm_->advance(t_sub);
            // U_ takes the iterate the solve ended at, as SNESSolve leaves it.
            FALL_N_PETSC_CHECK(VecCopy(engine_lm_->last_iterate(), U_));

            EngineResult solve_result;
            solve_result.reason = step.converged      ? SNES_CONVERGED_FNORM_ABS
                                  : step.domain_error ? SNES_DIVERGED_FUNCTION_DOMAIN
                                                      : SNES_DIVERGED_MAX_IT;
            solve_result.iterations = static_cast<PetscInt>(step.num_iter);
            solve_result.function_norm = static_cast<PetscReal>(step.residual);
            if (!step.converged) {
                reseed_engine_ = true;
            }
            return solve_result;
        }

        FALL_N_PETSC_CHECK(SNESSolve(snes_, nullptr, U_));
        EngineResult solve_result;
        FALL_N_PETSC_CHECK(SNESGetConvergedReason(snes_, &solve_result.reason));
        FALL_N_PETSC_CHECK(SNESGetIterationNumber(snes_, &solve_result.iterations));
        FALL_N_PETSC_CHECK(SNESGetFunctionNorm(snes_, &solve_result.function_norm));
        return solve_result;
    }

    /// Crack counts of the stored material state, with no opening threshold.
    struct CrackCounts {
        int cracked_points{0}; ///< material points with at least one crack
        int max_per_point{0};  ///< largest number of cracks at one point, 0 to 3
    };

    /// Outcome of one sub-stepped ramp (solve_ramp_adaptive_, solve_rescued_ramp_).
    ///
    /// Fractions are global: a ramp over the span [b, b + w] of the macro increment reports
    /// b + w·p for its local progress p.
    struct RampResult {
        bool converged{false};            ///< true when the ramp reached the end of its span
        int last_reason{0};               ///< SNES reason of the last attempted sub-step
        PetscInt last_snes_iterations{0}; ///< iterations of the last attempted sub-step
        double last_function_norm{0.0};   ///< ‖R‖₂ at the end of the last attempted sub-step [F]
        int total_substeps{0};            ///< accepted, and committed, sub-steps
        int total_bisections{0};          ///< failed sub-steps, each followed by a halving
        int total_rescues{0};             ///< tail rescues started
        double achieved_fraction{0.0};    ///< fraction reached by the accepted sub-steps [-]
        /// Fraction where the first rescue began, 0 if none [-].
        double rescue_start{0.0};
        double last_target{0.0};   ///< target fraction of the last attempted sub-step [-]
        double last_step{0.0};     ///< size of the last attempted sub-step [-]
        double smallest_step{0.0}; ///< smallest sub-step the halvings allow [-]
        int failed_substep{0};     ///< 1-based index of the sub-step that failed, 0 if none
        FailureCause failure_cause{FailureCause::none}; ///< why the ramp stopped short
    };

    /// Failure cause of a SNES reason that did not meet the tolerances.
    ///
    /// A domain error gives function_domain, a failed linear or inner solve gives linear_solve,
    /// and every other reason, the iteration cap SNES_DIVERGED_MAX_IT and the stop by the size of
    /// the step SNES_CONVERGED_SNORM_RELATIVE included, gives newton_diverged.
    [[nodiscard]] static FailureCause classify_failure_(SNESConvergedReason reason) noexcept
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
    static void copy_crack_counts_(SolveReport& result, const CrackCounts& counts) noexcept
    {
        result.num_cracked = counts.cracked_points;
        result.max_cracks = counts.max_per_point;
    }

    /// Counts the cracked points of every element from its stored material state.
    [[nodiscard]] CrackCounts count_cracks_() const
    {
        CrackCounts counts;
        if (!model_) {
            return counts;
        }

        for (const auto& elem : model_->elements()) {
            const auto snapshots = elem.field_snapshots();
            for (const auto& snap : snapshots) {
                if (snap.num_cracks.value_or(0) > 0) {
                    ++counts.cracked_points;
                }
                counts.max_per_point = std::max(counts.max_per_point, snap.num_cracks.value_or(0));
            }
        }

        return counts;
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
    [[nodiscard]] bool can_rescue_(const RampResult& stats,
                                   double global_base_fraction,
                                   double global_span_fraction,
                                   int rescue_attempts_done) const noexcept
    {
        if (options_.rescue.max_tries <= 0 || rescue_attempts_done >= options_.rescue.max_tries ||
            stats.converged) {
            return false;
        }

        if (stats.failure_cause != FailureCause::min_fraction &&
            stats.failure_cause != FailureCause::max_steps) {
            return false;
        }

        if (global_span_fraction <= 1.0e-12) {
            return false;
        }

        const double local_progress =
            (stats.achieved_fraction - global_base_fraction) / global_span_fraction;
        const double segment_end = global_base_fraction + global_span_fraction;
        const double remaining = segment_end - stats.achieved_fraction;
        return local_progress >= options_.rescue.min_progress && remaining > 1.0e-12;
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
    /// \param imp_prev               imposed vector at p = 0 [L]
    /// \param imp_target             imposed vector at p = 1 [L]
    /// \param initial_step_fraction  first Δp₀ [-], clamped to [10⁻¹², 1]
    /// \param max_bisections         halvings of Δp₀ allowed (negative counts as 0)
    /// \param max_substeps           accepted sub-steps allowed (at least 1)
    /// \param track_good_fraction    true stores each next Δp as the first sub-step of the
    ///                                    next sub-stepped solve
    /// \param global_base_fraction   start b of the span in the macro increment [-]
    /// \param global_span_fraction   width w of the span [-]
    /// \return the ramp outcome, with global fractions
    /// \pre the model and the PETSc objects exist (not checked)
    [[nodiscard]] RampResult solve_ramp_adaptive_(Vec imp_prev,
                                                  Vec imp_target,
                                                  double initial_step_fraction,
                                                  int max_bisections,
                                                  int max_substeps,
                                                  bool track_good_fraction,
                                                  double global_base_fraction = 0.0,
                                                  double global_span_fraction = 1.0)
    {
        RampResult stats;
        stats.achieved_fraction = global_base_fraction;
        stats.last_target = global_base_fraction;

        const double initial_step = std::clamp(initial_step_fraction, 1.0e-12, 1.0);
        const int bisections = std::max(0, max_bisections);
        const int clamped_substeps = std::max(1, max_substeps);
        const double min_frac_local = std::ldexp(initial_step, -bisections);
        stats.smallest_step = global_span_fraction * min_frac_local;

        auto restore_imposed_at_progress = [&](double progress_fraction) {
            FALL_N_PETSC_CHECK(VecCopy(imp_prev, model_->prescribed()));
            FALL_N_PETSC_CHECK(VecScale(model_->prescribed(), 1.0 - progress_fraction));
            FALL_N_PETSC_CHECK(VecAXPY(model_->prescribed(), progress_fraction, imp_target));
        };

        double progress = 0.0;
        double step_frac = initial_step;

        // Rollback point of the ramp, in the member vectors allocated by setup_solver().
        Vec U_saved = U_saved_;
        Vec imp_checkpoint = imp_checkpoint_;
        FALL_N_PETSC_CHECK(VecCopy(U_, U_saved));
        restore_imposed_at_progress(progress);
        FALL_N_PETSC_CHECK(VecCopy(model_->prescribed(), imp_checkpoint));

        while (progress < 1.0 - 1.0e-12) {
            const double target_p = std::min(progress + step_frac, 1.0);
            const double global_target_p = global_base_fraction + global_span_fraction * target_p;
            const double global_step_frac = global_span_fraction * step_frac;
            restore_imposed_at_progress(target_p);

            const auto engine_result = solve_imposed_state_(global_target_p);
            const SNESConvergedReason reason = engine_result.reason;
            const PetscInt snes_iters = engine_result.iterations;
            const PetscReal fnorm = engine_result.function_norm;

            stats.last_reason = static_cast<int>(reason);
            stats.last_snes_iterations = snes_iters;
            stats.last_function_norm = static_cast<double>(fnorm);
            stats.last_target = global_target_p;
            stats.last_step = global_step_frac;
            stats.failed_substep = stats.total_substeps + 1;

            if (solve::detail::met_tolerance(reason)) {
                commit();
                FALL_N_PETSC_CHECK(VecCopy(U_, U_saved));
                FALL_N_PETSC_CHECK(VecCopy(model_->prescribed(), imp_checkpoint));
                progress = target_p;
                stats.achieved_fraction = global_base_fraction + global_span_fraction * progress;
                ++stats.total_substeps;
                double next_step_frac = step_frac;
                if (snes_iters <= options_.substep.easy_iter) {
                    next_step_frac *= options_.substep.grow_factor;
                } else if (snes_iters >= options_.substep.hard_iter) {
                    next_step_frac *= options_.substep.cut_factor;
                }
                next_step_frac = std::clamp(next_step_frac, 1.0e-12, 1.0);
                if (track_good_fraction) {
                    last_good_frac_ = next_step_frac;
                }

                if (stats.total_substeps >= clamped_substeps && progress < 1.0 - 1.0e-12) {
                    stats.failure_cause = FailureCause::max_steps;
                    break;
                }

                util::debug("fe2::ContinuumLocal",
                            "[local model {:2d}] sub-step {:2d}: "
                            "p={:.1f}→{:.1f}%  SNES={:2d} iters  reason={}  frac={:.3e}",
                            sub_->element_id, stats.total_substeps,
                            (global_target_p - global_step_frac) * 100.0, global_target_p * 100.0,
                            static_cast<int>(snes_iters), static_cast<int>(reason),
                            global_step_frac);

                step_frac = std::min(next_step_frac, 1.0 - progress);
                if (step_frac <= 0.0) {
                    break;
                }
                continue;
            }

            FALL_N_PETSC_CHECK(VecCopy(U_saved, U_));
            FALL_N_PETSC_CHECK(VecCopy(imp_checkpoint, model_->prescribed()));
            revert();
            reseed_engine_ = true; // U_ rolled back: restart the regularized driver
            ++stats.total_bisections;
            stats.failure_cause = classify_failure_(reason);

            util::debug("fe2::ContinuumLocal",
                        "[local model {:2d}] BISECT at p={:.1f}%  "
                        "SNES diverged (reason={})  frac {:.3e}→{:.3e}",
                        sub_->element_id, global_target_p * 100.0, static_cast<int>(reason),
                        global_step_frac, global_span_fraction * step_frac * 0.5);

            step_frac *= 0.5;
            if (step_frac < min_frac_local) {
                stats.failure_cause = FailureCause::min_fraction;
                break;
            }
        }

        stats.converged = (progress >= 1.0 - 1.0e-12);
        stats.achieved_fraction = global_base_fraction + global_span_fraction * progress;
        if (stats.converged) {
            stats.failure_cause = FailureCause::none;
        } else if (stats.total_substeps >= clamped_substeps && progress < 1.0 - 1.0e-12) {
            stats.failure_cause = FailureCause::max_steps;
        }

        if (stats.converged) {
            util::info("fe2::ContinuumLocal",
                       "[local model {}] Adaptive ramp: {} sub-steps, {} bisections "
                       "to reach target",
                       sub_->element_id, stats.total_substeps, stats.total_bisections);
        } else if (stats.total_substeps > 0) {
            util::warning("fe2::ContinuumLocal",
                          "[local model {}] Adaptive ramp PARTIAL: {} sub-steps reached "
                          "{:.1f}% ({} bisections)",
                          sub_->element_id, stats.total_substeps, progress * 100.0,
                          stats.total_bisections);
        } else {
            util::warning("fe2::ContinuumLocal",
                          "[local model {}] Adaptive ramp FAILED after {} bisections "
                          "(min frac {:.1e})",
                          sub_->element_id, stats.total_bisections, stats.smallest_step);
        }

        // U_saved_ and imp_checkpoint_ are members; nothing to destroy here.
        return stats;
    }

    /// Runs solve_ramp_adaptive_ and, when it stops short, restarts it from where it stopped.
    ///
    /// While can_rescue_ holds, rescue k (1-based) ramps from the reached imposed
    /// vector to the same target with the first fraction RescueOptions::first_fraction of the
    /// remaining span, max_substeps + k·extra_steps sub-steps and max_bisections + k·extra_cuts
    /// halvings. It stops at the first rescue that converges or makes no
    /// progress. Counts accumulate; the last rescue sets the failure fields. Parameters as in
    /// solve_ramp_adaptive_.
    ///
    /// \return the combined ramp outcome, with global fractions
    [[nodiscard]] RampResult solve_rescued_ramp_(Vec imp_prev,
                                                 Vec imp_target,
                                                 double initial_step_fraction,
                                                 int max_bisections,
                                                 int max_substeps,
                                                 bool track_good_fraction,
                                                 double global_base_fraction = 0.0,
                                                 double global_span_fraction = 1.0)
    {
        auto stats = solve_ramp_adaptive_(imp_prev, imp_target, initial_step_fraction,
                                          max_bisections, max_substeps, track_good_fraction,
                                          global_base_fraction, global_span_fraction);

        const double segment_end = global_base_fraction + global_span_fraction;
        while (
            can_rescue_(stats, global_base_fraction, global_span_fraction, stats.total_rescues)) {
            ++stats.total_rescues;
            if (stats.rescue_start <= 0.0) {
                stats.rescue_start = stats.achieved_fraction;
            }

            const double rescue_base = stats.achieved_fraction;
            const double rescue_span = segment_end - rescue_base;
            const int rescue_substeps =
                std::max(1, max_substeps + stats.total_rescues * options_.rescue.extra_steps);
            const int rescue_cuts =
                std::max(0, max_bisections + stats.total_rescues * options_.rescue.extra_cuts);
            const int accepted_before = stats.total_substeps;

            Vec rescue_prev{nullptr};
            FALL_N_PETSC_CHECK(VecDuplicate(model_->prescribed(), &rescue_prev));
            FALL_N_PETSC_CHECK(VecCopy(model_->prescribed(), rescue_prev));

            util::info("fe2::ContinuumLocal",
                       "[local model {}] Tail rescue {}/{} from {:.1f}% "
                       "(remaining {:.3e}, substeps {}, bisections {})",
                       sub_->element_id, stats.total_rescues, options_.rescue.max_tries,
                       rescue_base * 100.0, rescue_span, rescue_substeps, rescue_cuts);

            auto rescue_stats = solve_ramp_adaptive_(
                rescue_prev, imp_target, options_.rescue.first_fraction, rescue_cuts,
                rescue_substeps, track_good_fraction, rescue_base, rescue_span);
            FALL_N_PETSC_CHECK(VecDestroy(&rescue_prev));

            stats.last_reason = rescue_stats.last_reason;
            stats.last_snes_iterations = rescue_stats.last_snes_iterations;
            stats.last_function_norm = rescue_stats.last_function_norm;
            stats.total_substeps += rescue_stats.total_substeps;
            stats.total_bisections += rescue_stats.total_bisections;
            stats.achieved_fraction = rescue_stats.achieved_fraction;
            stats.last_target = rescue_stats.last_target;
            stats.last_step = rescue_stats.last_step;
            stats.smallest_step = std::min(stats.smallest_step, rescue_stats.smallest_step);
            stats.failure_cause = rescue_stats.failure_cause;
            stats.converged = rescue_stats.converged;
            stats.failed_substep =
                rescue_stats.converged ? 0 : accepted_before + rescue_stats.failed_substep;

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

    /// Discards the model, the solver, the ties and the crack data; the next solve_step rebuilds
    /// the model from zero.
    void reset_transient_model_()
    {
        reset_local_engine_();
        destroy_handles();
        model_.reset();
        model_ready_ = false;
        penalty_couplings_.clear();
        condensed_workspace_->reset();
        latest_cracks_.clear();
        crack_report_ = {};
        trial_cracks_ = {};
    }

    /// SNES residual callback: R(u) = f_int(u) + f_tie(u), with u the free part plus the imposed
    /// values. It is the residual of the model (Model::assemble_residual), whose load factor
    /// stays at zero, and the ties are its term TieTerm.
    ///
    /// A trial state outside a material's domain (DomainError) is reported to SNES as a
    /// domain error through petsc::guard, and the local vectors go back to the DM.
    ///
    /// \param snes     solver that calls back
    /// \param u_global free-DOF iterate [L]
    /// \param R_out    residual [F], overwritten
    /// \param ctx_ptr  the Context of this object (not owned)
    /// \return PETSC_SUCCESS, or PETSC_ERR_LIB when another exception is kept by petsc::guard
    static PetscErrorCode FormResidual(SNES snes, Vec u_global, Vec R_out, void* ctx_ptr)
    {
        PetscFunctionBeginUser;
        const PetscErrorCode status = petsc::guard(snes, [&] {
            static_cast<Context*>(ctx_ptr)->model->assemble_residual(petsc::Unknowns{u_global},
                                                                     petsc::Unknowns{R_out});
        });
        PetscFunctionReturn(status);
    }

    /// SNES Jacobian callback: K_T(u) = Σ_e K_T,e(u) plus the tie stiffness, each tie component
    /// with the tangent of its force law at the current gap (Model::assemble_K_T).
    ///
    /// \param snes     solver that calls back
    /// \param u_global free-DOF iterate [L]
    /// \param J_mat    Jacobian [F/L], overwritten
    /// \param P_mat    preconditioning matrix, the same matrix as J_mat here
    /// \param ctx_ptr  the Context of this object (not owned)
    /// \return PETSC_SUCCESS, or PETSC_ERR_LIB when petsc::guard keeps an exception
    static PetscErrorCode FormJacobian(SNES snes, Vec u_global, Mat J_mat, Mat P_mat, void* ctx_ptr)
    {
        PetscFunctionBeginUser;
        const PetscErrorCode status = petsc::guard(snes, J_mat, P_mat, [&] {
            static_cast<Context*>(ctx_ptr)->model->assemble_K_T(petsc::Unknowns{u_global}, J_mat);
        });
        PetscFunctionReturn(status);
    }

    /// Passes the VTK settings of the options to the writer.
    void configure_writer_()
    {
        if (output_writer_.directory() != options_.vtk.directory) {
            output_writer_ =
                detail::VtkWriter{options_.vtk.directory, sub_->element_id, sub_->output_id()};
        }
        output_writer_.set_options(options_.vtk);
    }

    /// Takes normalized options at construction: seeds the sub-step rule and the first
    /// sub-step fraction, caches the layer nodes in layers mode and configures the writer.
    void adopt_options_(const ContinuumLocalOptions& options)
    {
        check_options_(options);
        options_ = detail::normalize(options);
        substep_ = options_.substep.when;
        last_good_frac_ = options_.substep.first_fraction;
        if (has_layers()) {
            cache_layer_nodes_();
        }
        configure_writer_();
    }

public:
    /// Options type of the constructor and of options().
    using options_type = ContinuumLocalOptions;

    /// Band length l_b = 10³·max(dx, dy, dz) [mm] of the default concrete tension softening.
    ///
    /// The crack band takes the largest nominal side of a cell, not the cube root of its volume
    /// [BazantOh1983_CrackBandConcrete] [Ko-Bathe2026_NewConcreteMaterialModel]. The factor 10³
    /// assumes the grid in m; the Ko–Bathe concrete takes l_b in mm.
    ///
    /// \param sub  local domain whose grid gives the nominal cell sides dx, dy, dz [L], in m
    /// \return l_b [mm]
    [[nodiscard]] static double band_length_mm(const LocalDomain& sub) noexcept
    {
        return 1.0e3 * std::max({sub.grid.dx, sub.grid.dy, sub.grid.dz});
    }

    /// Local model with the default materials: Ko–Bathe concrete and Menegotto–Pinto bars.
    ///
    /// The concrete is the stabilized Ko–Bathe law for f'c and l_b = band_length_mm(sub), with
    /// its secant material tangent (rc::detail::KoBatheConcrete)
    /// [Ko-Bathe2026_NewConcreteMaterialModel]; its initial modulus is the Ko–Bathe E, not
    /// 4700·√f'c nor 1000·f'c. The bars are Menegotto–Pinto steel with E_s = 200000 MPa,
    /// f_y = 420 MPa and b = 0.01 [MenegottoPinto1973_SteelHysteresis]. No model is built until
    /// the first solve_step.
    ///
    /// \param sub      local domain (not owned; must outlive this object and stay at its
    ///                 address)
    /// \param fc_MPa   f'c, concrete compressive strength [F/L²] in MPa
    /// \param options  options, brought into range by detail::normalize; options.vtk.directory
    ///                 is the directory of the VTK files
    /// \throws fall_n::Error of kind unsupported for Interior::layers with a FaceRestraint other
    ///         than rigid
    ContinuumLocal(LocalDomain& sub, double fc_MPa, const ContinuumLocalOptions& options = {})
        : sub_{&sub},
          materials_{.concrete = rc::detail::make_concrete(
                         {.fc_MPa = fc_MPa, .lb_mm = band_length_mm(sub)})},
          output_writer_{options.vtk.directory, sub.element_id, sub.output_id()}
    {
        adopt_options_(options);
    }

    /// Local model with the given materials.
    ///
    /// \param sub        local domain (not owned; must outlive this object)
    /// \param materials  prototypes of the concrete of every cell and the steel of every bar
    /// \param options    options, brought into range by detail::normalize; options.vtk.directory
    ///                   is the directory of the VTK files
    /// \throws fall_n::Error of kind unsupported for Interior::layers with a FaceRestraint other
    ///         than rigid
    ContinuumLocal(LocalDomain& sub, Materials materials, const ContinuumLocalOptions& options = {})
        : sub_{&sub},
          materials_{std::move(materials)},
          output_writer_{options.vtk.directory, sub.element_id, sub.output_id()}
    {
        adopt_options_(options);
    }

    /// Destroys the PETSc objects; the model and the regularized driver go with their owners.
    ~ContinuumLocal() { destroy_handles(); }

    /// Options the local model runs with, as detail::normalize left them.
    [[nodiscard]] const ContinuumLocalOptions& options() const noexcept { return options_; }

    /// Replaces the options.
    ///
    /// The new options are normalized and take effect from the next use of each field. The
    /// current sub-step rule restarts from SubstepOptions::when, and the first sub-step of the
    /// next sub-stepped solve from SubstepOptions::first_fraction, only when that field changes.
    /// A change of driver drops the regularized driver, which is rebuilt when needed. Both
    /// drivers read the tie stiffness and law at every evaluation. The SNES driver keeps the
    /// tolerances it received when the model was built, and the constrained DOFs of
    /// Interior::layers and of FaceRestraint are fixed then too.
    ///
    /// \param options  new options
    /// \throws fall_n::Error of kind unsupported, before anything changes, for Interior::layers
    ///         with a FaceRestraint other than rigid
    void set_options(const ContinuumLocalOptions& options)
    {
        check_options_(options);
        const ContinuumLocalOptions next = detail::normalize(options);
        if (next.substep.when != options_.substep.when) {
            substep_ = next.substep.when;
        }
        if (next.substep.first_fraction != options_.substep.first_fraction) {
            last_good_frac_ = next.substep.first_fraction;
        }
        const bool engine_changed = next.engine != options_.engine;
        options_ = next;
        if (engine_changed) {
            reset_local_engine_();
        }
        if (has_layers()) {
            cache_layer_nodes_();
        }
        configure_writer_();
    }

    /// Replaces the VTK options, ContinuumLocalOptions::vtk (OutputSettable).
    ///
    /// \param vtk  VTK output from the next write on
    void set_output(const VtkOptions& vtk)
    {
        options_.vtk = vtk;
        configure_writer_();
    }

    /// Not copyable: the object owns PETSc objects and a model.
    ContinuumLocal(const ContinuumLocal&) = delete;
    /// Not copy-assignable.
    ContinuumLocal& operator=(const ContinuumLocal&) = delete;

    /// Moves the model, the PETSc objects and the settings; the source keeps no solver.
    ///
    /// SNES still holds the heap Context, so only its pointer to the ties is re-pointed, and a
    /// moved object solves like an unmoved one. The regularized driver is not moved: the
    /// destination rebuilds it when needed.
    ContinuumLocal(ContinuumLocal&& o) noexcept
        : sub_{o.sub_},
          materials_{std::move(o.materials_)},
          options_{o.options_},
          model_{std::move(o.model_)},
          model_ready_{o.model_ready_},
          ctx_{std::move(o.ctx_)},
          snes_{std::exchange(o.snes_, nullptr)},
          U_{std::exchange(o.U_, nullptr)},
          R_{std::exchange(o.R_, nullptr)},
          J_{std::exchange(o.J_, nullptr)},
          U_work_{std::exchange(o.U_work_, nullptr)},
          imp_work_{std::exchange(o.imp_work_, nullptr)},
          U_saved_{std::exchange(o.U_saved_, nullptr)},
          imp_checkpoint_{std::exchange(o.imp_checkpoint_, nullptr)},
          guess_{std::move(o.guess_)},
          output_writer_{std::move(o.output_writer_)},
          step_count_{o.step_count_},
          commit_rule_{o.commit_rule_},
          latest_cracks_{std::move(o.latest_cracks_)},
          crack_report_{o.crack_report_},
          trial_cracks_{o.trial_cracks_},
          last_solve_result_{o.last_solve_result_},
          substep_{o.substep_},
          failure_streak_{o.failure_streak_},
          last_good_frac_{o.last_good_frac_},
          penalty_couplings_{std::move(o.penalty_couplings_)},
          condensed_workspace_{std::move(o.condensed_workspace_)},
          state_transfer_callback_{std::move(o.state_transfer_callback_)},
          layer_node_ids_{std::move(o.layer_node_ids_)},
          interior_layer_bcs_{std::move(o.interior_layer_bcs_)},
          layer_kins_{std::move(o.layer_kins_)}
    {
        if (!condensed_workspace_) {
            condensed_workspace_ = std::make_unique<Workspace>();
        }
        //  SNES still holds ctx_.get(): only the pointers back into this object change. The
        //  model stays as setup_solver() left it.
        repoint_context_();
        //  The regularized driver is not moved; the destination rebuilds its own.
        o.reset_local_engine_();
    }

    /// Move assignment: releases this object's solver and model, then takes those of the source.
    ContinuumLocal& operator=(ContinuumLocal&& o) noexcept
    {
        if (this != &o) {
            //  Drop this object's regularized driver before replacing the model it references.
            reset_local_engine_();
            destroy_handles();
            sub_ = o.sub_;
            materials_ = std::move(o.materials_);
            options_ = o.options_;
            model_ = std::move(o.model_);
            model_ready_ = o.model_ready_;
            //  This object's SNES is gone (destroy_handles above), so its Context can go
            //  with it; take the source's together with the SNES that points at it.
            ctx_ = std::move(o.ctx_);
            snes_ = std::exchange(o.snes_, nullptr);
            U_ = std::exchange(o.U_, nullptr);
            R_ = std::exchange(o.R_, nullptr);
            J_ = std::exchange(o.J_, nullptr);
            U_work_ = std::exchange(o.U_work_, nullptr);
            imp_work_ = std::exchange(o.imp_work_, nullptr);
            U_saved_ = std::exchange(o.U_saved_, nullptr);
            imp_checkpoint_ = std::exchange(o.imp_checkpoint_, nullptr);
            guess_ = std::move(o.guess_);
            output_writer_ = std::move(o.output_writer_);
            step_count_ = o.step_count_;
            commit_rule_ = o.commit_rule_;
            latest_cracks_ = std::move(o.latest_cracks_);
            crack_report_ = o.crack_report_;
            trial_cracks_ = o.trial_cracks_;
            last_solve_result_ = o.last_solve_result_;
            substep_ = o.substep_;
            failure_streak_ = o.failure_streak_;
            last_good_frac_ = o.last_good_frac_;
            penalty_couplings_ = std::move(o.penalty_couplings_);
            condensed_workspace_ = std::move(o.condensed_workspace_);
            if (!condensed_workspace_) {
                condensed_workspace_ = std::make_unique<Workspace>();
            }
            layer_node_ids_ = std::move(o.layer_node_ids_);
            interior_layer_bcs_ = std::move(o.interior_layer_bcs_);
            layer_kins_ = std::move(o.layer_kins_);
            //  The source's engine captured the source `this`: drop it.
            o.reset_local_engine_();
            repoint_context_();
        }
        return *this;
    }

    /// Saved state of the local model, enough to undo the steps solved after it (see checkpoint).
    ///
    /// It holds the face kinematics, the state of the sub-step path and, once the model exists,
    /// the material state and copies of the solution and imposed vectors. It does not hold the
    /// options, the interior planes of the layers mode or the crack data.
    struct Checkpoint {
        petsc::OwnedVec u{}; ///< copy of the free-DOF solution U_ [L]; empty before the model
        petsc::OwnedVec prescribed{}; ///< copy of the imposed vector [L]; empty before the model
        std::optional<MixedCheckpoint> model{}; ///< material and state checkpoint of the model
        SectionKinematics face_a{};             ///< kinematics imposed on face_a
        SectionKinematics face_b{};             ///< kinematics imposed on face_b
        bool has_model{false};                  ///< true when the model had been built
        Substep substep{Substep::never};        ///< current sub-step rule of the later steps
        int num_failures{0};                    ///< consecutive full-step failures
        double next_fraction{1.0}; ///< first sub-step fraction of the next sub-stepped solve [-]
        int num_steps{0};          ///< finish_step calls, which number the VTK files [-]

        /// Name of a type of the model whose state has no form as bytes; empty when there is none,
        /// and before the model exists (solve::ArchivableCheckpoint).
        [[nodiscard]] std::string_view unwritable_type() const
        {
            return model ? model->unwritable_type() : std::string_view{};
        }

        /// Appends the bytes of the state.
        ///
        /// \throws fall_n::Error of kind usage when unwritable_type() is not empty, with its name
        void write(util::ByteWriter& out) const
        {
            out.write(model.has_value());
            mat::detail::write_value(out, face_a);
            mat::detail::write_value(out, face_b);
            out.write(has_model);
            out.write(substep);
            out.write(num_failures);
            out.write(next_fraction);
            out.write(num_steps);
            if (model) {
                petsc::detail::write_vec(out, u);
                petsc::detail::write_vec(out, prescribed);
                model->write(out);
            }
        }

        /// Replaces the state with that of the bytes that write appended.
        ///
        /// \param in  reader at the first byte of the state
        /// \pre this checkpoint was just taken from the local model that will take the state
        /// \throws fall_n::Error of kind usage when the bytes hold a model and this checkpoint does
        ///         not, because its local model has not been solved, and of kind io when the bytes
        ///         are of another model
        void read(util::ByteReader& in)
        {
            bool with_model = false;
            in.read(with_model);
            if (with_model && !model) {
                throw Error{
                    ErrorKind::usage,
                    "fall_n::fe2::ContinuumLocal: the bytes hold the state of a local model "
                    "that had been solved, and this one has no model before its first "
                    "solve. Call fe2::Analysis::initialize before resume."};
            }
            mat::detail::read_value(in, face_a);
            mat::detail::read_value(in, face_b);
            in.read(has_model);
            in.read(substep);
            in.read(num_failures);
            in.read(next_fraction);
            in.read(num_steps);
            if (with_model) {
                petsc::detail::read_vec(in, u);
                petsc::detail::read_vec(in, prescribed);
                model->read(in);
            } else {
                u = petsc::OwnedVec{};
                prescribed = petsc::OwnedVec{};
                model.reset();
            }
        }
    };

    /// Checkpoint type that the LocalModel concept requires.
    using checkpoint_type = Checkpoint;

    /// Whether every later step is solved by sub-steps: Substep::always given in the options, or
    /// the automatic switch after SubstepOptions::auto_after consecutive failed full steps.
    [[nodiscard]] bool is_substepping() const noexcept { return substep_ == Substep::always; }

    /// Sets who commits the material history of a converged full step.
    ///
    /// With solve::CommitRule::manual, a converged full step only synchronizes the
    /// displacement and the caller commits (commit). Sub-stepped solves and the first ramp
    /// commit every accepted sub-step whatever the rule says.
    ///
    /// \param rule  solve::CommitRule::automatic (the default) commits
    void set_commit_rule(solve::CommitRule rule) noexcept { commit_rule_ = rule; }
    /// Who commits the material history of a converged full step.
    [[nodiscard]] solve::CommitRule commit_rule() const noexcept { return commit_rule_; }

    /// Whether the layers mode is on (Interior::layers).
    [[nodiscard]] bool has_layers() const noexcept { return options_.interior == Interior::layers; }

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
            stations.push_back(2.0 * grid.z(grid.step * k) / length - 1.0);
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
    /// \throws fall_n::Error of kind usage when kins has fewer than 2 sections, or, in layers mode,
    ///         not one per element level
    /// \throws fall_n::Error of kind usage when a face or level node list does not match the domain
    void drive_profile(std::span<const SectionKinematics> kins)
    {
        if (kins.size() < 2) {
            throw Error{ErrorKind::usage, "fall_n::fe2::ContinuumLocal::drive_profile: "
                                          "needs at least the two extreme sections."};
        }
        if (!has_layers()) {
            drive(kins.front(), kins.back());
            return;
        }

        cache_layer_nodes_();
        if (kins.size() != layer_node_ids_.size()) {
            throw Error{ErrorKind::usage, "fall_n::fe2::ContinuumLocal::drive_profile: "
                                          "expected one SectionKinematics per element-layer level "
                                          "(kinematic_sample_stations().size())."};
        }

        layer_kins_.assign(kins.begin(), kins.end());
        interior_layer_bcs_.clear();
        interior_layer_bcs_.reserve(layer_node_ids_.size() - 2u);
        for (std::size_t k = 1; k + 1 < layer_node_ids_.size(); ++k) {
            interior_layer_bcs_.push_back(
                boundary_values(kins[k], sub_->domain, layer_node_ids_[k]));
        }
        make_bc_applicator_().update_kinematics(kins.front(), kins.back());
    }

    /// Sets the route that forms D, LocalTangent::mode of the options (TangentSelectable).
    ///
    /// \param mode  condensed (the default; finite differences when the condensation fails),
    ///              checked (condensed, replaced by finite differences when they disagree) or
    ///              fd_only
    void set_tangent_mode(TangentMode mode) noexcept { options_.tangent.mode = mode; }

    /// Callback that receives the element container of the model, concrete cells first and then
    /// the truss bars, to inject macro material history.
    using callback_type = std::function<void(typename MixedModel::container_type&)>;

    /// Registers the callback that the first solve_step calls once, after the model and the
    /// solver are built and before the first ramp.
    ///
    /// \param cb  callback; an empty one disables the transfer
    void set_state_transfer(callback_type cb) { state_transfer_callback_ = std::move(cb); }

    /// Saves the state needed to undo the steps solved after this call.
    ///
    /// Once the model exists the checkpoint copies the solution and imposed vectors and the
    /// model's material state; before that it holds only the face kinematics and the state of
    /// the sub-step path.
    ///
    /// \return a checkpoint that owns its PETSc vectors
    /// \throws petsc::Error when a vector copy fails
    [[nodiscard]] checkpoint_type checkpoint() const
    {
        checkpoint_type checkpoint;
        checkpoint.face_a = sub_->face_a;
        checkpoint.face_b = sub_->face_b;
        checkpoint.has_model = model_ready_;
        checkpoint.substep = substep_;
        checkpoint.num_failures = failure_streak_;
        checkpoint.next_fraction = last_good_frac_;
        checkpoint.num_steps = step_count_;

        if (model_ready_ && U_ && model_) {
            checkpoint.model.emplace(model_->checkpoint());
            FALL_N_PETSC_CHECK(VecDuplicate(U_, checkpoint.u.ptr()));
            FALL_N_PETSC_CHECK(VecCopy(U_, checkpoint.u.get()));
            FALL_N_PETSC_CHECK(VecDuplicate(model_->prescribed(), checkpoint.prescribed.ptr()));
            FALL_N_PETSC_CHECK(VecCopy(model_->prescribed(), checkpoint.prescribed.get()));
        }

        return checkpoint;
    }

    /// Returns the local model to a checkpoint.
    ///
    /// The face kinematics, the state of the sub-step path and the step count always come back. A
    /// checkpoint taken before the model existed discards the model, so the next solve_step
    /// rebuilds it from zero.
    /// Otherwise the material state, U_ and the imposed vector are restored (U_ set to zero and
    /// the imposed vector rewritten from the faces when the checkpoint lacks them) and the model's
    /// displacement is synchronized. The interior planes of the layers mode are not restored. A
    /// guess given before (set_guess) is dropped.
    ///
    /// \param checkpoint  a checkpoint of this object
    /// \pre if the checkpoint holds a model, this object still has its model (not checked; without
    ///      one, only the kinematics and the sub-step path are restored)
    /// \throws petsc::Error when a vector copy fails
    void restore(const checkpoint_type& checkpoint)
    {
        make_bc_applicator_().update_kinematics(checkpoint.face_a, checkpoint.face_b);
        guess_.reset();
        reseed_engine_ = true; // U_ will change: restart the regularized driver
        substep_ = checkpoint.substep;
        failure_streak_ = checkpoint.num_failures;
        last_good_frac_ = checkpoint.next_fraction;
        step_count_ = checkpoint.num_steps;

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
            FALL_N_PETSC_CHECK(VecCopy(checkpoint.prescribed.get(), model_->prescribed()));
        } else {
            make_bc_applicator_().write_values();
        }

        make_state_ops_().sync();
        model_ready_ = true;
    }

    /// The free displacements that the last solve_step() left, as a start for a later solve of the
    /// same step (GuessKeeping).
    ///
    /// \return a copy of the solution [L]; empty before the first solve_step
    /// \throws petsc::Error when the copy fails
    [[nodiscard]] petsc::OwnedUnknowns guess() const
    {
        petsc::OwnedUnknowns copy;
        if (model_ready_ && U_) {
            copy = petsc::duplicate(petsc::Unknowns{U_});
            FALL_N_PETSC_CHECK(VecCopy(U_, copy));
        }
        return copy;
    }

    /// Gives the displacements from which the next solve_step() starts its full step.
    ///
    /// The solution, the imposed values and the material of the start of the step stay what they
    /// are: they are what a failed solve returns to. When the full step does not converge from the
    /// guess, it is solved again from the start of the step, as without a guess, and the report is
    /// that of the second solve. The next solve_step() spends the guess, also when it solves by
    /// sub-steps, which start from the start of the step, and restore() drops it. Before the first
    /// solve_step, whose model starts from zero, the call does nothing.
    ///
    /// \param guess  a guess() of this object; an empty one leaves the start of the step
    void set_guess(petsc::OwnedUnknowns guess) noexcept
    {
        if (model_ready_) {
            guess_ = std::move(guess);
        }
    }

    /// Drives the two end faces with macro section kinematics.
    ///
    /// Stores kin_A as face_a and kin_B as face_b and rebuilds their Dirichlet lists: every face
    /// node takes the plane-section displacement of its section at its position
    /// (boundary_values), of which the model keeps the components that FaceRestraint leaves
    /// prescribed. The imposed vector is written by the next solve_step; in layers mode the
    /// interior planes keep their values (drive_profile updates them).
    ///
    /// \param kin_A  kinematics of face_a, the z_min end
    /// \param kin_B  kinematics of face_b, the z_max end
    /// \throws fall_n::Error of kind usage when the face node lists are empty or do not match the
    ///         domain
    /// \throws fall_n::Error of kind unsupported, before anything changes, with a FaceRestraint
    ///         other than rigid when the section axes of a face are not along the global axes
    void drive(const SectionKinematics& kin_A, const SectionKinematics& kin_B)
    {
        if (options_.restraint != FaceRestraint::rigid) {
            (void)section_axes_(kin_A);
            (void)section_axes_(kin_B);
        }
        make_bc_applicator_().update_kinematics(kin_A, kin_B);
    }

    /// Solves the block for the face kinematics last given; call it once per staggered iteration.
    ///
    /// The first call builds the model and ramps it from zero to the imposed values (first ramp,
    /// ContinuumLocalOptions::first). Later calls solve the step from the last solution, or from
    /// the guess of set_guess, as SubstepOptions::when says: a full step, retried by sub-steps when it fails with
    /// Substep::on_failure, or sub-steps only with Substep::skip_full and Substep::always. The
    /// call does not write VTK nor advance the step count (finish_step does); it stores the
    /// report and the crack summary of the reached state (trial_cracks).
    ///
    /// A local solve converges when ‖R‖₂ ≤ atol or ‖R‖₂ ≤ rtol·‖R₀‖₂. A solve that reaches the
    /// iteration cap (SNES_DIVERGED_MAX_IT) or whose step falls below NewtonLimits::step_rtol
    /// before that (SNES_CONVERGED_SNORM_RELATIVE) fails, cause newton_diverged, and is never
    /// committed as converged:
    ///  - a failed full step is rolled back: U_, the imposed vector and the material return to
    ///    the start of the step, while the faces keep the target kinematics for the next attempt;
    ///  - a sub-stepped solve keeps its accepted sub-steps committed and rolls back only the
    ///    failed remainder;
    ///  - the first ramp keeps its converged increments and the model counts as built.
    /// The failure is reported, not thrown: SolveReport::converged is false,
    /// SolveReport::progress is the fraction of the step reached (0 for a failed full step),
    /// SolveReport::failure and SolveReport::reason give the cause, and the caller may restore
    /// a checkpoint.
    ///
    /// \return report of the solve: route, convergence, iterations, residual, sub-steps, cuts,
    ///         rescues, reached fraction, failure data, averages and crack counts
    /// \throws fall_n::Error of kind usage from the first call when the layers mode is on and
    ///         drive_profile was never called
    /// \throws fall_n::Error of kind unsupported from the first call, with a FaceRestraint other
    ///         than rigid, when the section axes of a face are not along the global axes or a
    ///         released axis has no concrete face node on its centroidal line
    /// \throws petsc::Error when a PETSc call fails
    SolveReport solve_step(double /*time*/)
    {

        SolveReport result;

        if (!model_ready_)
            result = first_solve();
        else
            result = subsequent_solve();

        last_solve_result_ = result;
        if (model_ready_ && model_ && U_) {
            trial_cracks_ = CrackReport<MixedModel>::collect(*model_, *sub_, petsc::Unknowns{U_},
                                                             options_.min_opening, false)
                                .report;
        } else {
            trial_cracks_ = {};
        }

        // The detailed crack data, the VTK output and the step count wait for finish_step, so
        // the staggered iterations of one macro step neither repeat them nor advance the count.

        return result;
    }

    /// Closes an accepted macro step: collects the crack data, writes VTK when scheduled and
    /// advances the step count.
    ///
    /// VTK is written, and the detailed crack records kept, when the VTK interval of the options
    /// (VtkOptions::interval) is > 0 and the step count is a multiple of it. The crack summary is
    /// refreshed every call. A file that cannot be written logs a warning, and the run goes on.
    ///
    /// \param time  time of the macro step, as the analysis counts it, written in the VTK series
    void finish_step(double time)
    {
        const bool scheduled_vtk =
            options_.vtk.interval > 0 && step_count_ % options_.vtk.interval == 0;
        collect_crack_data(scheduled_vtk);

        if (scheduled_vtk) {
            static_cast<void>(try_write_(time, step_count_));
        }

        ++step_count_;
    }

    /// Writes the VTK files of the current state at once, whatever the interval, with the detailed
    /// crack records.
    ///
    /// The step count does not change.
    ///
    /// \param time  time written in the VTK series
    /// \param step  index that names the files
    /// \return status "written" with the paths of the files and the number of crack records,
    ///         status "not_initialized" before the first solve_step, or the message of the failure
    ///         when a file cannot be written, which is also logged as a warning
    [[nodiscard]] fe2::VtkReport write_output(double time, int step, double /*visual_scale*/ = 0.0)
    {
        fe2::VtkReport snapshot{};
        if (!model_ready_ || !model_ || !U_) {
            snapshot.status = "not_initialized";
            return snapshot;
        }

        collect_crack_data(/*retain_detail=*/true);
        if (std::string failure = try_write_(time, step); !failure.empty()) {
            snapshot.status = std::move(failure);
            return snapshot;
        }
        snapshot.written = true;
        snapshot.mesh_path = output_writer_.mesh_path(step);
        snapshot.gauss_path = output_writer_.profile() != io::vtk::OutputLevel::minimal
                                  ? output_writer_.gauss_path(step)
                                  : std::string{};
        if (output_writer_.profile() != io::vtk::OutputLevel::minimal) {
            const auto mode = output_writer_.crack_filter();
            if (mode == io::vtk::CrackFilter::all || mode == io::vtk::CrackFilter::both) {
                snapshot.cracks_path = output_writer_.cracks_path(step);
            }
            if (mode == io::vtk::CrackFilter::visible || mode == io::vtk::CrackFilter::both) {
                snapshot.cracks_visible_path = output_writer_.visible_cracks_path(step);
            }
        }
        snapshot.num_cracks = latest_cracks_.size();
        snapshot.status = "written";
        return snapshot;
    }

    /// Writes the VTK series files of the writer. A file that cannot be written logs a warning.
    void finalize()
    {
        static_cast<void>(logged_write_([this] { output_writer_.finalize(); }));
    }

    /// Id of the macro element this block belongs to.
    [[nodiscard]] std::size_t element_id() const noexcept { return sub_->element_id; }
    /// Number of finish_step calls so far.
    [[nodiscard]] int num_steps() const noexcept { return step_count_; }
    /// Local domain of the block.
    [[nodiscard]] const LocalDomain& domain() const noexcept { return *sub_; }
    /// Local domain of the block, mutable.
    [[nodiscard]] LocalDomain& domain() noexcept { return *sub_; }
    /// Crack records of the last detailed collection (a finish_step that wrote VTK, or
    /// write_output), not filtered by opening; empty after a finish_step without VTK.
    [[nodiscard]] const std::vector<mat::CrackRecord>& cracks() const noexcept
    {
        return latest_cracks_;
    }
    /// Report of the last solve_step.
    [[nodiscard]] const SolveReport& last_report() const noexcept { return last_solve_result_; }

    /// Crack summary of the last finish_step or write_output, counting openings above the threshold.
    [[nodiscard]] mat::CrackReport crack_report() const noexcept { return crack_report_; }

    /// Crack summary of the state the last solve_step reached, converged or not.
    [[nodiscard]] mat::CrackReport trial_cracks() const noexcept { return trial_cracks_; }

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
    /// of LocalTangent::correction. D inherits the material tangent the elements assemble; the
    /// default Ko–Bathe concrete gives the secant one. Entries pairing N or V with an axial or
    /// shear chord strain are [F], those pairing a moment with a rotation measure [F·L²], and the
    /// mixed ones [F·L].
    ///
    /// \param width   section width b [L]; it only scales the gaps of checked mode
    /// \param height  section height h [L]; it only scales the gaps of checked mode
    /// \param h_pert  relative perturbation h [-]; the face motion is about h·L (default 10⁻⁶)
    /// \return D; zero before the first solve_step and in invalid columns
    [[nodiscard]] Eigen::Matrix<double, 6, 6>
    tangent([[maybe_unused]] double width, [[maybe_unused]] double height, double h_pert = 1.0e-6)
    {
        return make_local_homogenizer_(width, height).compute_tangent(h_pert).tangent;
    }

    /// Section forces s = [N, M_y, M_z, V_y, V_z, M_t] at the current state, from the face_b
    /// reactions; the forces D is the tangent of.
    ///
    /// The element internal forces are assembled at the current solution, and the forces f_n on
    /// the face_b Dirichlet nodes are reduced to the face_b centroid x_b and rotated into the
    /// beam frame: F = R_b Σ f_n and M = R_b Σ (x_n − x_b) × f_n. Only the prescribed components
    /// of a node count: a component that FaceRestraint leaves free carries no reaction. They
    /// come from the solved field, not from stored integration-point state.
    ///
    /// \param width   not used by the reaction operator [L]
    /// \param height  not used by the reaction operator [L]
    /// \return s, forces [F] and moments [F·L]; zero before the first solve_step
    [[nodiscard]] Eigen::Vector<double, 6> resultants([[maybe_unused]] double width,
                                                      [[maybe_unused]] double height)
    {
        if (!model_ready_)
            return Eigen::Vector<double, 6>::Zero();
        return make_local_homogenizer_(width, height).resultants();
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
    [[nodiscard]] Eigen::Vector<double, 6> average_resultants(double width, double height)
    {
        if (!model_ready_)
            return Eigen::Vector<double, 6>::Zero();

        SolveReport result = extract_results(true);
        detail::HomogenizedSection hs = detail::average_section(result, *sub_, width, height);

        Eigen::Vector<double, 6> f_hom;
        f_hom << hs.N, hs.My, hs.Mz, hs.Vy, hs.Vz, 0.0;
        return f_hom;
    }

    /// Section forces s, tangent D and their diagnostics, the effective operator of the
    /// LocalModel concept.
    ///
    /// s and D are formed as resultants() and tangent() state.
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
    [[nodiscard]] SectionResponse response(double width, double height, double h_pert = 1.0e-6)
    {
        auto response = make_local_homogenizer_(width, height).response(h_pert);
        //  Comparison operator: the volume-average estimate replaces the face_b reaction forces,
        //  while D stays the reaction one.
        if (options_.forces == Homogenization::volume_average && model_ready_ &&
            response.status != ResponseStatus::not_ready &&
            response.status != ResponseStatus::solve_failed) {
            response.forces = average_resultants(width, height);
            response.homogenization = Homogenization::volume_average;
            response.consistent = false;
        }
        return response;
    }

    /// Copies the current total displacement (U_ plus the imposed values) into the model's
    /// displacement vector without committing the material history.
    void sync() { make_state_ops_().sync(); }

    /// Commits the material history of every element at the current total displacement and
    /// synchronizes the model's displacement vector.
    void commit() { make_state_ops_().commit(); }

    /// Returns the material state of every element to its last commit; the displacement vectors
    /// are not touched.
    void revert() { make_state_ops_().revert(); }

private:
    /// Destroys the PETSc vectors, matrix and SNES that exist and nulls their handles.
    void destroy_handles()
    {
        if (U_) {
            FALL_N_PETSC_CHECK(VecDestroy(&U_));
            U_ = nullptr;
        }
        if (R_) {
            FALL_N_PETSC_CHECK(VecDestroy(&R_));
            R_ = nullptr;
        }
        if (U_work_) {
            FALL_N_PETSC_CHECK(VecDestroy(&U_work_));
            U_work_ = nullptr;
        }
        if (imp_work_) {
            FALL_N_PETSC_CHECK(VecDestroy(&imp_work_));
            imp_work_ = nullptr;
        }
        if (U_saved_) {
            FALL_N_PETSC_CHECK(VecDestroy(&U_saved_));
            U_saved_ = nullptr;
        }
        if (imp_checkpoint_) {
            FALL_N_PETSC_CHECK(VecDestroy(&imp_checkpoint_));
            imp_checkpoint_ = nullptr;
        }
        if (J_) {
            FALL_N_PETSC_CHECK(MatDestroy(&J_));
            J_ = nullptr;
        }
        if (snes_) {
            FALL_N_PETSC_CHECK(SNESDestroy(&snes_));
            snes_ = nullptr;
        }
    }

    /// Re-points the SNES context to this object's ties and options after a move; the heap
    /// Context and its SNES came along, but those pointers still named the source members.
    void repoint_context_() noexcept
    {
        if (ctx_) {
            ctx_->penalty_couplings = &penalty_couplings_;
            ctx_->options = &options_;
        }
    }

    /// Writes the face Dirichlet values, and in layers mode the interior plane values, into the
    /// imposed vector of the model; every other entry becomes zero.
    void write_imposed_values() { make_bc_applicator_().write_values(); }

    /// 1D Lagrange shape function on [−1, 1]: linear for n = 2, quadratic for n = 3.
    ///
    /// n = 2: N₀ = (1 − t)/2, N₁ = (1 + t)/2. n = 3, nodes at −1, 0, 1: N₀ = t(t − 1)/2,
    /// N₁ = (1 − t)(1 + t), N₂ = t(t + 1)/2.
    ///
    /// \param n  number of nodes, 2 or 3; any other value is treated as 3
    /// \param i  local node index; out of range gives 0 for n = 3
    /// \param t  natural coordinate [-]
    /// \return N_i(t) [-]
    static double shape_value_1d(int n, int i, double t) noexcept
    {
        if (n == 2)
            return (i == 0) ? (1.0 - t) * 0.5 : (1.0 + t) * 0.5;
        switch (i) {
        case 0:
            return t * (t - 1.0) * 0.5;
        case 1:
            return (1.0 - t) * (1.0 + t);
        case 2:
            return t * (t + 1.0) * 0.5;
        default:
            return 0.0;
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
    void build_ties()
    {
        penalty_couplings_.clear();

        if (!sub_->has_rebar() || sub_->rebar_embeddings.empty())
            return;

        const auto& grid = sub_->grid;
        const int step = grid.step;
        const int nz = grid.num_cells_z;
        const int n_per = (step == 1) ? 2 : 3; // nodes per element dir

        const std::size_t num_bars = sub_->rebar_diameters.size();
        const std::size_t rpb = static_cast<std::size_t>(step * nz + 1);

        auto& domain = sub_->domain;

        for (std::size_t b = 0; b < num_bars; ++b) {
            for (std::size_t iz_sub = 0; iz_sub < rpb; ++iz_sub) {
                // The end nodes carry the face Dirichlet values.
                if (iz_sub == 0 || iz_sub == rpb - 1)
                    continue;

                const std::size_t idx = b * rpb + iz_sub;
                const auto& emb = sub_->rebar_embeddings[idx];

                const PetscInt bar_id = domain.vertex_plex_id(static_cast<std::size_t>(emb.node));

                rc::Tie pc;
                pc.bar_id = bar_id;

                for (int i2 = 0; i2 < n_per; ++i2) {
                    for (int i1 = 0; i1 < n_per; ++i1) {
                        for (int i0 = 0; i0 < n_per; ++i0) {
                            int gix = step * emb.host_elem_ix + i0;
                            int giy = step * emb.host_elem_iy + i1;
                            int giz = step * emb.host_elem_iz + i2;

                            PetscInt hnid = grid.node_id(gix, giy, giz);
                            PetscInt host_id =
                                domain.vertex_plex_id(static_cast<std::size_t>(hnid));

                            double Ni = shape_value_1d(n_per, i0, emb.xi) *
                                        shape_value_1d(n_per, i1, emb.eta) *
                                        shape_value_1d(n_per, i2, emb.zeta);

                            if (std::abs(Ni) > 1e-15)
                                pc.weights.emplace_back(host_id, Ni);
                        }
                    }
                }

                penalty_couplings_.push_back(std::move(pc));
            }
        }

        const auto& law = options_.bond.law;
        if (law.saturating) {
            util::info("fe2::ContinuumLocal",
                       "[local model {}] Bond-slip coupling: {} interior rebar "
                       "nodes, α0 = {:.1e}, αr/α0 = {:.2f}, s_ref = {:.3e} m",
                       sub_->element_id, penalty_couplings_.size(), options_.bond.penalty,
                       law.residual_ratio, law.slip_scale);
            if (law.adaptive) {
                util::info("fe2::ContinuumLocal",
                           "[local model {}] Adaptive bond-slip: s_ref_max/s_ref = "
                           "{:.2f}, αr_floor/α0 = {:.2f}",
                           sub_->element_id, law.max_slip_factor, law.min_residual_ratio);
            }
        } else {
            util::info("fe2::ContinuumLocal",
                       "[local model {}] Penalty coupling: {} interior "
                       "rebar nodes, α = {:.1e}",
                       sub_->element_id, penalty_couplings_.size(), options_.bond.penalty);
        }
    }

    /// Creates the persistent solver: U_ (zero), the work and rollback vectors, the Jacobian
    /// matrix, the heap Context and the SNES with its callbacks.
    ///
    /// SNES takes the tolerances and the iteration cap at this call only. The SNES has the
    /// options prefix
    /// solve::local_options_prefix ("local_"), so the unprefixed options meant for the macro
    /// solver do not reach it. The settings below are written first and SNESSetFromOptions
    /// runs after them, so an option with that prefix (-local_snes_type, -local_snes_rtol,
    /// -local_ksp_type, -local_pc_type, -local_snes_linesearch_type, ...) wins over them.
    void setup_solver()
    {
        DM dm = model_->dm();

        FALL_N_PETSC_CHECK(DMCreateGlobalVector(dm, &U_));
        FALL_N_PETSC_CHECK(VecDuplicate(U_, &R_));
        FALL_N_PETSC_CHECK(VecDuplicate(U_, &U_work_));
        FALL_N_PETSC_CHECK(VecDuplicate(U_, &U_saved_));
        FALL_N_PETSC_CHECK(VecDuplicate(model_->prescribed(), &imp_work_));
        FALL_N_PETSC_CHECK(VecDuplicate(model_->prescribed(), &imp_checkpoint_));
        J_ = std::as_const(*model_).make_matrix().release();

        FALL_N_PETSC_CHECK(VecSet(U_, 0.0));

        if (!ctx_) {
            ctx_ = std::make_unique<Context>();
        }
        *ctx_ = Context{model_.get(), &penalty_couplings_, &options_};

        FALL_N_PETSC_CHECK(SNESCreate(PETSC_COMM_SELF, &snes_));
        FALL_N_PETSC_CHECK(
            SNESSetOptionsPrefix(snes_, std::string{solve::local_options_prefix}.c_str()));
        FALL_N_PETSC_CHECK(SNESSetFunction(snes_, R_, FormResidual, ctx_.get()));
        FALL_N_PETSC_CHECK(SNESSetJacobian(snes_, J_, J_, FormJacobian, ctx_.get()));

        // Settings of this solver, written before SNESSetFromOptions so that the options with
        // the prefix of the local models win over them.
        //
        // Newton with a line search. The L2 line search minimizes ‖F(x + λΔx)‖₂² along the
        // Newton direction. Backtracking (bt) rejects many steps when the material tangent is
        // secant, and the full step (basic) can overshoot into states outside the material
        // domain (SNES_DIVERGED_FUNCTION_DOMAIN). The function-evaluation cap keeps the PETSc
        // default.
        {
            SNESSetType(snes_, SNESNEWTONLS);
            FALL_N_PETSC_CHECK(SNESSetTolerances(snes_, options_.newton.atol, options_.newton.rtol,
                                                 options_.newton.step_rtol,
                                                 options_.newton.max_iter, PETSC_DEFAULT));
            SNESLineSearch linesearch;
            FALL_N_PETSC_CHECK(SNESGetLineSearch(snes_, &linesearch));
            SNESLineSearchSetType(linesearch, SNESLINESEARCHL2);

            //  Direct LU on the local system, with the fill-reducing ordering of PETSc's PCLU
            //  default (nested dissection). PCFactorSetReuseOrdering keeps the ordering across
            //  factorizations, since the sparsity pattern does not change between steps.
            KSP ksp;
            FALL_N_PETSC_CHECK(SNESGetKSP(snes_, &ksp));
            KSPSetType(ksp, KSPPREONLY);
            PC pc;
            FALL_N_PETSC_CHECK(KSPGetPC(ksp, &pc));
            PCSetType(pc, PCLU);
            FALL_N_PETSC_CHECK(PCFactorSetReuseOrdering(pc, PETSC_TRUE));
        }
        FALL_N_PETSC_CHECK(SNESSetFromOptions(snes_));
    }

    /// Builds the model and loads it from zero to the imposed values: the first solve_step.
    ///
    /// Every concrete cell gets a copy of the concrete prototype and every bar cell (2- or 3-node
    /// truss) a copy of the steel prototype and its bar area; the face values that FaceRestraint
    /// leaves prescribed, and in layers mode the interior plane values, are prescribed before
    /// setup. Then the ties, the SNES and the
    /// optional state transfer, and the first ramp from a zero imposed vector to the target:
    /// adaptive (solve_rescued_ramp_) when sub-stepping is on or bisections are allowed,
    /// otherwise N fixed increments that stop at the first failure, which rolls back the material
    /// but leaves U_ and the imposed vector at the failed increment. Converged increments are
    /// committed, and the model counts as built whether or not the ramp converged.
    ///
    /// \return report with route first_ramp
    /// \throws fall_n::Error of kind usage when the layers mode is on with more than one element
    ///         layer and no interior planes were given
    /// \throws fall_n::Error of kind unsupported, before the model is built, as face_masks_
    SolveReport first_solve()
    {
        // 0. Components of the face nodes that stay prescribed; checked before anything is built.
        const auto masks_a = face_masks_(sub_->bc_a, sub_->face_a);
        const auto masks_b = face_masks_(sub_->bc_b, sub_->face_b);

        // 1. Materials, copies of the prototypes.
        Material<Policy> mat = materials_.concrete;

        // Element list: elem::Continuum cells for the concrete, elem::Truss cells for the bars.
        std::vector<Element<3>> elems;

        const std::size_t rebar_first =
            sub_->has_rebar() ? sub_->rebar_range.first : sub_->domain.num_cells();

        {
            std::size_t idx = 0;
            for (auto& geom : sub_->domain.cells()) {
                if (idx >= rebar_first)
                    break;
                elems.emplace_back(ConcreteElement{&geom, mat});
                ++idx;
            }
        }

        // Bar cells, num_cells_z per bar, each with the area of its bar.
        if (sub_->has_rebar()) {
            Material<mat::Uniaxial> steel_mat = materials_.steel;

            const int nz = sub_->grid.num_cells_z;
            std::size_t bar_idx = 0;
            for (std::size_t i = sub_->rebar_range.first; i < sub_->rebar_range.end; ++i) {
                auto& geom = sub_->domain.cells()[i];
                double area = sub_->rebar_areas[bar_idx / static_cast<std::size_t>(nz)];
                if (sub_->num_bar_nodes == 3) {
                    elems.emplace_back(elem::Truss<3, 3>{&geom, steel_mat, area});
                } else {
                    elems.emplace_back(elem::Truss<3>{&geom, steel_mat, area});
                }
                ++bar_idx;
            }
        }

        model_ = std::make_unique<MixedModel>(sub_->domain, std::move(elems));

        // 2. Dirichlet values; prescribe must precede setup.
        prescribe_face_(sub_->bc_a, masks_a);
        prescribe_face_(sub_->bc_b, masks_b);

        //  Layers mode: the interior element levels are Dirichlet planes too; drive_profile must
        //  have filled their lists.
        if (has_layers()) {
            if (interior_layer_bcs_.empty() && sub_->grid.num_cells_z > 1) {
                throw Error{ErrorKind::usage, "fall_n::fe2::ContinuumLocal: interior kinematics "
                                              "enabled but update_kinematics_profile() was never "
                                              "called before the first solve."};
            }
            for (const auto& bc_list : interior_layer_bcs_)
                for (const auto& [nid, u] : bc_list)
                    model_->prescribe(nid, {u[0], u[1], u[2]});
        }

        model_->setup();

        // 3. Bar ties, then a fresh condensation workspace.
        build_ties();
        condensed_workspace_->reset();

        // 4. Persistent solver and, when selected, the regularized driver. The ties enter the
        //    model as one term, which both drivers evaluate with the elements.
        setup_solver();
        model_->add_term(TieTerm{ctx_.get()});
        ensure_local_engine_();
        reseed_engine_ = true;

        // 5. Macro material history into the elements before the ramp, so that the bars start
        //    with their cyclic history and the cells with their initial state.
        if (state_transfer_callback_) {
            state_transfer_callback_(model_->elements());
        }

        // 6. Keep the target imposed vector and ramp to it from zero.
        Vec target;
        FALL_N_PETSC_CHECK(VecDuplicate(model_->prescribed(), &target));
        FALL_N_PETSC_CHECK(VecCopy(model_->prescribed(), target));
        const int N = options_.first.count;
        const int first_bisections = options_.first.max_bisections;

        // Size of the target and ramp settings, logged once at debug level.
        {
            PetscReal tnorm;
            FALL_N_PETSC_CHECK(VecNorm(target, NORM_INFINITY, &tnorm));
            util::debug("fe2::ContinuumLocal", "[first_solve] target ||imposed||_inf = {:.6e}",
                        tnorm);
            util::debug("fe2::ContinuumLocal",
                        "[first_solve] N={} increments, snes_max_it={}, atol={:.2e}, rtol={:.2e}",
                        N, options_.newton.max_iter, options_.newton.atol, options_.newton.rtol);
        }

        Vec imp_zero;
        FALL_N_PETSC_CHECK(VecDuplicate(model_->prescribed(), &imp_zero));
        FALL_N_PETSC_CHECK(VecSet(imp_zero, 0.0));
        FALL_N_PETSC_CHECK(VecCopy(imp_zero, model_->prescribed()));

        const bool use_adaptive = substep_ == Substep::always || first_bisections > 0;
        RampResult adaptive_stats{};
        bool converged = true;
        int substeps_done = 0;
        int last_reason = 0;
        PetscInt last_nits = 0;
        double last_fnorm = 0.0;
        int total_bisections = 0;
        double smallest_step = (N > 0) ? 1.0 / static_cast<double>(N) : 0.0;
        double last_target = 0.0;
        double last_step = smallest_step;
        int failed_substep = 0;
        FailureCause failure_cause = FailureCause::none;

        if (use_adaptive) {
            const int max_substeps = std::max(options_.substep.max_steps,
                                              std::max(1, N) * (std::max(0, first_bisections) + 1));
            adaptive_stats =
                solve_rescued_ramp_(imp_zero, target, (N > 0) ? 1.0 / static_cast<double>(N) : 1.0,
                                    first_bisections, max_substeps, false);
            converged = adaptive_stats.converged;
            substeps_done = adaptive_stats.total_substeps;
            last_reason = adaptive_stats.last_reason;
            last_nits = adaptive_stats.last_snes_iterations;
            last_fnorm = adaptive_stats.last_function_norm;
            total_bisections = adaptive_stats.total_bisections;
            smallest_step = adaptive_stats.smallest_step;
            last_target = adaptive_stats.last_target;
            last_step = adaptive_stats.last_step;
            failed_substep = adaptive_stats.failed_substep;
            failure_cause = adaptive_stats.failure_cause;
        } else {
            for (int k = 1; k <= N; ++k) {
                const double p = static_cast<double>(k) / static_cast<double>(N);

                FALL_N_PETSC_CHECK(VecCopy(target, model_->prescribed()));
                FALL_N_PETSC_CHECK(VecScale(model_->prescribed(), p));

                const auto engine_result = solve_imposed_state_(p);
                const SNESConvergedReason reason = engine_result.reason;
                const PetscInt nits = engine_result.iterations;
                const PetscReal fnorm = engine_result.function_norm;
                last_reason = static_cast<int>(reason);
                last_nits = nits;
                last_fnorm = static_cast<double>(fnorm);

                util::debug("fe2::ContinuumLocal",
                            "[first_solve] k={}/{} p={:.4f} reason={} iters={} ||F||={:.4e}", k, N,
                            p, static_cast<int>(reason), nits, fnorm);

                if (solve::detail::met_tolerance(reason)) {
                    commit();
                    substeps_done = k;
                } else {
                    revert();
                    converged = false;
                    failed_substep = substeps_done + 1;
                    last_target = (N > 0)
                                      ? static_cast<double>(failed_substep) / static_cast<double>(N)
                                      : 0.0;
                    failure_cause = classify_failure_(reason);
                    break;
                }
            }
        }

        FALL_N_PETSC_CHECK(VecDestroy(&target));
        FALL_N_PETSC_CHECK(VecDestroy(&imp_zero));
        model_ready_ = true;

        const auto crack_counts = count_cracks_();
        auto result = extract_results(converged);
        result.route = SolveRoute::first_ramp;
        result.failure = converged ? FailureCause::none : failure_cause;
        result.reason = last_reason;
        result.num_iter = last_nits;
        result.residual_norm = last_fnorm;
        result.num_substeps = substeps_done;
        result.num_cuts = total_bisections;
        result.num_rescues = adaptive_stats.total_rescues;
        result.progress =
            use_adaptive
                ? adaptive_stats.achieved_fraction
                : ((N > 0) ? static_cast<double>(substeps_done) / static_cast<double>(N) : 0.0);
        result.rescue_progress = adaptive_stats.rescue_start;
        result.substepped = substep_ == Substep::always;
        result.failed_index = converged ? 0 : failed_substep;
        result.failed_target = converged ? result.progress : last_target;
        result.failed_step = last_step;
        result.min_step = smallest_step;
        copy_crack_counts_(result, crack_counts);
        return result;
    }

    /// Solves a later step from the current solution: every solve_step after the first.
    ///
    /// With Substep::always or Substep::skip_full it goes to substepped_solve.
    /// Otherwise it writes the imposed values and solves the whole increment at once from U_, or
    /// from the guess of set_guess, and once more from U_ when it does not converge from the
    /// guess. A converged full step commits the material (or only synchronizes it with
    /// solve::CommitRule::manual) and clears the failure count. A failed one
    /// restores U_, the imposed vector and the material to the start of the step; then it retries
    /// by sub-steps with Substep::on_failure, or counts the failure and, at
    /// SubstepOptions::auto_after consecutive failures, switches to Substep::always for good and
    /// retries by sub-steps; otherwise it returns a report with converged = false and progress 0.
    ///
    /// \return report with route full_step, or the report of the sub-stepped solve
    SolveReport subsequent_solve()
    {
        // This solve spends the guess whatever its route.
        const petsc::OwnedUnknowns guess = std::exchange(guess_, petsc::OwnedUnknowns{});

        if (substep_ == Substep::always)
            return substepped_solve();

        if (substep_ == Substep::skip_full) {
            util::debug("fe2::ContinuumLocal",
                        "[local model {}] Skipping full-step SNES; using adaptive "
                        "sub-stepping",
                        sub_->element_id);
            return substepped_solve();
        }

        // Full step.

        // The regularized driver restarts from U_ with a fresh secant history at every call.
        reseed_engine_ = true;

        // Keep the imposed vector of the start of the step, then write the target one.
        FALL_N_PETSC_CHECK(VecCopy(model_->prescribed(), imp_work_));

        write_imposed_values();

        // Keep U_ of the start of the step for the rollback.
        FALL_N_PETSC_CHECK(VecCopy(U_, U_work_));

        // The solve starts from the guess, or from the current U_, not from zero.
        if (guess) {
            FALL_N_PETSC_CHECK(VecCopy(guess, U_));
        }
        const auto engine_result = solve_imposed_state_(1.0);
        const SNESConvergedReason reason = engine_result.reason;
        const PetscInt nits = engine_result.iterations;
        const PetscReal fnorm = engine_result.function_norm;

        if (options_.trace == solve::Trace::on) {
            util::info("fe2::ContinuumLocal",
                       "[local-solve] sub={} fnorm={:.3e} iters={} reason={}", sub_->element_id,
                       static_cast<double>(fnorm), static_cast<int>(nits),
                       static_cast<int>(reason));
        }

        bool converged = solve::detail::met_tolerance(reason);
        if (converged) {
            if (commit_rule_ == solve::CommitRule::automatic)
                commit();
            else
                sync();
            failure_streak_ = 0;
        } else {
            FALL_N_PETSC_CHECK(VecCopy(U_work_, U_)); // solution of the start of the step
            FALL_N_PETSC_CHECK(VecCopy(
                imp_work_, model_->prescribed())); // imposed vector of the start of the step
            revert();
            reseed_engine_ = true; // U_ rolled back: restart the regularized driver

            if (guess) {
                util::debug("fe2::ContinuumLocal",
                            "[local model {}] No convergence from the guess; solving from the "
                            "start of the step",
                            sub_->element_id);
                return subsequent_solve(); // guess_ is empty: this happens once
            }

            if (substep_ == Substep::on_failure) {
                util::info("fe2::ContinuumLocal",
                           "[local model {}] Full-step SNES diverged; retrying with "
                           "adaptive sub-stepping",
                           sub_->element_id);
                return substepped_solve();
            }

            // Repeated failures turn sub-stepping on for every later step.
            ++failure_streak_;
            if (failure_streak_ >= options_.substep.auto_after) {
                substep_ = Substep::always;
                util::warning("fe2::ContinuumLocal",
                              "[local model {}] Auto-enabling adaptive sub-stepping "
                              "after {} consecutive SNES divergences",
                              sub_->element_id, failure_streak_);
                return substepped_solve();
            }
        }

        const auto crack_counts = count_cracks_();
        auto result = extract_results(converged);
        result.route = SolveRoute::full_step;
        result.failure = converged ? FailureCause::none : classify_failure_(reason);
        result.reason = static_cast<int>(reason);
        result.num_iter = nits;
        result.residual_norm = static_cast<double>(fnorm);
        result.progress = converged ? 1.0 : 0.0;
        result.substepped = false;
        result.failed_index = converged ? 0 : 1;
        result.failed_target = 1.0;
        result.failed_step = 1.0;
        result.min_step = 1.0;
        copy_crack_counts_(result, crack_counts);
        return result;
    }

    /// Solves a later step by adaptive sub-steps of the imposed displacement.
    ///
    /// The imposed values are ramped from those of the start of the step to the target
    /// (solve_rescued_ramp_), starting from the first fraction the previous sub-stepped
    /// solve left, with the sub-step and halving limits of SubstepOptions; no
    /// arc-length constraint is involved. Accepted sub-steps stay committed even when the ramp
    /// stops short. The failure count is cleared when the ramp converges or accepts at least one
    /// sub-step, and grows otherwise.
    ///
    /// \return report with route substepped and the reached fraction as progress
    SolveReport substepped_solve()
    {
        // The regularized driver restarts from U_ with a fresh secant history at every call.
        reseed_engine_ = true;

        // 1. Imposed values of the start of the step.
        Vec imp_prev;
        FALL_N_PETSC_CHECK(VecDuplicate(model_->prescribed(), &imp_prev));
        FALL_N_PETSC_CHECK(VecCopy(model_->prescribed(), imp_prev));

        // 2. Imposed values of the target.
        write_imposed_values();

        Vec imp_target;
        FALL_N_PETSC_CHECK(VecDuplicate(model_->prescribed(), &imp_target));
        FALL_N_PETSC_CHECK(VecCopy(model_->prescribed(), imp_target));
        const auto stats =
            solve_rescued_ramp_(imp_prev, imp_target, std::clamp(last_good_frac_, 1.0e-12, 1.0),
                                options_.substep.max_cuts, options_.substep.max_steps, true);

        // 3. Failure count; the ramp already stored the next first fraction.
        if (stats.converged) {
            failure_streak_ = 0;
        } else {
            if (stats.total_substeps > 0) {
                // Partial progress: the accepted sub-steps stay committed.
                failure_streak_ = 0;
            } else {
                ++failure_streak_;
            }
        }

        FALL_N_PETSC_CHECK(VecDestroy(&imp_prev));
        FALL_N_PETSC_CHECK(VecDestroy(&imp_target));

        const auto crack_counts = count_cracks_();
        auto result = extract_results(stats.converged);
        result.route = SolveRoute::substepped;
        result.failure = stats.converged ? FailureCause::none : stats.failure_cause;
        result.reason = stats.last_reason;
        result.num_iter = stats.last_snes_iterations;
        result.residual_norm = stats.last_function_norm;
        result.num_substeps = stats.total_substeps;
        result.num_cuts = stats.total_bisections;
        result.num_rescues = stats.total_rescues;
        result.progress = stats.achieved_fraction;
        result.rescue_progress = stats.rescue_start;
        result.substepped = true;
        result.failed_target = stats.last_target;
        result.failed_step = stats.last_step;
        result.min_step = stats.smallest_step;
        result.failed_index = stats.converged ? 0 : stats.failed_substep;
        copy_crack_counts_(result, crack_counts);
        return result;
    }

    /// Field summary of the current state for a solve report.
    ///
    /// It fills the largest |u| of the model's displacement vector, the unweighted means σ̄ and ε̄
    /// of the stress and strain over the integration points of the concrete at the current
    /// solution (the bars are left out: the axial stress of a bar is on its own axis and not a
    /// component in the frame of the block), the largest von Mises stress, the number of points,
    /// and E_eff = σ̄_xx/ε̄_xx and
    /// G_eff = σ̄_xy/γ̄_xy in global axes (left at zero when the strain is below 10⁻¹⁵).
    ///
    /// \param converged  value stored as SolveReport::converged
    /// \return the report, without route, iteration or failure data
    SolveReport extract_results(bool converged)
    {
        SolveReport result;
        result.converged = converged;

        // Largest |u| of the model's displacement vector.
        const PetscScalar* arr;
        PetscInt n;
        FALL_N_PETSC_CHECK(VecGetLocalSize(model_->trial_displacement(), &n));
        FALL_N_PETSC_CHECK(VecGetArrayRead(model_->trial_displacement(), &arr));
        for (PetscInt i = 0; i < n; ++i)
            result.max_displacement = std::max(result.max_displacement, std::abs(arr[i]));
        FALL_N_PETSC_CHECK(VecRestoreArrayRead(model_->trial_displacement(), &arr));

        // Unweighted point means of stress and strain, and the largest von Mises stress.
        Eigen::Vector<double, 6> sum_stress = Eigen::Vector<double, 6>::Zero();
        Eigen::Vector<double, 6> sum_strain = Eigen::Vector<double, 6>::Zero();
        double max_vm = 0.0;

        {
            DM dm = model_->dm();
            petsc::DMLocalVector u_lease{dm};
            const petsc::DofField u_local = u_lease;
            FALL_N_PETSC_CHECK(VecSet(u_local, 0.0));
            FALL_N_PETSC_CHECK(DMGlobalToLocal(dm, U_, INSERT_VALUES, u_local));
            FALL_N_PETSC_CHECK(VecAXPY(u_local, 1.0, model_->prescribed()));

            // The elements of the bars give their points too. They stay out of these means.
            const auto& elements = model_->elements();
            const std::size_t first_bar =
                sub_->has_rebar() ? sub_->rebar_range.first : elements.size();
            const std::size_t last_bar =
                sub_->has_rebar() ? sub_->rebar_range.end : elements.size();
            for (std::size_t e = 0; e < elements.size(); ++e) {
                if (e >= first_bar && e < last_bar) {
                    continue;
                }
                for (const auto& snap : elements[e].point_snapshots(u_local)) {
                    sum_stress += snap.stress;
                    sum_strain += snap.strain;

                    const auto& sv = snap.stress;
                    const double vm = std::sqrt(
                        std::max(0.0, sv[0] * sv[0] + sv[1] * sv[1] + sv[2] * sv[2] -
                                          sv[0] * sv[1] - sv[1] * sv[2] - sv[0] * sv[2] +
                                          3.0 * (sv[3] * sv[3] + sv[4] * sv[4] + sv[5] * sv[5])));
                    max_vm = std::max(max_vm, vm);
                    ++result.num_points;
                }
            }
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
    void collect_crack_data(bool retain_detail = false)
    {
        if (!model_) {
            latest_cracks_.clear();
            crack_report_ = {};
            trial_cracks_ = {};
            return;
        }
        const auto crack_state = CrackReport<MixedModel>::collect(
            *model_, *sub_, petsc::Unknowns{U_}, options_.min_opening, retain_detail);
        latest_cracks_ = crack_state.cracks;
        crack_report_ = crack_state.report;
        trial_cracks_ = crack_state.report;
    }

    /// Writes the VTK files of the current state: mesh, points, cracks above the opening
    /// threshold, and the bars with their tie data.
    ///
    /// \param time  time written in the VTK series
    /// \param step  index that names the files
    void write_files_(double time, int step)
    {
        output_writer_.write_snapshot(
            time, step, *model_, petsc::Unknowns{U_}, *sub_, options_.vtk.axes[0],
            options_.vtk.axes[1], options_.vtk.axes[2], latest_cracks_, options_.min_opening,
            &penalty_couplings_, options_.bond.penalty, options_.bond.law);
    }

    /// Runs a write and logs a file that cannot be written as a warning, so that the output of a
    /// site never stops the run.
    ///
    /// \param write  callable without arguments
    /// \return the message of the failure; empty when every file was written
    template <typename Write>
    [[nodiscard]] std::string logged_write_(Write&& write) const
    {
        try {
            std::forward<Write>(write)();
        } catch (const Error& error) {
            if (error.kind() != ErrorKind::io) {
                throw;
            }
            util::warning("fe2::ContinuumLocal", "output of the local model of element {}: {}",
                          sub_->element_id, error.what());
            return error.what();
        }
        return {};
    }

    /// write_files_ through logged_write_.
    [[nodiscard]] std::string try_write_(double time, int step)
    {
        return logged_write_([this, time, step] { write_files_(time, step); });
    }

public:
    /// Snapshots of the material points of every element at the current solution.
    ///
    /// The points keep no strain, so the strain and the stress of a snapshot are evaluated here
    /// at the displacement of the model, the solution plus the imposed values.
    ///
    /// \return entry e holds the points of element e of the model in rule order. The concrete
    ///         cells come first. The entries of the bars follow them: a point of a bar has its
    ///         axial strain and stress in the first component. Empty before the first
    ///         solve_step
    [[nodiscard]] std::vector<std::vector<elem::PointSnapshot>> point_snapshots() const
    {
        if (!model_ || !model_ready_ || U_ == nullptr)
            return {};

        DM dm = model_->dm();
        const petsc::DMLocalVector u_local{dm};
        FALL_N_PETSC_CHECK(VecSet(u_local, 0.0));
        FALL_N_PETSC_CHECK(DMGlobalToLocal(dm, U_, INSERT_VALUES, u_local));
        FALL_N_PETSC_CHECK(VecAXPY(u_local, 1.0, model_->prescribed()));

        std::vector<std::vector<elem::PointSnapshot>> points;
        points.reserve(model_->elements().size());
        for (const auto& element : model_->elements())
            points.push_back(element.point_snapshots(u_local));
        return points;
    }

    /// Mean axial strain of every bar at the current solution.
    ///
    /// For bar b, the mean over its num_cells_z bar cells of the axial strain at the first
    /// integration point of each cell.
    ///
    /// \return one strain per bar [-], in the order of the bars of the domain; empty without
    ///         rebar or before the first solve_step
    [[nodiscard]] std::vector<double> rebar_strains() const
    {
        if (!sub_->has_rebar() || !model_)
            return {};

        DM dm = model_->dm();
        petsc::DMLocalVector u_lease{dm};
        const petsc::DofField u_local = u_lease;
        FALL_N_PETSC_CHECK(VecSet(u_local, 0.0));
        FALL_N_PETSC_CHECK(DMGlobalToLocal(dm, U_, INSERT_VALUES, u_local));
        FALL_N_PETSC_CHECK(VecAXPY(u_local, 1.0, model_->prescribed()));

        const int nz = sub_->grid.num_cells_z;
        const std::size_t num_bars = sub_->rebar_diameters.size();
        std::vector<double> bar_strains(num_bars, 0.0);

        std::size_t bar_idx = 0;
        for (std::size_t i = sub_->rebar_range.first; i < sub_->rebar_range.end; ++i, ++bar_idx) {
            auto& elem = model_->elements()[i];
            auto gf = elem.fields(u_local);
            if (!gf.empty() && !gf[0].strain.empty()) {
                std::size_t bar = bar_idx / static_cast<std::size_t>(nz);
                if (bar < num_bars)
                    bar_strains[bar] += gf[0].strain[0] / static_cast<double>(nz);
            }
        }

        return bar_strains;
    }
};

static_assert(LocalModel<ContinuumLocal<>>, "ContinuumLocal<> must satisfy the LocalModel concept");
static_assert(LocalModel<ContinuumLocal<kin::TotalLagrangian>>,
              "ContinuumLocal<kin::TotalLagrangian> must satisfy the LocalModel concept");
static_assert(LocalModel<ContinuumLocal<kin::UpdatedLagrangian>>,
              "ContinuumLocal<kin::UpdatedLagrangian> must satisfy the LocalModel concept");
static_assert(LocalModel<ContinuumLocal<kin::detail::Corotational>>,
              "ContinuumLocal<kin::detail::Corotational> must satisfy the LocalModel concept");

//  Value semantics: the local models live in std::vector and std::variant, whose growth
//  relocates them. The SNES context sits behind ctx_ (unique_ptr), so relocation is safe;
//  nothrow keeps std::vector on the move path.
static_assert(std::is_nothrow_move_constructible_v<ContinuumLocal<>> &&
                  std::is_nothrow_move_assignable_v<ContinuumLocal<>>,
              "ContinuumLocal must stay nothrow-movable");
static_assert(!std::is_copy_constructible_v<ContinuumLocal<>>,
              "ContinuumLocal owns PETSc objects and must not be copied");

} // namespace fall_n::fe2
