// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// fe2::LocalVariant, the closed set of local models that one FE² site may host
/// [FeyelChaboche2000_FE2]: the XFEM patch model XfemLocal and the continuum model ContinuumLocal
/// with small-strain, total Lagrangian, updated Lagrangian or corotational cells, held in one
/// std::variant that forwards the local-model protocol (LocalModel) and the optional output
/// members. Also the labels of the family (LocalFamily) and of the continuum
/// kinematics (CellKinematics) of the held model.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <fall_n/Error.hh>
#include <fall_n/fe2/ContinuumLocal.hh>
#include <fall_n/fe2/XfemLocal.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/mat/archive.hh>
#include <fall_n/solve/RestartOptions.hh>
#include <fall_n/util/bytes.hh>
#include <fall_n/util/Label.hh>

namespace fall_n::fe2 {

/// Family of the local model that an FE² site hosts, as a run records it.
///
/// The value is a label given to LocalVariant by its caller; the variant does not check it
/// against the mesh of the model.
enum class LocalFamily {
    /// XFEM patch model (XfemLocal): 8-node hexahedra with cohesive crack planes.
    managed_xfem,
    /// Continuum model (ContinuumLocal) with 20-node hexahedra and Ko–Bathe concrete.
    continuum_hex20,
    /// Continuum model (ContinuumLocal) with 27-node hexahedra and Ko–Bathe concrete.
    continuum_hex27
};

/// Kinematics of the concrete cells of a continuum local model.
///
/// The XFEM patch model is small-strain and reports small_strain.
enum class CellKinematics {
    /// Small strain (kin::SmallStrain).
    small_strain,
    /// Total Lagrangian (kin::TotalLagrangian).
    total_lagrangian,
    /// Updated Lagrangian (kin::UpdatedLagrangian).
    updated,
    /// Corotational (kin::detail::Corotational).
    corotational
};

/// Label table of LocalFamily, found by argument-dependent lookup; an output schema.
[[nodiscard]] constexpr std::array<util::Label<LocalFamily>, 3> labels(LocalFamily) noexcept
{
    using enum LocalFamily;
    return {{{managed_xfem, "managed_xfem"},
             {continuum_hex20, "continuum_kobathe_hex20"},
             {continuum_hex27, "continuum_kobathe_hex27"}}};
}
static_assert(util::is_complete(labels(LocalFamily{})));

/// Label of a local-model family from labels(LocalFamily), as written to output files.
///
/// \param family  family
/// \return "managed_xfem", "continuum_kobathe_hex20" or "continuum_kobathe_hex27"; "unknown" for
///         a value outside the enumeration
[[nodiscard]] constexpr std::string_view to_string(LocalFamily family) noexcept
{
    return util::to_string(family);
}

/// Label table of CellKinematics, found by argument-dependent lookup; an output schema.
[[nodiscard]] constexpr std::array<util::Label<CellKinematics>, 4> labels(CellKinematics) noexcept
{
    using enum CellKinematics;
    return {{{small_strain, "small"},
             {total_lagrangian, "tl"},
             {updated, "ul"},
             {corotational, "corotational"}}};
}
static_assert(util::is_complete(labels(CellKinematics{})));

/// Short label of a continuum kinematics from labels(CellKinematics), as written to output files
/// and command lines.
///
/// \param kinematics  kinematics
/// \return "small", "tl", "ul" or "corotational"; "unknown" for a value outside the enumeration
[[nodiscard]] constexpr std::string_view to_string(CellKinematics kinematics) noexcept
{
    return util::to_string(kinematics);
}

/// Local model of one FE² site, chosen at run time from a closed set: the XFEM patch model
/// XfemLocal or the continuum model ContinuumLocal with one of four cell kinematics.
///
/// The members of the local-model protocol (LocalModel) go to the held model through std::visit.
/// The optional members (set_macro_state, set_guess, set_fd_tangent, the plane and VTK members, and
/// the sample, patch and transition queries) go to the held model when it has them. Otherwise a
/// setter does nothing and a query returns a neutral value or the state that the variant keeps
/// itself.
///
/// That state is a boundary sample that drive, set_macro_state and solve_step fill for the
/// alternatives without last_sample(), and the last response. The sample is a record, not a
/// boundary that any model reads.
///
/// The object is movable and not copyable, like the models it holds.
class LocalVariant {
public:
    /// Checkpoint of the XFEM patch alternative.
    using ManagedCheckpoint = XfemLocal::checkpoint_type;
    /// Checkpoint of the small-strain continuum alternative.
    using ContinuumCheckpoint = ContinuumLocal<>::checkpoint_type;
    /// Checkpoint of the total Lagrangian continuum alternative.
    using TotalCheckpoint = ContinuumLocal<kin::TotalLagrangian>::checkpoint_type;
    /// Checkpoint of the updated Lagrangian continuum alternative.
    using UpdatedCheckpoint = ContinuumLocal<kin::UpdatedLagrangian>::checkpoint_type;
    /// Checkpoint of the corotational continuum alternative.
    using CorotatedCheckpoint = ContinuumLocal<kin::detail::Corotational>::checkpoint_type;

    /// Value copy of the whole state: the checkpoint of the held model and the state that the
    /// variant keeps itself.
    struct Checkpoint {
        /// Checkpoint of the held model, of the alternative that matches it.
        std::variant<ManagedCheckpoint,
                     ContinuumCheckpoint,
                     TotalCheckpoint,
                     UpdatedCheckpoint,
                     CorotatedCheckpoint>
            local{};
        /// Last response returned by response().
        SectionResponse last_response{};
        /// Boundary sample recorded by the variant.
        SiteSample sample{};
        /// last_response holds a response.
        bool has_last_response{false};
        /// sample holds a recorded sample.
        bool has_sample{false};

        /// Name of a type of the held model whose state has no form as bytes, which is the case of
        /// XfemLocal; empty when there is none (solve::ArchivableCheckpoint).
        [[nodiscard]] std::string_view unwritable_type() const
        {
            return std::visit(
                [](const auto& kept) { return solve::detail::unwritable_type_of(kept); }, local);
        }
        /// Appends the bytes of the state.
        ///
        /// \throws fall_n::Error of kind usage when unwritable_type() is not empty, with its name
        void write(util::ByteWriter& out) const
        {
            out.write(std::uint64_t{local.index()});
            mat::detail::write_value(out, last_response);
            mat::detail::write_value(out, sample);
            out.write(has_last_response);
            out.write(has_sample);
            std::visit([&out](const auto& kept) { solve::detail::write_kept(out, kept); }, local);
        }
        /// Replaces the state with that of the bytes that write appended.
        ///
        /// \param in  reader at the first byte of the state
        /// \pre this checkpoint was just taken from the variant that will take the state
        /// \throws fall_n::Error of kind io when the bytes are of another alternative
        void read(util::ByteReader& in)
        {
            std::uint64_t index = 0;
            in.read(index);
            if (index != std::uint64_t{local.index()}) {
                throw Error{ErrorKind::io, "fall_n::fe2::LocalVariant: the bytes are of a local "
                                           "model of another kind"};
            }
            mat::detail::read_value(in, last_response);
            mat::detail::read_value(in, sample);
            in.read(has_last_response);
            in.read(has_sample);
            std::visit([&in](auto& kept) { solve::detail::read_kept(in, kept); }, local);
        }
    };

    /// Checkpoint type that the LocalModel concept requires.
    using checkpoint_type = Checkpoint;

private:
    /// The held local model.
    std::variant<XfemLocal,
                 ContinuumLocal<>,
                 ContinuumLocal<kin::TotalLagrangian>,
                 ContinuumLocal<kin::UpdatedLagrangian>,
                 ContinuumLocal<kin::detail::Corotational>>
        model_;
    /// Family label given at construction.
    LocalFamily family_{LocalFamily::managed_xfem};
    /// Cell kinematics of the held model, set by the constructor overload.
    CellKinematics kinematics_{CellKinematics::small_strain};
    /// Last response returned by response().
    SectionResponse last_response_{};
    /// last_response_ holds a response.
    bool has_last_response_{false};
    /// Boundary sample recorded by drive, set_macro_state and solve_step; last_sample() returns
    /// it for the alternatives without last_sample().
    SiteSample sample_{};
    /// The variant has recorded a boundary sample.
    bool has_sample_{false};

public:
    /// Holds an XFEM patch local model; the family is managed_xfem and the kinematics
    /// small_strain.
    ///
    /// \warning The XFEM local model of fe2 is experimental in this release and has not been
    /// validated against experiments.
    ///
    /// \param model  local model, moved in
    explicit LocalVariant(XfemLocal model)
        : model_{std::move(model)},
          family_{LocalFamily::managed_xfem},
          kinematics_{CellKinematics::small_strain}
    {
    }

    /// Holds a small-strain continuum local model.
    ///
    /// \param model   local model, moved in
    /// \param family  family label, continuum_hex20 or continuum_hex27 after the cells of the
    ///                model (not checked)
    LocalVariant(ContinuumLocal<> model, LocalFamily family)
        : model_{std::move(model)}, family_{family}, kinematics_{CellKinematics::small_strain}
    {
    }

    /// Holds a total Lagrangian continuum local model.
    ///
    /// \param model   local model, moved in
    /// \param family  family label after the cells of the model (not checked)
    LocalVariant(ContinuumLocal<kin::TotalLagrangian> model, LocalFamily family)
        : model_{std::move(model)}, family_{family}, kinematics_{CellKinematics::total_lagrangian}
    {
    }

    /// Holds an updated Lagrangian continuum local model.
    ///
    /// \param model   local model, moved in
    /// \param family  family label after the cells of the model (not checked)
    LocalVariant(ContinuumLocal<kin::UpdatedLagrangian> model, LocalFamily family)
        : model_{std::move(model)}, family_{family}, kinematics_{CellKinematics::updated}
    {
    }

    /// Holds a corotational continuum local model.
    ///
    /// \param model   local model, moved in
    /// \param family  family label after the cells of the model (not checked)
    LocalVariant(ContinuumLocal<kin::detail::Corotational> model, LocalFamily family)
        : model_{std::move(model)}, family_{family}, kinematics_{CellKinematics::corotational}
    {
    }

    /// Moves the held model and the recorded state.
    LocalVariant(LocalVariant&&) noexcept = default;
    /// Moves the held model and the recorded state.
    LocalVariant& operator=(LocalVariant&&) noexcept = default;
    /// Not copyable: the held models own PETSc objects.
    LocalVariant(const LocalVariant&) = delete;
    /// Not copyable: the held models own PETSc objects.
    LocalVariant& operator=(const LocalVariant&) = delete;

    /// Family label given at construction.
    [[nodiscard]] LocalFamily family() const noexcept { return family_; }

    /// Cell kinematics of the held model.
    [[nodiscard]] CellKinematics kinematics() const noexcept { return kinematics_; }

    /// Passes the end-face kinematics to the held model for the next solve_step.
    ///
    /// Also records in the variant's sample the averages of the two faces for the curvatures
    /// and the axial strain.
    ///
    /// \param kin_A  section kinematics at the element end ξ = −1 (face A)
    /// \param kin_B  section kinematics at the element end ξ = +1 (face B)
    void drive(const SectionKinematics& kin_A, const SectionKinematics& kin_B)
    {
        sample_.curvature_y = 0.5 * (kin_A.kappa_y + kin_B.kappa_y);
        sample_.curvature_z = 0.5 * (kin_A.kappa_z + kin_B.kappa_z);
        sample_.axial_strain = 0.5 * (kin_A.eps_0 + kin_B.eps_0);
        has_sample_ = true;
        std::visit([&](auto& model) { model.drive(kin_A, kin_B); }, model_);
    }

    /// Passes the macro section state of the site to the held model when it accepts one.
    ///
    /// Also records in the variant's sample: site = state.site.element_id (the index of the
    /// macro element), z_over_l = (ξ + 1)/2 clamped to [0, 1], the axial strain, the two
    /// curvatures, the two moments and the shear −V_z along patch x.
    ///
    /// \param state  macro generalized strain and resultants at the site
    void set_macro_state(const SectionState& state)
    {
        sample_.site = state.site.element_id;
        sample_.z_over_l = std::clamp(0.5 * (state.site.xi + 1.0), 0.0, 1.0);
        sample_.axial_strain = state.strain[0];
        sample_.curvature_y = state.strain[1];
        sample_.curvature_z = state.strain[2];
        sample_.moment_y = state.forces[1];
        sample_.moment_z = state.forces[2];
        sample_.base_shear = -state.forces[4];
        has_sample_ = true;
        std::visit(
            [&](auto& model) {
                if constexpr (MacroAware<decltype(model)>) {
                    model.set_macro_state(state);
                }
            },
            model_);
    }

    /// Solution of the last solve of the held model, as a start for a later solve of the same step
    /// (GuessKeeping).
    ///
    /// \return a copy of the solution; empty for a held model that keeps no guess (XfemLocal)
    [[nodiscard]] petsc::OwnedUnknowns guess() const
    {
        return std::visit(
            [](const auto& model) -> petsc::OwnedUnknowns {
                if constexpr (GuessKeeping<std::remove_cvref_t<decltype(model)>>) {
                    return model.guess();
                } else {
                    return {};
                }
            },
            model_);
    }

    /// Gives the held model the start of its next solve when it takes one; XfemLocal ignores the
    /// call.
    ///
    /// \param guess  a guess() of this object
    void set_guess(petsc::OwnedUnknowns guess)
    {
        std::visit(
            [&](auto& model) {
                if constexpr (GuessKeeping<decltype(model)>) {
                    model.set_guess(std::move(guess));
                }
            },
            model_);
    }

    /// Sets the route by which the held model forms its section tangent D.
    ///
    /// \param mode  tangent route
    void set_tangent_mode(TangentMode mode) noexcept
    {
        std::visit([&](auto& model) { model.set_tangent_mode(mode); }, model_);
    }

    /// Sets the finite-difference options of the held model when it has them (XfemLocal); the
    /// continuum alternatives have no such member and ignore the call.
    ///
    /// \param options  step rule and tolerances of the finite-difference tangent
    void set_fd_tangent(FdTangentOptions options) noexcept
    {
        std::visit(
            [&](auto& model) {
                if constexpr (FdTangentSettable<decltype(model)>) {
                    model.set_fd_tangent(options);
                }
            },
            model_);
    }

    /// Solves the held model at the macro pseudo-time `time`.
    ///
    /// Records time and physical_time = time and index = num_steps() (0 when negative) in the
    /// variant's sample before the solve.
    ///
    /// \param time  macro pseudo-time [T or -]
    /// \return the report of the held model
    [[nodiscard]] SolveReport solve_step(double time)
    {
        sample_.time = time;
        sample_.physical_time = time;
        sample_.index = static_cast<std::size_t>(std::max(num_steps(), 0));
        return std::visit([&](auto& model) { return model.solve_step(time); }, model_);
    }

    /// Homogenized section response of the held model, kept as the last response.
    ///
    /// \param width   section width b [L]
    /// \param height  section height [L]
    /// \param h_pert  finite-difference step h [-] (SectionRequest::h)
    /// \return the section resultants, the tangent D and their diagnostics
    [[nodiscard]] SectionResponse response(double width, double height, double h_pert = 1.0e-6)
    {
        last_response_ =
            std::visit([&](auto& model) { return model.response(width, height, h_pert); }, model_);
        has_last_response_ = true;
        return last_response_;
    }

    /// Section tangent D of response(width, height, h_pert), which it evaluates again.
    ///
    /// \param width   section width b [L]
    /// \param height  section height [L]
    /// \param h_pert  finite-difference step h [-]
    /// \return D (6 × 6), entry (i, j) in the dimension of s_i / ε̄_j
    [[nodiscard]] Eigen::Matrix<double, 6, 6>
    tangent(double width, double height, double h_pert = 1.0e-6)
    {
        return response(width, height, h_pert).tangent;
    }

    /// Section resultants s of response(width, height), which it evaluates again.
    ///
    /// \param width   section width b [L]
    /// \param height  section height [L]
    /// \return s = (N, M_y, M_z, V_y, V_z, T) [F, F·L, F·L, F, F, F·L]
    [[nodiscard]] Eigen::Vector<double, 6> resultants(double width, double height)
    {
        return response(width, height).forces;
    }

    /// Last response returned by response(), or a default SectionResponse before the first.
    [[nodiscard]] SectionResponse last_response() const
    {
        return has_last_response_ ? last_response_ : SectionResponse{};
    }

    /// Report of the last solve of the held model.
    [[nodiscard]] const SolveReport& last_report() const noexcept
    {
        return std::visit(
            [](const auto& model) -> const SolveReport& { return model.last_report(); }, model_);
    }

    /// Boundary sample of the last solve: that of the held model when it has one (XfemLocal),
    /// otherwise the sample recorded by the variant.
    [[nodiscard]] const SiteSample& last_sample() const noexcept
    {
        return std::visit(
            [&](const auto& model) -> const SiteSample& {
                if constexpr (Sampling<decltype(model)>) {
                    return model.last_sample();
                } else {
                    return sample_;
                }
            },
            model_);
    }

    /// Whether the held model has committed a sample (XfemLocal); for the other alternatives,
    /// whether the variant has recorded a sample, committed or not.
    [[nodiscard]] bool has_committed_sample() const noexcept
    {
        return std::visit(
            [&](const auto& model) {
                if constexpr (SampleCommitting<decltype(model)>) {
                    return model.has_committed_sample();
                } else {
                    return has_sample_;
                }
            },
            model_);
    }

    /// Patch of the held model when it has one (XfemLocal), otherwise a default PatchSpec.
    [[nodiscard]] const PatchSpec& patch() const noexcept
    {
        static const PatchSpec none{};
        return std::visit(
            [&](const auto& model) -> const PatchSpec& {
                if constexpr (Patched<decltype(model)>) {
                    return model.patch();
                } else {
                    return none;
                }
            },
            model_);
    }

    /// Sub-step plan of the last solve of the held model when it has one (XfemLocal), otherwise
    /// a default Transition.
    [[nodiscard]] const Transition& last_transition() const noexcept
    {
        static const Transition none{};
        return std::visit(
            [&](const auto& model) -> const Transition& {
                if constexpr (TransitionReporting<decltype(model)>) {
                    return model.last_transition();
                } else {
                    return none;
                }
            },
            model_);
    }

    /// Makes the current state of the held model its committed state (LocalModel protocol).
    void commit()
    {
        std::visit([](auto& model) { model.commit(); }, model_);
    }

    /// Asks the held model to return to its committed state (LocalModel protocol); what it
    /// restores depends on the alternative.
    void revert()
    {
        std::visit([](auto& model) { model.revert(); }, model_);
    }

    /// End-of-step hook of the held model after an accepted macro step.
    ///
    /// \param time  macro pseudo-time of the step [T or -]
    void finish_step(double time)
    {
        std::visit([&](auto& model) { model.finish_step(time); }, model_);
    }

    /// Sets who commits the trial state of the held model at the end of solve_step.
    ///
    /// \param rule  solve::CommitRule::automatic to commit after each converged solve
    void set_commit_rule(solve::CommitRule rule) noexcept
    {
        std::visit([&](auto& model) { model.set_commit_rule(rule); }, model_);
    }

    /// Value copy of the whole state: the checkpoint of the held model and the state of the
    /// variant.
    [[nodiscard]] checkpoint_type checkpoint() const
    {
        checkpoint_type checkpoint{};
        checkpoint.last_response = last_response_;
        checkpoint.has_last_response = has_last_response_;
        checkpoint.sample = sample_;
        checkpoint.has_sample = has_sample_;
        std::visit([&](const auto& model) { checkpoint.local = model.checkpoint(); }, model_);
        return checkpoint;
    }

    /// Puts a checkpoint back.
    ///
    /// The state of the variant is always restored. The held model is restored only when the
    /// checkpoint holds the alternative of the held model; a checkpoint of another alternative
    /// leaves the held model as it is, without an error.
    ///
    /// \param checkpoint  checkpoint taken by checkpoint()
    void restore(const checkpoint_type& checkpoint)
    {
        last_response_ = checkpoint.last_response;
        has_last_response_ = checkpoint.has_last_response;
        sample_ = checkpoint.sample;
        has_sample_ = checkpoint.has_sample;
        std::visit(
            [&](auto& model) {
                using Local = std::remove_cvref_t<decltype(model)>;
                using LocalCheckpoint = typename Local::checkpoint_type;
                if (const auto* cp = std::get_if<LocalCheckpoint>(&checkpoint.local)) {
                    model.restore(*cp);
                }
            },
            model_);
    }

    /// Index of the macro element that hosts the site.
    [[nodiscard]] std::size_t element_id() const noexcept
    {
        return std::visit([](const auto& model) { return model.element_id(); }, model_);
    }

    /// Number of finished macro steps of the held model (finish_step calls) [-].
    [[nodiscard]] int num_steps() const noexcept
    {
        return std::visit([](const auto& model) { return model.num_steps(); }, model_);
    }

    /// Crack summary of the held model at its last step.
    [[nodiscard]] mat::CrackReport crack_report() const noexcept
    {
        return std::visit([](const auto& model) { return model.crack_report(); }, model_);
    }

    /// Crack-plane sequence of the held model when it has one (XfemLocal), otherwise an empty
    /// list.
    ///
    /// \return a reference valid while the held model lives, or to a static empty list
    [[nodiscard]] const std::vector<PlaneRecord>& plane_records() const noexcept
    {
        static const std::vector<PlaneRecord> empty{};
        return std::visit(
            [](const auto& model) -> const std::vector<PlaneRecord>& {
                if constexpr (PlaneRecording<decltype(model)>) {
                    return model.plane_records();
                } else {
                    return empty;
                }
            },
            model_);
    }

    /// Writes the CSV of the cut-cell volumes of each crack plane when the held model has one
    /// (XfemLocal); the continuum alternatives write nothing.
    ///
    /// \param path  path of the CSV file
    void write_cell_volumes(const std::filesystem::path& path) const
    {
        std::visit(
            [&](const auto& model) {
                if constexpr (VolumeWriting<decltype(model)>) {
                    model.write_cell_volumes(path);
                }
            },
            model_);
    }

    /// Number of active crack planes of the held model (XfemLocal), otherwise 0 [-].
    [[nodiscard]] std::size_t num_active_planes() const noexcept
    {
        return std::visit(
            [](const auto& model) -> std::size_t {
                if constexpr (PlaneCounting<decltype(model)>) {
                    return model.num_active_planes();
                } else {
                    return 0;
                }
            },
            model_);
    }

    /// Identifier of the latest active crack plane of the held model (XfemLocal), otherwise 0.
    [[nodiscard]] int last_plane_id() const noexcept
    {
        return std::visit(
            [](const auto& model) -> int {
                if constexpr (PlaneTracking<decltype(model)>) {
                    return model.last_plane_id();
                } else {
                    return 0;
                }
            },
            model_);
    }

    /// Crack summary of the current trial state when the held model has one (ContinuumLocal),
    /// otherwise crack_report().
    [[nodiscard]] mat::CrackReport trial_cracks() const noexcept
    {
        return std::visit(
            [](const auto& model) {
                if constexpr (TrialCrackReporting<decltype(model)>) {
                    return model.trial_cracks();
                } else {
                    return model.crack_report();
                }
            },
            model_);
    }

    /// Sets the output root of the VTK series when the held model takes one (XfemLocal, which
    /// creates its folder there); the continuum alternatives ignore the call.
    ///
    /// \param root  output root directory
    void set_output_root(const std::filesystem::path& root)
    {
        std::visit(
            [&](auto& model) {
                if constexpr (OutputRootSettable<decltype(model)>) {
                    model.set_output_root(root);
                }
            },
            model_);
    }

    /// Replaces the VTK options of the held model, every alternative through its set_output.
    ///
    /// \param vtk  VTK output from the next write on
    void set_output(const VtkOptions& vtk) noexcept
    {
        std::visit(
            [&](auto& model) {
                if constexpr (OutputSettable<decltype(model)>) {
                    model.set_output(vtk);
                }
            },
            model_);
    }

    /// Writes one VTK snapshot of the held model at once.
    ///
    /// \param time          time written in the VTK series [T or -]
    /// \param step          index that names the files [-]
    /// \param visual_scale  passed on as the third argument of the held model: for XfemLocal the
    ///                      smallest crack opening that counts as visible [L]; the continuum
    ///                      alternatives ignore it
    /// \return the report of the snapshot
    [[nodiscard]] VtkReport write_output(double time, int step, double visual_scale = 0.0)
    {
        return std::visit([&](auto& model) { return model.write_output(time, step, visual_scale); },
                          model_);
    }

    /// Closes the VTK series files of the held model.
    void finalize()
    {
        std::visit([](auto& model) { model.finalize(); }, model_);
    }
};

} // namespace fall_n::fe2
