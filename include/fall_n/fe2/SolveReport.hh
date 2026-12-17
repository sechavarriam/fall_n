#pragma once

/// \file
/// Report of one local solve (SolveReport), with the route the solve took (SolveRoute) and the
/// cause of a failure (FailureCause), and SubModelSolver, a one-shot nonlinear solve of a
/// prismatic local domain under the end-face displacements of a beam, plain or with embedded
/// rebar, with Ko–Bathe concrete and Menegotto–Pinto steel by default
/// [Ko-Bathe2026_NewConcreteMaterialModel, MenegottoPinto1973_SteelHysteresis].

#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <string_view>

#include <Eigen/Dense>
#include <petsc.h>

#include <fall_n/fe2/Coordinator.hh>       // LocalDomain
#include <fall_n/rc/BondSlip.hh>

#include <fall_n/mat/ConstitutiveSpace.hh>
#include <fall_n/Material.hh>
#include "src/materials/SubmodelMaterialFactory.hh"
#include "src/materials/SubmodelMaterialFactoryDefaults.hh"

#include <fall_n/Model.hh>
#include <fall_n/rc/reinforced_box.hh>   // ElementRange
#include <fall_n/kin.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/Truss.hh>
#include <fall_n/Element.hh>
#include "src/elements/ElementPolicy.hh"

#include <fall_n/NonlinearAnalysis.hh>

#include <fall_n/io/vtk/ModelExporter.hh>
#include <fall_n/util/Label.hh>


namespace fall_n::fe2 {


/// Which solve branch of a local model produced a SolveReport.
///
/// The labels of labels(SolveRoute) are written to JSON and CSV files.
enum class SolveRoute {
    /// No solve has run, or the local model could not be initialized.
    not_run,
    /// First solve of a persistent local model: the face displacements are ramped from zero in
    /// increments, fixed or adaptive.
    first_ramp,
    /// First solve taken as a single step.
    first_single,
    /// Later solve that applies the whole macro increment in one Newton solve.
    full_step,
    /// Later solve through adaptive pseudo-time substeps.
    substepped
};

/// Why a local solve failed.
///
/// The labels of labels(FailureCause) are written to JSON and CSV files.
enum class FailureCause {
    /// The solve converged.
    none,
    /// Newton diverged for a reason not listed below.
    newton_diverged,
    /// The residual left its domain of definition (SNES_DIVERGED_FUNCTION_DOMAIN), or the local
    /// model could not be initialized.
    function_domain,
    /// A linear solve inside Newton failed (SNES_DIVERGED_LINEAR_SOLVE, SNES_DIVERGED_INNER).
    linear_solve,
    /// Adaptive substepping reached its smallest step fraction.
    min_fraction,
    /// Adaptive substepping exceeded its substep budget.
    max_steps
};

/// Labels of SolveRoute written to JSON and CSV files; the strings are an output schema.
[[nodiscard]] constexpr std::array<util::Label<SolveRoute>, 5> labels(SolveRoute) noexcept
{
    using enum SolveRoute;
    return {{{not_run, "not_run"},
             {first_ramp, "first_solve_ramp"},
             {first_single, "first_solve_single_step"},
             {full_step, "subsequent_full_step"},
             {substepped, "subsequent_adaptive_step"}}};
}
static_assert(util::is_complete(labels(SolveRoute{})));

/// Label of `stage` from labels(SolveRoute).
[[nodiscard]] constexpr std::string_view to_string(SolveRoute stage) noexcept
{
    return util::to_string(stage);
}

/// Labels of FailureCause written to JSON and CSV files; the strings are an output schema.
[[nodiscard]] constexpr std::array<util::Label<FailureCause>, 6> labels(FailureCause) noexcept
{
    using enum FailureCause;
    return {{{none, "none"},
             {newton_diverged, "newton_diverged"},
             {function_domain, "function_domain"},
             {linear_solve, "linear_solve_failed"},
             {min_fraction, "adaptive_min_fraction_reached"},
             {max_steps, "adaptive_substep_budget_exceeded"}}};
}
static_assert(util::is_complete(labels(FailureCause{})));

/// Label of `cause` from labels(FailureCause).
[[nodiscard]] constexpr std::string_view to_string(FailureCause cause) noexcept
{
    return util::to_string(cause);
}

/// Report of one solve of a local model.
///
/// The persistent local models fill the route, failure and counter fields as their solve branch
/// defines them. SubModelSolver fills only `converged` and the
/// state measures (max_displacement to num_points); the other fields keep their defaults. Stress
/// and strain follow the Voigt order (xx, yy, zz, yz, xz, xy) of the local model's global frame,
/// with engineering shear strains γ_ij = 2 ε_ij. The coupling analysis reads `converged`.
struct SolveReport {
    /// The solve reached its target.
    bool converged{false};
    /// Solve branch that ran.
    SolveRoute route{SolveRoute::not_run};
    /// Cause of the failure; none when converged.
    FailureCause failure{FailureCause::none};
    /// Converged reason of the last Newton solve as PETSc SNES reports it (positive converged,
    /// negative diverged); a value set by the local model under the regularized engine [-].
    int reason{0};
    /// Newton iterations of the last Newton solve [-].
    PetscInt num_iter{0};
    /// Residual norm ‖F‖ of the last Newton solve [F].
    double residual_norm{0.0};
    /// Substeps completed [-].
    int num_substeps{0};
    /// Substep bisections [-].
    int num_cuts{0};
    /// Attempts to finish the tail of an adaptive ramp after it stalled [-].
    int num_rescues{0};
    /// Fraction of the step reached, in [0, 1] [-].
    double progress{0.0};
    /// Fraction of the step at which the tail rescue was triggered [-].
    double rescue_from{0.0};
    /// Adaptive substepping was active.
    bool substepped{false};
    /// Target fraction of the substep that failed; equals progress when the solve converged [-].
    double failed_target{0.0};
    /// Size of the failed substep as a fraction of the step [-].
    double failed_step{0.0};
    /// Smallest substep fraction used [-].
    double min_step{0.0};
    /// Index of the failed substep, counted from 1; 0 when the solve converged [-].
    int failed_index{0};
    /// Material points with at least one active crack [-].
    int num_cracked{0};
    /// Largest number of cracks at one material point [-].
    int max_cracks{0};

    /// Largest absolute value of a displacement DOF of the local state vector, over the entries
    /// owned by this process [L].
    double max_displacement{0.0};

    /// Largest von Mises stress over the material points [F/L²].
    double max_von_mises{0.0};

    /// Mean stress over the material points, (σ_xx, σ_yy, σ_zz, τ_yz, τ_xz, τ_xy) [F/L²].
    Eigen::Vector<double, 6> avg_stress = Eigen::Vector<double, 6>::Zero();

    /// Mean strain over the material points, (ε_xx, ε_yy, ε_zz, γ_yz, γ_xz, γ_xy) [-].
    Eigen::Vector<double, 6> avg_strain = Eigen::Vector<double, 6>::Zero();

    /// Secant ratio ⟨σ⟩₀ / ⟨ε⟩₀ of the first Voigt components [F/L²]; 0 when |⟨ε⟩₀| ≤ 10⁻¹⁵.
    /// SubModelSolver::solve_reinforced stores the z ratio here instead (see there).
    double E_eff{0.0};

    /// Secant ratio ⟨τ_xy⟩ / ⟨γ_xy⟩ of the last Voigt components [F/L²]; 0 when
    /// |⟨γ_xy⟩| ≤ 10⁻¹⁵. SubModelSolver::solve_reinforced stores another ratio here (see there).
    double G_eff{0.0};

    /// Number of material points in the means [-].
    std::size_t num_points{0};
};

/// How SubModelSolver chooses the penalty stiffness α that ties embedded bars to the concrete.
enum class EmbeddedLinePenaltyMode {
    /// α = stiffness_factor · E_c, with E_c = 4700 √f'c the secant modulus of normal-weight
    /// concrete of ACI 318 (f'c and E_c in MPa).
    ReferenceConcreteHeuristic,
    /// α = alpha_penalty.
    ExplicitAlpha
};

/// Penalty tie between embedded bar nodes and their host concrete cells.
struct EmbeddedLinePenaltyCouplingConfig {
    /// How α is chosen.
    EmbeddedLinePenaltyMode mode{
        EmbeddedLinePenaltyMode::ReferenceConcreteHeuristic};
    /// α for ExplicitAlpha: penalty stiffness per tied node [F/L].
    double alpha_penalty{0.0};
    /// Multiplier of E_c for ReferenceConcreteHeuristic; α takes the numerical value
    /// stiffness_factor · E_c in the force and length units of the model [-].
    double stiffness_factor{1.0e4};
};


/// Menegotto–Pinto parameters of the embedded bars [MenegottoPinto1973_SteelHysteresis].
///
/// The curvature of the transition after a reversal is R = R0 − cR1 ξ / (cR2 + ξ), with ξ the
/// plastic excursion of the previous half cycle normalized by the yield strain.
struct RebarSteelConfig {
    double E_s;     ///< Young's modulus E_s [MPa]
    double fy;      ///< yield stress f_y [MPa]
    double b;       ///< hardening ratio, post-yield over elastic modulus, often 0.01–0.02 [-]
    double R0  = 20.0;    ///< initial transition curvature R0 [-]
    double cR1 = 18.5;    ///< curvature degradation coefficient cR1 [-]
    double cR2 = 0.15;    ///< curvature degradation coefficient cR2 [-]
};


/// One-shot nonlinear solve of a prismatic local domain under prescribed end-face displacements.
///
/// Each call builds a fresh small-strain model of 3-DOF nodes on LocalDomain::domain, prescribes
/// the displacements bc_a and bc_b of the two end faces (z = 0 and z = length) and solves with
/// NonlinearAnalysis::solve_incremental: 20 increments of the control p ∈ [0, 1] that scales the
/// prescribed displacements, a failed increment split by bisection up to 8 levels deep, without
/// body forces. Nothing persists between calls; the persistent local models of the coupling are
/// separate classes. The concrete law comes from the concrete factory, Ko–Bathe concrete for f'c
/// by default [Ko-Bathe2026_NewConcreteMaterialModel]. The bars of solve_reinforced use the rebar
/// factory, or Menegotto–Pinto steel built from RebarSteelConfig when there is none.
class SubModelSolver {

    double fc_;  ///< concrete compressive strength f'c [MPa]
    /// Factory of the concrete law (owned); null only after copying from an object without one.
    std::unique_ptr<ConcreteMaterialFactory> concrete_factory_;
    /// Factory of the bar law (owned); null selects the Menegotto–Pinto default.
    std::unique_ptr<RebarMaterialFactory> rebar_factory_;
    /// Penalty tie of the embedded bars.
    EmbeddedLinePenaltyCouplingConfig penalty_coupling_config_{};

    /// Copy of the concrete factory, or the default Ko–Bathe factory for fc_ when there is none.
    [[nodiscard]] std::unique_ptr<ConcreteMaterialFactory>
    clone_concrete_factory_() const
    {
        if (concrete_factory_) {
            return concrete_factory_->clone();
        }
        return make_default_submodel_concrete_factory(fc_);
    }

    /// Copy of the rebar factory, or the default Menegotto–Pinto factory built from `steel`.
    [[nodiscard]] std::unique_ptr<RebarMaterialFactory>
    make_rebar_factory_(const RebarSteelConfig& steel) const
    {
        if (rebar_factory_) {
            return rebar_factory_->clone();
        }
        return make_default_submodel_rebar_factory(
            steel.E_s, steel.fy, steel.b, steel.R0, steel.cR1, steel.cR2);
    }

    /// Penalty stiffness α of the bar tie (EmbeddedLinePenaltyMode).
    [[nodiscard]] double penalty_alpha_() const noexcept
    {
        if (penalty_coupling_config_.mode
            == EmbeddedLinePenaltyMode::ExplicitAlpha)
        {
            return penalty_coupling_config_.alpha_penalty;
        }
        const double E_c = 4700.0 * std::sqrt(fc_);
        return penalty_coupling_config_.stiffness_factor * E_c;
    }

public:

    /// Solver with the default Ko–Bathe concrete law and the default bar law.
    ///
    /// \param fc_MPa  concrete compressive strength f'c [MPa], for example 30.0
    explicit SubModelSolver(double fc_MPa)
        : fc_{fc_MPa}
        , concrete_factory_{make_default_submodel_concrete_factory(fc_MPa)}
    {}

    /// Solver with caller-supplied material factories.
    ///
    /// \param fc_MPa            concrete compressive strength f'c [MPa], used by the default
    ///                          concrete law and by the penalty heuristic
    /// \param concrete_factory  factory of the concrete law (ownership taken); null selects the
    ///                          default Ko–Bathe law
    /// \param rebar_factory     factory of the bar law (ownership taken); null selects
    ///                          Menegotto–Pinto steel from the RebarSteelConfig of each call
    SubModelSolver(double fc_MPa,
                   std::unique_ptr<ConcreteMaterialFactory> concrete_factory,
                   std::unique_ptr<RebarMaterialFactory> rebar_factory = nullptr)
        : fc_{fc_MPa}
        , concrete_factory_{concrete_factory ? std::move(concrete_factory)
                                             : make_default_submodel_concrete_factory(fc_MPa)}
        , rebar_factory_{std::move(rebar_factory)}
    {}

    /// Deep copy: the factories are cloned.
    SubModelSolver(const SubModelSolver& other)
        : fc_{other.fc_}
        , concrete_factory_{other.concrete_factory_
                                ? other.concrete_factory_->clone()
                                : nullptr}
        , rebar_factory_{other.rebar_factory_
                             ? other.rebar_factory_->clone()
                             : nullptr}
        , penalty_coupling_config_{other.penalty_coupling_config_}
    {}

    /// Deep copy assignment: the factories are cloned.
    SubModelSolver& operator=(const SubModelSolver& other)
    {
        if (this == &other) {
            return *this;
        }
        fc_ = other.fc_;
        concrete_factory_ =
            other.concrete_factory_ ? other.concrete_factory_->clone() : nullptr;
        rebar_factory_ =
            other.rebar_factory_ ? other.rebar_factory_->clone() : nullptr;
        penalty_coupling_config_ = other.penalty_coupling_config_;
        return *this;
    }

    /// Move construction; the source keeps no factories.
    SubModelSolver(SubModelSolver&&) noexcept = default;
    /// Move assignment; the source keeps no factories.
    SubModelSolver& operator=(SubModelSolver&&) noexcept = default;

    /// Sets how the penalty tie of the embedded bars chooses α.
    void set_embedded_line_coupling_config(
        const EmbeddedLinePenaltyCouplingConfig& config) noexcept
    {
        penalty_coupling_config_ = config;
    }

    /// Solves the plain local domain with the concrete law and returns its report.
    ///
    /// The model is built on sub.domain, whose DOF layout the call sets up. The means of the
    /// report are unweighted means over all material points, which equal volume averages only
    /// on a mesh of equal elements with equal quadrature weights. E_eff = ⟨σ_xx⟩ / ⟨ε_xx⟩ is a
    /// transverse ratio, since the axis of the domain is z.
    ///
    /// \param sub         local domain with its end-face displacements (not owned; its domain is
    ///                    modified)
    /// \param vtk_prefix  when not empty, the deformed mesh and the material-point cloud are
    ///                    written to {vtk_prefix}_mesh.vtu and {vtk_prefix}_gauss.vtu
    /// \return the report; route, failure and the counters keep their defaults
    SolveReport solve(LocalDomain& sub,
                               const std::string& vtk_prefix = "") {

        using Policy  = mat::Solid3D;
        constexpr std::size_t NDOF = 3;

        // 1. Material from the factory.
        Material<Policy> mat = clone_concrete_factory_()->create();

        // 2. Model on the local domain.
        Model<Policy, kin::SmallStrain, NDOF> M{sub.domain, mat};

        // 3. Prescribed displacements of both end faces.
        for (const auto& [nid, u] : sub.bc_a)
            M.prescribe(nid, {u[0], u[1], u[2]});

        for (const auto& [nid, u] : sub.bc_b)
            M.prescribe(nid, {u[0], u[1], u[2]});

        M.setup();

        // 4. Incremental solve. The control lambda scales the full prescribed displacement
        //    vector by p ∈ [0, 1]. The solver settings come from the typed profile that
        //    solve_incremental applies on every attempt, Newton with backtracking and a direct
        //    LU solve, and no global PETSc option is changed.
        NonlinearAnalysis<Policy, kin::SmallStrain, NDOF> nl{&M};

        // Snapshot of the full prescribed displacement vector.
        Vec u_full;
        VecDuplicate(M.prescribed(), &u_full);
        VecCopy(M.prescribed(), u_full);

        constexpr int NUM_STEPS    = 20;
        constexpr int MAX_BISECT   = 8;

        auto displacement_scheme = solve::make_control(
            [&u_full](double p, Vec /*f_full*/, Vec f_ext, auto* model) {
                VecSet(f_ext, 0.0);                        // no body forces
                VecCopy(u_full, model->prescribed()); // restore the full prescribed values
                VecScale(model->prescribed(), p);     // scale them to p · u_bc
            });

        bool ok = nl.solve_incremental(NUM_STEPS, MAX_BISECT, displacement_scheme);

        VecDestroy(&u_full);

        // 5. Results.
        SolveReport result;
        result.converged = ok;

        // Largest absolute displacement component.
        const PetscScalar* arr;
        PetscInt n;
        VecGetLocalSize(M.displacement(), &n);
        VecGetArrayRead(M.displacement(), &arr);
        for (PetscInt i = 0; i < n; ++i)
            result.max_displacement = std::max(result.max_displacement,
                                               std::abs(arr[i]));
        VecRestoreArrayRead(M.displacement(), &arr);

        // 6. Mean stress and strain over the material points. On a regular hex8 mesh (equal
        //    element sizes, equal quadrature weights) the unweighted mean is the volume average.
        Eigen::Vector<double, 6> sum_stress = Eigen::Vector<double, 6>::Zero();
        Eigen::Vector<double, 6> sum_strain = Eigen::Vector<double, 6>::Zero();
        double max_vm = 0.0;

        for (const auto& elem : M.elements()) {
            for (const auto& mp : elem.material_points()) {
                const auto& strain = mp.strain();
                const auto  stress = mp.stress(strain);

                const auto& sv = stress.components();
                const auto& ev = strain.components();

                sum_stress += sv;
                sum_strain += ev;

                // von Mises: σ_vm = √(σ_xx² + σ_yy² + σ_zz² − σ_xx σ_yy − σ_yy σ_zz − σ_zz σ_xx
                //                      + 3 (τ_yz² + τ_xz² + τ_xy²)).
                const double vm = std::sqrt(
                    std::max(0.0,
                        sv[0]*sv[0] + sv[1]*sv[1] + sv[2]*sv[2]
                      - sv[0]*sv[1] - sv[1]*sv[2] - sv[0]*sv[2]
                      + 3.0*(sv[3]*sv[3] + sv[4]*sv[4] + sv[5]*sv[5])
                    ));
                max_vm = std::max(max_vm, vm);

                ++result.num_points;
            }
        }

        if (result.num_points > 0) {
            const double inv = 1.0 / static_cast<double>(result.num_points);
            result.avg_stress = sum_stress * inv;
            result.avg_strain = sum_strain * inv;
        }
        result.max_von_mises = max_vm;

        // Secant ratios, skipped when the strain is near zero.
        constexpr double eps_tol = 1e-15;
        if (std::abs(result.avg_strain[0]) > eps_tol)
            result.E_eff = result.avg_stress[0] / result.avg_strain[0];
        // Voigt component 5 holds the engineering shear strain γ_xy = 2 ε_xy.
        if (std::abs(result.avg_strain[5]) > eps_tol)
            result.G_eff = result.avg_stress[5] / result.avg_strain[5];

        // Optional VTK output.
        if (!vtk_prefix.empty()) {
            io::vtk::ModelExporter exporter{M};
            exporter.set_displacement();
            exporter.compute_material_fields();
            exporter.write_mesh(vtk_prefix + "_mesh.vtu");
            exporter.write_gauss_points(vtk_prefix + "_gauss.vtu");
        }

        return result;
    }


    /// Solves the local domain with embedded bars and returns a report built from face reactions.
    ///
    /// Host cells use the concrete law; bar cells become two-node trusses with the bar law and
    /// the area of their bar. When sub.rebar_embeddings is not empty the bar nodes are tied to
    /// their host cells by a penalty of stiffness α (EmbeddedLinePenaltyCouplingConfig), except
    /// the end nodes of every bar. After the solve the element internal forces (without the tie
    /// forces) are summed over the nodes of face B into the reaction R, and ū is the mean
    /// prescribed displacement of face B. With A = width · height and L the length of the grid,
    /// the report holds avg_stress[2] = R_z / A, avg_strain[2] = ū_z / L,
    /// E_eff = avg_stress[2] / avg_strain[2], avg_stress[5] = R_x / A, avg_strain[5] = ū_x / L and
    /// G_eff = avg_stress[5] / avg_strain[5]; every other mean, max_von_mises and num_points stay
    /// zero. Deviation from the Voigt order of SolveReport: slot 5 holds an x–z quantity, the
    /// transverse face force over the area and the chord rotation ū_x / L, so G_eff here is a
    /// lateral secant stiffness that includes bending, not a shear modulus. Both ratios take face A
    /// as fixed.
    ///
    /// \param sub          reinforced local domain: host hexahedra at cell indices
    ///                     [0, rebar_range.first), bar cells at [rebar_range.first,
    ///                     rebar_range.end), bar by bar (not owned; its domain is modified)
    /// \param steel        parameters of the default bar law, used when no rebar factory is set
    /// \param rebar_range  cell index range of the bar cells
    /// \param rebar_areas  cross-section area of each bar [L²]
    /// \param nz           number of cells of each bar along z [-]
    /// \param vtk_prefix   when not empty, the deformed mesh and the material-point cloud are
    ///                     written to {vtk_prefix}_mesh.vtu and {vtk_prefix}_gauss.vtu
    /// \return the report; route, failure and the counters keep their defaults
    /// \pre rebar_areas has one entry per bar, (rebar_range.end − rebar_range.first) / nz
    ///      (not checked)
    /// \pre nz > 0 (not checked)
    SolveReport solve_reinforced(
            LocalDomain& sub,
            const RebarSteelConfig& steel,
            const rc::ElementRange& rebar_range,
            const std::vector<double>& rebar_areas,
            int nz,
            const std::string& vtk_prefix = "")
    {
        using Policy  = mat::Solid3D;
        constexpr std::size_t NDOF = 3;

        // 1. Materials.
        Material<Policy> concrete_mat = clone_concrete_factory_()->create();
        Material<mat::Uniaxial> rebar_mat =
            make_rebar_factory_(steel)->create();

        // 2. Heterogeneous element vector.
        using HexElement = elem::Continuum<Policy, NDOF, kin::SmallStrain>;

        std::vector<elem::FEM_Element> all_elements;
        all_elements.reserve(sub.domain.num_cells());

        // Host hexahedra, indices [0, rebar_range.first).
        for (std::size_t i = 0; i < rebar_range.first; ++i) {
            all_elements.emplace_back(
                HexElement{&sub.domain.cell(i), concrete_mat});
        }

        // Bar trusses, indices [rebar_range.first, rebar_range.end), nz per bar.
        const auto nz_sz = static_cast<std::size_t>(nz);
        for (std::size_t i = rebar_range.first; i < rebar_range.end; ++i) {
            std::size_t bar_idx = (i - rebar_range.first) / nz_sz;
            double area = rebar_areas[bar_idx];
            all_elements.emplace_back(
                elem::Truss<3>{&sub.domain.cell(i), rebar_mat, area});
        }

        // 3. Model with MultiElementPolicy.
        Model<Policy, kin::SmallStrain, NDOF, MultiElementPolicy>
            M{sub.domain, std::move(all_elements)};

        // 4. Prescribed displacements of both end faces.
        for (const auto& [nid, u] : sub.bc_a)
            M.prescribe(nid, {u[0], u[1], u[2]});

        for (const auto& [nid, u] : sub.bc_b)
            M.prescribe(nid, {u[0], u[1], u[2]});

        M.setup();

        // 4b. Penalty tie of the embedded bar nodes, end nodes left untied.
        rc::RebarTie penalty;
        if (!sub.rebar_embeddings.empty()) {
            const auto num_bars = sub.rebar_diameters.size();
            penalty.setup(sub.domain, sub.grid, sub.rebar_embeddings,
                          num_bars, penalty_alpha_(), /*skip_minz_maxz=*/true,
                          sub.grid.hex);
        }

        // 5. Incremental solve. The solver settings come from the typed profile that
        //    solve_incremental applies on every attempt, Newton with backtracking and a direct
        //    LU solve, and no global PETSc option is changed.
        NonlinearAnalysis<Policy, kin::SmallStrain, NDOF,
                          MultiElementPolicy> nl{&M};

        if (!sub.rebar_embeddings.empty()) {
            nl.set_residual_hook(
                [&penalty](Vec u, Vec f, DM dm){ penalty.add_ghosted_force(u, f, dm); });
            nl.set_jacobian_hook(
                [&penalty](Vec u, Mat J, DM dm){ penalty.add_tangent(u, J, dm); });
        }

        Vec u_full;
        VecDuplicate(M.prescribed(), &u_full);
        VecCopy(M.prescribed(), u_full);

        constexpr int NUM_STEPS  = 20;
        constexpr int MAX_BISECT = 8;

        auto displacement_scheme = solve::make_control(
            [&u_full](double p, Vec /*f_full*/, Vec f_ext, auto* model) {
                VecSet(f_ext, 0.0);
                VecCopy(u_full, model->prescribed());
                VecScale(model->prescribed(), p);
            });

        bool ok = nl.solve_incremental(NUM_STEPS, MAX_BISECT, displacement_scheme);

        VecDestroy(&u_full);

        // 6. Results from face reactions: with MultiElementPolicy the elements are type-erased
        //    FEM_Element objects that do not expose material_points().

        SolveReport result;
        result.converged = ok;

        // Largest absolute displacement component.
        const PetscScalar* arr;
        PetscInt n;
        VecGetLocalSize(M.displacement(), &n);
        VecGetArrayRead(M.displacement(), &arr);
        for (PetscInt i = 0; i < n; ++i)
            result.max_displacement = std::max(result.max_displacement,
                                               std::abs(arr[i]));
        VecRestoreArrayRead(M.displacement(), &arr);

        // Internal forces of the elements at the final state.
        Vec f_int;
        VecDuplicate(M.displacement(), &f_int);
        VecSet(f_int, 0.0);
        for (auto& elem : M.elements())
            elem.add_internal_force(M.displacement(), f_int);
        VecAssemblyBegin(f_int);
        VecAssemblyEnd(f_int);

        // Reaction: sum of the internal forces over the nodes of face B (z = length).
        Eigen::Vector3d reaction = Eigen::Vector3d::Zero();
        for (const auto& [nid, u] : sub.bc_b) {
            auto& node = sub.domain.node(nid);
            auto  dofs = node.dofs();
            PetscScalar vals[3];
            PetscInt idx[3] = {
                static_cast<PetscInt>(dofs[0]),
                static_cast<PetscInt>(dofs[1]),
                static_cast<PetscInt>(dofs[2])};
            VecGetValues(f_int, 3, idx, vals);
            reaction += Eigen::Vector3d{vals[0], vals[1], vals[2]};
        }

        VecDestroy(&f_int);

        // Secant ratios from the reaction: mean stress ≈ R / A and mean strain ≈ ū / L, with ū
        // the mean prescribed displacement of the face-B nodes (bc_b), A = width · height and
        // L the grid length.
        Eigen::Vector3d avg_bc_disp = Eigen::Vector3d::Zero();
        for (const auto& [nid, u] : sub.bc_b)
            avg_bc_disp += Eigen::Vector3d{u[0], u[1], u[2]};
        if (!sub.bc_b.empty())
            avg_bc_disp /= static_cast<double>(sub.bc_b.size());

        // Axial measure in slot 2 (z), transverse measure in slot 5.
        double cross_area = sub.grid.width * sub.grid.height;
        double length     = sub.grid.length;

        // Slot 2: σ_zz ≈ R_z / A. Slot 5: R_x / A, an x–z force measure in the τ_xy slot.
        if (cross_area > 0.0) {
            result.avg_stress[2] = reaction[2] / cross_area;      // σ_zz
            result.avg_stress[5] = reaction[0] / cross_area;      // R_x / A
        }
        if (length > 0.0) {
            result.avg_strain[2] = avg_bc_disp[2] / length;       // ε_zz
            result.avg_strain[5] = avg_bc_disp[0] / length;       // chord rotation ū_x / L
        }

        constexpr double eps_tol = 1e-15;
        if (std::abs(result.avg_strain[2]) > eps_tol)
            result.E_eff = result.avg_stress[2] / result.avg_strain[2];
        if (std::abs(result.avg_strain[5]) > eps_tol)
            result.G_eff = result.avg_stress[5] / result.avg_strain[5];

        // Optional VTK output.
        if (!vtk_prefix.empty()) {
            io::vtk::ModelExporter exporter{M};
            exporter.set_displacement();
            exporter.compute_material_fields();
            exporter.write_mesh(vtk_prefix + "_mesh.vtu");
            exporter.write_gauss_points(vtk_prefix + "_gauss.vtu");
        }

        return result;
    }
};


}  // namespace fall_n::fe2
