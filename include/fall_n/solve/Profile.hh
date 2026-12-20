#pragma once

/// \file
/// Named solver profiles of the nonlinear analyses. solve::Profile bundles a PETSc SNES
/// method and line search, tolerances, KSP and PC settings and a small-residual acceptance
/// rule; fall_n::apply_nonlinear_solve_profile and fall_n::apply_linear_solver_profile write
/// one into a SNES or a KSP [PETScUsersManual2026]. solve::Profile also documents how the
/// PETSc options of the user combine with the profiles and the options prefixes of the
/// solvers that the library creates. Also the incremental predictors
/// (solve::Predictor, solve::PredictorOptions) and the factories of the named profiles
/// [NocedalWright2006_NumericalOptimization], [Deuflhard2011_NewtonMethods].

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <petscsnes.h>
#include <petscversion.h>

#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/DMLocalVector.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/util/Label.hh>

namespace fall_n::solve {

/// Nonlinear method of a profile, one per PETSc SNES type that the profiles use.
///
/// A Profile selects it; detail::snes_type gives the PETSc name.
enum class Method {
    /// Newton's method K_T Δu = −R with a line search on the step (SNESNEWTONLS)
    /// [NocedalWright2006_NumericalOptimization].
    newton,
    /// Newton's method within a trust region (SNESNEWTONTR) [ConnGouldToint2000_TrustRegion].
    trust_region,
    /// Trust-region Newton whose step follows a dogleg path between the Cauchy and Newton
    /// steps (SNESNEWTONTRDC) [ConnGouldToint2000_TrustRegion].
    dogleg,
    /// Quasi-Newton update of the tangent (SNESQN, limited-memory BFGS unless the options
    /// database says otherwise) [NocedalWright2006_NumericalOptimization].
    quasi_newton,
    /// Nonlinear GMRES: the next iterate combines earlier ones to reduce ‖R‖ (SNESNGMRES).
    ngmres,
    /// Nonlinear conjugate gradient (SNESNCG) [NocedalWright2006_NumericalOptimization].
    ncg,
    /// Anderson mixing of earlier iterates and residuals (SNESANDERSON).
    anderson,
    /// Nonlinear Richardson iteration u ← u − α R(u), α from the line search
    /// (SNESNRICHARDSON).
    richardson
};

/// Line search of a profile, one per PETSc SNESLineSearch type that the profiles use.
///
/// detail::line_search_type gives the PETSc name. `l2` and `secant` name the same PETSc
/// line search.
enum class LineSearch {
    /// No type is set, so the SNES keeps the line search it has.
    ///
    /// That is the line search of the previous profile applied to it, or the PETSc default of
    /// its method.
    none,
    /// Full step, no search (SNESLINESEARCHBASIC).
    basic,
    /// Backtracking with quadratic or cubic interpolation until a sufficient decrease of ‖R‖²
    /// holds (SNESLINESEARCHBT) [Armijo1966_Minimization].
    backtracking,
    /// Secant search for the minimum of ‖R‖₂² along the step; "l2" before PETSc 3.24 and
    /// "secant" from 3.24 on, where SNESLINESEARCHL2 is a deprecated alias.
    l2,
    /// The same secant search as l2, under its PETSc 3.24 name (SNESLINESEARCHSECANT).
    secant,
    /// Step length of nonlinear conjugate gradient from a linearization (SNESLINESEARCHNCGLINEAR).
    ncg_linear,
    /// Secant search for a critical point of the objective whose gradient is R
    /// (SNESLINESEARCHCP).
    critical_point,
    /// Error-oriented, affine-invariant damping of Newton's step, NLEQ-ERR
    /// (SNESLINESEARCHNLEQERR) [Deuflhard2011_NewtonMethods].
    error_oriented
};

}  // namespace fall_n::solve

namespace fall_n::solve::detail {

/// Label of a PETSc ASM type: "basic", "restrict", "interpolate" or "none".
///
/// It is not an overload of to_string: PCASMType lives in the global namespace, so
/// argument-dependent lookup cannot find it. NonlinearAnalysis writes it into
/// StepReport::last_solver_pc_asm_type.
///
/// \param type  ASM variant
/// \return its label, or "unknown" for a type this function does not list
[[nodiscard]] constexpr std::string_view asm_type_label(PCASMType type) noexcept
{
    switch (type) {
        case PC_ASM_BASIC:
            return "basic";
        case PC_ASM_RESTRICT:
            return "restrict";
        case PC_ASM_INTERPOLATE:
            return "interpolate";
        case PC_ASM_NONE:
            return "none";
        default:
            // Types added by later PETSc releases (PC_ASM_WEIGHTED, for one).
            break;
    }
    return "unknown";
}

}  // namespace fall_n::solve::detail

namespace fall_n::solve {

/// Labels of the nonlinear methods, one per enumerator, for util::to_string.
///
/// The labels spell the method out ("newton_line_search", "nonlinear_gmres", ...) and differ
/// from the enumerator names. The static_assert below checks that every enumerator has one.
[[nodiscard]] constexpr std::array<util::Label<Method>, 8> labels(Method) noexcept
{
    using enum Method;
    return {{{newton, "newton_line_search"},
             {trust_region, "newton_trust_region"},
             {dogleg, "newton_trust_region_dogleg"},
             {quasi_newton, "quasi_newton"},
             {ngmres, "nonlinear_gmres"},
             {ncg, "nonlinear_conjugate_gradient"},
             {anderson, "anderson_acceleration"},
             {richardson, "nonlinear_richardson"}}};
}
static_assert(util::is_complete(labels(Method{})));

/// Label of a nonlinear method, as labels(Method) lists it.
[[nodiscard]] constexpr std::string_view to_string(Method kind) noexcept
{
    return util::to_string(kind);
}

/// Labels of the line searches, one per enumerator, equal to the enumerator names.
[[nodiscard]] constexpr std::array<util::Label<LineSearch>, 8> labels(LineSearch) noexcept
{
    using enum LineSearch;
    return {{{none, "none"},
             {basic, "basic"},
             {backtracking, "backtracking"},
             {l2, "l2"},
             {secant, "secant"},
             {ncg_linear, "ncg_linear"},
             {critical_point, "critical_point"},
             {error_oriented, "error_oriented"}}};
}
static_assert(util::is_complete(labels(LineSearch{})));

/// Label of a line search, as labels(LineSearch) lists it.
[[nodiscard]] constexpr std::string_view to_string(LineSearch kind) noexcept
{
    return util::to_string(kind);
}

}  // namespace fall_n::solve

namespace fall_n::solve::detail {

/// PETSc SNESType name of a nonlinear method.
///
/// \return a string literal; SNESNEWTONLS for a value outside the enumeration
[[nodiscard]] constexpr const char*
method_type(Method kind) noexcept
{
    switch (kind) {
        case Method::newton:
            return SNESNEWTONLS;
        case Method::trust_region:
            return SNESNEWTONTR;
        case Method::dogleg:
            return SNESNEWTONTRDC;
        case Method::quasi_newton:
            return SNESQN;
        case Method::ngmres:
            return SNESNGMRES;
        case Method::ncg:
            return SNESNCG;
        case Method::anderson:
            return SNESANDERSON;
        case Method::richardson:
            return SNESNRICHARDSON;
    }
    return SNESNEWTONLS;
}

/// PETSc SNESLineSearchType name of a line search.
///
/// \return a string literal; the empty string for LineSearch::none and for a value outside
///         the enumeration, which apply_nonlinear_solve_profile reads as "set no type"
[[nodiscard]] constexpr const char*
line_search_type(LineSearch kind) noexcept
{
    switch (kind) {
        case LineSearch::none:
            return "";
        case LineSearch::basic:
            return SNESLINESEARCHBASIC;
        case LineSearch::backtracking:
            return SNESLINESEARCHBT;
        case LineSearch::l2:
            return SNESLINESEARCHL2;
        case LineSearch::secant:
#if PETSC_VERSION_GE(3, 24, 0)
            return SNESLINESEARCHSECANT;
#else
            // The same line search, named "l2" before PETSc 3.24.
            return SNESLINESEARCHL2;
#endif
        case LineSearch::ncg_linear:
            return SNESLINESEARCHNCGLINEAR;
        case LineSearch::critical_point:
            return SNESLINESEARCHCP;
        case LineSearch::error_oriented:
            return SNESLINESEARCHNLEQERR;
    }
    return "";
}

}  // namespace fall_n::solve::detail

namespace fall_n::solve {

/// Initial guess of the Newton iteration of an incremental step of NonlinearAnalysis.
///
/// u_n is the solution at the start of the attempt, p_n its control parameter, and u_prior,
/// p_prior those at the start of the previous accepted sub-increment. The secant predictor is
///
///     u_pred = u_n + s (u_n − u_prior),   s = (p_target − p_n) / (p_n − p_prior),
///
/// with s bounded by PredictorOptions [Crisfield1991_NLFEA_Vol1]. Whenever a predictor
/// cannot be formed, the attempt starts from u_n.
enum class Predictor {
    /// No prediction: every attempt starts from u_n.
    none,
    /// Secant extrapolation; it needs one earlier accepted sub-increment.
    secant,
    /// Secant extrapolation, skipped after a hard step.
    ///
    /// A step is hard when it needed more than PredictorOptions::hard_iter Newton iterations
    /// per accepted sub-increment or, with PredictorOptions::skip_cutback, when it had a
    /// failed attempt or a bisection.
    adaptive_secant,
    /// Linearized equilibrium at the target load: the attempt starts from u_n + Δu.
    ///
    /// Δu solves K_T(u_n) Δu = −R(u_n) once, with the linear solver of the profile.
    tangent,
    /// Secant extrapolation when an earlier accepted sub-increment exists, tangent otherwise.
    secant_tangent
};

/// Settings of the incremental predictor of NonlinearAnalysis.
///
/// The default (enabled false) gives no prediction.
struct PredictorOptions {
    bool enabled{false};             ///< master switch; false means no prediction whatever kind
    Predictor kind{Predictor::none}; ///< predictor used when enabled
    double max_scale{1.5};           ///< upper bound of the secant scale s [-]
    /// Upper bound of ‖u_pred − u_n‖ / ‖u_n − u_prior‖ [-]. That ratio equals s, so this is
    /// a second upper bound of s.
    double max_relative_increment_norm{1.5};
    /// Mean Newton iterations per accepted sub-increment of the previous step above which
    /// adaptive_secant does not predict.
    int hard_iter{12};
    bool skip_bisection{true};       ///< no prediction of any kind inside a bisection level
    /// adaptive_secant does not predict after a step that had a failed attempt or a bisection.
    bool skip_cutback{true};
};

/// Rule that accepts a diverged SNES attempt whose final residual is already small.
///
/// PETSc stops some solves with a negative reason (a line-search or trust-region safeguard,
/// residual growth, the iteration cap) although ‖R‖ is below what the problem needs. The rule
/// accepts such an attempt when its reason is one of the four admitted below and
/// ‖R‖₂ ≤ limit, with
///
///     limit = max(atol, atol_factor · Profile::atol)   when atol_factor > 0 and
///                                                       Profile::atol is finite and > 0,
///     limit = atol                                      otherwise.
///
/// Known limitation: the limit is absolute and does not scale with the load. NonlinearAnalysis
/// commits an attempt accepted this way exactly like a converged one (material state,
/// step count, callbacks) and reports it with StepReport::converged true and
/// StepReport::by_residual true, so the committed step did not meet the SNES tolerances.
/// The rule is off by default (both atol and atol_factor zero).
struct ResidualAcceptance {
    /// Absolute limit on ‖R‖₂, in the units of the residual ([F] for a force residual);
    /// 0 removes this part of the limit.
    double atol{0.0};
    /// Multiplier of Profile::atol in the limit [-]; 0 removes this part of the limit.
    double atol_factor{0.0};
    bool accept_diverged_line_search{false}; ///< admit SNES_DIVERGED_LINE_SEARCH
    /// Admit SNES_DIVERGED_TR_DELTA, a trust-region radius below its minimum.
    bool accept_diverged_tr_delta{false};
    /// Admit SNES_DIVERGED_DTOL, ‖R‖ grown above Profile::dtol times its initial value.
    bool accept_diverged_dtol{false};
    bool accept_diverged_max_it{false};      ///< admit SNES_DIVERGED_MAX_IT, the iteration cap

    /// True when the rule can accept anything: atol > 0 or atol_factor > 0.
    [[nodiscard]] bool is_enabled() const noexcept
    {
        return atol > 0.0 ||
               atol_factor > 0.0;
    }

    /// True when reason is one of the four divergence reasons that the flags admit.
    ///
    /// Every other reason, among them a domain error, a failed linear solve or a residual
    /// that is not a number, is never admitted.
    [[nodiscard]] bool can_accept(SNESConvergedReason reason) const noexcept
    {
        switch (reason) {
            case SNES_DIVERGED_LINE_SEARCH:
                return accept_diverged_line_search;
            case SNES_DIVERGED_TR_DELTA:
                return accept_diverged_tr_delta;
            case SNES_DIVERGED_DTOL:
                return accept_diverged_dtol;
            case SNES_DIVERGED_MAX_IT:
                return accept_diverged_max_it;
            default:
                return false;
        }
    }
};

/// Options prefix of the KSP of the tangent predictor of NonlinearAnalysis; the prefix of the
/// profile of the attempt follows it (see Profile).
inline constexpr std::string_view predictor_options_prefix{"predictor_"};

/// Options prefix of the solvers of the FE² local models: the SNES of fe2::ContinuumLocal and
/// the analyses that the local models build for their own use (see Profile).
inline constexpr std::string_view local_options_prefix{"local_"};

/// Named bundle of the solver settings of one nonlinear solve attempt.
///
/// It holds the SNES method and line search, the convergence tolerances, the KSP and PC,
/// their tuning, and the small-residual acceptance rule.
///
/// NonlinearAnalysis keeps a list of profiles and writes them into its SNES one after the
/// other (apply_nonlinear_solve_profile), one per attempt, until an attempt is accepted.
/// DynamicAnalysis writes the profile it selects into the SNES of its TS. The settings
/// travel with the profile and not through the PETSc options database. The default profile
/// is Newton with backtracking line search and one direct LU solve per iteration (KSPPREONLY
/// with PCLU) [PETScUsersManual2026].
///
/// PETSc options of the user. The first profile of a list is the primary: the analyses write
/// it and then apply the PETSc options database on top of it (detail::apply_user_options), so
/// an option given on the command line, in PETSC_OPTIONS or in a .petscrc file wins over the
/// primary. The later profiles are the fallbacks, written without the options on top: a
/// fallback resets what it writes and keeps what it leaves alone (NonlinearAnalysis lists
/// both). The library never writes the global options database; the ASM subdomain settings
/// go to the subdomain solvers directly (apply_linear_solver_profile). Before PETSc 3.24 the
/// subdomain solvers read the user's options with their prefix on top of those settings for
/// every profile, fallbacks included.
///
/// Options prefixes. The solvers that the user drives read the options without a prefix of
/// their own. The solvers that the library creates for its own use read only the options
/// with their prefix, and those win over the settings of the library in the same way:
///
/// | Solver | Owner | Options prefix |
/// |---|---|---|
/// | SNES and line search | NonlinearAnalysis; DynamicAnalysis (SNES of the TS) | none |
/// | KSP and PC of that SNES | the same | linear_tuning.prefix of the profile |
/// | ASM subdomain KSP and PC | PCASM of a profile | prefix of the KSP, then `sub_` |
/// | KSP of the tangent predictor | NonlinearAnalysis | predictor_options_prefix (1) |
/// | SNES of each local model | fe2::ContinuumLocal | local_options_prefix |
/// | SNES of the analyses of the local models | fe2 local models (2) | local_options_prefix |
/// | KSP | LinearAnalysis, solve::ArcLength, solve::bordered::newton | none |
///
/// (1) followed by linear_tuning.prefix. (2) The regularized engine of fe2::ContinuumLocal,
/// fe2::SubModelSolver and fe2::XfemPatch.
///
/// An analysis built with an options prefix (NonlinearAnalysis(model, prefix)) puts it in
/// front of every prefix of its rows. The options apply on top of the primary profile before
/// each of its attempts (SNES, KSP, PC, line search, predictor), on top of the settings of a
/// local model once at its creation, on top of the direct LU of LinearAnalysis and
/// solve::ArcLength at their setup, and on top of the bordered settings at each bordered
/// solve. The ASM subdomain solvers read them when PCSetUp creates them.
/// solve::RegularizedNewton and solve::EnergyMinimizer do not read the options database.
///
/// SNES convergence, as PETSc tests it: ‖R‖₂ ≤ atol, or ‖R‖₂ ≤ rtol ‖R_0‖₂, or
/// ‖Δu‖₂ ≤ step_rtol ‖u‖₂.
struct Profile {
    /// Name of the profile in the trace and in StepReport::last_solver_profile_label.
    std::string label{"newton_backtracking"};
    /// Nonlinear method; snes_type replaces it when not empty.
    Method method{
        Method::newton};
    /// Line search; line_search_type replaces it when not empty.
    LineSearch line_search{
        LineSearch::backtracking};
    /// PETSc SNESType name that replaces the one of method; empty to use method.
    std::string snes_type{};
    /// PETSc SNESLineSearchType name that replaces the one of line_search; empty to use
    /// line_search.
    std::string line_search_type{};
    double rtol{1.0e-8};       ///< relative residual tolerance [-]
    double atol{1.0e-10};      ///< absolute residual tolerance, in the units of the residual
    double step_rtol{1.0e-12}; ///< relative step tolerance on ‖Δu‖₂ / ‖u‖₂ (SNES stol) [-]
    /// Divergence tolerance [-]: SNES stops with SNES_DIVERGED_DTOL when ‖R_n‖ grows above
    /// dtol · ‖R_0‖. PETSC_DETERMINE keeps the PETSc default and PETSC_UNLIMITED turns the
    /// test off. Keeping it in the profile makes continuations with tiny loads reproducible
    /// without options-database settings.
    double dtol{PETSC_DETERMINE};
    int max_iter{100};         ///< maximum nonlinear iterations per SNESSolve
    /// Maximum residual evaluations per SNESSolve. PETSC_DEFAULT, which from PETSc 3.22 on
    /// equals PETSC_CURRENT, keeps the value the SNES already has.
    int max_evals{PETSC_DEFAULT};
    /// KSP type; KSPPREONLY applies the preconditioner once.
    std::string ksp_type{KSPPREONLY};
    /// PC type; PCLU is a direct LU factorization.
    std::string pc_type{PCLU};
    /// Factorization package (MatSolverType, such as "mumps") for PCLU or PCCHOLESKY; empty
    /// leaves the PETSc choice. Ignored with any other PC.
    std::string factor_solver_type{};
    /// Tuning of the KSP, of the factorization, of ASM and of the SNES lags.
    ///
    /// The factorization tuning belongs to the profile rather than to the PETSc options
    /// database. Reusing symbolic information is safe for the fixed sparsity pattern of a
    /// finite-element matrix; it never reuses numeric factors when the tangent values change.
    /// A field at its "leave" value (empty string, -1, false, 0) writes nothing, so it keeps
    /// what an earlier profile wrote into the same KSP or SNES. The four KSP tolerances are
    /// always written.
    struct PetscLinearSolverTuning {
        double rtol{PETSC_DETERMINE};  ///< KSP relative tolerance [-]; PETSC_DETERMINE: default
        /// KSP absolute tolerance, in the units of the right-hand side; PETSC_DETERMINE: default.
        double atol{PETSC_DETERMINE};
        /// KSP divergence tolerance [-]; PETSC_DETERMINE: default, PETSC_UNLIMITED: no test.
        double dtol{PETSC_DETERMINE};
        int max_iter{PETSC_DETERMINE}; ///< maximum KSP iterations; PETSC_DETERMINE: default
        /// Ordering of the factorization (MatOrderingType, such as "nd" or "rcm"); empty leaves
        /// it. Used with LU, Cholesky, ILU and ICC.
        std::string ordering{};
        int levels{-1};                ///< fill levels of ILU(k) or ICC(k); -1 leaves them
        /// Reuse the ordering of the first factorization in the following ones
        /// (PCFactorSetReuseOrdering).
        bool reuse_ordering{false};
        /// Reuse the fill ratio of the first factorization (PCFactorSetReuseFill).
        bool reuse_fill{false};
        // ASM needs neither symmetry nor a uniform nodal block layout, so it applies to the
        // general AIJ matrices of the enriched local models.
        int overlap{-1};               ///< ASM overlap in layers of the matrix graph; -1 leaves it
        bool pc_asm_type_enabled{false}; ///< write asm_type into the PC
        /// ASM variant written when pc_asm_type_enabled (PC_ASM_RESTRICT, restricted ASM).
        PCASMType asm_type{PC_ASM_RESTRICT};
        /// Options prefix of the KSP, after the prefix of the SNES that owns it (or of the
        /// solver, for the tangent predictor); empty for none. The user's options with this
        /// prefix reach the KSP and its PC.
        std::string prefix{};
        /// KSP type of the ASM subdomains; empty leaves it. Written into each subdomain solver
        /// when PCSetUp creates it; -<KSP prefix>sub_ksp_type wins over it with the primary.
        std::string pc_sub_ksp_type{};
        /// PC type of the ASM subdomains; empty leaves it. Written into each subdomain solver
        /// when PCSetUp creates it; -<KSP prefix>sub_pc_type wins over it with the primary.
        std::string pc_sub_pc_type{};
        /// Factorization package of the ASM subdomains; empty leaves it. Written into each
        /// subdomain solver when PCSetUp creates it; -<KSP prefix>sub_pc_factor_mat_solver_type
        /// wins over it with the primary.
        std::string pc_sub_factor_solver_type{};
        /// Keep the preconditioner when the operator changes (KSPSetReusePreconditioner). With
        /// LU the first factorization serves every following solve, a modified Newton iteration.
        bool reuse_pc{false};
        /// SNESSetLagPreconditioner value: a positive n rebuilds the preconditioner every n-th
        /// time; the negative values are the one-shot and never modes of PETSc. 0 leaves the
        /// PETSc setting.
        int lag_pc{0};
        /// SNESSetLagJacobian value, with the same meaning for K_T; 0 leaves the PETSc setting.
        int lag_jacobian{0};
    } linear_tuning{};
    /// Rule that accepts a diverged attempt with a small residual; off by default.
    ResidualAcceptance acceptance{};

    /// SNESType name of the profile: snes_type when not empty, otherwise that of method.
    [[nodiscard]] std::string resolved_snes_type() const
    {
        if (!snes_type.empty()) {
            return snes_type;
        }
        return std::string{detail::method_type(method)};
    }

    /// SNESLineSearchType name of the profile; empty means that no type is set.
    ///
    /// It is line_search_type when not empty, otherwise the name of line_search.
    [[nodiscard]] std::string resolved_line_search() const
    {
        if (!line_search_type.empty()) {
            return line_search_type;
        }
        return std::string{detail::line_search_type(line_search)};
    }
};

}  // namespace fall_n::solve

namespace fall_n {

/// True when the PC of the profile is a factorization: LU, Cholesky, ILU or ICC.
///
/// apply_linear_solver_profile then writes the ordering, levels and reuse fields.
[[nodiscard]] inline bool profile_uses_factor_preconditioner(
    const solve::Profile& profile) noexcept
{
    return profile.pc_type == PCLU ||
           profile.pc_type == PCCHOLESKY ||
           profile.pc_type == PCILU ||
           profile.pc_type == PCICC;
}

}  // namespace fall_n

namespace fall_n::solve {

/// Verdict on one SNES attempt, as assess_nonlinear_solve_attempt gives it.
struct Acceptance {
    bool accepted{false};      ///< the attempt may be committed
    /// Accepted by the ResidualAcceptance rule, with a negative SNES reason.
    bool by_residual{false};
    /// Limit on ‖R‖₂ that accepted it, in the units of the residual; 0 unless by_residual.
    double residual_limit{0.0};
};

}  // namespace fall_n::solve

namespace fall_n {

/// Limit on ‖R‖₂ of the ResidualAcceptance rule of a profile.
///
///     limit = max(acceptance.atol, acceptance.atol_factor · atol)
///
/// when acceptance.atol_factor > 0 and the profile atol is finite and positive, and
/// acceptance.atol otherwise.
///
/// \return the limit, in the units of the residual; 0 when the rule is off
[[nodiscard]] inline double resolve_small_residual_acceptance_threshold(
    const solve::Profile& profile) noexcept
{
    const auto& policy = profile.acceptance;
    if (!policy.is_enabled()) {
        return 0.0;
    }

    double threshold = policy.atol;
    if (policy.atol_factor > 0.0 &&
        std::isfinite(profile.atol) &&
        profile.atol > 0.0)
    {
        threshold = std::max(
            threshold,
            profile.atol * policy.atol_factor);
    }

    return threshold;
}

/// Decides whether a finished SNES attempt is accepted.
///
/// A positive reason (converged) is accepted. A negative reason is accepted only when the
/// ResidualAcceptance rule of the profile is on, its limit is positive, it admits that
/// reason, and function_norm is finite and at most the limit; the verdict then has
/// by_residual true (see the known limitation of ResidualAcceptance). Reason 0 (still
/// iterating) is never accepted.
///
/// \param profile        profile of the attempt
/// \param reason         SNES reason at the end of the attempt
/// \param function_norm  ‖R‖₂ at the end of the attempt, in the units of the residual
/// \return the verdict; its residual_limit is 0 unless by_residual
[[nodiscard]] inline solve::Acceptance
assess_nonlinear_solve_attempt(
    const solve::Profile& profile,
    SNESConvergedReason reason,
    double function_norm) noexcept
{
    if (reason > 0) {
        return {
            .accepted = true,
            .by_residual = false,
            .residual_limit = 0.0};
    }

    const auto threshold = resolve_small_residual_acceptance_threshold(profile);
    if (!profile.acceptance.is_enabled() ||
        threshold <= 0.0 ||
        !profile.acceptance.can_accept(reason))
    {
        return {};
    }

    if (std::isfinite(function_norm) && function_norm <= threshold) {
        return {
            .accepted = true,
            .by_residual = true,
            .residual_limit = threshold};
    }

    return {};
}

/// Newton with backtracking line search and a direct LU solve; the default profile.
[[nodiscard]] inline solve::Profile make_newton_backtracking_profile(
    std::string label = "newton_backtracking")
{
    return solve::Profile{
        .label = std::move(label),
        .method = solve::Method::newton,
        .line_search = solve::LineSearch::backtracking,
    };
}

/// Newton with full steps (basic line search) and a direct LU solve.
[[nodiscard]] inline solve::Profile make_newton_basic_profile(
    std::string label = "newton_basic")
{
    return solve::Profile{
        .label = std::move(label),
        .method = solve::Method::newton,
        .line_search = solve::LineSearch::basic,
    };
}

/// Newton with the secant line search on ‖R‖₂² (LineSearch::l2) and a direct LU solve.
[[nodiscard]] inline solve::Profile make_newton_l2_profile(
    std::string label = "newton_l2")
{
    return solve::Profile{
        .label = std::move(label),
        .method = solve::Method::newton,
        .line_search = solve::LineSearch::l2,
    };
}

/// Newton with the secant line search and FGMRES preconditioned by additive Schwarz (ASM).
///
/// The ASM subdomains are solved exactly with LU.
///
/// Settings: KSP relative tolerance 1e-8, absolute 1e-12, no divergence test
/// (PETSC_UNLIMITED), at most 1000 iterations; ASM with one layer of overlap and the basic
/// (symmetric) variant; options prefix "fall_n_asm_"; subdomains KSPPREONLY with PCLU.
[[nodiscard]] inline solve::Profile make_newton_l2_gmres_asm_profile(
    std::string label = "newton_l2_gmres_asm")
{
    auto profile = make_newton_l2_profile(std::move(label));
    profile.ksp_type = KSPFGMRES;
    profile.pc_type = PCASM;
    profile.linear_tuning.rtol = 1.0e-8;
    profile.linear_tuning.atol = 1.0e-12;
    profile.linear_tuning.dtol = PETSC_UNLIMITED;
    profile.linear_tuning.max_iter = 1000;
    profile.linear_tuning.overlap = 1;
    profile.linear_tuning.pc_asm_type_enabled = true;
    profile.linear_tuning.asm_type = PC_ASM_BASIC;
    profile.linear_tuning.prefix = "fall_n_asm_";
    profile.linear_tuning.pc_sub_ksp_type = KSPPREONLY;
    profile.linear_tuning.pc_sub_pc_type = PCLU;
    return profile;
}

/// Trust-region Newton and a direct LU solve; no line-search type is set.
[[nodiscard]] inline solve::Profile make_newton_trust_region_profile(
    std::string label = "newton_trust_region")
{
    return solve::Profile{
        .label = std::move(label),
        .method = solve::Method::trust_region,
        .line_search = solve::LineSearch::none,
    };
}

/// Trust-region Newton with dogleg steps and a direct LU solve; no line-search type is set.
[[nodiscard]] inline solve::Profile
make_newton_trust_region_dogleg_profile(
    std::string label = "newton_trust_region_dogleg")
{
    return solve::Profile{
        .label = std::move(label),
        .method = solve::Method::dogleg,
        .line_search = solve::LineSearch::none,
    };
}

/// Nonlinear GMRES with the secant line search.
[[nodiscard]] inline solve::Profile
make_nonlinear_gmres_profile(std::string label = "nonlinear_gmres")
{
    return solve::Profile{
        .label = std::move(label),
        .method = solve::Method::ngmres,
        .line_search = solve::LineSearch::secant,
    };
}

/// Quasi-Newton with the critical-point line search.
[[nodiscard]] inline solve::Profile make_quasi_newton_profile(
    std::string label = "quasi_newton")
{
    return solve::Profile{
        .label = std::move(label),
        .method = solve::Method::quasi_newton,
        .line_search = solve::LineSearch::critical_point,
    };
}

/// Nonlinear conjugate gradient with its linearized step length (LineSearch::ncg_linear).
[[nodiscard]] inline solve::Profile
make_nonlinear_conjugate_gradient_profile(
    std::string label = "nonlinear_conjugate_gradient")
{
    return solve::Profile{
        .label = std::move(label),
        .method =
            solve::Method::ncg,
        .line_search = solve::LineSearch::ncg_linear,
    };
}

/// Anderson mixing with full steps (basic line search).
[[nodiscard]] inline solve::Profile make_anderson_profile(
    std::string label = "anderson_acceleration")
{
    return solve::Profile{
        .label = std::move(label),
        .method = solve::Method::anderson,
        .line_search = solve::LineSearch::basic,
    };
}

/// Nonlinear Richardson iteration with backtracking line search.
[[nodiscard]] inline solve::Profile make_nonlinear_richardson_profile(
    std::string label = "nonlinear_richardson")
{
    return solve::Profile{
        .label = std::move(label),
        .method = solve::Method::richardson,
        .line_search = solve::LineSearch::backtracking,
    };
}

/// Default profile list: the single profile of make_newton_backtracking_profile.
///
/// \return a list built on the first call and alive until the end of the program
inline const std::vector<solve::Profile>&
canonical_default_nonlinear_solve_profiles()
{
    static const std::vector<solve::Profile> defaults{
        make_newton_backtracking_profile()};
    return defaults;
}

}  // namespace fall_n

namespace fall_n::solve::detail {

/// Profiles that an analysis tries: the given list, or the default list when it is empty.
///
/// \return profiles itself, or the static default list; never empty
inline const std::vector<Profile>&
active_profiles(
    const std::vector<Profile>& profiles)
{
    return profiles.empty() ? canonical_default_nonlinear_solve_profiles()
                            : profiles;
}

/// Profile at position requested_index of active_profiles(profiles).
///
/// An index past the end selects the last profile, without notice.
inline const Profile&
select_profile(
    const std::vector<Profile>& profiles,
    std::size_t requested_index)
{
    const auto& active = active_profiles(profiles);
    const auto index =
        std::min(requested_index, active.empty() ? std::size_t{0}
                                                 : active.size() - 1);
    return active[index];
}

}  // namespace fall_n::solve::detail

namespace fall_n::solve::detail {

/// Subdomain settings of an ASM profile, held by the PC between the profile and the setup
/// that creates the subdomain solvers.
///
/// From PETSc 3.24 on, stage_asm_options and restore_asm_options pass them to the subdomain
/// solvers through the options database during the first setup; before 3.24,
/// configure_asm_subdomains writes them into each subdomain solver that PCSetUp creates.
struct AsmSubdomainSettings {
    /// An option that stage_asm_options wrote into the global options database, with the
    /// value it held before, if it held one.
    struct StagedOption {
        std::string name{};                ///< option name, with the leading dash
        std::optional<std::string> prior{};  ///< value before staging; empty if unset
    };

    std::string ksp_type{};            ///< Profile::PetscLinearSolverTuning::pc_sub_ksp_type
    std::string pc_type{};             ///< Profile::PetscLinearSolverTuning::pc_sub_pc_type
    /// Profile::PetscLinearSolverTuning::pc_sub_factor_solver_type.
    std::string factor_solver_type{};
    /// The PETSc options of the subdomain solvers apply on top of the settings (the profile is
    /// the primary, see apply_user_options). Before PETSc 3.24 PCASM reads them on top of the
    /// settings for every profile, and this flag has no effect.
    bool user_options{false};
    /// Options staged for the setup in progress, restored by restore_asm_options.
    std::vector<StagedOption> staged{};
    /// A setup of the PC as PCASM has read the settings; later setups stage nothing.
    bool read{false};
};

/// Name under which a PC holds its AsmSubdomainSettings.
inline constexpr const char* asm_settings_name = "fall_n_asm_subdomain_settings";
/// Name under which a subdomain solver records that configure_asm_subdomains has written it.
inline constexpr const char* asm_configured_name = "fall_n_asm_subdomain_configured";

/// Restores the options that stage_asm_options staged in the global options database: the
/// value each held before, or none, in the reverse order of staging.
///
/// \param settings  settings whose staged options are restored; staged is emptied
/// \throws petsc::Error when a PETSc call fails
inline void unstage_asm_options(AsmSubdomainSettings& settings)
{
    for (auto it = settings.staged.rbegin(); it != settings.staged.rend(); ++it) {
        if (it->prior.has_value()) {
            FALL_N_PETSC_CHECK(PetscOptionsSetValue(
                nullptr, it->name.c_str(), it->prior->empty() ? nullptr : it->prior->c_str()));
        } else {
            FALL_N_PETSC_CHECK(PetscOptionsClearValue(nullptr, it->name.c_str()));
        }
    }
    settings.staged.clear();
}

#if PETSC_VERSION_GE(3, 23, 0)
/// Parameter type of a function of type F.
template <class F>
struct FirstParameter;

template <class R, class A>
struct FirstParameter<R(A)> {
    using type = A;
};

/// Parameter of PetscCtxDestroyFn, the address of the context pointer. PETSc 3.23 and 3.24
/// declare it `void**`. From 3.25 on it is `PetscCtxRt`, a `void*` that holds the same address.
using DestroyArgument = typename FirstParameter<PetscCtxDestroyFn>::type;

/// Deletes the AsmSubdomainSettings that a container holds, when its PC is destroyed or the
/// settings are removed. Options still staged, after a setup that failed between the two
/// hooks, are restored first.
///
/// \param context  address of the pointer to the settings, which is set to null
inline PetscErrorCode destroy_asm_settings(DestroyArgument context) noexcept
{
    void** slot = static_cast<void**>(context);
    auto* settings = static_cast<AsmSubdomainSettings*>(*slot);
    const PetscErrorCode status =
        settings == nullptr ? PETSC_SUCCESS : petsc::guard([&] { unstage_asm_options(*settings); });
    delete settings;
    *slot = nullptr;
    return status;
}
#else
/// Deletes the AsmSubdomainSettings that a container holds, when its PC is destroyed or the
/// settings are removed.
inline PetscErrorCode destroy_asm_settings(void* context) noexcept
{
    delete static_cast<AsmSubdomainSettings*>(context);
    return PETSC_SUCCESS;
}
#endif

/// AsmSubdomainSettings held by a PC, or null when it holds none.
///
/// \param pc  preconditioner; not owned
/// \return the settings, owned by the PC
/// \throws petsc::Error when a PETSc call fails
[[nodiscard]] inline AsmSubdomainSettings* asm_settings(PC pc)
{
    // A void* to query into: PETSc 3.22 takes a void**, which a pointer to a typed pointer
    // does not convert to.
    void* settings{nullptr};
    FALL_N_PETSC_CHECK(PetscObjectContainerQuery(
        reinterpret_cast<PetscObject>(pc), asm_settings_name, &settings));
    return static_cast<AsmSubdomainSettings*>(settings);
}

#if !PETSC_VERSION_GE(3, 24, 0)
/// Writes the AsmSubdomainSettings of a PCASM preconditioner into the subdomain solvers that it
/// has created and that this function has not written yet.
///
/// Each such solver gets the KSP type, the PC type and the factorization package that are not
/// empty. When user_options is set and PCASM has already read the options of the subdomain
/// solvers, KSPSetFromOptions follows, so that the options of the user win over the settings.
/// Solvers written before keep their settings. The global options database is neither read
/// nor written by the settings. A PC that is not PCASM or holds no settings is left alone.
///
/// \param pc                  the preconditioner, whose subdomain solvers exist
/// \param options_read_after  PCASM reads the options of the subdomain solvers after this
///                            call, so no KSPSetFromOptions is needed here
/// \return PETSC_SUCCESS, or the code of the first PETSc call that failed
inline PetscErrorCode write_asm_subdomains(PC pc, bool options_read_after) noexcept
{
    PetscFunctionBeginUser;
    void* held{nullptr};
    PetscCall(PetscObjectContainerQuery(
        reinterpret_cast<PetscObject>(pc), asm_settings_name, &held));
    auto* settings = static_cast<AsmSubdomainSettings*>(held);
    PetscBool is_asm{PETSC_FALSE};
    PetscCall(PetscObjectTypeCompare(reinterpret_cast<PetscObject>(pc), PCASM, &is_asm));
    if (settings == nullptr || !is_asm) {
        PetscFunctionReturn(PETSC_SUCCESS);
    }
    PetscInt num_local{0};
    PetscInt first{0};
    KSP* subdomains{nullptr};
    PetscCall(PCASMGetSubKSP(pc, &num_local, &first, &subdomains));
    for (PetscInt i = 0; i < num_local; ++i) {
        KSP sub = subdomains[i];
        auto* object = reinterpret_cast<PetscObject>(sub);
        void* configured{nullptr};
        PetscCall(PetscObjectContainerQuery(object, asm_configured_name, &configured));
        if (configured != nullptr) {
            continue;
        }
        if (!settings->ksp_type.empty()) {
            PetscCall(KSPSetType(sub, settings->ksp_type.c_str()));
        }
        PC sub_pc{nullptr};
        PetscCall(KSPGetPC(sub, &sub_pc));
        if (!settings->pc_type.empty()) {
            PetscCall(PCSetType(sub_pc, settings->pc_type.c_str()));
        }
        if (!settings->factor_solver_type.empty()) {
            PetscCall(PCFactorSetMatSolverType(sub_pc, settings->factor_solver_type.c_str()));
        }
        if (settings->user_options && !options_read_after) {
            PetscCall(KSPSetFromOptions(sub));
        }
        // A non-null pointer without a destructor: it only marks the solver as written.
        PetscCall(PetscObjectContainerCompose(
            object, asm_configured_name, const_cast<char*>(asm_configured_name), nullptr));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}

/// Submatrix hook of a PCASM preconditioner (PCSetModifySubMatrices) that writes the
/// AsmSubdomainSettings of the PC into the subdomain solvers (write_asm_subdomains); it does
/// not change the submatrices.
///
/// PCSetUp of PCASM calls it after it has created the subdomain solvers and before it reads
/// their options (prefix of the PC, then `sub_`) on the first setup, so the options of the
/// user apply on top of the settings for every profile, fallbacks included.
///
/// \param pc  the preconditioner being set up
/// \return PETSC_SUCCESS, or the code of the first PETSc call that failed
inline PetscErrorCode configure_asm_subdomains(PC pc, PetscInt, const IS[], const IS[], Mat[],
                                               void*) noexcept
{
    return write_asm_subdomains(pc, true);
}
#else
/// Submatrix hook of a PCASM preconditioner (PCSetModifySubMatrices) that stages the
/// AsmSubdomainSettings of the PC in the global options database; it does not change the
/// submatrices.
///
/// PCSetUp of PCASM calls it after it has created the subdomain solvers and before they read
/// their options (prefix of the PC, then `sub_`) on the first setup. Each setting that is not
/// empty is written as `-<prefix>sub_ksp_type`, `-<prefix>sub_pc_type` or
/// `-<prefix>sub_pc_factor_mat_solver_type`, and the value the option held before is kept
/// for restore_asm_options. When user_options is set, an option that the user has set is
/// left as it is, so the options of the user win. From PETSc 3.26 on PCASMGetSubKSP refuses
/// to return the subdomain solvers until PCSetUp has returned, so they cannot be written
/// directly before they are set up. Settings that a setup has already read are not staged
/// again.
///
/// \param pc  the preconditioner being set up
/// \return PETSC_SUCCESS or PETSC_ERR_LIB (petsc::guard)
inline PetscErrorCode stage_asm_options(PC pc, PetscInt, const IS[], const IS[], Mat[],
                                        void*) noexcept
{
    return petsc::guard([&] {
        AsmSubdomainSettings* settings = asm_settings(pc);
        PetscBool is_asm{PETSC_FALSE};
        FALL_N_PETSC_CHECK(
            PetscObjectTypeCompare(reinterpret_cast<PetscObject>(pc), PCASM, &is_asm));
        if (settings == nullptr || !is_asm || settings->read || !settings->staged.empty()) {
            return;
        }
        const char* prefix{nullptr};
        FALL_N_PETSC_CHECK(PCGetOptionsPrefix(pc, &prefix));
        const std::string head = std::string{"-"} + (prefix != nullptr ? prefix : "") + "sub_";
        const std::array<std::pair<const char*, const std::string*>, 3> entries{{
            {"ksp_type", &settings->ksp_type},
            {"pc_type", &settings->pc_type},
            {"pc_factor_mat_solver_type", &settings->factor_solver_type},
        }};
        for (const auto& [suffix, value] : entries) {
            if (value->empty()) {
                continue;
            }
            std::string name = head + suffix;
            std::array<char, PETSC_MAX_PATH_LEN> prior{};
            PetscBool set{PETSC_FALSE};
            FALL_N_PETSC_CHECK(PetscOptionsGetString(
                nullptr, nullptr, name.c_str(), prior.data(), prior.size(), &set));
            if (set && settings->user_options) {
                continue;
            }
            settings->staged.push_back(
                {.name = name,
                 .prior = set ? std::optional<std::string>{prior.data()} : std::nullopt});
            FALL_N_PETSC_CHECK(PetscOptionsSetValue(nullptr, name.c_str(), value->c_str()));
        }
    });
}

/// Post-setup hook of a PCASM preconditioner (PCSetPostSetUp) that restores the options that
/// stage_asm_options staged (unstage_asm_options).
///
/// PCSetUp calls it after PCASM has created the subdomain solvers and read their options, and
/// before it sets them up. After a setup of the PC as PCASM the settings count as read.
///
/// \param pc  the preconditioner that was set up
/// \return PETSC_SUCCESS or PETSC_ERR_LIB (petsc::guard)
inline PetscErrorCode restore_asm_options(PC pc) noexcept
{
    return petsc::guard([&] {
        AsmSubdomainSettings* settings = asm_settings(pc);
        if (settings == nullptr) {
            return;
        }
        unstage_asm_options(*settings);
        PetscBool is_asm{PETSC_FALSE};
        FALL_N_PETSC_CHECK(
            PetscObjectTypeCompare(reinterpret_cast<PetscObject>(pc), PCASM, &is_asm));
        if (is_asm) {
            settings->read = true;
        }
    });
}
#endif

/// Writes the linear part of a profile into a KSP and its PC, under the options prefix
/// prefix_head followed by the prefix of the profile.
///
/// In order: the options prefix (cleared when both parts are empty), the KSP type, the four
/// KSP tolerances, the PC type; for PCLU or PCCHOLESKY the factorization package when given;
/// for a factorization PC (profile_uses_factor_preconditioner) the ordering, the fill levels
/// and the reuse flags when set; for PCASM the overlap and the variant when set and the
/// subdomain settings; and the reuse of the preconditioner when set. It does not set the
/// operators and does not read the options database.
///
/// The ASM subdomain settings (pc_sub_ksp_type, pc_sub_pc_type, pc_sub_factor_solver_type)
/// reach the subdomain solvers that the next PCSetUp creates, those of the first setup after
/// the PC becomes PCASM: the PC holds them (AsmSubdomainSettings) and hooks of the PC pass
/// them on. From PETSc 3.24 on the submatrix hook stages them in the global options database
/// for the subdomain solvers to read, and the post-setup hook restores the database
/// (stage_asm_options, restore_asm_options), so it holds the settings only during that
/// PCSetUp. Before 3.24 the submatrix hook writes them into the subdomain solvers
/// (configure_asm_subdomains). Existing subdomain solvers keep the settings they were
/// written with. A profile without subdomain settings removes those that an earlier profile
/// left in the PC, and the hooks.
///
/// Fields at their "leave" value write nothing, so on a KSP that already received a profile
/// they keep what that profile wrote (reuse_pc, reuse_ordering, reuse_fill, ordering,
/// levels, overlap, the ASM variant and the factorization package).
///
/// \param ksp          linear solver to configure; not owned
/// \param profile      profile whose linear part is written
/// \param prefix_head  options prefix in front of the prefix of the profile; empty for none
/// \throws petsc::Error when a PETSc call fails
inline void write_linear_solver_profile(KSP ksp,
                                        const Profile& profile,
                                        std::string_view prefix_head)
{
    const auto& tuning = profile.linear_tuning;
    const std::string prefix = std::string{prefix_head} + tuning.prefix;
    FALL_N_PETSC_CHECK(KSPSetOptionsPrefix(ksp, prefix.empty() ? nullptr : prefix.c_str()));
    FALL_N_PETSC_CHECK(KSPSetType(ksp, profile.ksp_type.c_str()));
    FALL_N_PETSC_CHECK(KSPSetTolerances(
        ksp,
        tuning.rtol,
        tuning.atol,
        tuning.dtol,
        tuning.max_iter));

    PC pc{nullptr};
    FALL_N_PETSC_CHECK(KSPGetPC(ksp, &pc));
    FALL_N_PETSC_CHECK(PCSetType(pc, profile.pc_type.c_str()));

    if (!profile.factor_solver_type.empty() &&
        (profile.pc_type == PCLU || profile.pc_type == PCCHOLESKY))
    {
        FALL_N_PETSC_CHECK(
            PCFactorSetMatSolverType(pc, profile.factor_solver_type.c_str()));
    }

    if (profile_uses_factor_preconditioner(profile)) {
        if (!tuning.ordering.empty()) {
            FALL_N_PETSC_CHECK(PCFactorSetMatOrderingType(
                pc, tuning.ordering.c_str()));
        }
        if (tuning.levels >= 0) {
            FALL_N_PETSC_CHECK(PCFactorSetLevels(
                pc, tuning.levels));
        }
        if (tuning.reuse_ordering) {
            FALL_N_PETSC_CHECK(PCFactorSetReuseOrdering(pc, PETSC_TRUE));
        }
        if (tuning.reuse_fill) {
            FALL_N_PETSC_CHECK(PCFactorSetReuseFill(pc, PETSC_TRUE));
        }
    }

    if (profile.pc_type == PCASM) {
        if (tuning.overlap >= 0) {
            FALL_N_PETSC_CHECK(
                PCASMSetOverlap(pc, tuning.overlap));
        }
        if (tuning.pc_asm_type_enabled) {
            FALL_N_PETSC_CHECK(PCASMSetType(pc, tuning.asm_type));
        }
    }

    const bool subdomain_settings =
        profile.pc_type == PCASM &&
        (!tuning.pc_sub_ksp_type.empty() ||
         !tuning.pc_sub_pc_type.empty() ||
         !tuning.pc_sub_factor_solver_type.empty());
    if (subdomain_settings) {
        AsmSubdomainSettings* settings = asm_settings(pc);
        if (settings != nullptr) {
            unstage_asm_options(*settings);
        }
        if (settings == nullptr) {
            auto owned = std::make_unique<AsmSubdomainSettings>();
            FALL_N_PETSC_CHECK(PetscObjectContainerCompose(
                reinterpret_cast<PetscObject>(pc), asm_settings_name, owned.get(),
                destroy_asm_settings));
            settings = owned.release();
        }
        *settings = AsmSubdomainSettings{
            .ksp_type = tuning.pc_sub_ksp_type,
            .pc_type = tuning.pc_sub_pc_type,
            .factor_solver_type = tuning.pc_sub_factor_solver_type,
            .user_options = false};
#if PETSC_VERSION_GE(3, 24, 0)
        FALL_N_PETSC_CHECK(PCSetModifySubMatrices(pc, stage_asm_options, nullptr));
        FALL_N_PETSC_CHECK(PCSetPostSetUp(pc, restore_asm_options));
#else
        FALL_N_PETSC_CHECK(PCSetModifySubMatrices(pc, configure_asm_subdomains, nullptr));
#endif
    } else if (asm_settings(pc) != nullptr) {
        FALL_N_PETSC_CHECK(PetscObjectCompose(
            reinterpret_cast<PetscObject>(pc), asm_settings_name, nullptr));
#if PETSC_VERSION_GE(3, 24, 0)
        FALL_N_PETSC_CHECK(PCSetPostSetUp(pc, nullptr));
#endif
        FALL_N_PETSC_CHECK(PCSetModifySubMatrices(pc, nullptr, nullptr));
    }

    if (tuning.reuse_pc) {
        FALL_N_PETSC_CHECK(KSPSetReusePreconditioner(ksp, PETSC_TRUE));
    }
}

/// Lets the PETSc options apply on top of the ASM subdomain settings that a profile left in
/// the PC of a KSP, when it left any.
///
/// \param ksp  linear solver that received a profile; not owned
/// \throws petsc::Error when a PETSc call fails
inline void apply_user_options_to_subdomains(KSP ksp)
{
    PC pc{nullptr};
    FALL_N_PETSC_CHECK(KSPGetPC(ksp, &pc));
    if (AsmSubdomainSettings* settings = asm_settings(pc); settings != nullptr) {
        settings->user_options = true;
    }
}

/// Applies the PETSc options database on top of what a profile wrote into a KSP.
///
/// KSPSetFromOptions reads the options with the prefix of the KSP into the KSP and its PC;
/// the ASM subdomain solvers that the next setup creates read theirs on top of the subdomain
/// settings of the profile (stage_asm_options, configure_asm_subdomains before PETSc 3.24).
///
/// \param ksp  linear solver that received a profile; not owned
/// \throws petsc::Error when a PETSc call fails
inline void apply_user_options(KSP ksp)
{
    apply_user_options_to_subdomains(ksp);
    FALL_N_PETSC_CHECK(KSPSetFromOptions(ksp));
}

/// Applies the PETSc options database on top of what a profile wrote into a SNES.
///
/// SNESSetFromOptions reads the options with the prefix of the SNES into the SNES and its
/// line search, and those with the prefix of its KSP into the KSP and its PC; the ASM
/// subdomain solvers read theirs as for apply_user_options(KSP).
///
/// \param snes  nonlinear solver that received a profile; not owned
/// \throws petsc::Error when a PETSc call fails
inline void apply_user_options(SNES snes)
{
    KSP ksp{nullptr};
    FALL_N_PETSC_CHECK(SNESGetKSP(snes, &ksp));
    apply_user_options_to_subdomains(ksp);
    FALL_N_PETSC_CHECK(SNESSetFromOptions(snes));
}

}  // namespace fall_n::solve::detail

namespace fall_n {

/// Writes the linear part of a profile into a KSP and its PC.
///
/// The options prefix of the KSP becomes the prefix of the profile (cleared when empty); the
/// rest is solve::detail::write_linear_solver_profile, which lists the order and writes the
/// ASM subdomain settings into the subdomain solvers. It does not set the operators and does
/// not read the options database; KSPSetFromOptions after it lets the options of the user win
/// over the profile.
///
/// \param ksp      linear solver to configure; not owned
/// \param profile  profile whose linear part is written
/// \throws petsc::Error when a PETSc call fails
inline void apply_linear_solver_profile(KSP ksp,
                                        const solve::Profile& profile)
{
    solve::detail::write_linear_solver_profile(ksp, profile, {});
}

/// Writes a whole profile into a SNES: method, tolerances, lags, linear solver, line search.
///
/// In order: SNESSetType with resolved_snes_type(); SNESSetTolerances with atol, rtol,
/// step_rtol, max_iter and max_evals; SNESSetDivergenceTolerance with dtol; the
/// preconditioner and Jacobian lags when not zero; the linear part on the KSP of the SNES
/// (solve::detail::write_linear_solver_profile), whose options prefix becomes the prefix of
/// the SNES followed by the prefix of the profile; and the line-search type when
/// resolved_line_search() is not empty. It does not read the options database: the values
/// written replace those that the options database gave the SNES before, and
/// solve::detail::apply_user_options after it lets the options of the user win over the
/// profile. Settings that this profile leaves alone (an empty line-search type, a zero lag,
/// the "leave" fields of the linear tuning) keep what an earlier profile or the options
/// database wrote into the same SNES.
///
/// \param snes     nonlinear solver to configure; not owned
/// \param profile  profile to write
/// \throws petsc::Error when a PETSc call fails
inline void apply_nonlinear_solve_profile(SNES snes,
                                          const solve::Profile& profile)
{
    const auto snes_type = profile.resolved_snes_type();
    const auto linesearch_type = profile.resolved_line_search();

    FALL_N_PETSC_CHECK(SNESSetType(snes, snes_type.c_str()));
    FALL_N_PETSC_CHECK(SNESSetTolerances(snes,
                                        profile.atol,
                                        profile.rtol,
                                        profile.step_rtol,
                                        profile.max_iter,
                                        profile.max_evals));
    FALL_N_PETSC_CHECK(
        SNESSetDivergenceTolerance(snes, profile.dtol));

    if (profile.linear_tuning.lag_pc != 0) {
        FALL_N_PETSC_CHECK(SNESSetLagPreconditioner(
            snes, profile.linear_tuning.lag_pc));
    }
    if (profile.linear_tuning.lag_jacobian != 0) {
        FALL_N_PETSC_CHECK(SNESSetLagJacobian(
            snes, profile.linear_tuning.lag_jacobian));
    }

    const char* snes_prefix{nullptr};
    FALL_N_PETSC_CHECK(SNESGetOptionsPrefix(snes, &snes_prefix));
    KSP ksp{nullptr};
    FALL_N_PETSC_CHECK(SNESGetKSP(snes, &ksp));
    solve::detail::write_linear_solver_profile(
        ksp, profile, snes_prefix != nullptr ? std::string_view{snes_prefix}
                                             : std::string_view{});

    if (!linesearch_type.empty()) {
        SNESLineSearch line_search{nullptr};
        FALL_N_PETSC_CHECK(SNESGetLineSearch(snes, &line_search));
        FALL_N_PETSC_CHECK(
            SNESLineSearchSetType(line_search, linesearch_type.c_str()));
    }
}

} // namespace fall_n
