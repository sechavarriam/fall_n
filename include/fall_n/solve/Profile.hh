#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <petscsnes.h>
#include <petscversion.h>

#include "src/petsc/PetscRaii.hh"
#include <fall_n/util/Label.hh>

namespace fall_n::solve {

// Shared nonlinear-solver declaration surface for both static incremental
// analyses and PETSc-TS-driven dynamic solves.
//
// The enum is intentionally broader than the currently promoted baselines:
// methods that benchmark poorly today still belong here if they are real,
// audited extension routes. This keeps future integrations such as
// TAO/Levenberg-Marquardt-style damped least-squares solves on the same typed
// declaration seam instead of forcing driver-specific ad hoc switches.

enum class Method {
    newton,
    trust_region,
    dogleg,
    quasi_newton,
    ngmres,
    ncg,
    anderson,
    richardson
};

enum class LineSearch {
    none,
    basic,
    backtracking,
    l2,
    secant,
    ncg_linear,
    critical_point,
    error_oriented
};

}  // namespace fall_n::solve

namespace fall_n::solve::detail {

// Label of a PETSc ASM type. It is not an overload of to_string: PCASMType
// lives in the global namespace, so argument-dependent lookup cannot find it.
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

[[nodiscard]] constexpr std::string_view to_string(Method kind) noexcept
{
    return util::to_string(kind);
}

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

[[nodiscard]] constexpr std::string_view to_string(LineSearch kind) noexcept
{
    return util::to_string(kind);
}

}  // namespace fall_n::solve

namespace fall_n::solve::detail {

[[nodiscard]] constexpr const char*
snes_type(Method kind) noexcept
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

enum class Predictor {
    none,
    secant,
    adaptive_secant,
    tangent,
    secant_tangent
};

struct PredictorOptions {
    bool enabled{false};
    Predictor kind{Predictor::none};
    double max_scale{1.5};
    double max_relative_increment_norm{1.5};
    int hard_iter{12};
    bool skip_bisection{true};
    bool skip_cutback{true};
};

struct ResidualAcceptance {
    // Optional post-SNES acceptance seam for cases where PETSc exits with a
    // negative reason (typically line-search/trust-region safeguards) even
    // though the final nonlinear residual is already negligible for the
    // declared benchmark tolerances.
    //
    // This keeps the decision typed, auditable, and reusable across
    // validation slices instead of hiding it in ad hoc options-database
    // tweaks or benchmark-specific "if residual < ..." branches.
    double atol{0.0};
    double atol_factor{0.0};
    bool accept_diverged_line_search{false};
    bool accept_diverged_tr_delta{false};
    bool accept_diverged_dtol{false};
    bool accept_diverged_max_it{false};

    [[nodiscard]] bool is_enabled() const noexcept
    {
        return atol > 0.0 ||
               atol_factor > 0.0;
    }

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

struct Profile {
    std::string label{"newton_backtracking"};
    Method method{
        Method::newton};
    LineSearch line_search{
        LineSearch::backtracking};
    std::string snes_type{};
    std::string line_search_type{};
    double rtol{1.0e-8};
    double atol{1.0e-10};
    double step_rtol{1.0e-12};
    // PETSc stops with SNES_DIVERGED_DTOL when ||F_n|| grows above
    // divergence_tolerance * ||F_0||. Keeping this on the typed profile makes
    // tiny-load continuation audits reproducible instead of hiding them behind
    // ad hoc options-database tweaks.
    double dtol{PETSC_DETERMINE};
    int max_iter{100};
    int max_evals{PETSC_DEFAULT};
    std::string ksp_type{KSPPREONLY};
    std::string pc_type{PCLU};
    std::string factor_solver_type{};
    struct PetscLinearSolverTuning {
        // Factorization tuning is intentionally attached to the typed profile
        // rather than to PETSc's global options database.  Reusing symbolic
        // information is safe for fixed finite-element sparsity patterns; it
        // does not reuse stale numeric factors when the tangent values change.
        double rtol{PETSC_DETERMINE};
        double atol{PETSC_DETERMINE};
        double dtol{PETSC_DETERMINE};
        int max_iter{PETSC_DETERMINE};
        std::string ordering{};
        int levels{-1};
        bool reuse_ordering{false};
        bool reuse_fill{false};
        // ASM is the first scalable preconditioner family we expose for the
        // enriched local-model branch because it does not require symmetry or
        // a uniform nodal block layout.  The physical field split will add
        // explicit index sets later; ASM gives an auditable general-AIJ bridge.
        int overlap{-1};
        bool pc_asm_type_enabled{false};
        PCASMType asm_type{PC_ASM_RESTRICT};
        // PETSc configures ASM subdomain KSPs lazily during PC setup.  We keep
        // their options namespaced by a profile prefix so global application
        // options are not required and unrelated solvers do not inherit them.
        std::string prefix{};
        std::string pc_sub_ksp_type{};
        std::string pc_sub_pc_type{};
        std::string pc_sub_factor_solver_type{};
        bool reuse_pc{false};
        // Zero means "leave PETSc's default". PETSc documents positive values
        // as rebuild periods and negative values as special one-shot modes.
        int lag_pc{0};
        int lag_jacobian{0};
    } linear_tuning{};
    ResidualAcceptance acceptance{};

    [[nodiscard]] std::string resolved_snes_type() const
    {
        if (!snes_type.empty()) {
            return snes_type;
        }
        return std::string{detail::snes_type(method)};
    }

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

struct Acceptance {
    bool accepted{false};
    bool by_residual{false};
    double residual_limit{0.0};
};

}  // namespace fall_n::solve

namespace fall_n {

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

[[nodiscard]] inline solve::Profile make_newton_backtracking_profile(
    std::string label = "newton_backtracking")
{
    return solve::Profile{
        .label = std::move(label),
        .method = solve::Method::newton,
        .line_search = solve::LineSearch::backtracking,
    };
}

[[nodiscard]] inline solve::Profile make_newton_basic_profile(
    std::string label = "newton_basic")
{
    return solve::Profile{
        .label = std::move(label),
        .method = solve::Method::newton,
        .line_search = solve::LineSearch::basic,
    };
}

[[nodiscard]] inline solve::Profile make_newton_l2_profile(
    std::string label = "newton_l2")
{
    return solve::Profile{
        .label = std::move(label),
        .method = solve::Method::newton,
        .line_search = solve::LineSearch::l2,
    };
}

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

[[nodiscard]] inline solve::Profile make_newton_trust_region_profile(
    std::string label = "newton_trust_region")
{
    return solve::Profile{
        .label = std::move(label),
        .method = solve::Method::trust_region,
        .line_search = solve::LineSearch::none,
    };
}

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

[[nodiscard]] inline solve::Profile
make_nonlinear_gmres_profile(std::string label = "nonlinear_gmres")
{
    return solve::Profile{
        .label = std::move(label),
        .method = solve::Method::ngmres,
        .line_search = solve::LineSearch::secant,
    };
}

[[nodiscard]] inline solve::Profile make_quasi_newton_profile(
    std::string label = "quasi_newton")
{
    return solve::Profile{
        .label = std::move(label),
        .method = solve::Method::quasi_newton,
        .line_search = solve::LineSearch::critical_point,
    };
}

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

[[nodiscard]] inline solve::Profile make_anderson_profile(
    std::string label = "anderson_acceleration")
{
    return solve::Profile{
        .label = std::move(label),
        .method = solve::Method::anderson,
        .line_search = solve::LineSearch::basic,
    };
}

[[nodiscard]] inline solve::Profile make_nonlinear_richardson_profile(
    std::string label = "nonlinear_richardson")
{
    return solve::Profile{
        .label = std::move(label),
        .method = solve::Method::richardson,
        .line_search = solve::LineSearch::backtracking,
    };
}

inline const std::vector<solve::Profile>&
canonical_default_nonlinear_solve_profiles()
{
    static const std::vector<solve::Profile> defaults{
        make_newton_backtracking_profile()};
    return defaults;
}

}  // namespace fall_n

namespace fall_n::solve::detail {

inline const std::vector<Profile>&
active_profiles(
    const std::vector<Profile>& profiles)
{
    return profiles.empty() ? canonical_default_nonlinear_solve_profiles()
                            : profiles;
}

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

namespace fall_n {

inline void apply_nonlinear_solve_profile(SNES snes,
                                          const solve::Profile& profile);

inline void apply_linear_solver_profile(KSP ksp,
                                        const solve::Profile& profile)
{
    FALL_N_PETSC_CHECK(KSPSetOptionsPrefix(
        ksp,
        profile.linear_tuning.prefix.empty()
            ? nullptr
            : profile.linear_tuning.prefix.c_str()));
    FALL_N_PETSC_CHECK(KSPSetType(ksp, profile.ksp_type.c_str()));
    FALL_N_PETSC_CHECK(KSPSetTolerances(
        ksp,
        profile.linear_tuning.rtol,
        profile.linear_tuning.atol,
        profile.linear_tuning.dtol,
        profile.linear_tuning.max_iter));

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
        const auto& tuning = profile.linear_tuning;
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
        const auto& tuning = profile.linear_tuning;
        if (tuning.overlap >= 0) {
            FALL_N_PETSC_CHECK(
                PCASMSetOverlap(pc, tuning.overlap));
        }
        if (tuning.pc_asm_type_enabled) {
            FALL_N_PETSC_CHECK(PCASMSetType(pc, tuning.asm_type));
        }
        const auto option_name = [&](std::string_view suffix) {
            return std::string{"-"} + tuning.prefix +
                   std::string{suffix};
        };
        if (!tuning.pc_sub_ksp_type.empty()) {
            const auto name = option_name("sub_ksp_type");
            FALL_N_PETSC_CHECK(PetscOptionsSetValue(
                nullptr, name.c_str(), tuning.pc_sub_ksp_type.c_str()));
        }
        if (!tuning.pc_sub_pc_type.empty()) {
            const auto name = option_name("sub_pc_type");
            FALL_N_PETSC_CHECK(PetscOptionsSetValue(
                nullptr, name.c_str(), tuning.pc_sub_pc_type.c_str()));
        }
        if (!tuning.pc_sub_factor_solver_type.empty()) {
            const auto name = option_name("sub_pc_factor_mat_solver_type");
            FALL_N_PETSC_CHECK(PetscOptionsSetValue(
                nullptr,
                name.c_str(),
                tuning.pc_sub_factor_solver_type.c_str()));
        }
        if (!tuning.pc_sub_ksp_type.empty() ||
            !tuning.pc_sub_pc_type.empty() ||
            !tuning.pc_sub_factor_solver_type.empty())
        {
            FALL_N_PETSC_CHECK(KSPSetFromOptions(ksp));
        }
    }

    if (profile.linear_tuning.reuse_pc) {
        FALL_N_PETSC_CHECK(KSPSetReusePreconditioner(ksp, PETSC_TRUE));
    }
}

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

    KSP ksp{nullptr};
    FALL_N_PETSC_CHECK(SNESGetKSP(snes, &ksp));
    apply_linear_solver_profile(ksp, profile);

    if (!linesearch_type.empty()) {
        SNESLineSearch line_search{nullptr};
        FALL_N_PETSC_CHECK(SNESGetLineSearch(snes, &line_search));
        FALL_N_PETSC_CHECK(
            SNESLineSearchSetType(line_search, linesearch_type.c_str()));
    }
}

} // namespace fall_n
