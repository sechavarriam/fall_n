#pragma once

/// \file
/// Compile-time admissibility of an analysis route, alone and for an element family with a
/// kinematic formulation: solve::AnalysisRouteKind, solve::AnalysisRouteSupportLevel, the
/// declared scope of a route (solve::AnalysisRouteAuditScope) and of a family, formulation and
/// route triple (solve::FamilyFormulationAnalysisRouteAuditScope), their constexpr tables, and
/// the tag a solver carries to name its route (solve::AnalysisRouteTaggedSolver).

#include <algorithm>
#include <array>
#include <optional>
#include <string_view>
#include <type_traits>
#include <concepts>

#include "src/continuum/FormulationScopeAudit.hh"

namespace fall_n::solve {

// A kinematic formulation that is available for an element family does not make every analysis
// route equally mature with it: a formulation may be tested under incremental Newton and only
// declared for implicit dynamics or arc-length continuation. The scopes below state, per route
// and per family, formulation and route, what exists, what is tested and what is recommended.
// They are constexpr data, read by concepts, tests and the documentation, and no numerical
// kernel depends on them.

/// Analysis route: the solution procedure an analysis follows.
enum class AnalysisRouteKind {
    linear_static,                  ///< one linear solve K u = f (LinearAnalysis)
    /// Incremental Newton iteration on R(u) = 0 along a load or displacement control
    /// (NonlinearAnalysis).
    nonlinear_incremental_newton,
    /// Implicit time integration of the second-order equations of motion, inertia included
    /// (DynamicAnalysis).
    implicit_second_order_dynamics,
    arc_length_continuation         ///< arc-length continuation through limit points (ArcLength)
};

/// How far the library supports a route, from absent to the reference the others are compared
/// with. Only partial and above count toward normative support.
enum class AnalysisRouteSupportLevel {
    unavailable,         ///< no implementation
    interface_declared,  ///< the interface exists; its behavior is not established
    partial,             ///< it runs, with known gaps
    implemented,         ///< complete implementation
    reference_baseline   ///< the implementation the other routes are compared with
};

/// Empty type that names an analysis route at compile time; a solver exposes it as its member
/// type analysis_route_tag (see AnalysisRouteTaggedSolver).
/// \tparam Kind  the route named
template <AnalysisRouteKind Kind>
struct AnalysisRouteTag {
    static constexpr AnalysisRouteKind kind = Kind;  ///< the route named
};

/// Label of a route kind, the enumerator name; "unknown_analysis_route" for a value outside the
/// enumeration.
[[nodiscard]] constexpr std::string_view to_string(AnalysisRouteKind kind) noexcept {
    switch (kind) {
        case AnalysisRouteKind::linear_static:
            return "linear_static";
        case AnalysisRouteKind::nonlinear_incremental_newton:
            return "nonlinear_incremental_newton";
        case AnalysisRouteKind::implicit_second_order_dynamics:
            return "implicit_second_order_dynamics";
        case AnalysisRouteKind::arc_length_continuation:
            return "arc_length_continuation";
    }
    return "unknown_analysis_route";
}

/// Label of a support level, the enumerator name; "unknown_analysis_route_support_level" for a
/// value outside the enumeration.
[[nodiscard]] constexpr std::string_view to_string(AnalysisRouteSupportLevel level) noexcept {
    switch (level) {
        case AnalysisRouteSupportLevel::unavailable:
            return "unavailable";
        case AnalysisRouteSupportLevel::interface_declared:
            return "interface_declared";
        case AnalysisRouteSupportLevel::partial:
            return "partial";
        case AnalysisRouteSupportLevel::implemented:
            return "implemented";
        case AnalysisRouteSupportLevel::reference_baseline:
            return "reference_baseline";
    }
    return "unknown_analysis_route_support_level";
}

/// The four route kinds in declaration order; the rows and the table below follow it.
inline constexpr std::array<AnalysisRouteKind, 4> canonical_analysis_route_kinds{
    AnalysisRouteKind::linear_static,
    AnalysisRouteKind::nonlinear_incremental_newton,
    AnalysisRouteKind::implicit_second_order_dynamics,
    AnalysisRouteKind::arc_length_continuation
};

/// Declared scope of one analysis route, whatever the element family and formulation.
///
/// The members are listed in the order of aggregate initialization, which
/// canonical_analysis_route_audit_scope() relies on.
struct AnalysisRouteAuditScope {
    AnalysisRouteKind route_kind{AnalysisRouteKind::linear_static};  ///< route described
    /// How far the library supports the route.
    AnalysisRouteSupportLevel support_level{AnalysisRouteSupportLevel::unavailable};
    /// Evidence behind the route: none, interface only, regression tests, benchmark
    /// comparison or reference.
    kin::AuditEvidenceLevel evidence_level{kin::AuditEvidenceLevel::none};
    /// A solver runs the route, beyond an interface.
    bool has_runtime_path{false};
    /// The caller can advance one step at a time (Steppable).
    bool supports_manual_step_control{false};
    /// The state can be checkpointed and restored (Checkpointable).
    bool supports_checkpoint_restart{false};
    /// A StepDirector can pause or stop it after a step.
    bool supports_condition_directors{false};
    /// Trial states can be evaluated and discarded before a commit (TrialControllable).
    bool supports_trial_state_control{false};
    /// The increment size adapts (cutback and growth).
    bool supports_adaptive_increment_control{false};
    /// The route passes limit points of the equilibrium path.
    bool supports_limit_point_continuation{false};
    /// The route includes inertia.
    bool supports_inertial_terms{false};
    /// The library recommends the route to users choosing one.
    bool recommended_for_new_work{false};
    /// The route is a default reference for comparisons.
    bool default_reference_route{false};

    /// True when the evidence is regression_tested, validation_benchmarked or
    /// reference_baseline.
    [[nodiscard]] constexpr bool has_validation_evidence() const noexcept {
        return evidence_level == kin::AuditEvidenceLevel::regression_tested ||
               evidence_level == kin::AuditEvidenceLevel::validation_benchmarked ||
               evidence_level == kin::AuditEvidenceLevel::reference_baseline;
    }

    /// True when the library stands behind the route: it runs, has validation evidence and its
    /// support level is partial or above.
    [[nodiscard]] constexpr bool supports_normatively() const noexcept {
        return has_runtime_path &&
               has_validation_evidence() &&
               support_level != AnalysisRouteSupportLevel::unavailable &&
               support_level != AnalysisRouteSupportLevel::interface_declared;
    }

    /// True when the route is a default reference, recommended and normatively supported.
    [[nodiscard]] constexpr bool is_reference_route() const noexcept {
        return default_reference_route &&
               recommended_for_new_work &&
               supports_normatively();
    }

    /// True when a user of the route must be told its limits: it is not normatively supported
    /// or not recommended.
    [[nodiscard]] constexpr bool requires_scope_disclaimer() const noexcept {
        return !supports_normatively() || !recommended_for_new_work;
    }
};

/// Declared scope of one analysis route for one element family with one kinematic formulation.
///
/// The members mean what they mean in AnalysisRouteAuditScope, restricted to the pair; there is
/// no trial-state flag.
struct FamilyFormulationAnalysisRouteAuditScope {
    /// Element family of the triple.
    kin::ElementFamilyKind element_family{kin::ElementFamilyKind::continuum_solid_3d};
    /// Kinematic formulation of the triple.
    kin::FormulationKind formulation_kind{kin::FormulationKind::small_strain};
    AnalysisRouteKind route_kind{AnalysisRouteKind::linear_static};  ///< route of the triple
    /// How far the library supports the route for the pair.
    AnalysisRouteSupportLevel support_level{AnalysisRouteSupportLevel::unavailable};
    /// Evidence behind the route for the pair.
    kin::AuditEvidenceLevel evidence_level{kin::AuditEvidenceLevel::none};
    bool has_runtime_path{false};                     ///< a solver runs the route for the pair
    /// The family and formulation pair itself is normatively supported, as
    /// kin::canonical_family_formulation_audit_scope() declares it.
    bool family_formulation_normatively_supported{false};
    bool has_dedicated_route_regression_tests{false}; ///< tests exercise this route for the pair
    bool supports_checkpoint_restart{false};          ///< as in AnalysisRouteAuditScope
    bool supports_manual_step_control{false};         ///< as in AnalysisRouteAuditScope
    bool supports_condition_directors{false};         ///< as in AnalysisRouteAuditScope
    bool supports_adaptive_increment_control{false};  ///< as in AnalysisRouteAuditScope
    bool supports_limit_point_continuation{false};    ///< as in AnalysisRouteAuditScope
    bool supports_inertial_terms{false};              ///< as in AnalysisRouteAuditScope
    /// The library recommends the route for the pair.
    bool recommended_for_new_work{false};
    /// The route is the default reference for the pair.
    bool default_reference_route_for_scope{false};

    /// True when the evidence is regression_tested, validation_benchmarked or
    /// reference_baseline.
    [[nodiscard]] constexpr bool has_validation_evidence() const noexcept {
        return evidence_level == kin::AuditEvidenceLevel::regression_tested ||
               evidence_level == kin::AuditEvidenceLevel::validation_benchmarked ||
               evidence_level == kin::AuditEvidenceLevel::reference_baseline;
    }

    /// True when the library stands behind the triple: the route runs, the pair is normatively
    /// supported, there is validation evidence and the support level is partial or above.
    [[nodiscard]] constexpr bool supports_normatively() const noexcept {
        return has_runtime_path &&
               family_formulation_normatively_supported &&
               has_validation_evidence() &&
               support_level != AnalysisRouteSupportLevel::unavailable &&
               support_level != AnalysisRouteSupportLevel::interface_declared;
    }

    /// True when the route is the default reference for the pair, recommended and normatively
    /// supported.
    [[nodiscard]] constexpr bool is_reference_route_for_scope() const noexcept {
        return default_reference_route_for_scope &&
               recommended_for_new_work &&
               supports_normatively();
    }

    /// True when a user of the triple must be told its limits: it is not normatively supported
    /// or not recommended.
    [[nodiscard]] constexpr bool requires_scope_disclaimer() const noexcept {
        return !supports_normatively() || !recommended_for_new_work;
    }
};

/// Declared scope of an analysis route, the reference table of the library.
///
/// - linear_static: reference baseline with regression tests; no step control; recommended and
///   default reference.
/// - nonlinear_incremental_newton: reference baseline; manual steps, checkpoints, directors,
///   trial states and adaptive increments; no limit points or inertia; recommended and default
///   reference.
/// - implicit_second_order_dynamics: implemented with regression tests; manual steps,
///   checkpoints, directors and inertia; recommended and default reference.
/// - arc_length_continuation: partial, with interface-only evidence; manual steps, adaptive
///   increments and limit points; neither recommended nor a reference, so it requires a scope
///   disclaimer (ArcLength is experimental).
///
/// A value outside the enumeration gives a value-initialized scope (linear_static,
/// unavailable).
/// \param route_kind  route to describe
/// \return its declared scope
[[nodiscard]] constexpr AnalysisRouteAuditScope
canonical_analysis_route_audit_scope(AnalysisRouteKind route_kind) noexcept
{
    using kin::AuditEvidenceLevel;

    switch (route_kind) {
        case AnalysisRouteKind::linear_static:
            return {
                route_kind,
                AnalysisRouteSupportLevel::reference_baseline,
                kin::AuditEvidenceLevel::regression_tested,
                true,
                false,
                false,
                false,
                false,
                false,
                false,
                false,
                true,
                true
            };

        case AnalysisRouteKind::nonlinear_incremental_newton:
            return {
                route_kind,
                AnalysisRouteSupportLevel::reference_baseline,
                kin::AuditEvidenceLevel::reference_baseline,
                true,
                true,
                true,
                true,
                true,
                true,
                false,
                false,
                true,
                true
            };

        case AnalysisRouteKind::implicit_second_order_dynamics:
            return {
                route_kind,
                AnalysisRouteSupportLevel::implemented,
                kin::AuditEvidenceLevel::regression_tested,
                true,
                true,
                true,
                true,
                false,
                false,
                false,
                true,
                true,
                true
            };

        case AnalysisRouteKind::arc_length_continuation:
            return {
                route_kind,
                AnalysisRouteSupportLevel::partial,
                kin::AuditEvidenceLevel::interface_declared,
                true,
                true,
                false,
                false,
                false,
                true,
                true,
                false,
                false,
                false
            };
    }

    return {};
}

/// canonical_analysis_route_audit_scope(Route) as a compile-time constant.
/// \tparam Route  route to describe
template <AnalysisRouteKind Route>
inline constexpr AnalysisRouteAuditScope canonical_analysis_route_audit_scope_v =
    canonical_analysis_route_audit_scope(Route);

/// Declared scope of an analysis route for an element family with a kinematic formulation.
///
/// The table lists continuum_solid_3d with small_strain, total and updated, and beam_1d and
/// shell_2d with small_strain and corotational; every other pair, and every value outside the
/// enumerations, gives an unavailable scope without evidence. For the listed pairs the
/// arc-length route is at most partial with interface-only evidence, and only the small-strain
/// continuum has dedicated route tests beyond Newton. family_formulation_normatively_supported
/// comes from kin::canonical_family_formulation_audit_scope() for the pair.
/// \param family            element family
/// \param formulation_kind  kinematic formulation
/// \param route_kind        analysis route
/// \return the declared scope of the triple
[[nodiscard]] constexpr FamilyFormulationAnalysisRouteAuditScope
canonical_family_formulation_analysis_route_audit_scope(
    kin::ElementFamilyKind family,
    kin::FormulationKind formulation_kind,
    AnalysisRouteKind route_kind) noexcept
{
    using kin::AuditEvidenceLevel;
    using kin::ElementFamilyKind;
    using kin::FormulationKind;

    const auto family_formulation_scope =
        kin::canonical_family_formulation_audit_scope(family, formulation_kind);

    // Builds the scope of the triple from the route-specific fields, in the order of the
    //  parameters (not the order of the members).
    const auto make_scope =
        [family, formulation_kind, route_kind, family_formulation_scope](
            AnalysisRouteSupportLevel support_level,
            kin::AuditEvidenceLevel evidence_level,
            bool has_runtime_path,
            bool has_dedicated_route_regression_tests,
            bool supports_checkpoint_restart,
            bool supports_manual_step_control,
            bool supports_condition_directors,
            bool supports_adaptive_increment_control,
            bool supports_limit_point_continuation,
            bool supports_inertial_terms,
            bool recommended_for_new_work,
            bool default_reference_route_for_scope) constexpr
        {
            return FamilyFormulationAnalysisRouteAuditScope{
                .element_family = family,
                .formulation_kind = formulation_kind,
                .route_kind = route_kind,
                .support_level = support_level,
                .evidence_level = evidence_level,
                .has_runtime_path = has_runtime_path,
                .family_formulation_normatively_supported =
                    family_formulation_scope.supports_normatively(),
                .has_dedicated_route_regression_tests =
                    has_dedicated_route_regression_tests,
                .supports_checkpoint_restart = supports_checkpoint_restart,
                .supports_manual_step_control = supports_manual_step_control,
                .supports_condition_directors = supports_condition_directors,
                .supports_adaptive_increment_control =
                    supports_adaptive_increment_control,
                .supports_limit_point_continuation =
                    supports_limit_point_continuation,
                .supports_inertial_terms = supports_inertial_terms,
                .recommended_for_new_work = recommended_for_new_work,
                .default_reference_route_for_scope =
                    default_reference_route_for_scope
            };
        };

    switch (family) {
        case kin::ElementFamilyKind::continuum_solid_3d:
            switch (formulation_kind) {
                case kin::FormulationKind::small_strain:
                    switch (route_kind) {
                        case AnalysisRouteKind::linear_static:
                            return make_scope(
                                AnalysisRouteSupportLevel::reference_baseline,
                                kin::AuditEvidenceLevel::regression_tested,
                                true, true,
                                false, false, false, false, false, false,
                                true, true);
                        case AnalysisRouteKind::nonlinear_incremental_newton:
                            return make_scope(
                                AnalysisRouteSupportLevel::implemented,
                                kin::AuditEvidenceLevel::regression_tested,
                                true, true,
                                true, true, true, true, false, false,
                                true, true);
                        case AnalysisRouteKind::implicit_second_order_dynamics:
                            return make_scope(
                                AnalysisRouteSupportLevel::reference_baseline,
                                kin::AuditEvidenceLevel::regression_tested,
                                true, true,
                                true, true, true, false, false, true,
                                true, true);
                        case AnalysisRouteKind::arc_length_continuation:
                            return make_scope(
                                AnalysisRouteSupportLevel::partial,
                                kin::AuditEvidenceLevel::interface_declared,
                                true, false,
                                false, true, false, true, true, false,
                                false, false);
                    }
                    break;

                case kin::FormulationKind::total:
                    switch (route_kind) {
                        case AnalysisRouteKind::linear_static:
                            return make_scope(
                                AnalysisRouteSupportLevel::unavailable,
                                kin::AuditEvidenceLevel::none,
                                false, false,
                                false, false, false, false, false, false,
                                false, false);
                        case AnalysisRouteKind::nonlinear_incremental_newton:
                            return make_scope(
                                AnalysisRouteSupportLevel::reference_baseline,
                                kin::AuditEvidenceLevel::reference_baseline,
                                true, true,
                                true, true, true, true, false, false,
                                true, true);
                        case AnalysisRouteKind::implicit_second_order_dynamics:
                            return make_scope(
                                AnalysisRouteSupportLevel::interface_declared,
                                kin::AuditEvidenceLevel::interface_declared,
                                true, false,
                                true, true, true, false, false, true,
                                false, false);
                        case AnalysisRouteKind::arc_length_continuation:
                            return make_scope(
                                AnalysisRouteSupportLevel::partial,
                                kin::AuditEvidenceLevel::interface_declared,
                                true, false,
                                false, true, false, true, true, false,
                                false, false);
                    }
                    break;

                case kin::FormulationKind::updated:
                    switch (route_kind) {
                        case AnalysisRouteKind::linear_static:
                            return make_scope(
                                AnalysisRouteSupportLevel::unavailable,
                                kin::AuditEvidenceLevel::none,
                                false, false,
                                false, false, false, false, false, false,
                                false, false);
                        case AnalysisRouteKind::nonlinear_incremental_newton:
                            return make_scope(
                                AnalysisRouteSupportLevel::partial,
                                kin::AuditEvidenceLevel::regression_tested,
                                true, true,
                                true, true, true, true, false, false,
                                false, false);
                        case AnalysisRouteKind::implicit_second_order_dynamics:
                            return make_scope(
                                AnalysisRouteSupportLevel::interface_declared,
                                kin::AuditEvidenceLevel::interface_declared,
                                true, false,
                                true, true, true, false, false, true,
                                false, false);
                        case AnalysisRouteKind::arc_length_continuation:
                            return make_scope(
                                AnalysisRouteSupportLevel::partial,
                                kin::AuditEvidenceLevel::interface_declared,
                                true, false,
                                false, true, false, true, true, false,
                                false, false);
                    }
                    break;

                case kin::FormulationKind::corotational:
                    break;
            }
            break;

        case kin::ElementFamilyKind::beam_1d:
            switch (formulation_kind) {
                case kin::FormulationKind::small_strain:
                    switch (route_kind) {
                        case AnalysisRouteKind::linear_static:
                            return make_scope(
                                AnalysisRouteSupportLevel::implemented,
                                kin::AuditEvidenceLevel::regression_tested,
                                true, false,
                                false, false, false, false, false, false,
                                true, true);
                        case AnalysisRouteKind::nonlinear_incremental_newton:
                            return make_scope(
                                AnalysisRouteSupportLevel::implemented,
                                kin::AuditEvidenceLevel::regression_tested,
                                true, true,
                                true, true, true, true, false, false,
                                true, true);
                        case AnalysisRouteKind::implicit_second_order_dynamics:
                            return make_scope(
                                AnalysisRouteSupportLevel::interface_declared,
                                kin::AuditEvidenceLevel::interface_declared,
                                true, false,
                                true, true, true, false, false, true,
                                false, false);
                        case AnalysisRouteKind::arc_length_continuation:
                            return make_scope(
                                AnalysisRouteSupportLevel::interface_declared,
                                kin::AuditEvidenceLevel::interface_declared,
                                true, false,
                                false, true, false, true, true, false,
                                false, false);
                    }
                    break;

                case kin::FormulationKind::corotational:
                    switch (route_kind) {
                        case AnalysisRouteKind::linear_static:
                            return make_scope(
                                AnalysisRouteSupportLevel::unavailable,
                                kin::AuditEvidenceLevel::none,
                                false, false,
                                false, false, false, false, false, false,
                                false, false);
                        case AnalysisRouteKind::nonlinear_incremental_newton:
                            return make_scope(
                                AnalysisRouteSupportLevel::partial,
                                kin::AuditEvidenceLevel::interface_declared,
                                true, false,
                                true, true, true, true, false, false,
                                false, false);
                        case AnalysisRouteKind::implicit_second_order_dynamics:
                            return make_scope(
                                AnalysisRouteSupportLevel::interface_declared,
                                kin::AuditEvidenceLevel::interface_declared,
                                true, false,
                                true, true, true, false, false, true,
                                false, false);
                        case AnalysisRouteKind::arc_length_continuation:
                            return make_scope(
                                AnalysisRouteSupportLevel::interface_declared,
                                kin::AuditEvidenceLevel::interface_declared,
                                true, false,
                                false, true, false, true, true, false,
                                false, false);
                    }
                    break;

                case kin::FormulationKind::total:
                case kin::FormulationKind::updated:
                    break;
            }
            break;

        case kin::ElementFamilyKind::shell_2d:
            switch (formulation_kind) {
                case kin::FormulationKind::small_strain:
                    switch (route_kind) {
                        case AnalysisRouteKind::linear_static:
                            return make_scope(
                                AnalysisRouteSupportLevel::implemented,
                                kin::AuditEvidenceLevel::regression_tested,
                                true, false,
                                false, false, false, false, false, false,
                                true, true);
                        case AnalysisRouteKind::nonlinear_incremental_newton:
                            return make_scope(
                                AnalysisRouteSupportLevel::interface_declared,
                                kin::AuditEvidenceLevel::interface_declared,
                                true, false,
                                true, true, true, true, false, false,
                                false, false);
                        case AnalysisRouteKind::implicit_second_order_dynamics:
                            return make_scope(
                                AnalysisRouteSupportLevel::interface_declared,
                                kin::AuditEvidenceLevel::interface_declared,
                                true, false,
                                true, true, true, false, false, true,
                                false, false);
                        case AnalysisRouteKind::arc_length_continuation:
                            return make_scope(
                                AnalysisRouteSupportLevel::interface_declared,
                                kin::AuditEvidenceLevel::interface_declared,
                                true, false,
                                false, true, false, true, true, false,
                                false, false);
                    }
                    break;

                case kin::FormulationKind::corotational:
                    switch (route_kind) {
                        case AnalysisRouteKind::linear_static:
                            return make_scope(
                                AnalysisRouteSupportLevel::unavailable,
                                kin::AuditEvidenceLevel::none,
                                false, false,
                                false, false, false, false, false, false,
                                false, false);
                        case AnalysisRouteKind::nonlinear_incremental_newton:
                            return make_scope(
                                AnalysisRouteSupportLevel::partial,
                                kin::AuditEvidenceLevel::interface_declared,
                                true, false,
                                true, true, true, true, false, false,
                                false, false);
                        case AnalysisRouteKind::implicit_second_order_dynamics:
                            return make_scope(
                                AnalysisRouteSupportLevel::interface_declared,
                                kin::AuditEvidenceLevel::interface_declared,
                                true, false,
                                true, true, true, false, false, true,
                                false, false);
                        case AnalysisRouteKind::arc_length_continuation:
                            return make_scope(
                                AnalysisRouteSupportLevel::interface_declared,
                                kin::AuditEvidenceLevel::interface_declared,
                                true, false,
                                false, true, false, true, true, false,
                                false, false);
                    }
                    break;

                case kin::FormulationKind::total:
                case kin::FormulationKind::updated:
                    break;
            }
            break;
    }

    // Pairs absent from the table, and values outside the enumerations.
    return make_scope(
        AnalysisRouteSupportLevel::unavailable,
        kin::AuditEvidenceLevel::none,
        false, false,
        false, false, false, false, false, false,
        false, false);
}

/// canonical_family_formulation_analysis_route_audit_scope(Family, Formulation, Route) as a
/// compile-time constant.
/// \tparam Family       element family
/// \tparam Formulation  kinematic formulation
/// \tparam Route        analysis route
template <kin::ElementFamilyKind Family,
          kin::FormulationKind Formulation,
          AnalysisRouteKind Route>
inline constexpr FamilyFormulationAnalysisRouteAuditScope
    canonical_family_formulation_analysis_route_audit_scope_v =
        canonical_family_formulation_analysis_route_audit_scope(
            Family, Formulation, Route);

/// Scopes of the four routes for one family and formulation, in the order of
/// canonical_analysis_route_kinds.
/// \param family            element family
/// \param formulation_kind  kinematic formulation
[[nodiscard]] constexpr auto canonical_family_formulation_analysis_route_row(
    kin::ElementFamilyKind family,
    kin::FormulationKind formulation_kind) noexcept
    -> std::array<FamilyFormulationAnalysisRouteAuditScope, canonical_analysis_route_kinds.size()>
{
    std::array<FamilyFormulationAnalysisRouteAuditScope, canonical_analysis_route_kinds.size()> row{};
    for (std::size_t i = 0; i < canonical_analysis_route_kinds.size(); ++i) {
        row[i] = canonical_family_formulation_analysis_route_audit_scope(
            family, formulation_kind, canonical_analysis_route_kinds[i]);
    }
    return row;
}

/// Scopes of every family, formulation and route triple (3 × 4 × 4 = 48), family-major, then
/// formulation, then route, in the orders of kin::canonical_element_family_kinds,
/// kin::canonical_formulation_kinds and canonical_analysis_route_kinds.
[[nodiscard]] constexpr auto canonical_family_formulation_analysis_route_table() noexcept
    -> std::array<FamilyFormulationAnalysisRouteAuditScope,
                  kin::canonical_element_family_kinds.size() *
                  kin::canonical_formulation_kinds.size() *
                  canonical_analysis_route_kinds.size()>
{
    std::array<FamilyFormulationAnalysisRouteAuditScope,
               kin::canonical_element_family_kinds.size() *
               kin::canonical_formulation_kinds.size() *
               canonical_analysis_route_kinds.size()> table{};

    std::size_t cursor = 0;
    for (const auto family : kin::canonical_element_family_kinds) {
        for (const auto formulation_kind : kin::canonical_formulation_kinds) {
            for (const auto route_kind : canonical_analysis_route_kinds) {
                table[cursor++] =
                    canonical_family_formulation_analysis_route_audit_scope(
                        family, formulation_kind, route_kind);
            }
        }
    }
    return table;
}

/// Number of routes whose scope for the pair supports_normatively().
/// \param family            element family
/// \param formulation_kind  kinematic formulation
[[nodiscard]] constexpr std::size_t count_normatively_supported_analysis_routes(
    kin::ElementFamilyKind family,
    kin::FormulationKind formulation_kind) noexcept
{
    const auto row = canonical_family_formulation_analysis_route_row(family, formulation_kind);
    return std::ranges::count_if(
        row, [](const auto& scope) { return scope.supports_normatively(); });
}

/// Number of routes with a runtime path for the pair, normatively supported or not.
/// \param family            element family
/// \param formulation_kind  kinematic formulation
[[nodiscard]] constexpr std::size_t count_runtime_declared_analysis_routes(
    kin::ElementFamilyKind family,
    kin::FormulationKind formulation_kind) noexcept
{
    const auto row = canonical_family_formulation_analysis_route_row(family, formulation_kind);
    return std::ranges::count_if(
        row, [](const auto& scope) { return scope.has_runtime_path; });
}

/// A solver type, cv and reference qualifiers removed, that names its analysis route: it has the
/// member type analysis_route_tag and a static member analysis_route_kind convertible to
/// AnalysisRouteKind. The static member analysis_route_audit_scope that
/// solver_analysis_route_audit_scope_v reads is not required here.
/// \tparam SolverT  solver type
template <typename SolverT>
concept AnalysisRouteTaggedSolver =
    requires {
        typename std::remove_cvref_t<SolverT>::analysis_route_tag;
        { std::remove_cvref_t<SolverT>::analysis_route_kind } -> std::convertible_to<AnalysisRouteKind>;
    };

/// Analysis route of a tagged solver.
/// \tparam SolverT  solver type; models AnalysisRouteTaggedSolver
template <typename SolverT>
    requires AnalysisRouteTaggedSolver<SolverT>
inline constexpr AnalysisRouteKind solver_analysis_route_kind_v =
    std::remove_cvref_t<SolverT>::analysis_route_kind;

/// Declared scope that a tagged solver carries in its static member analysis_route_audit_scope.
/// \tparam SolverT  solver type; models AnalysisRouteTaggedSolver and has that member (the
///                  concept does not check it)
template <typename SolverT>
    requires AnalysisRouteTaggedSolver<SolverT>
inline constexpr AnalysisRouteAuditScope solver_analysis_route_audit_scope_v =
    std::remove_cvref_t<SolverT>::analysis_route_audit_scope;

}  // namespace fall_n::solve
