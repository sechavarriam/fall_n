#ifndef FALL_N_CONTINUUM_SEMANTICS_HH
#define FALL_N_CONTINUUM_SEMANTICS_HH

/// \file
/// Strain and stress measures of continuum mechanics and their work-conjugate pairing: the enums
/// kin::StrainMeasure (ε, E, e), kin::StressMeasure (σ, S) and kin::FormulationKind with their
/// labels, kin::are_work_conjugate and kin::ConjugateMeasureSemantics [BonetWood2008]
/// [Holzapfel2000]. Also declares descriptive types for configurations, placements, the
/// virtual-work statement and the declared status of each formulation, which kin::Measures and
/// KinematicFormulationTraits carry [MarsdenHughes1994_MathematicalFoundationsOfElasticity].

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <string_view>

#include <fall_n/math/Tensor2.hh>
#include <fall_n/util/Label.hh>

namespace fall_n::kin {

/// Strain measure that a formulation hands to the constitutive law [BonetWood2008].
///
/// With F = ∂x/∂X, C = FᵀF and b = FFᵀ, the three measures agree to first order in the
/// displacement gradient and differ in the configuration they refer to. E and e are related by
/// e = F⁻ᵀ E F⁻¹.
enum class StrainMeasure {
    /// Small strain ε = ½(∇u + ∇uᵀ) of the geometrically linear theory [-]. The corotational
    /// formulation also uses this label for its corotated strain ê = sym(RᵀF) − I.
    infinitesimal,
    /// Green–Lagrange strain E = ½(C − I), referred to the reference configuration [-].
    green_lagrange,
    /// Almansi strain e = ½(I − b⁻¹), referred to the current configuration [-].
    almansi
};

/// Stress measure that a constitutive law returns, the work conjugate of the strain it reads.
///
/// Work-conjugate pairs and the internal virtual work each one gives [BonetWood2008]
/// [Holzapfel2000], with u the displacement and δu its variation:
///
///  - (E, S): δW = ∫_Ω₀ S : δE dV, on the reference configuration Ω₀.
///  - (F, P): δW = ∫_Ω₀ P : δF dV, with the first Piola–Kirchhoff stress P = F S.
///  - (e, σ): δW = ∫_Ω σ : δd dv, on the current configuration Ω, with dv = det F dV and
///    δd = sym(∂δu/∂x) = F⁻ᵀ δE F⁻¹, so that σ : δd dv = S : δE dV. Per unit reference volume
///    the conjugate of δd is the Kirchhoff stress τ = (det F) σ.
///  - (ε, σ): δW = ∫_Ω₀ σ : δε dV, geometrically linear, with Ω and Ω₀ equal to first order.
///
/// The enumeration names only the stresses a law of the library returns. P and τ are not
/// enumerators; math::first_piola and math::kirchhoff_stress convert S into them.
enum class StressMeasure {
    /// Cauchy stress σ, force per unit current area, symmetric [F/L²].
    cauchy,
    /// Second Piola–Kirchhoff stress S = (det F) F⁻¹ σ F⁻ᵀ, referred to the reference
    /// configuration, symmetric [F/L²].
    second_piola
};

/// Configuration of the body to which a point, a measure or an integral refers.
enum class ConfigurationKind {
    material_body,  ///< the body as a set of material points, before any placement
    reference,      ///< reference configuration Ω₀, coordinates X
    current,        ///< current configuration Ω, coordinates x
    corotated       ///< frame rotated by the rotation R of F = RU
};

/// Description in which a formulation states its kinematics.
enum class KinematicDescriptionKind {
    linearized,  ///< geometrically linear, small strain ε
    material,    ///< material (Lagrangian) description in X
    spatial,     ///< spatial (Eulerian) description in x
    corotated    ///< small strain in a frame that rotates with the material point
};

/// Kinematic formulation of a continuum element, one per policy [Belytschko2014_NonlinearFEM].
enum class FormulationKind {
    /// Geometrically linear, pair (ε, σ) integrated over Ω₀, kin::SmallStrain.
    small_strain,
    /// Total Lagrangian, pair (E, S) integrated over Ω₀, kin::TotalLagrangian.
    total,
    /// Updated Lagrangian, pair (e, σ) integrated over Ω with dv = det F dV,
    /// kin::UpdatedLagrangian.
    updated,
    /// Corotational, the corotated strain ê with the rotated Cauchy stress and a tangent that
    /// keeps R fixed, kin::detail::Corotational. Experimental.
    corotational
};

/// Implementation status that the library declares for a formulation.
enum class FormulationMaturity {
    implemented,  ///< implemented in full
    partial,      ///< runs, with parts unverified
    placeholder,  ///< declared, without a working path
    proposed      ///< planned only
};

/// Volume element of the internal virtual work of a formulation.
enum class VolumeMeasureKind {
    reference,  ///< dV of the reference configuration Ω₀
    current,    ///< dv = det F dV of the current configuration Ω
    corotated   ///< volume of the corotated frame, which the element integrates as dV
};

/// Relation of a formulation's internal virtual work to the exact virtual work of its pair.
enum class VirtualWorkCompatibilityKind {
    exact,                  ///< the exact virtual work of a work-conjugate pair
    linearized_equivalent,  ///< its geometrically linear limit
    unaudited_placeholder   ///< not verified against the exact virtual work
};

/// Strongest evidence the library holds for a formulation, in increasing order.
enum class AuditEvidenceLevel {
    none,                    ///< no evidence
    interface_declared,      ///< only the interface exists
    regression_tested,       ///< dedicated regression tests
    validation_benchmarked,  ///< compared with benchmark results
    reference_baseline       ///< the formulation the others are compared with
};

/// Empty type that names the configuration Kind at compile time.
///
/// \tparam Kind  the configuration named
template <ConfigurationKind Kind>
struct ConfigurationTag {
    /// The configuration named, Kind.
    static constexpr ConfigurationKind kind = Kind;
};

/// Tag of the body as a set of material points.
using MaterialBodyTag = ConfigurationTag<ConfigurationKind::material_body>;
/// Tag of the reference configuration Ω₀.
using ReferenceConfigurationTag = ConfigurationTag<ConfigurationKind::reference>;
/// Tag of the current configuration Ω.
using CurrentConfigurationTag = ConfigurationTag<ConfigurationKind::current>;
/// Tag of the corotated frame.
using CorotatedConfigurationTag = ConfigurationTag<ConfigurationKind::corotated>;

/// Point of ℝ^dim tagged with the configuration its coordinates belong to.
///
/// \tparam dim   spatial dimension, 1 ≤ dim ≤ 3 (models math::Embeddable)
/// \tparam Kind  configuration of the coordinates
template <std::size_t dim, ConfigurationKind Kind>
    requires fall_n::math::Embeddable<dim>
struct ConfigurationPoint {
    /// Spatial dimension dim.
    static constexpr std::size_t dimension = dim;
    /// Configuration of the coordinates, Kind.
    static constexpr ConfigurationKind configuration_kind = Kind;

    /// Coordinates of the point [L].
    std::array<double, dim> coordinates{};

    /// Point at the origin.
    constexpr ConfigurationPoint() = default;

    /// Point with the given coordinates [L].
    constexpr explicit ConfigurationPoint(const std::array<double, dim>& values) noexcept
        : coordinates{values} {}

    /// Point from dim coordinates [L], each converted to double.
    ///
    /// \tparam Args  dim types convertible to double
    template <std::convertible_to<double>... Args>
        requires (sizeof...(Args) == dim)
    constexpr explicit ConfigurationPoint(Args... args) noexcept
        : coordinates{static_cast<double>(args)...} {}

    /// Coordinate i [L]. \pre i < dim (not checked)
    [[nodiscard]] constexpr double coord(std::size_t i) const noexcept {
        return coordinates[i];
    }

    /// All coordinates [L].
    [[nodiscard]] constexpr const std::array<double, dim>& coord() const noexcept {
        return coordinates;
    }
};

/// Material point of the body, before any placement.
template <std::size_t dim>
using BodyPoint = ConfigurationPoint<dim, ConfigurationKind::material_body>;

/// Point X of the reference configuration Ω₀.
template <std::size_t dim>
using ReferencePoint = ConfigurationPoint<dim, ConfigurationKind::reference>;

/// Point x of the current configuration Ω.
template <std::size_t dim>
using CurrentPoint = ConfigurationPoint<dim, ConfigurationKind::current>;

/// Point of the corotated frame.
template <std::size_t dim>
using CorotatedPoint = ConfigurationPoint<dim, ConfigurationKind::corotated>;

/// Local data of a map between two configurations at one point: the point, its image, the
/// gradient of the map and its determinant.
///
/// \tparam dim   spatial dimension, 1 ≤ dim ≤ 3 (models math::Embeddable)
/// \tparam From  configuration of the domain point
/// \tparam To    configuration of the image point
template <std::size_t dim, ConfigurationKind From, ConfigurationKind To>
    requires fall_n::math::Embeddable<dim>
struct PlacementMap {
    /// Type of the domain point.
    using DomainPointT = ConfigurationPoint<dim, From>;
    /// Type of the image point.
    using ImagePointT = ConfigurationPoint<dim, To>;

    /// Spatial dimension dim.
    static constexpr std::size_t dimension = dim;
    /// Configuration of the domain, From.
    static constexpr ConfigurationKind from_configuration = From;
    /// Configuration of the image, To.
    static constexpr ConfigurationKind to_configuration = To;

    /// Point at which the map is evaluated.
    DomainPointT domain_point{};
    /// Image of domain_point.
    ImagePointT image_point{};
    /// Gradient of the map at domain_point [-].
    fall_n::math::Tensor2<dim> gradient = fall_n::math::Tensor2<dim>::identity();
    /// Determinant of gradient [-].
    double jacobian{1.0};

    /// Identity map at the origin.
    constexpr PlacementMap() = default;

    /// Map with the given point, image and gradient. jacobian is computed as det gradient.
    constexpr PlacementMap(
        const DomainPointT& from_point,
        const ImagePointT& to_point,
        const fall_n::math::Tensor2<dim>& map_gradient) noexcept
        : domain_point{from_point},
          image_point{to_point},
          gradient{map_gradient},
          jacobian{map_gradient.determinant()} {}

    /// Whether |jacobian| > tolerance, so that the map is locally invertible.
    [[nodiscard]] bool is_locally_invertible(double tolerance = 0.0) const noexcept {
        return std::abs(jacobian) > tolerance;
    }

    /// Whether jacobian > tolerance, so that the map preserves orientation.
    [[nodiscard]] bool is_orientation_preserving(double tolerance = 0.0) const noexcept {
        return jacobian > tolerance;
    }
};

/// Placement of the body in the reference configuration.
template <std::size_t dim>
using ReferencePlacement = PlacementMap<dim, ConfigurationKind::material_body, ConfigurationKind::reference>;

/// Placement of the body in the current configuration.
template <std::size_t dim>
using CurrentPlacement = PlacementMap<dim, ConfigurationKind::material_body, ConfigurationKind::current>;

/// Placement of the body in the corotated frame.
template <std::size_t dim>
using CorotatedPlacement = PlacementMap<dim, ConfigurationKind::material_body, ConfigurationKind::corotated>;

/// State of one material point at a time t: its body, reference and current points, F and det F.
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3 (models math::Embeddable)
template <std::size_t dim>
    requires fall_n::math::Embeddable<dim>
struct MotionSnapshot {
    /// Spatial dimension dim.
    static constexpr std::size_t dimension = dim;

    /// Time t of the snapshot [T].
    double time{0.0};
    /// Material point.
    BodyPoint<dim> body_point{};
    /// Its position X in the reference configuration [L].
    ReferencePoint<dim> reference_point{};
    /// Its position x in the current configuration [L].
    CurrentPoint<dim> current_point{};
    /// Deformation gradient F = ∂x/∂X [-].
    fall_n::math::Tensor2<dim> deformation_gradient = fall_n::math::Tensor2<dim>::identity();
    /// det F [-], set by the caller and not computed from deformation_gradient.
    double jacobian{1.0};

    /// Whether |jacobian| > tolerance, so that the motion is locally invertible.
    [[nodiscard]] bool is_locally_invertible(double tolerance = 0.0) const noexcept {
        return std::abs(jacobian) > tolerance;
    }

    /// Whether jacobian > tolerance, so that the motion preserves orientation.
    [[nodiscard]] bool is_orientation_preserving(double tolerance = 0.0) const noexcept {
        return jacobian > tolerance;
    }
};

/// Label table of StrainMeasure, found by argument-dependent lookup.
///
/// \return  the rows infinitesimal "infinitesimal", green_lagrange "green_lagrange" and
///          almansi "almansi", in enumerator order
[[nodiscard]] constexpr std::array<fall_n::util::Label<StrainMeasure>, 3> labels(StrainMeasure) noexcept
{
    using enum StrainMeasure;
    return {{{infinitesimal, "infinitesimal"},
             {green_lagrange, "green_lagrange"},
             {almansi, "almansi"}}};
}
static_assert(fall_n::util::is_complete(labels(StrainMeasure{})));

/// Label table of StressMeasure, found by argument-dependent lookup.
///
/// \return  the rows cauchy "cauchy" and second_piola "second_piola_kirchhoff", in enumerator
///          order
[[nodiscard]] constexpr std::array<fall_n::util::Label<StressMeasure>, 2> labels(StressMeasure) noexcept
{
    using enum StressMeasure;
    return {{{cauchy, "cauchy"},
             {second_piola, "second_piola_kirchhoff"}}};
}
static_assert(fall_n::util::is_complete(labels(StressMeasure{})));

/// Text of a ConfigurationKind, "unknown_configuration" for a value outside the enumeration.
[[nodiscard]] constexpr std::string_view to_string(ConfigurationKind kind) noexcept {
    switch (kind) {
        case ConfigurationKind::material_body:  return "material_body";
        case ConfigurationKind::reference:      return "reference";
        case ConfigurationKind::current:        return "current";
        case ConfigurationKind::corotated:      return "corotated";
    }
    return "unknown_configuration";
}

/// Text of a KinematicDescriptionKind, "unknown_description" for a value outside the enumeration.
[[nodiscard]] constexpr std::string_view to_string(KinematicDescriptionKind kind) noexcept {
    switch (kind) {
        case KinematicDescriptionKind::linearized:  return "linearized";
        case KinematicDescriptionKind::material:    return "material";
        case KinematicDescriptionKind::spatial:     return "spatial";
        case KinematicDescriptionKind::corotated:   return "corotated";
    }
    return "unknown_description";
}

/// Label table of FormulationKind, found by argument-dependent lookup.
///
/// \return  the rows small_strain "small_strain", total "total_lagrangian", updated
///          "updated_lagrangian" and corotational "corotational", in enumerator order
[[nodiscard]] constexpr std::array<fall_n::util::Label<FormulationKind>, 4> labels(FormulationKind) noexcept
{
    using enum FormulationKind;
    return {{{small_strain, "small_strain"},
             {total, "total_lagrangian"},
             {updated, "updated_lagrangian"},
             {corotational, "corotational"}}};
}
static_assert(fall_n::util::is_complete(labels(FormulationKind{})));

/// Text of a FormulationKind from its label table, "unknown" for a value outside the table.
[[nodiscard]] constexpr std::string_view to_string(FormulationKind kind) noexcept
{
    return fall_n::util::to_string(kind);
}

/// Text of a FormulationMaturity, "unknown_maturity" for a value outside the enumeration.
[[nodiscard]] constexpr std::string_view to_string(FormulationMaturity maturity) noexcept {
    switch (maturity) {
        case FormulationMaturity::implemented:  return "implemented";
        case FormulationMaturity::partial:      return "partial";
        case FormulationMaturity::placeholder:  return "placeholder";
        case FormulationMaturity::proposed:     return "proposed";
    }
    return "unknown_maturity";
}

/// Text of a VolumeMeasureKind, "unknown_volume_measure" for a value outside the enumeration.
[[nodiscard]] constexpr std::string_view to_string(VolumeMeasureKind kind) noexcept {
    switch (kind) {
        case VolumeMeasureKind::reference:  return "reference";
        case VolumeMeasureKind::current:    return "current";
        case VolumeMeasureKind::corotated:  return "corotated";
    }
    return "unknown_volume_measure";
}

/// Text of a VirtualWorkCompatibilityKind, "unknown_virtual_work_compatibility" for a value
/// outside the enumeration.
[[nodiscard]] constexpr std::string_view to_string(VirtualWorkCompatibilityKind kind) noexcept {
    switch (kind) {
        case VirtualWorkCompatibilityKind::exact:                  return "exact";
        case VirtualWorkCompatibilityKind::linearized_equivalent:  return "linearized_equivalent";
        case VirtualWorkCompatibilityKind::unaudited_placeholder:  return "unaudited_placeholder";
    }
    return "unknown_virtual_work_compatibility";
}

/// Text of an AuditEvidenceLevel, "unknown_audit_evidence" for a value outside the enumeration.
[[nodiscard]] constexpr std::string_view to_string(AuditEvidenceLevel level) noexcept {
    switch (level) {
        case AuditEvidenceLevel::none:                   return "none";
        case AuditEvidenceLevel::interface_declared:     return "interface_declared";
        case AuditEvidenceLevel::regression_tested:      return "regression_tested";
        case AuditEvidenceLevel::validation_benchmarked: return "validation_benchmarked";
        case AuditEvidenceLevel::reference_baseline:     return "reference_baseline";
    }
    return "unknown_audit_evidence";
}

/// Whether a strain measure and a stress measure form a work-conjugate pair [BonetWood2008].
///
/// True for (ε, σ), (E, S) and (e, σ), false for every other combination, such as (E, σ) or
/// (e, S). The pairs and their virtual work are listed at StressMeasure. (E, S) is exact on the
/// reference configuration. (e, σ) is exact on the current configuration in the sense
/// σ : δd dv = S : δE dV, where δd = F⁻ᵀ δE F⁻¹ is the push-forward of δE and not the plain
/// variation of e. (ε, σ) is conjugate in the geometrically linear theory only.
///
/// \param strain_measure  strain measure of the pair
/// \param stress_measure  stress measure of the pair
/// \return                true when the two measures are work-conjugate
[[nodiscard]] constexpr bool are_work_conjugate(
    StrainMeasure strain_measure,
    StressMeasure stress_measure) noexcept
{
    return (strain_measure == StrainMeasure::infinitesimal &&
            stress_measure == StressMeasure::cauchy) ||
           (strain_measure == StrainMeasure::green_lagrange &&
            stress_measure == StressMeasure::second_piola) ||
           (strain_measure == StrainMeasure::almansi &&
            stress_measure == StressMeasure::cauchy);
}

/// A strain measure, a stress measure and the configurations on which each one is defined.
///
/// The default is the small-strain pair (ε, σ), with ε on the reference and σ on the current
/// configuration, two configurations that coincide to first order in the geometrically linear
/// theory.
struct ConjugateMeasureSemantics {
    /// Strain measure of the pair.
    StrainMeasure strain_measure{StrainMeasure::infinitesimal};
    /// Stress measure of the pair.
    StressMeasure stress_measure{StressMeasure::cauchy};
    /// Configuration on which the strain measure is defined.
    ConfigurationKind strain_configuration{ConfigurationKind::reference};
    /// Configuration on which the stress measure is defined.
    ConfigurationKind stress_configuration{ConfigurationKind::current};

    /// Whether the two measures are work-conjugate, are_work_conjugate(strain_measure,
    /// stress_measure). The configurations are not compared, so the corotational pair (ε, σ)
    /// in the corotated frame also gives true.
    [[nodiscard]] constexpr bool is_work_conjugate() const noexcept {
        return are_work_conjugate(strain_measure, stress_measure);
    }
};

/// Virtual-work statement of a formulation: its pair, the configuration and volume element of
/// the integral, and how it relates to the exact virtual work of the pair.
///
/// The default is the small-strain statement: (ε, σ) integrated over Ω₀ with dV as the
/// geometrically linear limit of the exact virtual work.
struct VirtualWorkSemantics {
    /// Formulation the statement belongs to.
    FormulationKind formulation_kind{FormulationKind::small_strain};
    /// Strain and stress measures of the internal virtual work and their configurations.
    ConjugateMeasureSemantics conjugate_pair{};
    /// Configuration over which the internal virtual work is integrated.
    ConfigurationKind integration_configuration{ConfigurationKind::reference};
    /// Volume element of the integral.
    VolumeMeasureKind volume_measure{VolumeMeasureKind::reference};
    /// Relation of the statement to the exact virtual work of the pair.
    VirtualWorkCompatibilityKind compatibility{VirtualWorkCompatibilityKind::linearized_equivalent};
    /// True when the library declares the pair verified for the formulation.
    bool pair_is_normatively_audited{true};

    /// Whether the pair is work-conjugate (see ConjugateMeasureSemantics::is_work_conjugate).
    [[nodiscard]] constexpr bool has_work_conjugate_pair() const noexcept {
        return conjugate_pair.is_work_conjugate();
    }

    /// Whether the statement is the exact virtual work of a work-conjugate pair. True for the
    /// total and updated Lagrangian statements.
    [[nodiscard]] constexpr bool is_exact() const noexcept {
        return compatibility == VirtualWorkCompatibilityKind::exact &&
               has_work_conjugate_pair();
    }

    /// Whether the statement is declared verified: the pair is declared verified, the
    /// compatibility is not unaudited_placeholder and the pair is work-conjugate. False for the
    /// corotational statement only.
    [[nodiscard]] constexpr bool is_normatively_acceptable() const noexcept {
        return pair_is_normatively_audited &&
               compatibility != VirtualWorkCompatibilityKind::unaudited_placeholder &&
               has_work_conjugate_pair();
    }
};

/// Declared scope, status and evidence of a formulation for the 3D continuum element.
struct FormulationAuditScope {
    FormulationKind formulation_kind{FormulationKind::small_strain};  ///< formulation described
    FormulationMaturity maturity{FormulationMaturity::proposed};      ///< implementation status
    VirtualWorkSemantics virtual_work{};                              ///< virtual-work statement
    AuditEvidenceLevel evidence_level{AuditEvidenceLevel::none};      ///< strongest evidence held
    bool has_continuum_3d_path{false};       ///< the 3D continuum element can use it
    bool supports_finite_kinematics{false};  ///< it represents finite strains or rotations
    bool validated_for_continuum_3d{false};  ///< declared validated in the 3D continuum element
    bool default_reference_path{false};      ///< the default finite-kinematics formulation
    /// Recommended for models that need finite kinematics.
    bool recommended_for_new_finite_kinematics_work{false};
    bool has_dedicated_regression_tests{false};  ///< regression tests of its own exist

    /// Whether the 3D continuum element can run it: it has a path and its maturity is
    /// implemented or partial.
    [[nodiscard]] constexpr bool has_runtime_path() const noexcept {
        return has_continuum_3d_path &&
               maturity != FormulationMaturity::placeholder &&
               maturity != FormulationMaturity::proposed;
    }

    /// Whether evidence_level is regression_tested or stronger.
    [[nodiscard]] constexpr bool has_validation_evidence() const noexcept {
        return evidence_level == AuditEvidenceLevel::regression_tested ||
               evidence_level == AuditEvidenceLevel::validation_benchmarked ||
               evidence_level == AuditEvidenceLevel::reference_baseline;
    }

    /// Whether it is the default, recommended and validated finite-kinematics formulation, with
    /// evidence. True for the total Lagrangian formulation only.
    [[nodiscard]] constexpr bool is_reference_finite_kinematics_path() const noexcept {
        return supports_finite_kinematics &&
               default_reference_path &&
               recommended_for_new_finite_kinematics_work &&
               validated_for_continuum_3d &&
               has_validation_evidence();
    }

    /// Whether it supports finite kinematics with a runtime path, validation, evidence and a
    /// virtual-work statement declared verified. True for total and updated Lagrangian.
    [[nodiscard]] constexpr bool supports_finite_kinematics_normatively() const noexcept {
        return supports_finite_kinematics &&
               has_runtime_path() &&
               validated_for_continuum_3d &&
               has_validation_evidence() &&
               virtual_work.is_normatively_acceptable();
    }

    /// Whether results need a statement of the finite-kinematics limits: true unless the
    /// formulation supports finite kinematics fully and is recommended for it, that is, for every
    /// formulation except total Lagrangian.
    [[nodiscard]] constexpr bool requires_finite_kinematics_scope_disclaimer() const noexcept {
        return !supports_finite_kinematics_normatively() ||
               !recommended_for_new_finite_kinematics_work;
    }
};

/// Work-conjugate pair of a strain measure, with the configuration of each measure
/// [BonetWood2008].
///
/// ε gives (ε, σ) with ε on the reference and σ on the current configuration, E gives (E, S)
/// with both on the reference configuration, and e gives (e, σ) with both on the current
/// configuration.
///
/// \param strain_measure  strain measure of the pair
/// \return                the pair, or the default small-strain pair for a value outside the
///                        enumeration
[[nodiscard]] constexpr ConjugateMeasureSemantics
canonical_conjugate_pair(StrainMeasure strain_measure) noexcept
{
    switch (strain_measure) {
        case StrainMeasure::infinitesimal:
            return {StrainMeasure::infinitesimal,
                    StressMeasure::cauchy,
                    ConfigurationKind::reference,
                    ConfigurationKind::current};
        case StrainMeasure::green_lagrange:
            return {StrainMeasure::green_lagrange,
                    StressMeasure::second_piola,
                    ConfigurationKind::reference,
                    ConfigurationKind::reference};
        case StrainMeasure::almansi:
            return {StrainMeasure::almansi,
                    StressMeasure::cauchy,
                    ConfigurationKind::current,
                    ConfigurationKind::current};
    }
    return {};
}

/// Virtual-work statement of each formulation [Belytschko2014_NonlinearFEM].
///
///  - small_strain: (ε, σ) over Ω₀ with dV, the geometrically linear limit.
///  - total: (E, S) over Ω₀ with dV, exact.
///  - updated: (e, σ) over Ω with dv = det F dV, exact.
///  - corotational: (ε, σ) in the corotated frame, not verified, and the pair is not declared
///    verified.
///
/// Deviation from [Holzapfel2000] in the corotational statement: with R the polar rotation, the
/// corotated strain ê = sym(RᵀF) − I is the Biot strain U − I, whose work conjugate is the
/// symmetric part of RᵀP. The formulation pairs ê with the rotated Cauchy stress RᵀσR, which
/// equals it only to first order in the strain.
///
/// \param formulation_kind  formulation
/// \return                  its statement, or the default small-strain statement for a value
///                          outside the enumeration
[[nodiscard]] constexpr VirtualWorkSemantics
canonical_virtual_work_semantics(FormulationKind formulation_kind) noexcept
{
    switch (formulation_kind) {
        case FormulationKind::small_strain:
            return {
                FormulationKind::small_strain,
                canonical_conjugate_pair(StrainMeasure::infinitesimal),
                ConfigurationKind::reference,
                VolumeMeasureKind::reference,
                VirtualWorkCompatibilityKind::linearized_equivalent,
                true
            };
        case FormulationKind::total:
            return {
                FormulationKind::total,
                canonical_conjugate_pair(StrainMeasure::green_lagrange),
                ConfigurationKind::reference,
                VolumeMeasureKind::reference,
                VirtualWorkCompatibilityKind::exact,
                true
            };
        case FormulationKind::updated:
            return {
                FormulationKind::updated,
                canonical_conjugate_pair(StrainMeasure::almansi),
                ConfigurationKind::current,
                VolumeMeasureKind::current,
                VirtualWorkCompatibilityKind::exact,
                true
            };
        case FormulationKind::corotational:
            return {
                FormulationKind::corotational,
                {
                    StrainMeasure::infinitesimal,
                    StressMeasure::cauchy,
                    ConfigurationKind::corotated,
                    ConfigurationKind::corotated
                },
                ConfigurationKind::corotated,
                VolumeMeasureKind::corotated,
                VirtualWorkCompatibilityKind::unaudited_placeholder,
                false
            };
    }
    return {};
}

/// Declared scope, status and evidence of each formulation for the 3D continuum element.
[[nodiscard]] constexpr FormulationAuditScope
canonical_formulation_audit_scope(FormulationKind formulation_kind) noexcept
{
    switch (formulation_kind) {
        case FormulationKind::small_strain:
            return {
                FormulationKind::small_strain,
                FormulationMaturity::implemented,
                canonical_virtual_work_semantics(FormulationKind::small_strain),
                AuditEvidenceLevel::regression_tested,
                true,
                false,
                true,
                false,
                false,
                true
            };
        case FormulationKind::total:
            return {
                FormulationKind::total,
                FormulationMaturity::implemented,
                canonical_virtual_work_semantics(FormulationKind::total),
                AuditEvidenceLevel::reference_baseline,
                true,
                true,
                true,
                true,
                true,
                true
            };
        case FormulationKind::updated:
            return {
                FormulationKind::updated,
                FormulationMaturity::partial,
                canonical_virtual_work_semantics(FormulationKind::updated),
                AuditEvidenceLevel::regression_tested,
                true,
                true,
                true,
                false,
                false,
                true
            };
        case FormulationKind::corotational:
            return {
                FormulationKind::corotational,
                FormulationMaturity::partial,
                canonical_virtual_work_semantics(FormulationKind::corotational),
                AuditEvidenceLevel::regression_tested,
                true,
                true,
                false,
                false,
                false,
                true
            };
    }
    return {};
}

}  // namespace fall_n::kin

#endif // FALL_N_CONTINUUM_SEMANTICS_HH
