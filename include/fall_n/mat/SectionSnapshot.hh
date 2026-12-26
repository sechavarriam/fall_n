// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Read-only snapshot of a structural section for post-processing: SectionSnapshot gathers the
/// elastic properties of a beam (BeamSnapshot) or shell (ShellSnapshot) section and the state
/// of each fiber of a fiber section (FiberSample, tagged by FiberRole)
/// [Spacone1996_FibreBeamColumnModel]. The function section_snapshot of Material.hh fills it from
/// the laws that model BeamSectionLaw, ShellSectionLaw or FiberSampledLaw.

#include <array>
#include <cstddef>
#include <optional>
#include <string_view>
#include <vector>

#include <fall_n/mat/FieldSnapshot.hh>
#include <fall_n/util/Label.hh>

namespace fall_n::mat {

/// Material role of a fiber in a reinforced-concrete fiber section.
enum class FiberRole {
    unknown,    ///< role not declared by the section builder
    unconfined, ///< unconfined concrete (cover)
    confined,   ///< concrete confined by the transverse reinforcement (core)
    steel,      ///< longitudinal reinforcing steel bar
};

/// Text of each FiberRole written to output files.
///
/// \return one label per enumerator: unknown, unconfined_concrete, confined_concrete and
///         reinforcing_steel. A static assertion checks that the table covers every enumerator.
[[nodiscard]] constexpr std::array<fall_n::util::Label<FiberRole>, 4> labels(FiberRole) noexcept
{
    using enum FiberRole;
    return {{{unknown, "unknown"},
             {unconfined, "unconfined_concrete"},
             {confined, "confined_concrete"},
             {steel, "reinforcing_steel"}}};
}
static_assert(fall_n::util::is_complete(labels(FiberRole{})));

/// Label of role, as listed by labels(FiberRole).
[[nodiscard]] constexpr std::string_view to_string(FiberRole role) noexcept
{
    return fall_n::util::to_string(role);
}

/// True if role is unconfined or confined concrete.
[[nodiscard]] constexpr bool is_concrete(FiberRole role) noexcept
{
    return role == FiberRole::unconfined || role == FiberRole::confined;
}

/// True if role is reinforcing steel.
[[nodiscard]] constexpr bool is_steel(FiberRole role) noexcept
{
    return role == FiberRole::steel;
}

/// State of one fiber of a fiber section at the section strain of the snapshot.
///
/// The fiber section evaluates the fiber's uniaxial law at the fiber strain, which in 3D is
/// ε − z κ_y + y κ_z and in 2D is ε + y κ, with (ε, κ_y, κ_z) or (ε, κ) the section strain
/// [Spacone1996_FibreBeamColumnModel].
struct FiberSample {
    std::size_t fiber_index{0};         ///< position of the fiber in the section's fiber list
    double y{0.0};                      ///< fiber centroid coordinate on the local y axis [L]
    double z{0.0};                      ///< fiber centroid coordinate on the local z axis [L]
    double area{0.0};                   ///< fiber area [L²]
    FiberRole role{FiberRole::unknown}; ///< material role of the fiber
    double strain_xx{0.0};              ///< axial strain of the fiber [-]
    double stress_xx{0.0};              ///< axial stress of the fiber's uniaxial law [F/L²]
    double tangent_xx{0.0}; ///< tangent modulus dσ/dε of the fiber's uniaxial law [F/L²]
    /// Internal fields of the fiber's uniaxial law. Its span members view the state of that
    /// law and are valid while the section and its state are unchanged.
    FieldSnapshot fields{};
};

/// Elastic properties of a beam section, for the reconstruction of point stresses and for
/// export. A member stays zero when the section law does not provide it.
struct BeamSnapshot {
    /// Young's modulus E [F/L²]. For a fiber section it is the axial modulus Σ E_f A_f / Σ A_f of
    /// the initial fiber moduli, so E ε is an elastic estimate and not the stress of a fiber.
    double young_modulus{0.0};
    double shear_modulus{0.0}; ///< shear modulus G [F/L²]
    double area{0.0};          ///< cross-section area A [L²]
    /// Second moment of area I_y about the local y axis [L⁴]; for a 2D section, its single
    /// second moment of area.
    double inertia_y{0.0};
    double inertia_z{0.0};        ///< second moment of area I_z about the local z axis [L⁴]
    double torsion_constant{0.0}; ///< Saint-Venant torsion constant J [L⁴]
    /// Shear correction factor k_y of the shear in the local y direction [-]; a law with a
    /// single factor gives it to both directions.
    double shear_factor_y{0.0};
    double shear_factor_z{0.0}; ///< shear correction factor k_z of the shear in z [-]
};

/// Elastic properties of a shell section, for export. A member stays zero when the section
/// law does not provide it.
struct ShellSnapshot {
    double young_modulus{0.0}; ///< Young's modulus E [F/L²]
    double poisson_ratio{0.0}; ///< Poisson's ratio ν [-]
    double shear_modulus{0.0}; ///< shear modulus G [F/L²]
    double thickness{0.0};     ///< shell thickness t [L]
    double shear_factor{0.0};  ///< transverse shear correction factor k [-]
};

/// Snapshot of a structural section: the properties of a beam or shell section and the
/// samples of its fibers, each present only when the section law provides it.
struct SectionSnapshot {
    std::optional<BeamSnapshot> beam{};   ///< beam section properties, if the law has them
    std::optional<ShellSnapshot> shell{}; ///< shell section properties, if the law has them
    /// One sample per fiber, empty for a section without fibers.
    std::vector<FiberSample> fibers{};

    /// True if beam section properties are present.
    [[nodiscard]] bool has_beam() const noexcept { return beam.has_value(); }

    /// True if shell section properties are present.
    [[nodiscard]] bool has_shell() const noexcept { return shell.has_value(); }

    /// True if the section has at least one fiber sample.
    [[nodiscard]] bool has_fibers() const noexcept { return !fibers.empty(); }
};

/// Beam section law that reports its elastic properties: young_modulus() E, shear_modulus() G
/// and area() A, on a const law.
///
/// section_snapshot (Material.hh) fills the BeamSnapshot of such a law. ElasticSection3D,
/// ElasticSection2D and FiberSection model it.
///
/// \tparam R  law type
template <typename R>
concept BeamSectionLaw = requires(const R& r) {
    r.young_modulus();
    r.shear_modulus();
    r.area();
};

/// Shell section law that reports its elastic properties: young_modulus() E, poisson_ratio() ν
/// and thickness() t, on a const law.
///
/// section_snapshot (Material.hh) fills the ShellSnapshot of such a law. ElasticShellSection
/// models it.
///
/// \tparam R  law type
template <typename R>
concept ShellSectionLaw = requires(const R& r) {
    r.young_modulus();
    r.poisson_ratio();
    r.thickness();
};

/// Section law that samples its fibers at a strain k of type K through
/// fiber_field_snapshot(k), on a const law.
///
/// section_snapshot (Material.hh) stores the samples in SectionSnapshot::fibers. FiberSection
/// models it.
///
/// \tparam R  law type
/// \tparam K  strain type of the section
template <typename R, typename K>
concept FiberSampledLaw = requires(const R& r, const K& k) { r.fiber_field_snapshot(k); };

} // namespace fall_n::mat

// Optional section properties that section_snapshot (Material.hh) reads one by one, each on a
// const law, when the law reports them.
namespace fall_n::mat::detail {

/// Law with inertia_y(), the second moment of area I_y [L⁴]. ElasticSection3D models
/// it.
template <typename R>
concept InertiaY = requires(const R& r) { r.inertia_y(); };

/// Law with moment_of_inertia(), the second moment of area I of a plane section [L⁴].
/// ElasticSection2D models it.
template <typename R>
concept Inertia = requires(const R& r) { r.moment_of_inertia(); };

/// Law with inertia_z(), the second moment of area I_z [L⁴]. ElasticSection3D models
/// it.
template <typename R>
concept InertiaZ = requires(const R& r) { r.inertia_z(); };

/// Law with torsional_constant(), the torsion constant J [L⁴]. ElasticSection3D and
/// FiberSection model it.
template <typename R>
concept TorsionConstant = requires(const R& r) { r.torsional_constant(); };

/// Law with shear_correction_y(), the shear correction factor k_y [-]. ElasticSection3D and
/// FiberSection model it.
template <typename R>
concept ShearCorrectionY = requires(const R& r) { r.shear_correction_y(); };

/// Law with shear_correction_z(), the shear correction factor k_z [-]. ElasticSection3D and
/// FiberSection model it.
template <typename R>
concept ShearCorrectionZ = requires(const R& r) { r.shear_correction_z(); };

/// Law with shear_factor(), one shear correction factor k [-] for every direction.
/// ElasticSection2D and ElasticShellSection model it.
template <typename R>
concept ShearFactor = requires(const R& r) { r.shear_factor(); };

/// Law with shear_modulus(), the shear modulus G [F/L²]. ElasticShellSection and the beam
/// sections model it.
template <typename R>
concept ShearModulus = requires(const R& r) { r.shear_modulus(); };

/// Section properties of a law for output and mass.
///
/// A BeamSectionLaw (young_modulus(), shear_modulus() and area()) fills the beam block.
/// Inertias, torsion constant and shear factors are read when the law has them, and
/// shear_factor() fills both directions when per-axis factors are missing. A ShellSectionLaw
/// (young_modulus(), poisson_ratio() and thickness()) fills the shell block.
///
/// \tparam LawType  law type
/// \param relation  the law
/// \return  the snapshot, without fiber samples. Blocks the law does not support stay empty
template <class LawType>
[[nodiscard]] SectionSnapshot law_section_properties(const LawType& relation)
{
    SectionSnapshot snap;

    if constexpr (BeamSectionLaw<LawType>) {
        BeamSnapshot beam;
        beam.young_modulus = relation.young_modulus();
        beam.shear_modulus = relation.shear_modulus();
        beam.area = relation.area();

        if constexpr (InertiaY<LawType>) {
            beam.inertia_y = relation.inertia_y();
        } else if constexpr (Inertia<LawType>) {
            beam.inertia_y = relation.moment_of_inertia();
        }

        if constexpr (InertiaZ<LawType>) {
            beam.inertia_z = relation.inertia_z();
        }

        if constexpr (TorsionConstant<LawType>) {
            beam.torsion_constant = relation.torsional_constant();
        }

        if constexpr (ShearCorrectionY<LawType>) {
            beam.shear_factor_y = relation.shear_correction_y();
        } else if constexpr (ShearFactor<LawType>) {
            beam.shear_factor_y = relation.shear_factor();
        }

        if constexpr (ShearCorrectionZ<LawType>) {
            beam.shear_factor_z = relation.shear_correction_z();
        } else if constexpr (ShearFactor<LawType>) {
            beam.shear_factor_z = relation.shear_factor();
        }

        snap.beam = beam;
    }

    if constexpr (ShellSectionLaw<LawType>) {
        ShellSnapshot shell;
        shell.young_modulus = relation.young_modulus();
        shell.poisson_ratio = relation.poisson_ratio();
        if constexpr (ShearModulus<LawType>) {
            shell.shear_modulus = relation.shear_modulus();
        }
        shell.thickness = relation.thickness();
        if constexpr (ShearFactor<LawType>) {
            shell.shear_factor = relation.shear_factor();
        }
        snap.shell = shell;
    }

    return snap;
}

} // namespace fall_n::mat::detail
