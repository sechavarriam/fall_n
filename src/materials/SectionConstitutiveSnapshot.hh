#ifndef FALL_N_SECTION_CONSTITUTIVE_SNAPSHOT_HH
#define FALL_N_SECTION_CONSTITUTIVE_SNAPSHOT_HH

/// \file
/// Read-only snapshot of a structural section for post-processing: SectionSnapshot gathers the
/// elastic properties of a beam (BeamSnapshot) or shell (ShellSnapshot) section and the state
/// of each fiber of a fiber section (FiberSample, tagged by FiberRole)
/// [Spacone1996_FibreBeamColumnModel]. The function section_snapshot of Material.hh fills it.

#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <string_view>

#include "InternalFieldSnapshot.hh"
#include <fall_n/util/Label.hh>

namespace fall_n::mat {

/// Material role of a fiber in a reinforced-concrete fiber section.
enum class FiberRole {
    unknown,     ///< role not declared by the section builder
    unconfined,  ///< unconfined concrete (cover)
    confined,    ///< concrete confined by the transverse reinforcement (core)
    steel,       ///< longitudinal reinforcing steel bar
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
[[nodiscard]] constexpr bool
is_concrete(FiberRole role) noexcept
{
    return role == FiberRole::unconfined ||
           role == FiberRole::confined;
}

/// True if role is reinforcing steel.
[[nodiscard]] constexpr bool
is_steel(FiberRole role) noexcept
{
    return role == FiberRole::steel;
}

/// State of one fiber of a fiber section at the section strain of the snapshot.
///
/// The fiber section evaluates the fiber's uniaxial law at the fiber strain, which in 3D is
/// ε − z κ_y + y κ_z and in 2D is ε + y κ, with (ε, κ_y, κ_z) or (ε, κ) the section strain
/// [Spacone1996_FibreBeamColumnModel].
struct FiberSample {
    std::size_t fiber_index{0};  ///< position of the fiber in the section's fiber list
    double y{0.0};               ///< fiber centroid coordinate on the local y axis [L]
    double z{0.0};               ///< fiber centroid coordinate on the local z axis [L]
    double area{0.0};            ///< fiber area [L²]
    FiberRole role{FiberRole::unknown};  ///< material role of the fiber
    double strain_xx{0.0};       ///< axial strain of the fiber [-]
    double stress_xx{0.0};       ///< axial stress of the fiber's uniaxial law [F/L²]
    double tangent_xx{0.0};      ///< tangent modulus dσ/dε of the fiber's uniaxial law [F/L²]
    /// Internal fields of the fiber's uniaxial law. Its span members view the state of that
    /// law and are valid while the section and its state are unchanged.
    FieldSnapshot fields{};
};

/// Elastic properties of a beam section, for the reconstruction of point stresses and for
/// export. A member stays zero when the section law does not provide it.
struct BeamSnapshot {
    /// Young's modulus E [F/L²]; zero for a fiber section, which has no single modulus.
    double young_modulus{0.0};
    double shear_modulus{0.0};     ///< shear modulus G [F/L²]
    double area{0.0};              ///< cross-section area A [L²]
    /// Second moment of area I_y about the local y axis [L⁴]; for a 2D section, its single
    /// second moment of area.
    double inertia_y{0.0};
    double inertia_z{0.0};         ///< second moment of area I_z about the local z axis [L⁴]
    double torsion_constant{0.0};  ///< Saint-Venant torsion constant J [L⁴]
    /// Shear correction factor k_y of the shear in the local y direction [-]; a law with a
    /// single factor gives it to both directions.
    double shear_factor_y{0.0};
    double shear_factor_z{0.0};    ///< shear correction factor k_z of the shear in z [-]
};

/// Elastic properties of a shell section, for export. A member stays zero when the section
/// law does not provide it.
struct ShellSnapshot {
    double young_modulus{0.0};  ///< Young's modulus E [F/L²]
    double poisson_ratio{0.0};  ///< Poisson's ratio ν [-]
    double shear_modulus{0.0};  ///< shear modulus G [F/L²]
    double thickness{0.0};      ///< shell thickness t [L]
    double shear_factor{0.0};   ///< transverse shear correction factor k [-]
};

/// Snapshot of a structural section: the properties of a beam or shell section and the
/// samples of its fibers, each present only when the section law provides it.
struct SectionSnapshot {
    std::optional<BeamSnapshot>  beam{};   ///< beam section properties, if the law has them
    std::optional<ShellSnapshot> shell{};  ///< shell section properties, if the law has them
    /// One sample per fiber, empty for a section without fibers. A view into storage owned by
    /// the section law, valid until the law recomputes it or is destroyed.
    std::span<const FiberSample>             fibers{};

    /// True if beam section properties are present.
    [[nodiscard]] bool has_beam() const noexcept {
        return beam.has_value();
    }

    /// True if shell section properties are present.
    [[nodiscard]] bool has_shell() const noexcept {
        return shell.has_value();
    }

    /// True if the section has at least one fiber sample.
    [[nodiscard]] bool has_fibers() const noexcept {
        return !fibers.empty();
    }
};

}  // namespace fall_n::mat

#endif // FALL_N_SECTION_CONSTITUTIVE_SNAPSHOT_HH
