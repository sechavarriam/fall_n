#ifndef FALL_N_SECTION_CONSTITUTIVE_SNAPSHOT_HH
#define FALL_N_SECTION_CONSTITUTIVE_SNAPSHOT_HH

#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <string_view>

#include "InternalFieldSnapshot.hh"
#include <fall_n/util/Label.hh>

namespace fall_n::mat {

enum class FiberSectionMaterialRole {
    unknown,
    unconfined_concrete,
    confined_concrete,
    reinforcing_steel,
};

[[nodiscard]] constexpr std::array<fall_n::util::Label<FiberSectionMaterialRole>, 4> labels(FiberSectionMaterialRole) noexcept
{
    using enum FiberSectionMaterialRole;
    return {{{unknown, "unknown"},
             {unconfined_concrete, "unconfined_concrete"},
             {confined_concrete, "confined_concrete"},
             {reinforcing_steel, "reinforcing_steel"}}};
}
static_assert(fall_n::util::is_complete(labels(FiberSectionMaterialRole{})));

[[nodiscard]] constexpr std::string_view to_string(FiberSectionMaterialRole role) noexcept
{
    return fall_n::util::to_string(role);
}

[[nodiscard]] constexpr bool
is_concrete(FiberSectionMaterialRole role) noexcept
{
    return role == FiberSectionMaterialRole::unconfined_concrete ||
           role == FiberSectionMaterialRole::confined_concrete;
}

[[nodiscard]] constexpr bool
is_reinforcing_steel(FiberSectionMaterialRole role) noexcept
{
    return role == FiberSectionMaterialRole::reinforcing_steel;
}

struct FiberSectionSample {
    std::size_t fiber_index{0};
    double y{0.0};
    double z{0.0};
    double area{0.0};
    FiberSectionMaterialRole material_role{FiberSectionMaterialRole::unknown};
    double strain_xx{0.0};
    double stress_xx{0.0};
    double tangent_xx{0.0};
    InternalFieldSnapshot internal_fields{};
};

struct BeamSectionConstitutiveSnapshot {
    double young_modulus{0.0};
    double shear_modulus{0.0};
    double area{0.0};
    double moment_y{0.0};
    double moment_z{0.0};
    double torsion_J{0.0};
    double shear_factor_y{0.0};
    double shear_factor_z{0.0};
};

struct ShellSectionConstitutiveSnapshot {
    double young_modulus{0.0};
    double poisson_ratio{0.0};
    double shear_modulus{0.0};
    double thickness{0.0};
    double shear_correction{0.0};
};

struct SectionConstitutiveSnapshot {
    std::optional<BeamSectionConstitutiveSnapshot>  beam{};
    std::optional<ShellSectionConstitutiveSnapshot> shell{};
    std::span<const FiberSectionSample>             fibers{};

    [[nodiscard]] bool has_beam() const noexcept {
        return beam.has_value();
    }

    [[nodiscard]] bool has_shell() const noexcept {
        return shell.has_value();
    }

    [[nodiscard]] bool has_fibers() const noexcept {
        return !fibers.empty();
    }
};

}  // namespace fall_n::mat

#endif // FALL_N_SECTION_CONSTITUTIVE_SNAPSHOT_HH
