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

enum class FiberRole {
    unknown,
    unconfined,
    confined,
    steel,
};

[[nodiscard]] constexpr std::array<fall_n::util::Label<FiberRole>, 4> labels(FiberRole) noexcept
{
    using enum FiberRole;
    return {{{unknown, "unknown"},
             {unconfined, "unconfined_concrete"},
             {confined, "confined_concrete"},
             {steel, "reinforcing_steel"}}};
}
static_assert(fall_n::util::is_complete(labels(FiberRole{})));

[[nodiscard]] constexpr std::string_view to_string(FiberRole role) noexcept
{
    return fall_n::util::to_string(role);
}

[[nodiscard]] constexpr bool
is_concrete(FiberRole role) noexcept
{
    return role == FiberRole::unconfined ||
           role == FiberRole::confined;
}

[[nodiscard]] constexpr bool
is_steel(FiberRole role) noexcept
{
    return role == FiberRole::steel;
}

struct FiberSample {
    std::size_t fiber_index{0};
    double y{0.0};
    double z{0.0};
    double area{0.0};
    FiberRole role{FiberRole::unknown};
    double strain_xx{0.0};
    double stress_xx{0.0};
    double tangent_xx{0.0};
    FieldSnapshot fields{};
};

struct BeamSnapshot {
    double young_modulus{0.0};
    double shear_modulus{0.0};
    double area{0.0};
    double inertia_y{0.0};
    double inertia_z{0.0};
    double torsion_constant{0.0};
    double shear_factor_y{0.0};
    double shear_factor_z{0.0};
};

struct ShellSnapshot {
    double young_modulus{0.0};
    double poisson_ratio{0.0};
    double shear_modulus{0.0};
    double thickness{0.0};
    double shear_factor{0.0};
};

struct SectionSnapshot {
    std::optional<BeamSnapshot>  beam{};
    std::optional<ShellSnapshot> shell{};
    std::span<const FiberSample>             fibers{};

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
