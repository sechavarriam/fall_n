#pragma once

/// \file
/// Fiber sections of reinforced-concrete members: the patch and bar fiber helpers, the uniaxial
/// material factories, and the nonlinear and elastic Timoshenko fiber sections rc::make_section
/// and rc::make_elastic_section of a column (rc::ColumnSpec, rc::RCRectColumnSpec) and a beam
/// (rc::BeamSpec). Fiber sections after [Spacone1996_FibreBeamColumnModel], concrete after
/// [KentPark1971_FlexuralMembersConfinedConcrete], steel after
/// [MenegottoPinto1973_SteelHysteresis].

#include <fall_n/Material.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/FiberSection.hh>
#include <fall_n/mat/KentPark.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/moduli.hh>
#include <fall_n/rc/ColumnSpec.hh>
#include <fall_n/rc/SectionProperties.hh>

#include <array>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace fall_n::rc {

// ═════════════════════════════════════════════════════════════════════════
//  Fiber placement helpers
// ═════════════════════════════════════════════════════════════════════════

/// Rectangle of a fiber section divided into num_y × num_z equal cells, one fiber per cell.
///
/// The fields follow the order of use: the bounds, the number of cells along each axis and the
/// role of every fiber, for example {.y = {-0.15, 0.15}, .z = {-0.25, 0.25}, .num_y = 1,
/// .num_z = 50, .role = mat::FiberRole::unconfined}.
struct FiberPatch {
    /// Bounds {y_min, y_max} of the patch along y [L]; {0, 0} by default.
    std::array<double, 2> y{0.0, 0.0};
    /// Bounds {z_min, z_max} of the patch along z [L]; {0, 0} by default.
    std::array<double, 2> z{0.0, 0.0};
    /// Number of cells along y, positive [-]; 1 by default.
    int num_y{1};
    /// Number of cells along z, positive [-]; 1 by default.
    int num_z{1};
    /// Role stored in every fiber; mat::FiberRole::unknown by default.
    mat::FiberRole role{mat::FiberRole::unknown};

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const FiberPatch&) const = default;
};

/// Bars of a fiber section with one area and one role.
///
/// The positions are borrowed: they must outlive the call that reads them.
struct BarSet {
    /// Bar centers (y, z) [L]; empty by default.
    std::span<const std::pair<double, double>> positions{};
    /// Area of one bar [L²]; 0 by default.
    double area{0.0};
    /// Role stored in every fiber; mat::FiberRole::unknown by default.
    mat::FiberRole role{mat::FiberRole::unknown};
};

/// Appends the fibers of a rectangular patch, one per cell.
///
/// Each fiber sits at the centroid of its cell and has the area Δy Δz, with
/// Δy = (y_max − y_min)/num_y and Δz = (z_max − z_min)/num_z. The y index is the outer loop.
///
/// \tparam Factory          callable with no arguments that returns Material<mat::Uniaxial>
/// \param fibers            fiber list, appended to
/// \param patch             bounds, cell counts and role of the fibers
/// \param material_factory  called once per fiber for a material with its own history
/// \pre patch.num_y > 0 and patch.num_z > 0 (not checked)
template <typename Factory>
void add_patch(
    std::vector<mat::Fiber>& fibers,
    const FiberPatch& patch,
    Factory&& material_factory)
{
    const double y_min = patch.y[0];
    const double z_min = patch.z[0];
    const double dy = (patch.y[1] - y_min) / static_cast<double>(patch.num_y);
    const double dz = (patch.z[1] - z_min) / static_cast<double>(patch.num_z);

    for (int iy = 0; iy < patch.num_y; ++iy) {
        for (int iz = 0; iz < patch.num_z; ++iz) {
            const double y = y_min + (static_cast<double>(iy) + 0.5) * dy;
            const double z = z_min + (static_cast<double>(iz) + 0.5) * dz;
            const double A = dy * dz;
            fibers.emplace_back(mat::FiberPosition{y, z}, A, material_factory(), patch.role);
        }
    }
}

/// Appends one bar fiber at each position of a bar set, all with its area and role.
///
/// \tparam Factory          callable with no arguments that returns Material<mat::Uniaxial>
/// \param fibers            fiber list, appended to
/// \param bars              positions, area and role of the bars
/// \param material_factory  called once per fiber for a material with its own history
template <typename Factory>
void add_bars(
    std::vector<mat::Fiber>& fibers,
    const BarSet& bars,
    Factory&& material_factory)
{
    for (const auto& [y, z] : bars.positions) {
        fibers.emplace_back(mat::FiberPosition{y, z}, bars.area, material_factory(), bars.role);
    }
}

// ═════════════════════════════════════════════════════════════════════════
//  Uniaxial material factories
// ═════════════════════════════════════════════════════════════════════════

/// Menegotto–Pinto cyclic steel law with the inelastic update
/// [MenegottoPinto1973_SteelHysteresis].
///
/// \param steel  constants of the steel, for example {.E = 200000.0, .fy = 420.0, .b = 0.01}
/// \return the fiber material, with a virgin history
inline Material<mat::Uniaxial>
make_steel_fiber_material(const mat::MenegottoPintoParameters& steel) {
    return Material<mat::Uniaxial>{
        mat::InelasticMaterial<mat::MenegottoPinto>{steel},
        mat::InelasticUpdate{}
    };
}

/// Linear-elastic uniaxial law σ = E ε with the elastic update.
///
/// \param E  Young's modulus [F/L²]
/// \return the fiber material
inline Material<mat::Uniaxial>
make_elastic_uniaxial_material(double E) {
    mat::Instance<mat::detail::LinearElastic<mat::Uniaxial>> elastic_inst(E);
    return Material<mat::Uniaxial>{std::move(elastic_inst), mat::ElasticUpdate{}};
}

/// Kent–Park concrete with the inelastic update [KentPark1971_FlexuralMembersConfinedConcrete].
///
/// ρ_s = 0 gives unconfined concrete. ρ_s > 0 raises the strength to K f'c,
/// K = 1 + ρ_s f_yh/f'c, and the slope of the descending branch depends on
/// ε_50h = 0.75 ρ_s √(h'/s_h). An empty f_t selects f_t = 0.10 f'c.
///
/// \param concrete  constants of the concrete, for example {.fc = 30.0} or
///                  {.fc = 30.0, .rho_s = 0.01, .fy_hoop = 420.0, .h_core = 0.25, .s_hoop = 0.1}
/// \return the fiber material with the inelastic update, with a virgin history
inline Material<mat::Uniaxial>
make_concrete(const mat::KentParkParameters& concrete) {
    return Material<mat::Uniaxial>{
        mat::InelasticMaterial<mat::KentPark>{concrete},
        mat::InelasticUpdate{}
    };
}

}  // namespace fall_n::rc

namespace fall_n::rc {

// ═════════════════════════════════════════════════════════════════════════
//  Column sections
// ═════════════════════════════════════════════════════════════════════════

/// Fibers of the column section, with one material factory per material role.
///
/// The concrete fibers are those of place_fibers(s). The cover fibers get make_unconfined()
/// and mat::FiberRole::unconfined, and the core fibers get make_confined() and
/// mat::FiberRole::confined. The bars of place_bars(s) follow, with make_steel(), the area
/// bar_area(s) and mat::FiberRole::steel.
///
/// \tparam UnconfinedFactory  callable with no arguments that returns Material<mat::Uniaxial>
/// \tparam ConfinedFactory    callable with no arguments that returns Material<mat::Uniaxial>
/// \tparam SteelFactory       callable with no arguments that returns Material<mat::Uniaxial>
/// \param s                   column section
/// \param make_unconfined     called once per cover fiber
/// \param make_confined       called once per core fiber
/// \param make_steel          called once per bar
/// \return the fibers, in the order of place_fibers(s)
/// \throws fall_n::Error of kind input from make_patches, and of kind unsupported from
///         place_bars
template <typename UnconfinedFactory,
          typename ConfinedFactory,
          typename SteelFactory>
[[nodiscard]] inline std::vector<mat::Fiber>
make_fibers(const ColumnSpec& s,
                       UnconfinedFactory&& make_unconfined,
                       ConfinedFactory&& make_confined,
                       SteelFactory&& make_steel)
{
    std::vector<mat::Fiber> fibers;
    fibers.reserve(num_fibers(s));

    for (const auto& patch : make_patches(s)) {
        const auto fiber_role =
            patch.role == RCSectionMaterialRole::confined_concrete
                ? mat::FiberRole::confined
                : mat::FiberRole::unconfined;
        add_patch(
            fibers,
            {.y = {patch.y_min, patch.y_max}, .z = {patch.z_min, patch.z_max}, .num_y = patch.ny,
             .num_z = patch.nz, .role = fiber_role},
            [&]() {
                return patch.role ==
                               RCSectionMaterialRole::confined_concrete
                           ? make_confined()
                           : make_unconfined();
            });
    }

    add_bars(
        fibers,
        {.positions = place_bars(s), .area = bar_area(s), .role = mat::FiberRole::steel},
        make_steel);
    return fibers;
}

/// Nonlinear Timoshenko fiber section of a rectangular reinforced-concrete column.
///
/// The fibers are those of make_fibers: four cover patches of unconfined Kent–Park concrete, a
/// core of confined Kent–Park concrete, and s.num_bars Menegotto–Pinto bars. Both concretes take
/// the tension branch of s, with f_t = s.concrete_ft_ratio · f'c. The core takes ρ_s = s.rho_s,
/// f_yh = s.tie_fy, s_h = s.tie_spacing and h' = 2 min(b/2 − cover, h/2 − cover), the shorter
/// core side measured between bar centers. Shear and torsion are elastic, with
/// G = E_c/(2 (1 + ν)), E_c = kent_park_modulus(f'c), the shear factors s.ky and s.kz, and
/// J = torsion_constant(b, h) [Spacone1996_FibreBeamColumnModel].
///
/// \param s  column section, stresses in MPa
/// \return the section law with the inelastic update, with virgin fiber histories
/// \throws fall_n::Error of kind input if a count of s.grid is not positive, and of kind
///         unsupported if s.num_bars is neither 8 nor 12
inline Material<mat::Timoshenko3D>
make_section(const ColumnSpec& s) {
    const double Ec = kent_park_modulus(s.fpc);
    const double Gc = mat::shear_modulus(Ec, s.nu);
    const double J  = torsion_constant(s.b, s.h);
    const double y_core = 0.5 * s.b - s.cover;
    const double z_core = 0.5 * s.h - s.cover;
    const double ft = s.concrete_ft_ratio * s.fpc;
    const mat::KentParkParameters cover{
        .fc = s.fpc,
        .ft = ft > 0.0 ? std::optional<double>{ft} : std::nullopt,
        .softening = s.concrete_tension_softening_multiplier,
        .residual_tangent = s.concrete_tension_residual_tangent_ratio,
        .transition = s.concrete_tension_transition_multiplier,
    };
    mat::KentParkParameters core = cover;
    core.rho_s = s.rho_s;
    core.fy_hoop = s.tie_fy;
    core.h_core = 2.0 * std::min(y_core, z_core);
    core.s_hoop = s.tie_spacing;

    auto fibers = make_fibers(
        s,
        [&] { return make_concrete(cover); },
        [&] { return make_concrete(core); },
        [&] {
            return make_steel_fiber_material({
                .E = s.steel_E,
                .fy = s.steel_fy,
                .b = s.steel_b});
        });

    mat::FiberSection3D section{{.G = Gc, .ky = s.ky, .kz = s.kz, .J = J}, std::move(fibers)};
    return Material<mat::Timoshenko3D>{
        mat::InelasticMaterial<mat::FiberSection3D>{std::move(section)},
        mat::InelasticUpdate{}
    };
}

/// Elastic Timoshenko fiber section with the fiber layout of make_section(const ColumnSpec&).
///
/// Every concrete fiber is linear elastic with E_c = kent_park_modulus(f'c) and every bar with
/// E_s = s.steel_E. Shear and torsion are those of make_section. The geometry of the section is
/// the one of the nonlinear section, so elastic frame models of the same member compare with
/// it directly.
///
/// \param s  column section, stresses in MPa
/// \return the section law
/// \throws fall_n::Error of kind input if a count of s.grid is not positive, and of kind
///         unsupported if s.num_bars is neither 8 nor 12
inline Material<mat::Timoshenko3D>
make_elastic_section(const ColumnSpec& s) {
    const double Ec = kent_park_modulus(s.fpc);
    const double Gc = mat::shear_modulus(Ec, s.nu);
    const double J  = torsion_constant(s.b, s.h);

    auto fibers = make_fibers(
        s,
        [&] { return make_elastic_uniaxial_material(Ec); },
        [&] { return make_elastic_uniaxial_material(Ec); },
        [&] { return make_elastic_uniaxial_material(s.steel_E); });

    mat::FiberSection3D section{{.G = Gc, .ky = s.ky, .kz = s.kz, .J = J}, std::move(fibers)};
    return Material<mat::Timoshenko3D>{
        mat::InelasticMaterial<mat::FiberSection3D>{std::move(section)},
        mat::InelasticUpdate{}
    };
}

// ═════════════════════════════════════════════════════════════════════════
//  Twelve-bar column section
// ═════════════════════════════════════════════════════════════════════════

/// Geometry and materials of a rectangular column section with twelve longitudinal bars.
///
/// make_rc_rect_column_section builds its nonlinear fiber section with a fixed subdivision and
/// a fixed bar layout. Stresses are in MPa, as in ColumnSpec.
struct RCRectColumnSpec {
    // Section geometry
    double bx;              ///< width along the local y axis [L]
    double by;              ///< depth along the local z axis [L]
    double cover;           ///< distance from each face to the bar centers and core boundary [L]
    double bar_diameter;    ///< longitudinal bar diameter [L]
    double tie_spacing;     ///< spacing s_h of the transverse ties [L]

    // Concrete
    double fpc;             ///< compressive strength f'c of the unconfined concrete [F/L²], in MPa
    double nu;              ///< Poisson's ratio ν of the concrete [-], for the shear modulus

    // Steel
    double steel_E;         ///< Young's modulus E_s of the bars [F/L²]
    double steel_fy;        ///< yield stress f_y of the bars [F/L²]
    double steel_b;         ///< strain-hardening ratio b of the Menegotto–Pinto steel [-]

    // Transverse reinforcement
    double tie_fy;          ///< yield stress f_yh of the ties [F/L²]
    double rho_s = 0.015;   ///< volume of transverse steel over volume of the core ρ_s [-]

    // Shear correction factors
    double ky = 5.0/6.0;    ///< shear correction factor k_y [-]
    double kz = 5.0/6.0;    ///< shear correction factor k_z [-]
};

/// Nonlinear Timoshenko fiber section of a rectangular column with twelve longitudinal bars.
///
/// The concrete has 104 fibers: top and bottom covers of 10 × 2, side covers of 2 × 4 and a core
/// of 8 × 6, with unconfined and confined Kent–Park laws at f_t = 0.10 f'c. Each face normal
/// to z carries 5 bars, at y = −y_bar, −y_bar/3, 0, y_bar/3 and y_bar (uneven spacing), and
/// each face normal to y carries one more bar at z = 0. This layout differs from the twelve
/// bars of place_bars(const ColumnSpec&). The concrete patches cover the full bx × by without
/// deducting the area of the bars. h', shear and torsion follow make_section(const ColumnSpec&).
///
/// \param s  column section, stresses in MPa
/// \return the section law with the inelastic update, with virgin fiber histories
inline Material<mat::Timoshenko3D>
make_rc_rect_column_section(const RCRectColumnSpec& s) {
    const double Ec = kent_park_modulus(s.fpc);
    const double Gc = mat::shear_modulus(Ec, s.nu);
    const double J  = torsion_constant(s.bx, s.by);

    std::vector<mat::Fiber> fibers;
    fibers.reserve(80);

    const double y_edge = 0.5 * s.bx;
    const double z_edge = 0.5 * s.by;
    const double y_core = y_edge - s.cover;
    const double z_core = z_edge - s.cover;

    // Cover concrete (4 patches)
    auto unconfined = [&] { return make_concrete({.fc = s.fpc}); };

    add_patch(fibers, {.y = {-y_edge, y_edge}, .z = {-z_edge, -z_core}, .num_y = 10, .num_z = 2,
                       .role = mat::FiberRole::unconfined}, unconfined);
    add_patch(fibers, {.y = {-y_edge, y_edge}, .z = {z_core, z_edge}, .num_y = 10, .num_z = 2,
                       .role = mat::FiberRole::unconfined}, unconfined);
    add_patch(fibers, {.y = {-y_edge, -y_core}, .z = {-z_core, z_core}, .num_y = 2, .num_z = 4,
                       .role = mat::FiberRole::unconfined}, unconfined);
    add_patch(fibers, {.y = {y_core, y_edge}, .z = {-z_core, z_core}, .num_y = 2, .num_z = 4,
                       .role = mat::FiberRole::unconfined}, unconfined);

    // Confined core
    add_patch(
        fibers,
        {.y = {-y_core, y_core}, .z = {-z_core, z_core}, .num_y = 8, .num_z = 6,
         .role = mat::FiberRole::confined},
        [&] {
            return make_concrete({.fc = s.fpc,
                                  .rho_s = s.rho_s,
                                  .fy_hoop = s.tie_fy,
                                  .h_core = 2.0 * std::min(y_core, z_core),
                                  .s_hoop = s.tie_spacing});
        });

    // 12-bar reinforcement pattern:
    //   4 corners
    //   faces normal to z: bars at y = ±y_bar/3 and at y = 0
    //   faces normal to y: one bar at z = 0
    const double y_bar = y_edge - s.cover;
    const double z_bar = z_edge - s.cover;
    const double A_bar = bar_area(s.bar_diameter);

    // Intermediate bars of the faces normal to z, at ±y_bar/3
    const double y_mid1 = -y_bar / 3.0;
    const double y_mid2 =  y_bar / 3.0;

    const std::array<std::pair<double, double>, 12> bars = {{
        // corners
        {-y_bar, -z_bar}, { y_bar, -z_bar},
        {-y_bar,  z_bar}, { y_bar,  z_bar},
        // bottom face intermediates
        { y_mid1, -z_bar}, { y_mid2, -z_bar},
        // top face intermediates
        { y_mid1,  z_bar}, { y_mid2,  z_bar},
        // left face, middle bar
        {-y_bar, 0.0},
        // right face, middle bar
        { y_bar, 0.0},
        // faces normal to z: center bar
        { 0.0, -z_bar}, { 0.0, z_bar}
    }};

    add_bars(
        fibers,
        {.positions = bars, .area = A_bar, .role = mat::FiberRole::steel},
        [&] { return make_steel_fiber_material(
            {.E = s.steel_E, .fy = s.steel_fy, .b = s.steel_b}); });

    mat::FiberSection3D section{{.G = Gc, .ky = s.ky, .kz = s.kz, .J = J}, std::move(fibers)};
    return Material<mat::Timoshenko3D>{
        mat::InelasticMaterial<mat::FiberSection3D>{std::move(section)},
        mat::InelasticUpdate{}
    };
}

// ═════════════════════════════════════════════════════════════════════════
//  Beam sections
// ═════════════════════════════════════════════════════════════════════════

/// Geometry and materials of a rectangular reinforced-concrete beam section with six bars.
///
/// The section spans y ∈ [−b/2, b/2] and z ∈ [−h/2, h/2]. place_bars(const BeamSpec&) places
/// its bars, and make_section and make_elastic_section build its sections. Stresses are in
/// MPa, as in ColumnSpec.
struct BeamSpec {
    // Section geometry
    double b;               ///< width along the local y axis [L]
    double h;               ///< height along the local z axis [L]
    double cover;           ///< distance from each face to the bar centers and core boundary [L]
    double bar_diameter;    ///< longitudinal bar diameter [L]

    // Concrete
    double fpc;             ///< compressive strength f'c of the concrete [F/L²], in MPa
    double nu;              ///< Poisson's ratio ν of the concrete [-], for the shear modulus

    // Steel
    double steel_E;         ///< Young's modulus E_s of the bars [F/L²]
    double steel_fy;        ///< yield stress f_y of the bars [F/L²]
    double steel_b;         ///< strain-hardening ratio b of the Menegotto–Pinto steel [-]

    // Shear correction
    double ky = 5.0/6.0;    ///< shear correction factor k_y [-]
    double kz = 5.0/6.0;    ///< shear correction factor k_z [-]
};

/// Longitudinal bar positions (y, z) of the beam section: three bars at the bottom and three
/// at the top.
///
/// The bars lie at y = 0, ±(b/2 − cover) and z = ±(h/2 − cover), bottom row first. Both beam
/// fiber sections read this layout, and so does a local model that stands for a girder, so the
/// two scales carry the same bars.
///
/// \param s  beam section
/// \return the six positions [L]
[[nodiscard]] inline std::vector<std::pair<double, double>>
place_bars(const BeamSpec& s)
{
    const double y_bar = 0.5 * s.b - s.cover;
    const double z_bar = 0.5 * s.h - s.cover;
    return {
        {-y_bar, -z_bar}, {0.0, -z_bar}, { y_bar, -z_bar},
        {-y_bar,  z_bar}, {0.0,  z_bar}, { y_bar,  z_bar},
    };
}

/// Nonlinear Timoshenko fiber section of a rectangular reinforced-concrete beam.
///
/// The concrete has 72 fibers in four cover patches and a core, top and bottom covers of
/// 6 × 2, side covers of 2 × 6 and a core of 4 × 6. All of them, the core included, take
/// the unconfined Kent–Park law with f_t = 0.10 f'c. The six Menegotto–Pinto bars of
/// place_bars(s) follow. Shear and torsion are elastic, with G = E_c/(2 (1 + ν)),
/// E_c = kent_park_modulus(f'c), the shear factors s.ky and s.kz, and J = torsion_constant(b, h).
///
/// \param s  beam section, stresses in MPa
/// \return the section law with the inelastic update, with virgin fiber histories
inline Material<mat::Timoshenko3D>
make_section(const BeamSpec& s) {
    const double Ec = kent_park_modulus(s.fpc);
    const double Gc = mat::shear_modulus(Ec, s.nu);
    const double J  = torsion_constant(s.b, s.h);

    std::vector<mat::Fiber> fibers;
    fibers.reserve(42);

    const double y_edge = 0.5 * s.b;
    const double z_edge = 0.5 * s.h;
    const double y_core = y_edge - s.cover;
    const double z_core = z_edge - s.cover;

    auto unconfined = [&] { return make_concrete({.fc = s.fpc}); };

    // Cover and core — all unconfined for beams
    add_patch(fibers, {.y = {-y_edge, y_edge}, .z = {-z_edge, -z_core}, .num_y = 6, .num_z = 2,
                       .role = mat::FiberRole::unconfined}, unconfined);
    add_patch(fibers, {.y = {-y_edge, y_edge}, .z = {z_core, z_edge}, .num_y = 6, .num_z = 2,
                       .role = mat::FiberRole::unconfined}, unconfined);
    add_patch(fibers, {.y = {-y_edge, -y_core}, .z = {-z_core, z_core}, .num_y = 2, .num_z = 6,
                       .role = mat::FiberRole::unconfined}, unconfined);
    add_patch(fibers, {.y = {y_core, y_edge}, .z = {-z_core, z_core}, .num_y = 2, .num_z = 6,
                       .role = mat::FiberRole::unconfined}, unconfined);
    add_patch(fibers, {.y = {-y_core, y_core}, .z = {-z_core, z_core}, .num_y = 4, .num_z = 6,
                       .role = mat::FiberRole::unconfined}, unconfined);

    // 6-bar reinforcement: 3 bottom + 3 top
    add_bars(
        fibers,
        {.positions = place_bars(s),
         .area = bar_area(s.bar_diameter),
         .role = mat::FiberRole::steel},
        [&] { return make_steel_fiber_material(
            {.E = s.steel_E, .fy = s.steel_fy, .b = s.steel_b}); });

    mat::FiberSection3D section{{.G = Gc, .ky = s.ky, .kz = s.kz, .J = J}, std::move(fibers)};
    return Material<mat::Timoshenko3D>{
        mat::InelasticMaterial<mat::FiberSection3D>{std::move(section)},
        mat::InelasticUpdate{}
    };
}

/// Elastic Timoshenko fiber section with the fiber layout of make_section(const BeamSpec&).
///
/// Every concrete fiber is linear elastic with E_c = kent_park_modulus(f'c) and every bar with
/// E_s = s.steel_E. Shear and torsion are those of make_section. The geometry of the section is
/// the one of the nonlinear section, so elastic frame models of the same member compare with
/// it directly.
///
/// \param s  beam section, stresses in MPa
/// \return the section law
inline Material<mat::Timoshenko3D>
make_elastic_section(const BeamSpec& s) {
    const double Ec = kent_park_modulus(s.fpc);
    const double Gc = mat::shear_modulus(Ec, s.nu);
    const double J  = torsion_constant(s.b, s.h);

    std::vector<mat::Fiber> fibers;
    fibers.reserve(42);

    const double y_edge = 0.5 * s.b;
    const double z_edge = 0.5 * s.h;
    const double y_core = y_edge - s.cover;
    const double z_core = z_edge - s.cover;

    auto concrete = [&] { return make_elastic_uniaxial_material(Ec); };

    add_patch(fibers, {.y = {-y_edge, y_edge}, .z = {-z_edge, -z_core}, .num_y = 6, .num_z = 2,
                       .role = mat::FiberRole::unconfined}, concrete);
    add_patch(fibers, {.y = {-y_edge, y_edge}, .z = {z_core, z_edge}, .num_y = 6, .num_z = 2,
                       .role = mat::FiberRole::unconfined}, concrete);
    add_patch(fibers, {.y = {-y_edge, -y_core}, .z = {-z_core, z_core}, .num_y = 2, .num_z = 6,
                       .role = mat::FiberRole::unconfined}, concrete);
    add_patch(fibers, {.y = {y_core, y_edge}, .z = {-z_core, z_core}, .num_y = 2, .num_z = 6,
                       .role = mat::FiberRole::unconfined}, concrete);
    add_patch(fibers, {.y = {-y_core, y_core}, .z = {-z_core, z_core}, .num_y = 4, .num_z = 6,
                       .role = mat::FiberRole::unconfined}, concrete);

    add_bars(
        fibers,
        {.positions = place_bars(s),
         .area = bar_area(s.bar_diameter),
         .role = mat::FiberRole::steel},
        [&] { return make_elastic_uniaxial_material(s.steel_E); });

    mat::FiberSection3D section{{.G = Gc, .ky = s.ky, .kz = s.kz, .J = J}, std::move(fibers)};
    return Material<mat::Timoshenko3D>{
        mat::InelasticMaterial<mat::FiberSection3D>{std::move(section)},
        mat::InelasticUpdate{}
    };
}

/// Nonlinear fiber section of the reference column, make_section of reference_column.
///
/// \return the section law with the inelastic update, with virgin fiber histories
[[nodiscard]] inline Material<mat::Timoshenko3D>
make_default_reduced_rc_column_section_material()
{
    return make_section(
        to_rc_column_section_spec(reference_column));
}

}  // namespace fall_n::rc
