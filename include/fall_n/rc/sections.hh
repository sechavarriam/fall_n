// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Fiber sections of reinforced-concrete members: the patch and bar fiber helpers, the bars by
/// faces rc::FaceBars, the uniaxial material factories, and the Timoshenko fiber sections
/// rc::make_section and rc::make_elastic_section of a column (rc::ColumnSpec) and a beam
/// (rc::BeamSpec). Fiber sections after [Spacone1996_FibreBeamColumnModel], concrete after
/// [KentPark1971_FlexuralMembersConfinedConcrete], steel after
/// [MenegottoPinto1973_SteelHysteresis].

#include <fall_n/Error.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/Envelope.hh>
#include <fall_n/mat/LawMaterial.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/SectionPoints.hh>
#include <fall_n/mat/KentPark.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/StrainLimit.hh>
#include <fall_n/mat/moduli.hh>
#include <fall_n/rc/ColumnSpec.hh>
#include <fall_n/rc/OnsetStrains.hh>
#include <fall_n/rc/SectionProperties.hh>

#include <array>
#include <concepts>
#include <cstddef>
#include <format>
#include <initializer_list>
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

/// Longitudinal bars spaced evenly along the four faces of a rectangular section.
///
/// The section spans y ∈ [−b/2, b/2] and z ∈ [−h/2, h/2], and the bar centers lie at the
/// distance cover inside each face, on the lines y = ±y_b and z = ±z_b with y_b = b/2 − cover
/// and z_b = h/2 − cover. Each face normal to z holds num_y bars and each face normal to y
/// num_z bars, the four corner bars counted on both faces, so the section has
/// 2 num_y + 2 (num_z − 2) bars. place_bars(const FaceBars&) places them; for example
/// {.b = 0.3, .h = 0.5, .cover = 0.04, .num_y = 4, .num_z = 2} gives four bars at the bottom
/// and four at the top, and {.num_y = 3, .num_z = 3} the eight bars of a column with corner and
/// mid-side bars.
struct FaceBars {
    /// Width along y [L]; 0 by default.
    double b{0.0};
    /// Height along z [L]; 0 by default.
    double h{0.0};
    /// Distance from each face to the bar centers [L]; 0 by default.
    double cover{0.0};
    /// Bars on each face normal to z, the corners included, at least 2 [-]; 2 by default.
    int num_y{2};
    /// Bars on each face normal to y, the corners included, at least 2 [-]; 2 by default.
    int num_z{2};

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const FaceBars&) const = default;
};

/// Positions (y, z) of the bars of a FaceBars layout, evenly spaced along each face.
///
/// The bottom face z = −z_b comes first and the top face z = +z_b second, each with num_y bars
/// from y = −y_b to y = +y_b at y_i = y_b (2i − n + 1)/(n − 1), n = num_y. The bars between
/// the corners of the faces normal to y follow, the face y = −y_b first, each from bottom to
/// top at z_j = z_b (2j − m + 1)/(m − 1), m = num_z, j = 1, …, m − 2.
///
/// \param s  section and bar counts
/// \return the 2 num_y + 2 (num_z − 2) positions [L]
/// \throws fall_n::Error of kind input when num_y or num_z is below 2 (checked)
/// \pre 0 < cover < min(b, h)/2 (not checked)
[[nodiscard]] inline std::vector<std::pair<double, double>> place_bars(const FaceBars& s)
{
    if (s.num_y < 2 || s.num_z < 2) {
        throw Error{ErrorKind::input,
                    std::format("fall_n::rc::place_bars: a face holds at least its two corner "
                                "bars, got num_y = {} and num_z = {}",
                                s.num_y, s.num_z)};
    }
    const double y_b = 0.5 * s.b - s.cover;
    const double z_b = 0.5 * s.h - s.cover;
    // Coordinate k of n evenly spaced from −half to +half.
    const auto spaced = [](double half, int k, int n) {
        return half * (static_cast<double>(2 * k - n + 1) / static_cast<double>(n - 1));
    };

    std::vector<std::pair<double, double>> bars;
    bars.reserve(static_cast<std::size_t>(2 * s.num_y + 2 * (s.num_z - 2)));
    for (const double z : {-z_b, z_b}) {
        for (int i = 0; i < s.num_y; ++i)
            bars.emplace_back(spaced(y_b, i, s.num_y), z);
    }
    for (const double y : {-y_b, y_b}) {
        for (int j = 1; j + 1 < s.num_z; ++j)
            bars.emplace_back(y, spaced(z_b, j, s.num_z));
    }
    return bars;
}

/// Appends the fibers of a rectangular patch, one per cell, all of one material.
///
/// Each fiber sits at the centroid of its cell and has the area Δy Δz, with
/// Δy = (y_max − y_min)/num_y and Δz = (z_max − z_min)/num_z. The y index is the outer loop. The
/// fibers share the material, so a section evaluates them together over one law.
///
/// \param fibers    fiber list of a mat::SectionLayout with mat::AxialFibers, appended to
/// \param patch     bounds, cell counts and role of the fibers
/// \param material  material of every fiber of the patch
/// \pre patch.num_y > 0 and patch.num_z > 0 (not checked)
inline void add_patch(std::vector<mat::SectionFiber<mat::AxialFibers>>& fibers,
                      const FiberPatch& patch,
                      const Material<mat::Uniaxial>& material)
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
            fibers.push_back(
                {.place = {.y = y, .z = z, .area = A}, .material = material, .role = patch.role});
        }
    }
}

/// Appends one bar fiber at each position of a bar set, all of one material, with the area and
/// the role of the set.
///
/// \param fibers    fiber list of a mat::SectionLayout with mat::AxialFibers, appended to
/// \param bars      positions, area and role of the bars
/// \param material  material of every bar
inline void add_bars(std::vector<mat::SectionFiber<mat::AxialFibers>>& fibers,
                     const BarSet& bars,
                     const Material<mat::Uniaxial>& material)
{
    for (const auto& [y, z] : bars.positions) {
        fibers.push_back({.place = {.y = y, .z = z, .area = bars.area},
                          .material = material,
                          .role = bars.role});
    }
}

// ═════════════════════════════════════════════════════════════════════════
//  Uniaxial material factories
// ═════════════════════════════════════════════════════════════════════════

/// Menegotto–Pinto cyclic steel law [MenegottoPinto1973_SteelHysteresis].
///
/// \param steel  constants of the steel, for example {.E = 200000.0, .fy = 420.0, .b = 0.01}
/// \return the fiber material, with a virgin history
inline Material<mat::Uniaxial> make_steel(const mat::MenegottoPintoParameters& steel)
{
    return Material<mat::Uniaxial>{mat::MenegottoPinto{steel}};
}

/// Linear-elastic uniaxial law σ = E ε.
///
/// \param E  Young's modulus [F/L²]
/// \return the fiber material
inline Material<mat::Uniaxial> make_elastic(double E)
{
    return Material<mat::Uniaxial>{mat::detail::LinearElastic<mat::Uniaxial>{E}};
}

/// Kent–Park concrete [KentPark1971_FlexuralMembersConfinedConcrete].
///
/// ρ_s = 0 gives unconfined concrete. ρ_s > 0 raises the strength to K f'c,
/// K = 1 + ρ_s f_yh/f'c, and the slope of the descending branch depends on
/// ε_50h = 0.75 ρ_s √(h'/s_h). An empty f_t selects f_t = 0.10 f'c, and f_t = 0 gives concrete
/// without tension.
///
/// \param concrete  constants of the concrete, for example {.fc = 30.0} or
///                  {.fc = 30.0, .rho_s = 0.01, .fy_hoop = 420.0, .h_core = 0.25, .s_hoop = 0.1}
/// \return the fiber material, with a virgin history
inline Material<mat::Uniaxial> make_concrete(const mat::KentParkParameters& concrete)
{
    return Material<mat::Uniaxial>{mat::KentPark{concrete}};
}

} // namespace fall_n::rc

namespace fall_n::rc {

// ═════════════════════════════════════════════════════════════════════════
//  Column sections
// ═════════════════════════════════════════════════════════════════════════

/// Fibers of the column section, with one material per material role.
///
/// The concrete fibers are those of place_fibers(s). The cover fibers share unconfined and have
/// mat::FiberRole::unconfined, and the core fibers share confined and have
/// mat::FiberRole::confined. The bars of place_bars(s) follow: they share steel and have the area
/// bar_area(s) and mat::FiberRole::steel. The section evaluates each of the three over one law.
///
/// \param s           column section
/// \param unconfined  material of the cover fibers
/// \param confined    material of the core fibers
/// \param steel       material of the bars
/// \return the fibers of a mat::SectionLayout with mat::AxialFibers, in the order of
///         place_fibers(s)
/// \throws fall_n::Error of kind input from make_patches, and of kind unsupported from
///         place_bars
[[nodiscard]] inline std::vector<mat::SectionFiber<mat::AxialFibers>>
make_fibers(const ColumnSpec& s,
            const Material<mat::Uniaxial>& unconfined,
            const Material<mat::Uniaxial>& confined,
            const Material<mat::Uniaxial>& steel)
{
    std::vector<mat::SectionFiber<mat::AxialFibers>> fibers;
    fibers.reserve(num_fibers(s));

    for (const auto& patch : make_patches(s)) {
        add_patch(fibers,
                  {.y = {patch.y_min, patch.y_max},
                   .z = {patch.z_min, patch.z_max},
                   .num_y = patch.ny,
                   .num_z = patch.nz,
                   .role = patch.role},
                  patch.role == mat::FiberRole::confined ? confined : unconfined);
    }

    add_bars(fibers,
             {.positions = place_bars(s), .area = bar_area(s), .role = mat::FiberRole::steel},
             steel);
    return fibers;
}

namespace detail {

/// The fiber section of a 3D beam as a Material: one family of axial fibers and the elastic
/// closure of shear and torsion.
///
/// \param closure  shear modulus, shear factors and torsional constant
/// \param fibers   the fibers, in the order of the sums and of the output
[[nodiscard]] inline Material<mat::Timoshenko3D>
make_axial_section(const mat::ShearTorsion& closure,
                   std::vector<mat::SectionFiber<mat::AxialFibers>> fibers)
{
    return Material<mat::Timoshenko3D>{
        mat::SectionLayout<mat::Timoshenko3D, mat::ShearTorsion, mat::AxialFibers>{
            closure, std::move(fibers)}};
}

/// The uniaxial material of a law. With a limit, each of its points also carries the envelope
/// of its strain demand against that limit, mat::Envelope of a mat::StrainLimit.
///
/// \param law    the law
/// \param limit  strain limits of the material, or nothing
template <mat::ConstitutiveLaw Law>
[[nodiscard]] Material<mat::Uniaxial> limited(Law law, const std::optional<mat::StrainLimit>& limit)
{
    if (limit) {
        return Material<mat::Uniaxial>{
            mat::LawMaterial{std::move(law)}.with(mat::Envelope{*limit})};
    }
    return Material<mat::Uniaxial>{std::move(law)};
}

/// Strain limits of the unconfined concrete, the confined concrete and the steel of a section.
struct FiberLimits {
    std::optional<mat::StrainLimit> unconfined{}; ///< cover concrete
    std::optional<mat::StrainLimit> confined{};   ///< core concrete
    std::optional<mat::StrainLimit> steel{};      ///< bars
};

/// The limits that the onset strains give to each material, with the name of each.
///
/// \param onset  cracking, yield and compressive reference strains
[[nodiscard]] inline FiberLimits limits_of(const OnsetStrains& onset)
{
    return {.unconfined = mat::StrainLimit{.tension = onset.cracking,
                                           .compression = onset.compression,
                                           .name = "unconfined_concrete_onset"},
            .confined = mat::StrainLimit{.tension = onset.cracking,
                                         .compression = onset.compression,
                                         .name = "confined_concrete_onset"},
            .steel = mat::StrainLimit{.tension = onset.yield,
                                      .compression = onset.yield,
                                      .name = "reinforcing_steel_yield"}};
}

} // namespace detail

/// Nonlinear Timoshenko fiber section of a rectangular reinforced-concrete column.
///
/// The fibers are those of make_fibers: four cover patches of unconfined Kent–Park concrete, a
/// core of confined Kent–Park concrete, and s.num_bars Menegotto–Pinto bars. Both concretes take
/// the tension branch s.tension, with f_t = s.tension.ft_ratio · f'c; a ratio of 0 gives concrete
/// without tension (mat::KentParkParameters::ft). The core takes ρ_s = s.rho_s,
/// f_yh = s.tie_fy, s_h = s.tie_spacing and h' = 2 min(b/2 − cover, h/2 − cover), the shorter
/// core side measured between bar centers. Shear and torsion are elastic, with
/// G = E_c/(2 (1 + ν)), E_c = kent_park_modulus(f'c), the shear factors s.ky and s.kz, and
/// J = torsion_constant(b, h) [Spacone1996_FibreBeamColumnModel].
///
/// \param s  column section, stresses in MPa
/// \return the section, with virgin fiber histories
/// \throws fall_n::Error of kind input if s.tension.ft_ratio is negative or not a number, or a
///         count of s.grid is not positive, and of kind unsupported if s.num_bars is neither 8
///         nor 12
inline Material<mat::Timoshenko3D> make_section(const ColumnSpec& s);

/// The section of make_section(s) whose fibers also carry the envelope of their strain demand.
///
/// Each material follows its strain against its onset: the bars against the yield strain, and
/// the cover and the core against the cracking strain in tension and the reference strain in
/// compression. The demand of a fiber is the largest ratio that it reached at an accepted step,
/// 1 at its onset, and it is part of the state of the section: a checkpoint keeps it. The
/// criteria are named "reinforcing_steel_yield", "unconfined_concrete_onset" and
/// "confined_concrete_onset". solve::PointDemand reads the demand per element. The response of
/// the section is the one of make_section(s).
///
/// \param s      column section, stresses in MPa
/// \param onset  cracking, yield and compressive reference strains
/// \return the section, with virgin fiber histories and zero demand
/// \throws fall_n::Error as make_section(s)
inline Material<mat::Timoshenko3D> make_section(const ColumnSpec& s, const OnsetStrains& onset);

namespace detail {

/// The column section of make_section, with the strain limits of its materials.
inline Material<mat::Timoshenko3D> make_section(const ColumnSpec& s, const FiberLimits& limits)
{
    if (!(s.tension.ft_ratio >= 0.0)) {
        throw Error{ErrorKind::input,
                    std::format("fall_n::rc::make_section: the tension ratio f_t/f'c must be 0 or "
                                "positive, got {}",
                                s.tension.ft_ratio)};
    }
    const double Ec = kent_park_modulus(s.fpc);
    const double Gc = mat::shear_modulus(Ec, s.nu);
    const double J = torsion_constant(s.b, s.h);
    const double y_core = 0.5 * s.b - s.cover;
    const double z_core = 0.5 * s.h - s.cover;
    const mat::KentParkParameters cover{
        .fc = s.fpc,
        .ft = s.tension.ft_ratio * s.fpc,
        .softening = s.tension.softening,
        .residual_tangent = s.tension.residual_tangent,
        .transition = s.tension.transition,
    };
    mat::KentParkParameters core = cover;
    core.rho_s = s.rho_s;
    core.fy_hoop = s.tie_fy;
    core.h_core = 2.0 * std::min(y_core, z_core);
    core.s_hoop = s.tie_spacing;

    const Material<mat::Uniaxial> cover_concrete = limited(mat::KentPark{cover}, limits.unconfined);
    const Material<mat::Uniaxial> core_concrete = limited(mat::KentPark{core}, limits.confined);
    const Material<mat::Uniaxial> steel = limited(mat::MenegottoPinto{s.steel}, limits.steel);
    return detail::make_axial_section({.G = Gc, .ky = s.ky, .kz = s.kz, .J = J},
                                      make_fibers(s, cover_concrete, core_concrete, steel));
}

} // namespace detail

inline Material<mat::Timoshenko3D> make_section(const ColumnSpec& s)
{
    return detail::make_section(s, detail::FiberLimits{});
}

inline Material<mat::Timoshenko3D> make_section(const ColumnSpec& s, const OnsetStrains& onset)
{
    return detail::make_section(s, detail::limits_of(onset));
}

/// Elastic Timoshenko fiber section with the fiber layout of make_section(const ColumnSpec&).
///
/// Every concrete fiber is linear elastic with E_c = kent_park_modulus(f'c) and every bar with
/// E_s = s.steel.E. Shear and torsion are those of make_section. The geometry of the section is
/// the one of the nonlinear section, so elastic frame models of the same member compare with
/// it directly.
///
/// \param s  column section, stresses in MPa
/// \return the section
/// \throws fall_n::Error of kind input if a count of s.grid is not positive, and of kind
///         unsupported if s.num_bars is neither 8 nor 12
inline Material<mat::Timoshenko3D> make_elastic_section(const ColumnSpec& s)
{
    const double Ec = kent_park_modulus(s.fpc);
    const double Gc = mat::shear_modulus(Ec, s.nu);
    const double J = torsion_constant(s.b, s.h);

    const Material<mat::Uniaxial> concrete{mat::detail::LinearElastic<mat::Uniaxial>{Ec}};
    const Material<mat::Uniaxial> steel{mat::detail::LinearElastic<mat::Uniaxial>{s.steel.E}};
    return detail::make_axial_section({.G = Gc, .ky = s.ky, .kz = s.kz, .J = J},
                                      make_fibers(s, concrete, concrete, steel));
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
    double b;            ///< width along the local y axis [L]
    double h;            ///< height along the local z axis [L]
    double cover;        ///< distance from each face to the bar centers and core boundary [L]
    double bar_diameter; ///< longitudinal bar diameter [L]

    // Concrete
    double fpc; ///< compressive strength f'c of the concrete [F/L²], in MPa
    double nu;  ///< Poisson's ratio ν of the concrete [-], for the shear modulus

    /// Menegotto–Pinto law of the bars [F/L²]; the caller sets E, fy and b.
    mat::MenegottoPintoParameters steel{};

    // Shear correction
    double ky = 5.0 / 6.0; ///< shear correction factor k_y [-]
    double kz = 5.0 / 6.0; ///< shear correction factor k_z [-]
};

} // namespace fall_n::rc

namespace fall_n::rc::detail {

/// Number of fibers of the beam sections: 72 concrete fibers, in four cover patches of 12 and a
/// core of 24, and the 6 bars of place_bars(const BeamSpec&) [-].
inline constexpr std::size_t num_beam_fibers = 4 * 12 + 24 + 6;

} // namespace fall_n::rc::detail

namespace fall_n::rc {

/// Longitudinal bar positions (y, z) of the beam section: three bars at the bottom and three
/// at the top.
///
/// The bars lie at y = 0, ±(b/2 − cover) and z = ±(h/2 − cover), bottom row first. Both beam
/// fiber sections read this layout, and so does a local model that stands for a girder, so the
/// two scales carry the same bars.
///
/// \param s  beam section
/// \return the six positions [L]
[[nodiscard]] inline std::vector<std::pair<double, double>> place_bars(const BeamSpec& s)
{
    const double y_bar = 0.5 * s.b - s.cover;
    const double z_bar = 0.5 * s.h - s.cover;
    return {
        {-y_bar, -z_bar}, {0.0, -z_bar}, {y_bar, -z_bar},
        {-y_bar, z_bar},  {0.0, z_bar},  {y_bar, z_bar},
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
/// \return the section, with virgin fiber histories
inline Material<mat::Timoshenko3D> make_section(const BeamSpec& s);

/// The section of make_section(s) whose fibers also carry the envelope of their strain demand,
/// as make_section(const ColumnSpec&, const OnsetStrains&) does for a column. Every concrete
/// fiber of a beam is unconfined.
///
/// \param s      beam section, stresses in MPa
/// \param onset  cracking, yield and compressive reference strains
/// \return the section, with virgin fiber histories and zero demand
inline Material<mat::Timoshenko3D> make_section(const BeamSpec& s, const OnsetStrains& onset);

namespace detail {

/// The beam section of make_section, with the strain limits of its materials.
inline Material<mat::Timoshenko3D> make_section(const BeamSpec& s, const FiberLimits& limits)
{
    const double Ec = kent_park_modulus(s.fpc);
    const double Gc = mat::shear_modulus(Ec, s.nu);
    const double J = torsion_constant(s.b, s.h);

    std::vector<mat::SectionFiber<mat::AxialFibers>> fibers;
    fibers.reserve(detail::num_beam_fibers);

    const double y_edge = 0.5 * s.b;
    const double z_edge = 0.5 * s.h;
    const double y_core = y_edge - s.cover;
    const double z_core = z_edge - s.cover;

    const Material<mat::Uniaxial> unconfined =
        limited(mat::KentPark{{.fc = s.fpc}}, limits.unconfined);
    const Material<mat::Uniaxial> steel = limited(mat::MenegottoPinto{s.steel}, limits.steel);

    // Cover and core — all unconfined for beams
    add_patch(fibers,
              {.y = {-y_edge, y_edge},
               .z = {-z_edge, -z_core},
               .num_y = 6,
               .num_z = 2,
               .role = mat::FiberRole::unconfined},
              unconfined);
    add_patch(fibers,
              {.y = {-y_edge, y_edge},
               .z = {z_core, z_edge},
               .num_y = 6,
               .num_z = 2,
               .role = mat::FiberRole::unconfined},
              unconfined);
    add_patch(fibers,
              {.y = {-y_edge, -y_core},
               .z = {-z_core, z_core},
               .num_y = 2,
               .num_z = 6,
               .role = mat::FiberRole::unconfined},
              unconfined);
    add_patch(fibers,
              {.y = {y_core, y_edge},
               .z = {-z_core, z_core},
               .num_y = 2,
               .num_z = 6,
               .role = mat::FiberRole::unconfined},
              unconfined);
    add_patch(fibers,
              {.y = {-y_core, y_core},
               .z = {-z_core, z_core},
               .num_y = 4,
               .num_z = 6,
               .role = mat::FiberRole::unconfined},
              unconfined);

    // 6-bar reinforcement: 3 bottom + 3 top
    add_bars(fibers,
             {.positions = place_bars(s),
              .area = bar_area(s.bar_diameter),
              .role = mat::FiberRole::steel},
             steel);

    return detail::make_axial_section({.G = Gc, .ky = s.ky, .kz = s.kz, .J = J}, std::move(fibers));
}

} // namespace detail

inline Material<mat::Timoshenko3D> make_section(const BeamSpec& s)
{
    return detail::make_section(s, detail::FiberLimits{});
}

inline Material<mat::Timoshenko3D> make_section(const BeamSpec& s, const OnsetStrains& onset)
{
    return detail::make_section(s, detail::limits_of(onset));
}

/// Elastic Timoshenko fiber section with the fiber layout of make_section(const BeamSpec&).
///
/// Every concrete fiber is linear elastic with E_c = kent_park_modulus(f'c) and every bar with
/// E_s = s.steel.E. Shear and torsion are those of make_section. The geometry of the section is
/// the one of the nonlinear section, so elastic frame models of the same member compare with
/// it directly.
///
/// \param s  beam section, stresses in MPa
/// \return the section
inline Material<mat::Timoshenko3D> make_elastic_section(const BeamSpec& s)
{
    const double Ec = kent_park_modulus(s.fpc);
    const double Gc = mat::shear_modulus(Ec, s.nu);
    const double J = torsion_constant(s.b, s.h);

    std::vector<mat::SectionFiber<mat::AxialFibers>> fibers;
    fibers.reserve(detail::num_beam_fibers);

    const double y_edge = 0.5 * s.b;
    const double z_edge = 0.5 * s.h;
    const double y_core = y_edge - s.cover;
    const double z_core = z_edge - s.cover;

    const Material<mat::Uniaxial> concrete{mat::detail::LinearElastic<mat::Uniaxial>{Ec}};
    const Material<mat::Uniaxial> steel{mat::detail::LinearElastic<mat::Uniaxial>{s.steel.E}};

    add_patch(fibers,
              {.y = {-y_edge, y_edge},
               .z = {-z_edge, -z_core},
               .num_y = 6,
               .num_z = 2,
               .role = mat::FiberRole::unconfined},
              concrete);
    add_patch(fibers,
              {.y = {-y_edge, y_edge},
               .z = {z_core, z_edge},
               .num_y = 6,
               .num_z = 2,
               .role = mat::FiberRole::unconfined},
              concrete);
    add_patch(fibers,
              {.y = {-y_edge, -y_core},
               .z = {-z_core, z_core},
               .num_y = 2,
               .num_z = 6,
               .role = mat::FiberRole::unconfined},
              concrete);
    add_patch(fibers,
              {.y = {y_core, y_edge},
               .z = {-z_core, z_core},
               .num_y = 2,
               .num_z = 6,
               .role = mat::FiberRole::unconfined},
              concrete);
    add_patch(fibers,
              {.y = {-y_core, y_core},
               .z = {-z_core, z_core},
               .num_y = 4,
               .num_z = 6,
               .role = mat::FiberRole::unconfined},
              concrete);

    add_bars(fibers,
             {.positions = place_bars(s),
              .area = bar_area(s.bar_diameter),
              .role = mat::FiberRole::steel},
             steel);

    return detail::make_axial_section({.G = Gc, .ky = s.ky, .kz = s.kz, .J = J}, std::move(fibers));
}

} // namespace fall_n::rc
