#pragma once

/// \file
/// Input and fiber layout of a rectangular reinforced-concrete column section: the subdivision
/// rc::FiberGrid, the tension branch rc::ConcreteTension, the section rc::ColumnSpec, the zones
/// rc::Zone, the patches
/// rc::Patch and fiber records rc::FiberRecord with the functions that place them, and the
/// reference column rc::reference_column with its steel summary rc::steel_area. Concrete after
/// [KentPark1971_FlexuralMembersConfinedConcrete], steel after
/// [MenegottoPinto1973_SteelHysteresis].

#include <fall_n/Error.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/rc/SectionProperties.hh>
#include <fall_n/util/Label.hh>

#include <array>
#include <cstddef>
#include <string_view>
#include <utility>
#include <vector>

namespace fall_n::rc {

/// Fiber subdivision of the five concrete patches of a rectangular column section.
///
/// The top and bottom cover patches span the full width b, the left and right cover patches
/// span the height of the core, and the core patch spans the core. Each patch is divided into
/// ny × nz equal cells with one fiber per cell. The default grid gives 84 concrete fibers.
struct FiberGrid {
    /// Number of fibers of a patch along y and along z.
    struct Subdivision {
        int ny;  ///< fibers along y [-]
        int nz;  ///< fibers along z [-]
    };

    Subdivision top_cover{8, 2};   ///< top and bottom cover patches
    Subdivision side_cover{2, 4};  ///< left and right cover patches
    Subdivision core{6, 6};        ///< confined core

    /// Coarse grid, half the default subdivision in each direction: 21 concrete fibers.
    [[nodiscard]] static constexpr FiberGrid coarse() noexcept
    {
        return {.top_cover = {4, 1}, .side_cover = {1, 2}, .core = {3, 3}};
    }

    /// Fine grid, twice the default subdivision in each direction: 336 concrete fibers.
    [[nodiscard]] static constexpr FiberGrid fine() noexcept
    {
        return {.top_cover = {16, 4}, .side_cover = {4, 8}, .core = {12, 12}};
    }

    /// Very fine grid, three times the default subdivision in each direction: 756 concrete
    /// fibers.
    [[nodiscard]] static constexpr FiberGrid ultra_fine() noexcept
    {
        return {.top_cover = {24, 6}, .side_cover = {6, 12}, .core = {18, 18}};
    }

    /// True when every subdivision count of the grid is positive.
    [[nodiscard]] constexpr bool is_valid() const noexcept
    {
        return top_cover.ny > 0 && top_cover.nz > 0 &&
               side_cover.ny > 0 && side_cover.nz > 0 &&
               core.ny > 0 && core.nz > 0;
    }

    /// Number of concrete fibers of the grid [-]: 2 n_y n_z of the top and bottom covers,
    /// plus 2 n_y n_z of the side covers, plus n_y n_z of the core.
    [[nodiscard]] constexpr std::size_t num_cells() const noexcept
    {
        return 2u * static_cast<std::size_t>(top_cover.ny * top_cover.nz) +
               2u * static_cast<std::size_t>(side_cover.ny * side_cover.nz) +
               static_cast<std::size_t>(core.ny * core.nz);
    }
};

/// Tension branch of the concrete of a column section, with the names of
/// mat::KentParkParameters.
struct ConcreteTension {
    /// Tensile strength over compressive strength f_t/f'c [-]. A product f_t ≤ 0 selects
    /// f_t = 0.10 f'c in make_section.
    double ft_ratio = 0.10;
    double softening = 0.0;  ///< tension softening span in cracking strains [-]
    /// Zero-stress tension tangent over E_c [-].
    double residual_tangent = 1.0e-6;
    double transition = 0.0;  ///< rounding of the tension peak in [0, 1] [-]
};

/// Geometry, materials and fiber subdivision of a rectangular reinforced-concrete column section.
///
/// The section spans y ∈ [−b/2, b/2] and z ∈ [−h/2, h/2]. The longitudinal bar centers and the
/// boundary of the confined core lie at the distance cover inside each face. Stresses and
/// moduli are in MPa, because the Kent–Park initial modulus E_c = 1000 f'c holds only in MPa
/// (kent_park_modulus). The length unit then sets the force unit, MN for meters. make_section
/// builds the nonlinear fiber section and make_elastic_section its elastic counterpart.
struct ColumnSpec {
    double b;             ///< width along the local y axis [L]
    double h;             ///< height along the local z axis [L]
    double cover;         ///< distance from each face to the bar centers and the core boundary [L]
    double bar_diameter;  ///< diameter of every longitudinal bar [L]
    /// Number of longitudinal bars [-]: 8 for the four corners and four mid-sides, or 12 for four
    /// bars per face. place_bars rejects any other value.
    int num_bars = 8;
    double tie_spacing;   ///< spacing s_h of the transverse ties along the column [L]

    double fpc;  ///< compressive strength f'c of the unconfined concrete [F/L²], in MPa
    double nu;   ///< Poisson's ratio ν of the concrete [-], for G = E_c / (2 (1 + ν))
    ConcreteTension tension{};  ///< tension branch of both concretes
    /// Menegotto–Pinto law of the longitudinal steel [F/L²]; the caller sets E, fy and b.
    mat::MenegottoPintoParameters steel{};

    double tie_fy;        ///< yield stress f_yh of the transverse ties [F/L²]
    double rho_s = 0.015; ///< volume of transverse steel over volume of the confined core ρ_s [-]

    double ky = 5.0 / 6.0;  ///< shear correction factor k_y [-], 5/6 for a rectangle
    double kz = 5.0 / 6.0;  ///< shear correction factor k_z [-], 5/6 for a rectangle

    FiberGrid grid{};  ///< fiber subdivision of the concrete patches
};

/// Zone of a fiber of the rectangular column section.
///
/// The cover patches are named after the faces they touch, with top at z = h/2 and left at
/// y = −b/2. The left and right patches lie between the top and bottom ones.
enum class Zone {
    cover_top,     ///< top cover patch, z ∈ [h/2 − cover, h/2], full width
    cover_bottom,  ///< bottom cover patch, z ∈ [−h/2, −h/2 + cover], full width
    cover_left,    ///< left cover patch, y ∈ [−b/2, −b/2 + cover]
    cover_right,   ///< right cover patch, y ∈ [b/2 − cover, b/2]
    core,          ///< confined core, |y| ≤ b/2 − cover and |z| ≤ h/2 − cover
    bars,          ///< longitudinal steel bars
};

/// Label table of Zone, found by argument-dependent lookup (see util::Label).
///
/// The texts are the keys written to output files. For core and bars they differ from the
/// enumerator names.
[[nodiscard]] constexpr std::array<fall_n::util::Label<Zone>, 6> labels(Zone) noexcept
{
    using enum Zone;
    return {{{cover_top, "cover_top"},
             {cover_bottom, "cover_bottom"},
             {cover_left, "cover_left"},
             {cover_right, "cover_right"},
             {core, "confined_core"},
             {bars, "longitudinal_steel"}}};
}
static_assert(fall_n::util::is_complete(labels(Zone{})));

/// Text of a zone, its row in labels(Zone).
[[nodiscard]] constexpr std::string_view to_string(Zone zone) noexcept
{
    return fall_n::util::to_string(zone);
}

/// Rectangular concrete patch of the column layout, divided into ny × nz equal fibers.
struct Patch {
    double y_min;  ///< lower bound of the patch along y [L]
    double y_max;  ///< upper bound of the patch along y [L]
    int ny;        ///< number of fibers along y [-]
    double z_min;  ///< lower bound of the patch along z [L]
    double z_max;  ///< upper bound of the patch along z [L]
    int nz;        ///< number of fibers along z [-]
    Zone zone;     ///< zone of the patch
    mat::FiberRole role;  ///< material role of every fiber of the patch
};

/// One fiber of the column layout: index, centroid, area, zone and material role.
///
/// place_fibers lists the records in the order in which make_fibers creates the fibers, so id
/// is also the index of the fiber in the section built by make_section(const ColumnSpec&).
struct FiberRecord {
    std::size_t id;  ///< position of the fiber in the layout, 0-based [-]
    double y;        ///< centroid coordinate y [L]
    double z;        ///< centroid coordinate z [L]
    double area;     ///< tributary area [L²]
    Zone zone;       ///< zone of the fiber
    mat::FiberRole role;  ///< material role of the fiber
};

/// Concrete patches of the column section: the four cover patches and the confined core.
///
/// The core boundary lies at the distance cover inside each face, where the bar centers are.
/// The patches cover the full b × h without deducting the area of the bars, so the elastic
/// section has the transformed area b h + (E_s/E_c) A_s instead of b h + (E_s/E_c − 1) A_s.
///
/// \param s  column section
/// \return the patches in the order bottom, top, left and right cover, then the core
/// \throws fall_n::Error of kind input if a subdivision count of s.grid is not positive
[[nodiscard]] inline auto
make_patches(const ColumnSpec& s)
{
    if (!s.grid.is_valid()) {
        throw Error{ErrorKind::input,
            "fall_n::rc::make_patches: RC column section mesh requires strictly positive "
            "subdivisions."};
    }

    const double y_edge = 0.5 * s.b;
    const double z_edge = 0.5 * s.h;
    const double y_core = y_edge - s.cover;
    const double z_core = z_edge - s.cover;

    return std::array<Patch, 5>{{
        {
            .y_min = -y_edge,
            .y_max = y_edge,
            .ny = s.grid.top_cover.ny,
            .z_min = -z_edge,
            .z_max = -z_core,
            .nz = s.grid.top_cover.nz,
            .zone = Zone::cover_bottom,
            .role = mat::FiberRole::unconfined,
        },
        {
            .y_min = -y_edge,
            .y_max = y_edge,
            .ny = s.grid.top_cover.ny,
            .z_min = z_core,
            .z_max = z_edge,
            .nz = s.grid.top_cover.nz,
            .zone = Zone::cover_top,
            .role = mat::FiberRole::unconfined,
        },
        {
            .y_min = -y_edge,
            .y_max = -y_core,
            .ny = s.grid.side_cover.ny,
            .z_min = -z_core,
            .z_max = z_core,
            .nz = s.grid.side_cover.nz,
            .zone = Zone::cover_left,
            .role = mat::FiberRole::unconfined,
        },
        {
            .y_min = y_core,
            .y_max = y_edge,
            .ny = s.grid.side_cover.ny,
            .z_min = -z_core,
            .z_max = z_core,
            .nz = s.grid.side_cover.nz,
            .zone = Zone::cover_right,
            .role = mat::FiberRole::unconfined,
        },
        {
            .y_min = -y_core,
            .y_max = y_core,
            .ny = s.grid.core.ny,
            .z_min = -z_core,
            .z_max = z_core,
            .nz = s.grid.core.nz,
            .zone = Zone::core,
            .role = mat::FiberRole::confined,
        },
    }};
}

/// Area of one longitudinal bar of the column, π d²/4 with d = s.bar_diameter [L²].
[[nodiscard]] constexpr double
bar_area(const ColumnSpec& s) noexcept
{
    return bar_area(s.bar_diameter);
}

/// Positions (y, z) of the longitudinal bars of the column, for s.num_bars = 8 or 12.
///
/// Eight bars lie at the four corners, then at the mid-sides of the faces normal to z and of
/// the faces normal to y: y = 0, ±(b/2 − cover) and z = 0, ±(h/2 − cover). Twelve bars give four
/// bars per face: the corners, then y = ±y_b/3 on the faces normal to z and z = ±z_b/3 on the
/// faces normal to y, with y_b = b/2 − cover and z_b = h/2 − cover, so the bars of a face are
/// evenly spaced. This is the arrangement of the column specimens of Tanaka and Park in the
/// PEER structural performance database.
///
/// \param s  column section
/// \return the positions [L]
/// \throws fall_n::Error of kind unsupported if s.num_bars is neither 8 nor 12
[[nodiscard]] inline std::vector<std::pair<double, double>>
place_bars(const ColumnSpec& s)
{
    const double y_bar = 0.5 * s.b - s.cover;
    const double z_bar = 0.5 * s.h - s.cover;

    if (s.num_bars == 8) {
        return {
            {-y_bar, -z_bar}, { y_bar, -z_bar},
            {-y_bar,  z_bar}, { y_bar,  z_bar},
            { 0.0,   -z_bar}, { 0.0,    z_bar},
            {-y_bar,  0.0  }, { y_bar,   0.0  },
        };
    }
    if (s.num_bars == 12) {
        const double y_mid = y_bar / 3.0;
        const double z_mid = z_bar / 3.0;
        return {
            {-y_bar, -z_bar}, { y_bar, -z_bar},
            {-y_bar,  z_bar}, { y_bar,  z_bar},
            {-y_mid, -z_bar}, { y_mid, -z_bar},
            {-y_mid,  z_bar}, { y_mid,  z_bar},
            {-y_bar, -z_mid}, {-y_bar,  z_mid},
            { y_bar, -z_mid}, { y_bar,  z_mid},
        };
    }
    throw Error{ErrorKind::unsupported,
        "fall_n::rc::place_bars: RC column longitudinal bar layout supports 8 or 12 bars."};
}

/// Number of fibers of the column section, the concrete fibers of s.grid plus s.num_bars [-].
[[nodiscard]] constexpr std::size_t
num_fibers(const ColumnSpec& s) noexcept
{
    return s.grid.num_cells() +
           static_cast<std::size_t>(s.num_bars);
}

/// Fiber layout of the column section: one record per concrete cell and per bar.
///
/// The concrete fibers come first, patch by patch in the order of make_patches, with the
/// y index outer and the z index inner, at the cell centroids. The bars follow in the order of
/// place_bars, each with the area bar_area(s). make_fibers creates the fibers of a section in
/// the same order.
///
/// \param s  column section
/// \return the records, with id equal to the position in the vector
/// \throws fall_n::Error of kind input from make_patches, and of kind unsupported from
///         place_bars
[[nodiscard]] inline std::vector<FiberRecord>
place_fibers(const ColumnSpec& s)
{
    const auto patches = make_patches(s);
    const auto bars = place_bars(s);
    const auto area_bar = bar_area(s);

    std::vector<FiberRecord> layout;
    layout.reserve(num_fibers(s));

    const auto append_patch = [&](const Patch& patch) {
        const double dy =
            (patch.y_max - patch.y_min) / static_cast<double>(patch.ny);
        const double dz =
            (patch.z_max - patch.z_min) / static_cast<double>(patch.nz);
        const double area = dy * dz;

        for (int iy = 0; iy < patch.ny; ++iy) {
            for (int iz = 0; iz < patch.nz; ++iz) {
                layout.push_back({
                    .id = layout.size(),
                    .y = patch.y_min + (static_cast<double>(iy) + 0.5) * dy,
                    .z = patch.z_min + (static_cast<double>(iz) + 0.5) * dz,
                    .area = area,
                    .zone = patch.zone,
                    .role = patch.role,
                });
            }
        }
    };

    for (const auto& patch : patches) {
        append_patch(patch);
    }

    for (const auto& [y, z] : bars) {
        layout.push_back({
            .id = layout.size(),
            .y = y,
            .z = z,
            .area = area_bar,
            .zone = Zone::bars,
            .role = mat::FiberRole::steel,
        });
    }

    return layout;
}

}  // namespace fall_n::rc

namespace fall_n::rc {

/// Reference reinforced-concrete column: height, section, materials and fiber subdivision.
///
/// The defaults describe a column 3.2 m tall with a 0.25 m × 0.25 m section, eight 16 mm bars at
/// 30 mm cover, ties at 80 mm, f'c = 30 MPa and f_y = 420 MPa. Lengths are in meters and
/// stresses in MPa. column_spec turns it into a ColumnSpec, whose fields carry
/// the same meaning.
struct ReferenceColumn {
    double height{3.2};                         ///< column height [L], in meters
    double section_b_m{0.25};                   ///< section width b along y [L], in meters
    double section_h_m{0.25};                   ///< section height h along z [L], in meters
    double cover_m{0.03};                       ///< face to bar center distance [L], in meters
    double bar_diameter_m{0.016};  ///< longitudinal bar diameter [L], in meters
    int num_bars{8};                            ///< number of longitudinal bars, 8 or 12 [-]
    double tie_spacing_m{0.08};                 ///< spacing s_h of the ties [L], in meters

    double concrete_fpc_mpa{30.0};  ///< compressive strength f'c [F/L²], in MPa
    double concrete_nu{0.20};       ///< Poisson's ratio ν of the concrete [-]
    /// Tension branch of the concrete.
    ConcreteTension tension{.ft_ratio = 0.02,
                            .softening = 0.50,
                            .residual_tangent = 1.0e-6,
                            .transition = 0.50};
    /// Menegotto–Pinto law of the bars [F/L²], in MPa.
    mat::MenegottoPintoParameters steel{.E = 200000.0, .fy = 420.0, .b = 0.01};

    double tie_fy_mpa{420.0};  ///< yield stress f_yh of the ties [F/L²], in MPa
    double rho_s{0.015};       ///< volume of transverse steel over volume of the core ρ_s [-]

    double ky{5.0 / 6.0};  ///< shear correction factor k_y [-]
    double kz{5.0 / 6.0};  ///< shear correction factor k_z [-]

    FiberGrid grid{};  ///< fiber subdivision of the concrete patches
};

/// The reference column, with the default values of ReferenceColumn.
inline constexpr ReferenceColumn
reference_column{};

/// Longitudinal steel of a column section: bar count, bar areas and steel ratio.
struct SteelArea {
    std::size_t num_bars{0};  ///< number of longitudinal bars [-]
    double bar{0.0};          ///< area of one bar [L²]
    double total{0.0};        ///< area of all bars A_s [L²]
    double gross{0.0};        ///< gross section area A_g = b h [L²]
    double ratio{0.0};        ///< longitudinal steel ratio ρ_l = A_s/A_g [-]; 0 when A_g ≤ 0
};

/// Column section of a reference column: every field except the height, with the same meaning.
///
/// \param spec  reference column
/// \return the ColumnSpec of its section
[[nodiscard]] constexpr ColumnSpec
column_spec(const ReferenceColumn& spec) noexcept
{
    return ColumnSpec{
        .b = spec.section_b_m,
        .h = spec.section_h_m,
        .cover = spec.cover_m,
        .bar_diameter = spec.bar_diameter_m,
        .num_bars = spec.num_bars,
        .tie_spacing = spec.tie_spacing_m,
        .fpc = spec.concrete_fpc_mpa,
        .nu = spec.concrete_nu,
        .tension = spec.tension,
        .steel = spec.steel,
        .tie_fy = spec.tie_fy_mpa,
        .rho_s = spec.rho_s,
        .ky = spec.ky,
        .kz = spec.kz,
        .grid = spec.grid,
    };
}

/// Longitudinal steel area and ratio of a reference column.
///
/// \param spec  reference column, reference_column by default
/// \return bar count, bar areas, gross area b h and steel ratio
/// \throws fall_n::Error of kind unsupported if spec.num_bars is neither 8 nor 12
[[nodiscard]] inline SteelArea
steel_area(
    const ReferenceColumn& spec =
        reference_column)
{
    const auto section_spec = column_spec(spec);
    const auto positions = place_bars(section_spec);
    const double single_bar_area =
        bar_area(section_spec);
    const double total_steel_area =
        static_cast<double>(positions.size()) * single_bar_area;
    const double gross_area = spec.section_b_m * spec.section_h_m;

    return {
        .num_bars = positions.size(),
        .bar = single_bar_area,
        .total = total_steel_area,
        .gross = gross_area,
        .ratio =
            gross_area > 0.0 ? total_steel_area / gross_area : 0.0,
    };
}

}  // namespace fall_n::rc
