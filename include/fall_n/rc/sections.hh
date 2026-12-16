#pragma once

// =============================================================================
//  FiberSectionFactory.hh — Generic fiber-mesh discretization utilities
// =============================================================================
//
//  Provides two building blocks for constructing fiber sections:
//    - add_patch_fibers():  regular grid subdivision of a rectangular region
//    - add_rebar_fibers():  discrete rebar placement at known (y,z) positions
//
//  These are material-agnostic: the caller supplies a factory callable that
//  returns Material<UniaxialMaterial> for each fiber.
//
//  Also includes convenience factories for common uniaxial constitutive
//  models (Menegotto-Pinto steel, Kent-Park concrete).
//

#include <fall_n/Material.hh>
#include <fall_n/mat/Instance.hh>
#include "src/materials/update_strategy/IntegrationStrategy.hh"
#include <fall_n/mat/FiberSection.hh>
#include <fall_n/mat/KentPark.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/moduli.hh>
#include <fall_n/rc/ColumnSpec.hh>
#include <fall_n/rc/SectionProperties.hh>

#include <array>
#include <utility>
#include <vector>

namespace fall_n::rc {

// ═════════════════════════════════════════════════════════════════════════
//  Fiber mesh helpers
// ═════════════════════════════════════════════════════════════════════════

/// Discretize a rectangular concrete patch into an ny × nz grid of fibers.
///
/// Each fiber is centred at the midpoint of its sub-cell and has area
/// Δy·Δz.  The `material_factory` callable is invoked once per fiber
/// and must return `Material<UniaxialMaterial>`.
template <typename Factory>
void add_patch_fibers(
    std::vector<mat::Fiber>& fibers,
    double y_min, double y_max, int ny,
    double z_min, double z_max, int nz,
    mat::FiberRole material_role,
    Factory&& material_factory)
{
    const double dy = (y_max - y_min) / static_cast<double>(ny);
    const double dz = (z_max - z_min) / static_cast<double>(nz);

    for (int iy = 0; iy < ny; ++iy) {
        for (int iz = 0; iz < nz; ++iz) {
            const double y = y_min + (static_cast<double>(iy) + 0.5) * dy;
            const double z = z_min + (static_cast<double>(iz) + 0.5) * dz;
            const double A = dy * dz;
            fibers.emplace_back(y, z, A, material_factory(), material_role);
        }
    }
}

template <typename Factory>
void add_patch_fibers(
    std::vector<mat::Fiber>& fibers,
    double y_min, double y_max, int ny,
    double z_min, double z_max, int nz,
    Factory&& material_factory)
{
    add_patch_fibers(
        fibers, y_min, y_max, ny, z_min, z_max, nz,
        mat::FiberRole::unknown,
        std::forward<Factory>(material_factory));
}

/// Place reinforcement fibers at known (y, z) positions.
///
/// Each rebar fiber gets the same tributary area and a freshly created
/// material from the factory.
template <std::size_t N, typename Factory>
void add_rebar_fibers(
    std::vector<mat::Fiber>& fibers,
    const std::array<std::pair<double, double>, N>& positions,
    double area,
    mat::FiberRole material_role,
    Factory&& material_factory)
{
    for (const auto& [y, z] : positions) {
        fibers.emplace_back(y, z, area, material_factory(), material_role);
    }
}

//  Runtime-sized overload: bar layouts whose count is a specimen parameter
//  (8-bar canonical, 12-bar PEER patterns) arrive as vectors.
template <typename Factory>
void add_rebar_fibers(
    std::vector<mat::Fiber>& fibers,
    const std::vector<std::pair<double, double>>& positions,
    double area,
    mat::FiberRole material_role,
    Factory&& material_factory)
{
    for (const auto& [y, z] : positions) {
        fibers.emplace_back(y, z, area, material_factory(), material_role);
    }
}

template <std::size_t N, typename Factory>
void add_rebar_fibers(
    std::vector<mat::Fiber>& fibers,
    const std::array<std::pair<double, double>, N>& positions,
    double area,
    Factory&& material_factory)
{
    add_rebar_fibers(
        fibers, positions, area,
        mat::FiberRole::unknown,
        std::forward<Factory>(material_factory));
}

// ═════════════════════════════════════════════════════════════════════════
//  Uniaxial material convenience factories
// ═════════════════════════════════════════════════════════════════════════

/// Create a Menegotto-Pinto cyclic steel material.
inline Material<mat::Uniaxial>
make_steel_fiber_material(double E, double fy, double b) {
    return Material<mat::Uniaxial>{
        mat::InelasticMaterial<mat::MenegottoPinto>{E, fy, b},
        mat::InelasticUpdate{}
    };
}

/// Create a linear-elastic uniaxial fiber material.
inline Material<mat::Uniaxial>
make_elastic_uniaxial_material(double E) {
    mat::Instance<mat::detail::LinearElastic<mat::Uniaxial>> elastic_inst(E);
    return Material<mat::Uniaxial>{std::move(elastic_inst), mat::ElasticUpdate{}};
}

/// Create an unconfined Kent-Park concrete material.
///
/// Residual strength = 10% of f'c.
inline Material<mat::Uniaxial>
make_unconfined_concrete(double fpc) {
    return Material<mat::Uniaxial>{
        mat::InelasticMaterial<mat::KentPark>{fpc, 0.10 * fpc},
        mat::InelasticUpdate{}
    };
}

inline Material<mat::Uniaxial>
make_unconfined_concrete(double fpc, mat::KentParkParameters tension) {
    if (tension.ft <= 0.0) {
        tension.ft = 0.10 * fpc;
    }
    return Material<mat::Uniaxial>{
        mat::InelasticMaterial<mat::KentPark>{fpc, tension},
        mat::InelasticUpdate{}
    };
}

/// Create a confined Kent-Park concrete material with confinement parameters.
///
/// @param fpc         Unconfined cylinder strength (MPa)
/// @param rho_s       Volumetric transverse reinforcement ratio
/// @param fyh         Yield strength of transverse reinforcement (MPa)
/// @param h_prime     Core dimension to centre-lines of perimeter hoops (m)
/// @param sh          Spacing of hoops (m)
inline Material<mat::Uniaxial>
make_confined_concrete(double fpc, double rho_s,
                       double fyh, double h_prime, double sh) {
    return Material<mat::Uniaxial>{
        mat::InelasticMaterial<mat::KentPark>{fpc, 0.10 * fpc, rho_s, fyh, h_prime, sh},
        mat::InelasticUpdate{}
    };
}

inline Material<mat::Uniaxial>
make_confined_concrete(double fpc,
                       mat::KentParkParameters tension,
                       double rho_s,
                       double fyh,
                       double h_prime,
                       double sh) {
    if (tension.ft <= 0.0) {
        tension.ft = 0.10 * fpc;
    }
    return Material<mat::Uniaxial>{
        mat::InelasticMaterial<mat::KentPark>{
            fpc, tension, rho_s, fyh, h_prime, sh},
        mat::InelasticUpdate{}
    };
}

}  // namespace fall_n::rc

// =============================================================================
//  RCSectionBuilder.hh — RC fiber-section material builders
// =============================================================================
//
//  High-level factories for constructing nonlinear fiber-discretized beam
//  cross-section materials from standard RC detail parameters.
//
//  Two builders are provided:
//    - make_rc_column_section():  square/rectangular column with 8 bars
//    - make_rc_beam_section():    rectangular beam with configurable bars
//
//  Both return Material<TimoshenkoBeam3D> ready for use in BeamElement.
//

namespace fall_n::rc {

// ═════════════════════════════════════════════════════════════════════════
//  RC column section specification
// ═════════════════════════════════════════════════════════════════════════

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
        add_patch_fibers(
            fibers,
            patch.y_min,
            patch.y_max,
            patch.ny,
            patch.z_min,
            patch.z_max,
            patch.nz,
            fiber_role,
            [&]() {
                return patch.role ==
                               RCSectionMaterialRole::confined_concrete
                           ? make_confined()
                           : make_unconfined();
            });
    }

    add_rebar_fibers(
        fibers,
        place_bars(s),
        bar_area(s),
        mat::FiberRole::steel,
        make_steel);
    return fibers;
}

/// Build a nonlinear fiber-section material for a rectangular RC column.
///
/// Layout: 4 cover patches + 1 confined core + 8 longitudinal bars.
inline Material<mat::Timoshenko3D>
make_section(const ColumnSpec& s) {
    const double Ec = kent_park_modulus(s.fpc);
    const double Gc = mat::shear_modulus(Ec, s.nu);
    const double J  = torsion_constant(s.b, s.h);
    const double y_core = 0.5 * s.b - s.cover;
    const double z_core = 0.5 * s.h - s.cover;
    const mat::KentParkParameters concrete_tension{
        .ft = s.concrete_ft_ratio * s.fpc,
        .softening = s.concrete_tension_softening_multiplier,
        .residual_tangent = s.concrete_tension_residual_tangent_ratio,
        .transition = s.concrete_tension_transition_multiplier,
    };

    auto fibers = make_fibers(
        s,
        [&] { return make_unconfined_concrete(s.fpc, concrete_tension); },
        [&] {
            return make_confined_concrete(
                s.fpc,
                concrete_tension,
                s.rho_s,
                s.tie_fy,
                2.0 * std::min(y_core, z_core),
                s.tie_spacing);
        },
        [&] {
            return make_steel_fiber_material(
                s.steel_E, s.steel_fy, s.steel_b);
        });

    mat::FiberSection3D section(Gc, s.ky, s.kz, J, std::move(fibers));
    return Material<mat::Timoshenko3D>{
        mat::InelasticMaterial<mat::FiberSection3D>{std::move(section)},
        mat::InelasticUpdate{}
    };
}

// ═════════════════════════════════════════════════════════════════════════
//  RC rectangular column section (12 bars)
// ═════════════════════════════════════════════════════════════════════════

/// Build an elasticized control section over the same RC fiber layout.
///
/// The geometry, patch subdivision, and rebar placement match the nonlinear
/// column section exactly; only the constitutive fibers collapse to linear
/// elastic laws. This is useful as a parity slice when comparing section-level
/// observables against external tools.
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

    mat::FiberSection3D section(Gc, s.ky, s.kz, J, std::move(fibers));
    return Material<mat::Timoshenko3D>{
        mat::InelasticMaterial<mat::FiberSection3D>{std::move(section)},
        mat::InelasticUpdate{}
    };
}

struct RCRectColumnSpec {
    // Section geometry
    double bx;              // width  along local y (m)
    double by;              // depth  along local z (m)
    double cover;           // face to longitudinal bar centre, also the core boundary (m)
    double bar_diameter;    // longitudinal bar diameter (m)
    double tie_spacing;     // transverse tie spacing (m)

    // Concrete
    double fpc;             // unconfined cylinder strength (MPa)
    double nu;              // Poisson's ratio (for shear modulus)

    // Steel
    double steel_E;         // Young's modulus (MPa)
    double steel_fy;        // yield strength (MPa)
    double steel_b;         // strain-hardening ratio

    // Transverse reinforcement
    double tie_fy;          // tie yield strength (MPa)
    double rho_s = 0.015;   // volumetric transverse reinforcement ratio

    // Shear correction factors
    double ky = 5.0/6.0;
    double kz = 5.0/6.0;
};

/// Build a nonlinear fiber-section material for a rectangular RC column
/// with 12 longitudinal bars.
///
/// Layout: 4 cover patches + 1 confined core + 12 longitudinal bars. Each
/// face normal to z carries 5 bars, at y = -y_bar, -y_bar/3, 0, y_bar/3 and
/// y_bar (uneven spacing); each face normal to y carries one more bar at
/// z = 0. The concrete patches cover the full bx × by: the area displaced
/// by the bars is not deducted.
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
    auto unconfined = [&] { return make_unconfined_concrete(s.fpc); };

    add_patch_fibers(fibers, -y_edge, y_edge, 10, -z_edge, -z_core, 2,
                     mat::FiberRole::unconfined, unconfined);
    add_patch_fibers(fibers, -y_edge, y_edge, 10,  z_core,  z_edge, 2,
                     mat::FiberRole::unconfined, unconfined);
    add_patch_fibers(fibers, -y_edge, -y_core, 2, -z_core, z_core, 4,
                     mat::FiberRole::unconfined, unconfined);
    add_patch_fibers(fibers,  y_core,  y_edge, 2, -z_core, z_core, 4,
                     mat::FiberRole::unconfined, unconfined);

    // Confined core
    add_patch_fibers(
        fibers, -y_core, y_core, 8, -z_core, z_core, 6,
        mat::FiberRole::confined,
        [&] {
            return make_confined_concrete(
                s.fpc, s.rho_s, s.tie_fy,
                2.0 * std::min(y_core, z_core),
                s.tie_spacing);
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
        // left face intermediates
        {-y_bar, 0.0},
        // right face intermediates
        { y_bar, 0.0},
        // faces normal to z: centre bar
        { 0.0, -z_bar}, { 0.0, z_bar}
    }};

    add_rebar_fibers(
        fibers, bars, A_bar,
        mat::FiberRole::steel,
        [&] { return make_steel_fiber_material(s.steel_E, s.steel_fy, s.steel_b); });

    mat::FiberSection3D section(Gc, s.ky, s.kz, J, std::move(fibers));
    return Material<mat::Timoshenko3D>{
        mat::InelasticMaterial<mat::FiberSection3D>{std::move(section)},
        mat::InelasticUpdate{}
    };
}

// ═════════════════════════════════════════════════════════════════════════
//  RC beam section specification
// ═════════════════════════════════════════════════════════════════════════

struct BeamSpec {
    // Section geometry
    double b;               // width  (m)
    double h;               // height (m)
    double cover;           // face to longitudinal bar centre, also the core boundary (m)
    double bar_diameter;    // longitudinal bar diameter (m)

    // Concrete
    double fpc;             // unconfined cylinder strength (MPa)
    double nu;              // Poisson's ratio

    // Steel
    double steel_E;         // Young's modulus (MPa)
    double steel_fy;        // yield strength (MPa)
    double steel_b;         // strain-hardening ratio

    // Shear correction
    double ky = 5.0/6.0;
    double kz = 5.0/6.0;
};

/// Longitudinal bar positions (y, z) of the RC beam section: three bars at
/// the bottom and three at the top, centred at the cover from each face.
/// Both beam fiber sections below read this layout, and so does a local
/// model that stands for a girder, so the two scales carry the same bars.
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

/// Build a nonlinear fiber-section material for a rectangular RC beam.
///
/// Layout: 4 cover patches + 1 unconfined core + 6 longitudinal bars
/// (3 top + 3 bottom).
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

    auto unconfined = [&] { return make_unconfined_concrete(s.fpc); };

    // Cover and core — all unconfined for beams
    add_patch_fibers(fibers, -y_edge, y_edge, 6, -z_edge, -z_core, 2,
                     mat::FiberRole::unconfined, unconfined);
    add_patch_fibers(fibers, -y_edge, y_edge, 6,  z_core,  z_edge, 2,
                     mat::FiberRole::unconfined, unconfined);
    add_patch_fibers(fibers, -y_edge, -y_core, 2, -z_core, z_core, 6,
                     mat::FiberRole::unconfined, unconfined);
    add_patch_fibers(fibers,  y_core,  y_edge, 2, -z_core, z_core, 6,
                     mat::FiberRole::unconfined, unconfined);
    add_patch_fibers(fibers, -y_core,  y_core, 4, -z_core, z_core, 6,
                     mat::FiberRole::unconfined, unconfined);

    // 6-bar reinforcement: 3 bottom + 3 top
    add_rebar_fibers(
        fibers, place_bars(s), bar_area(s.bar_diameter),
        mat::FiberRole::steel,
        [&] { return make_steel_fiber_material(s.steel_E, s.steel_fy, s.steel_b); });

    mat::FiberSection3D section(Gc, s.ky, s.kz, J, std::move(fibers));
    return Material<mat::Timoshenko3D>{
        mat::InelasticMaterial<mat::FiberSection3D>{std::move(section)},
        mat::InelasticUpdate{}
    };
}

/// Build an elasticized control section over the same RC beam fiber layout.
///
/// The concrete patches and longitudinal bar locations match
/// make_rc_beam_section(); only the uniaxial fiber laws are replaced by
/// linear elastic materials.  This keeps the section geometry identical for
/// global parity checks against external elastic frame models.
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

    add_patch_fibers(fibers, -y_edge, y_edge, 6, -z_edge, -z_core, 2,
                     mat::FiberRole::unconfined, concrete);
    add_patch_fibers(fibers, -y_edge, y_edge, 6,  z_core,  z_edge, 2,
                     mat::FiberRole::unconfined, concrete);
    add_patch_fibers(fibers, -y_edge, -y_core, 2, -z_core, z_core, 6,
                     mat::FiberRole::unconfined, concrete);
    add_patch_fibers(fibers,  y_core,  y_edge, 2, -z_core, z_core, 6,
                     mat::FiberRole::unconfined, concrete);
    add_patch_fibers(fibers, -y_core,  y_core, 4, -z_core, z_core, 6,
                     mat::FiberRole::unconfined, concrete);

    add_rebar_fibers(
        fibers, place_bars(s), bar_area(s.bar_diameter),
        mat::FiberRole::steel,
        [&] { return make_elastic_uniaxial_material(s.steel_E); });

    mat::FiberSection3D section(Gc, s.ky, s.kz, J, std::move(fibers));
    return Material<mat::Timoshenko3D>{
        mat::InelasticMaterial<mat::FiberSection3D>{std::move(section)},
        mat::InelasticUpdate{}
    };
}

[[nodiscard]] inline Material<mat::Timoshenko3D>
make_default_reduced_rc_column_section_material()
{
    return make_section(
        to_rc_column_section_spec(reference_column));
}

}  // namespace fall_n::rc
