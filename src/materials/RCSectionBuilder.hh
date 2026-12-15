#ifndef FN_RC_SECTION_BUILDER_HH
#define FN_RC_SECTION_BUILDER_HH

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

#include "FiberSectionFactory.hh"
#include "RCSectionLayout.hh"
#include "../utils/SectionProperties.hh"

#include <utility>

namespace fall_n {

// ═════════════════════════════════════════════════════════════════════════
//  RC column section specification
// ═════════════════════════════════════════════════════════════════════════

template <typename UnconfinedFactory,
          typename ConfinedFactory,
          typename SteelFactory>
[[nodiscard]] inline std::vector<mat::Fiber>
build_rc_column_fibers(const RCColumnSpec& s,
                       UnconfinedFactory&& make_unconfined,
                       ConfinedFactory&& make_confined,
                       SteelFactory&& make_steel)
{
    std::vector<mat::Fiber> fibers;
    fibers.reserve(rc_column_fiber_count(s));

    for (const auto& patch : rc_column_patch_layout(s)) {
        const auto fiber_role =
            patch.material_role == RCSectionMaterialRole::confined_concrete
                ? mat::FiberSectionMaterialRole::confined_concrete
                : mat::FiberSectionMaterialRole::unconfined_concrete;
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
                return patch.material_role ==
                               RCSectionMaterialRole::confined_concrete
                           ? make_confined()
                           : make_unconfined();
            });
    }

    add_rebar_fibers(
        fibers,
        rc_column_longitudinal_bar_layout(s),
        rc_column_longitudinal_bar_area(s),
        mat::FiberSectionMaterialRole::reinforcing_steel,
        make_steel);
    return fibers;
}

/// Build a nonlinear fiber-section material for a rectangular RC column.
///
/// Layout: 4 cover patches + 1 confined core + 8 longitudinal bars.
inline Material<mat::TimoshenkoBeam3D>
make_rc_column_section(const RCColumnSpec& s) {
    const double Ec = concrete_initial_modulus(s.fpc);
    const double Gc = mat::isotropic_shear_modulus(Ec, s.nu);
    const double J  = rectangular_torsion_constant(s.b, s.h);
    const double y_core = 0.5 * s.b - s.cover;
    const double z_core = 0.5 * s.h - s.cover;
    const mat::KentParkConcreteTensionConfig concrete_tension{
        .tensile_strength = s.concrete_ft_ratio * s.fpc,
        .softening_multiplier = s.concrete_tension_softening_multiplier,
        .residual_tangent_ratio = s.concrete_tension_residual_tangent_ratio,
        .crack_transition_multiplier = s.concrete_tension_transition_multiplier,
    };

    auto fibers = build_rc_column_fibers(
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

    mat::FiberSection3D section(Gc, s.kappa_y, s.kappa_z, J, std::move(fibers));
    return Material<mat::TimoshenkoBeam3D>{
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
inline Material<mat::TimoshenkoBeam3D>
make_rc_column_section_elasticized(const RCColumnSpec& s) {
    const double Ec = concrete_initial_modulus(s.fpc);
    const double Gc = mat::isotropic_shear_modulus(Ec, s.nu);
    const double J  = rectangular_torsion_constant(s.b, s.h);

    auto fibers = build_rc_column_fibers(
        s,
        [&] { return make_elastic_uniaxial_material(Ec); },
        [&] { return make_elastic_uniaxial_material(Ec); },
        [&] { return make_elastic_uniaxial_material(s.steel_E); });

    mat::FiberSection3D section(Gc, s.kappa_y, s.kappa_z, J, std::move(fibers));
    return Material<mat::TimoshenkoBeam3D>{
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
    double kappa_y = 5.0/6.0;
    double kappa_z = 5.0/6.0;
};

/// Build a nonlinear fiber-section material for a rectangular RC column
/// with 12 longitudinal bars.
///
/// Layout: 4 cover patches + 1 confined core + 12 longitudinal bars. Each
/// face normal to z carries 5 bars, at y = -y_bar, -y_bar/3, 0, y_bar/3 and
/// y_bar (uneven spacing); each face normal to y carries one more bar at
/// z = 0. The concrete patches cover the full bx × by: the area displaced
/// by the bars is not deducted.
inline Material<mat::TimoshenkoBeam3D>
make_rc_rect_column_section(const RCRectColumnSpec& s) {
    const double Ec = concrete_initial_modulus(s.fpc);
    const double Gc = mat::isotropic_shear_modulus(Ec, s.nu);
    const double J  = rectangular_torsion_constant(s.bx, s.by);

    std::vector<mat::Fiber> fibers;
    fibers.reserve(80);

    const double y_edge = 0.5 * s.bx;
    const double z_edge = 0.5 * s.by;
    const double y_core = y_edge - s.cover;
    const double z_core = z_edge - s.cover;

    // Cover concrete (4 patches)
    auto unconfined = [&] { return make_unconfined_concrete(s.fpc); };

    add_patch_fibers(fibers, -y_edge, y_edge, 10, -z_edge, -z_core, 2,
                     mat::FiberSectionMaterialRole::unconfined_concrete, unconfined);
    add_patch_fibers(fibers, -y_edge, y_edge, 10,  z_core,  z_edge, 2,
                     mat::FiberSectionMaterialRole::unconfined_concrete, unconfined);
    add_patch_fibers(fibers, -y_edge, -y_core, 2, -z_core, z_core, 4,
                     mat::FiberSectionMaterialRole::unconfined_concrete, unconfined);
    add_patch_fibers(fibers,  y_core,  y_edge, 2, -z_core, z_core, 4,
                     mat::FiberSectionMaterialRole::unconfined_concrete, unconfined);

    // Confined core
    add_patch_fibers(
        fibers, -y_core, y_core, 8, -z_core, z_core, 6,
        mat::FiberSectionMaterialRole::confined_concrete,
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
        mat::FiberSectionMaterialRole::reinforcing_steel,
        [&] { return make_steel_fiber_material(s.steel_E, s.steel_fy, s.steel_b); });

    mat::FiberSection3D section(Gc, s.kappa_y, s.kappa_z, J, std::move(fibers));
    return Material<mat::TimoshenkoBeam3D>{
        mat::InelasticMaterial<mat::FiberSection3D>{std::move(section)},
        mat::InelasticUpdate{}
    };
}


// ═════════════════════════════════════════════════════════════════════════
//  RC beam section specification
// ═════════════════════════════════════════════════════════════════════════

struct RCBeamSpec {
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
    double kappa_y = 5.0/6.0;
    double kappa_z = 5.0/6.0;
};

/// Build a nonlinear fiber-section material for a rectangular RC beam.
///
/// Layout: 4 cover patches + 1 unconfined core + 6 longitudinal bars
/// (3 top + 3 bottom).
inline Material<mat::TimoshenkoBeam3D>
make_rc_beam_section(const RCBeamSpec& s) {
    const double Ec = concrete_initial_modulus(s.fpc);
    const double Gc = mat::isotropic_shear_modulus(Ec, s.nu);
    const double J  = rectangular_torsion_constant(s.b, s.h);

    std::vector<mat::Fiber> fibers;
    fibers.reserve(42);

    const double y_edge = 0.5 * s.b;
    const double z_edge = 0.5 * s.h;
    const double y_core = y_edge - s.cover;
    const double z_core = z_edge - s.cover;

    auto unconfined = [&] { return make_unconfined_concrete(s.fpc); };

    // Cover and core — all unconfined for beams
    add_patch_fibers(fibers, -y_edge, y_edge, 6, -z_edge, -z_core, 2,
                     mat::FiberSectionMaterialRole::unconfined_concrete, unconfined);
    add_patch_fibers(fibers, -y_edge, y_edge, 6,  z_core,  z_edge, 2,
                     mat::FiberSectionMaterialRole::unconfined_concrete, unconfined);
    add_patch_fibers(fibers, -y_edge, -y_core, 2, -z_core, z_core, 6,
                     mat::FiberSectionMaterialRole::unconfined_concrete, unconfined);
    add_patch_fibers(fibers,  y_core,  y_edge, 2, -z_core, z_core, 6,
                     mat::FiberSectionMaterialRole::unconfined_concrete, unconfined);
    add_patch_fibers(fibers, -y_core,  y_core, 4, -z_core, z_core, 6,
                     mat::FiberSectionMaterialRole::unconfined_concrete, unconfined);

    // 6-bar reinforcement: 3 bottom + 3 top
    const double y_bar = y_edge - s.cover;
    const double z_bar = z_edge - s.cover;
    const double A_bar = bar_area(s.bar_diameter);

    const std::array<std::pair<double, double>, 6> bars = {{
        {-y_bar, -z_bar}, {0.0, -z_bar}, { y_bar, -z_bar},
        {-y_bar,  z_bar}, {0.0,  z_bar}, { y_bar,  z_bar}
    }};

    add_rebar_fibers(
        fibers, bars, A_bar,
        mat::FiberSectionMaterialRole::reinforcing_steel,
        [&] { return make_steel_fiber_material(s.steel_E, s.steel_fy, s.steel_b); });

    mat::FiberSection3D section(Gc, s.kappa_y, s.kappa_z, J, std::move(fibers));
    return Material<mat::TimoshenkoBeam3D>{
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
inline Material<mat::TimoshenkoBeam3D>
make_rc_beam_section_elasticized(const RCBeamSpec& s) {
    const double Ec = concrete_initial_modulus(s.fpc);
    const double Gc = mat::isotropic_shear_modulus(Ec, s.nu);
    const double J  = rectangular_torsion_constant(s.b, s.h);

    std::vector<mat::Fiber> fibers;
    fibers.reserve(42);

    const double y_edge = 0.5 * s.b;
    const double z_edge = 0.5 * s.h;
    const double y_core = y_edge - s.cover;
    const double z_core = z_edge - s.cover;

    auto concrete = [&] { return make_elastic_uniaxial_material(Ec); };

    add_patch_fibers(fibers, -y_edge, y_edge, 6, -z_edge, -z_core, 2,
                     mat::FiberSectionMaterialRole::unconfined_concrete, concrete);
    add_patch_fibers(fibers, -y_edge, y_edge, 6,  z_core,  z_edge, 2,
                     mat::FiberSectionMaterialRole::unconfined_concrete, concrete);
    add_patch_fibers(fibers, -y_edge, -y_core, 2, -z_core, z_core, 6,
                     mat::FiberSectionMaterialRole::unconfined_concrete, concrete);
    add_patch_fibers(fibers,  y_core,  y_edge, 2, -z_core, z_core, 6,
                     mat::FiberSectionMaterialRole::unconfined_concrete, concrete);
    add_patch_fibers(fibers, -y_core,  y_core, 4, -z_core, z_core, 6,
                     mat::FiberSectionMaterialRole::unconfined_concrete, concrete);

    const double y_bar = y_edge - s.cover;
    const double z_bar = z_edge - s.cover;
    const double A_bar = bar_area(s.bar_diameter);

    const std::array<std::pair<double, double>, 6> bars = {{
        {-y_bar, -z_bar}, {0.0, -z_bar}, { y_bar, -z_bar},
        {-y_bar,  z_bar}, {0.0,  z_bar}, { y_bar,  z_bar}
    }};

    add_rebar_fibers(
        fibers, bars, A_bar,
        mat::FiberSectionMaterialRole::reinforcing_steel,
        [&] { return make_elastic_uniaxial_material(s.steel_E); });

    mat::FiberSection3D section(Gc, s.kappa_y, s.kappa_z, J, std::move(fibers));
    return Material<mat::TimoshenkoBeam3D>{
        mat::InelasticMaterial<mat::FiberSection3D>{std::move(section)},
        mat::InelasticUpdate{}
    };
}

} // namespace fall_n

#endif // FN_RC_SECTION_BUILDER_HH
