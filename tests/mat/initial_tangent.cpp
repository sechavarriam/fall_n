// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests that the tangent without a strain is the stiffness of the virgin point, whatever the
// history of the material: elem.linear_stiffness and xfem.linear_stiffness check the element
// stiffness assembled from it, and solve.dynamic_analysis the Rayleigh damping built on that
// stiffness.
//
// Section: every fiber contributes its initial modulus E_f, so at zero strain
//   EA = Σ E_f A_f,   EI_y = Σ E_f A_f z_f²,   EI_z = Σ E_f A_f y_f²,
// with E_c = 2 f'c / 0.002 for the unconfined Kent-Park concrete and E_s for Menegotto-Pinto.
// A Kent-Park fiber that has committed a compressive strain has no stiffness at zero strain
// (the gap behind the residual strain), so reading the tangent there loses the concrete.

#include <array>
#include <cmath>
#include <cstddef>
#include <string_view>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "doctest.h"

#include <fall_n/Material.hh>
#include <fall_n/mat/BeamStrain.hh>
#include <fall_n/mat/CyclicCrackBand3D.hh>
#include <fall_n/mat/FiberSection.hh>
#include <fall_n/mat/FiniteStrainDamage.hh>
#include <fall_n/mat/FixedCrackBand3D.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/KentPark.hh>
#include <fall_n/mat/KoBathe3D.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/StoredEnergy.hh>
#include <fall_n/mat/Strain.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/spaces.hh>

using namespace fall_n;

namespace {

using Vector6 = Eigen::Vector<double, 6>;

constexpr double fpc = 30.0; // MPa
constexpr double concrete_modulus = 2.0 * fpc / 0.002;
constexpr double steel_modulus = 200000.0; // MPa

Material<mat::Uniaxial> concrete()
{
    return Material<mat::Uniaxial>{mat::InelasticMaterial<mat::KentPark>{{.fc = fpc}},
                                   mat::InelasticUpdate{}};
}

Material<mat::Uniaxial> steel()
{
    return Material<mat::Uniaxial>{
        mat::InelasticMaterial<mat::MenegottoPinto>{{.E = steel_modulus, .fy = 420.0, .b = 0.01}},
        mat::InelasticUpdate{}};
}

mat::BeamStrain<6, 3> section_strain(double axial, double curvature_y, double curvature_z)
{
    Vector6 v;
    v << axial, curvature_y, curvature_z, 0.0, 0.0, 0.0;
    mat::BeamStrain<6, 3> e;
    e.set_components(v);
    return e;
}

} // namespace

// =============================================================================
//  Section
// =============================================================================

TEST_CASE("fiber section: the tangent without a strain is the sum of the initial fiber moduli")
{
    // Four concrete fibers and two bars, not symmetric about z, so that EI_z and the coupling
    // terms enter the comparison too.
    struct Layout {
        double y, z, area, modulus;
    };
    const std::array<Layout, 6> layout{{{-0.10, -0.15, 0.030, concrete_modulus},
                                        {0.10, -0.15, 0.030, concrete_modulus},
                                        {-0.10, 0.15, 0.030, concrete_modulus},
                                        {0.10, 0.15, 0.030, concrete_modulus},
                                        {0.05, -0.20, 4.0e-4, steel_modulus},
                                        {0.05, 0.20, 6.0e-4, steel_modulus}}};
    constexpr double G = 12500.0, ky = 5.0 / 6.0, kz = 5.0 / 6.0, J = 1.0e-3;

    mat::FiberSection3D law{{.G = G, .ky = ky, .kz = kz, .J = J}};
    Eigen::Matrix<double, 6, 6> expected = Eigen::Matrix<double, 6, 6>::Zero();
    double area = 0.0;
    for (const auto& f : layout) {
        law.add_fiber(
            mat::Fiber{{f.y, f.z}, f.area, f.modulus == steel_modulus ? steel() : concrete()});
        Eigen::RowVector<double, 6> b;
        b << 1.0, -f.z, f.y, 0.0, 0.0, 0.0;
        expected += f.modulus * f.area * b.transpose() * b;
        area += f.area;
    }
    expected(3, 3) = ky * G * area;
    expected(4, 4) = kz * G * area;
    expected(5, 5) = G * J;

    const Material<mat::Timoshenko3D> virgin{
        mat::InelasticMaterial<mat::FiberSection3D>{std::move(law)}, mat::InelasticUpdate{}};
    const double tol = 1.0e-12 * expected.norm();
    REQUIRE((virgin.tangent() - expected).norm() <= tol);

    struct History {
        std::string_view name;
        mat::BeamStrain<6, 3> strain;
    };
    for (const auto& [name, strain] :
         {History{"compression", section_strain(-3.0e-4, 0.0, 0.0)},
          History{"crushing", section_strain(-3.0e-3, 0.0, 0.0)},
          History{"cracking and yielding in bending", section_strain(0.0, 2.0e-2, 0.0)}}) {
        Material<mat::Timoshenko3D> section = virgin;
        section.commit(strain);
        const double EA = section.tangent()(0, 0);
        INFO(name << ": EA " << EA << " of " << expected(0, 0) << ", EI_y "
                  << section.tangent()(1, 1) << " of " << expected(1, 1));
        // The history changes the tangent at zero strain, so the two are different questions.
        REQUIRE((section.tangent(mat::BeamStrain<6, 3>{}) - expected).norm() >
                0.1 * expected.norm());
        CHECK((section.tangent() - expected).norm() <= tol);
        CHECK((section.ref().tangent() - expected).norm() <= tol);
        CHECK((section.cref().tangent() - expected).norm() <= tol);
    }
}

// =============================================================================
//  Laws
// =============================================================================

namespace {

// Commits the strain and requires the tangent without a strain of the untouched copy.
template <typename Space, typename StrainType>
void check_law(std::string_view name, const Material<Space>& virgin, const StrainType& strain)
{
    Material<Space> loaded = virgin;
    loaded.commit(strain);
    INFO(name << ": |D₀| " << virgin.tangent().norm() << ", after the commit "
              << loaded.tangent().norm());
    CHECK((virgin.tangent() - virgin.tangent(StrainType{})).norm() == 0.0);
    CHECK((loaded.tangent() - virgin.tangent()).norm() == 0.0);
}

} // namespace

TEST_CASE("the tangent without a strain does not change with the history of the law")
{
    const mat::Strain<6> tension = [] {
        mat::Strain<6> k;
        k.set_strain(Vector6{1.0e-3, -2.0e-4, -2.0e-4, 0.0, 0.0, 3.0e-4});
        return k;
    }();
    const mat::Strain<6> compression = [] {
        mat::Strain<6> k;
        k.set_strain(Vector6{-2.0e-3, 4.0e-4, 4.0e-4, 0.0, 0.0, 3.0e-4});
        return k;
    }();
    using Solid = Material<mat::Solid3D>;
    check_law("J2",
              Solid{mat::J2Material3D{{.E = 200.0, .nu = 0.3, .sigma_y = 0.1, .H = 10.0}},
                    mat::InelasticUpdate{}},
              tension);
    for (const auto& strain : {tension, compression}) {
        check_law("Ko-Bathe 3D",
                  Solid{mat::InelasticMaterial<mat::KoBathe3D>{30.0}, mat::InelasticUpdate{}},
                  strain);
        check_law("cyclic crack band",
                  Solid{mat::InelasticMaterial<mat::CyclicCrackBand3D>{{.fc = 30.0,
                                                                        .E = 25000.0,
                                                                        .nu = 0.2,
                                                                        .ft = 3.0,
                                                                        .Gf = 0.1,
                                                                        .band_width = 100.0}},
                        mat::InelasticUpdate{}},
                  strain);
        check_law("fixed crack band",
                  Solid{mat::InelasticMaterial<mat::FixedCrackBand3D>{{.fc = 30.0,
                                                                       .E = 25000.0,
                                                                       .nu = 0.2,
                                                                       .ft = 3.0,
                                                                       .Gf = 0.1,
                                                                       .band_width = 100.0}},
                        mat::InelasticUpdate{}},
                  strain);
    }
    check_law("neo-Hookean damage",
              Solid{mat::InelasticMaterial<mat::NeoHookeanDamage<3>>{
                        mat::NeoHookean<3>::from_E_nu(200.0, 0.3)},
                    mat::InelasticUpdate{}},
              tension);
    check_law("linear elastic", Solid{mat::ElasticMaterial3D{200.0, 0.3}, mat::ElasticUpdate{}},
              tension);
    for (const double strain : {-1.0e-4, -2.0e-3, -8.0e-3, 1.0e-2}) {
        check_law("Kent-Park", concrete(), mat::Strain<1>{strain});
        check_law("Menegotto-Pinto", steel(), mat::Strain<1>{strain});
    }
}
