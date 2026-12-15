// Tests that extracted material states injected into fresh materials reproduce the original response.

#include "header_files.hh"
#include "src/materials/constitutive_models/non_lineal/MenegottoPintoSteel.hh"
#include "src/materials/constitutive_models/non_lineal/KoBatheConcrete3D.hh"
#include "src/materials/ConstitutiveRelation.hh"
#include "src/materials/Material.hh"
#include "src/materials/ConstitutiveIntegrator.hh"
#include "src/materials/MaterialPolicy.hh"
#include "src/materials/LinealElasticMaterial.hh"

#include <cmath>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"


// ── Helper: double comparison with tolerance ─────────────────────────

static bool approx_eq(double a, double b, double tol = 1e-12) {
    return std::abs(a - b) < tol * (1.0 + std::abs(a) + std::abs(b));
}


// Cycle a steel through several reversals, extract its state, inject it into a
// fresh steel with the same parameters and compare both responses.
TEST_CASE("Menegotto-Pinto steel state round trip") {
    fall_n::mat::MenegottoPintoSteel steel(200000.0, 420.0, 0.01, 20.0, 18.5, 0.15);

    // Cycle through several reversals
    const double ey = 420.0 / 200000.0;  // yield strain
    std::vector<double> strain_history = {
        0.0, 0.5*ey, 1.0*ey, 2.0*ey, 5.0*ey,    // tension loading
        3.0*ey, 0.0, -2.0*ey, -5.0*ey,            // reversal into compression
        -3.0*ey, 0.0, 3.0*ey, 8.0*ey              // reversal back to tension
    };

    for (double eps : strain_history) {
        fall_n::mat::Strain<1> s;
        s.set_components(eps);
        steel.update(s);
    }

    const auto state = steel.internal_state();

    // The state has left the virgin branch.
    CHECK(state.yielded);
    CHECK(state.eps_max > 0.0);

    fall_n::mat::MenegottoPintoSteel steel2(200000.0, 420.0, 0.01, 20.0, 18.5, 0.15);
    steel2.set_internal_state(state);

    // Stress and tangent agree at several test strains.
    std::vector<double> test_strains = {0.0, 2.0*ey, -3.0*ey, 10.0*ey, -8.0*ey};
    for (double eps : test_strains) {
        INFO("strain = " << eps);
        fall_n::mat::Strain<1> s;
        s.set_components(eps);
        auto sig1 = steel.compute_response(s);
        auto sig2 = steel2.compute_response(s);
        auto C1 = steel.tangent(s);
        auto C2 = steel2.tangent(s);

        CHECK(approx_eq(sig1.components(), sig2.components()));
        CHECK(approx_eq(C1(0,0), C2(0,0)));
    }
}


TEST_CASE("Ko-Bathe 3D concrete state round trip") {
    fall_n::mat::KoBatheConcrete3D concrete(30.0);  // f'c = 30 MPa

    // Progressive uniaxial compression builds up internal state.
    Eigen::Matrix<double, 6, 1> v = Eigen::Matrix<double, 6, 1>::Zero();
    for (int i = 1; i <= 5; ++i) {
        v[0] = -0.0005 * i;
        fall_n::mat::Strain<6> s;
        s.set_components(v);
        concrete.update(s);
    }

    const auto state = concrete.internal_state();

    // The committed strain is nonzero.
    CHECK(std::abs(state.eps_committed[0]) > 1e-10);

    fall_n::mat::KoBatheConcrete3D concrete2(30.0);
    concrete2.set_internal_state(state);

    // Both produce the same stress at a further strain.
    v[0] = -0.003;
    fall_n::mat::Strain<6> test_strain;
    test_strain.set_components(v);

    auto sig1 = concrete.compute_response(test_strain);
    auto sig2 = concrete2.compute_response(test_strain);

    for (int i = 0; i < 6; ++i) {
        INFO("component " << i);
        CHECK(approx_eq(sig1[i], sig2[i]));
    }
}


TEST_CASE("type-erased state injection through Material") {
    // Cycle a raw steel to build state.
    fall_n::mat::MenegottoPintoSteel raw_steel(200000.0, 420.0, 0.01);

    const double ey = 420.0 / 200000.0;
    std::vector<double> strains = {0.0, 3.0*ey, -2.0*ey, 5.0*ey};
    for (double eps : strains) {
        fall_n::mat::Strain<1> s;
        s.set_components(eps);
        raw_steel.update(s);
    }
    const auto state = raw_steel.internal_state();

    // A type-erased Material<UniaxialMaterial> built from a fresh steel.
    fall_n::Material<fall_n::mat::UniaxialMaterial> mat{
        fall_n::mat::InelasticMaterial<fall_n::mat::MenegottoPintoSteel>{200000.0, 420.0, 0.01},
        fall_n::mat::InelasticUpdate{}
    };

    CHECK(mat.supports_state_injection());

    // Inject via StateRef through the type-erased interface (zero-copy)
    mat.inject_internal_state(fall_n::mat::StateRef::from(state));

    // The response matches at a test strain.
    fall_n::mat::Strain<1> test_s;
    test_s.set_components(5.0 * ey);
    auto sig_orig = raw_steel.compute_response(test_s);
    auto sig_mat  = mat.compute_response(test_s);

    CHECK(approx_eq(sig_orig.components(), sig_mat.components()));
}


TEST_CASE("materials satisfy ExternallyStateInjectable") {
    static_assert(fall_n::mat::ExternallyStateInjectable<fall_n::mat::MenegottoPintoSteel>,
                  "MenegottoPintoSteel must be ExternallyStateInjectable");
    static_assert(fall_n::mat::ExternallyStateInjectable<fall_n::mat::KoBatheConcrete3D>,
                  "KoBatheConcrete3D must be ExternallyStateInjectable");
}
