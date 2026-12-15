// Tests that the componentwise 3D Kent-Park concrete reproduces the uniaxial law axis by axis.

#include "../src/materials/ConstitutiveRelation.hh"
#include "../src/materials/constitutive_models/non_lineal/ComponentwiseKentParkConcrete3D.hh"

#include <Eigen/Dense>

#include "doctest.h"

#include <cmath>
#include <vector>

namespace {

fall_n::mat::Strain<6> make_strain(double exx,
                      double eyy,
                      double ezz,
                      double gyz = 0.0,
                      double gxz = 0.0,
                      double gxy = 0.0)
{
    Eigen::Matrix<double, 6, 1> v;
    v << exx, eyy, ezz, gyz, gxz, gxy;
    fall_n::mat::Strain<6> strain;
    strain.set_components(v);
    return strain;
}

fall_n::mat::Strain<1> make_uniaxial(double eps)
{
    fall_n::mat::Strain<1> strain;
    strain.set_components(eps);
    return strain;
}

bool close(double lhs, double rhs, double scale = 1.0)
{
    return std::abs(lhs - rhs) <= 1.0e-10 * std::max(scale, 1.0);
}

const fall_n::mat::KentParkConcreteTensionConfig tension{
    .tensile_strength = 0.02 * 30.0,
    .softening_multiplier = 0.50,
    .residual_tangent_ratio = 1.0e-6,
    .crack_transition_multiplier = 0.50,
};

} // namespace

static_assert(fall_n::mat::ConstitutiveRelation<ComponentwiseKentParkConcrete3D>);
static_assert(fall_n::mat::InelasticConstitutiveRelation<ComponentwiseKentParkConcrete3D>);
static_assert(
    fall_n::mat::ExternallyStateDrivenConstitutiveRelation<
        ComponentwiseKentParkConcrete3D>);

TEST_CASE("loaded axis follows the uniaxial Kent-Park law over a cyclic history")
{
    fall_n::mat::KentParkConcrete uniaxial{30.0, tension};
    ComponentwiseKentParkConcrete3D concrete{30.0, tension, 0.20};

    auto one_d_state = KentParkState{};
    auto three_d_state = ComponentwiseKentParkConcrete3DState{};
    const std::vector<double> history{
        0.0,
        0.5 * uniaxial.tensile_cracking_strain(),
        1.25 * uniaxial.tensile_cracking_strain(),
        0.0,
        -5.0e-4,
        -2.0e-3,
        -5.0e-4,
        2.0 * uniaxial.tensile_cracking_strain()};

    bool stress_matches = true;
    bool positive_tangent_policy_holds = true;
    bool positive_exact_tangents_match = true;
    for (const double eps : history) {
        const auto eps1 = make_uniaxial(eps);
        const auto eps3 = make_strain(eps, 0.0, 0.0);

        const double sig1 =
            uniaxial.compute_response(eps1, one_d_state).components();
        const double sig3 =
            concrete.compute_response(eps3, three_d_state)[0];
        const double et1 = uniaxial.tangent(eps1, one_d_state)(0, 0);
        const double et3 = concrete.tangent(eps3, three_d_state)(0, 0);

        stress_matches = stress_matches && close(sig1, sig3, std::abs(sig1));
        positive_tangent_policy_holds =
            positive_tangent_policy_holds && et3 > 0.0;
        if (et1 > 0.0) {
            positive_exact_tangents_match =
                positive_exact_tangents_match &&
                close(et1, et3, std::abs(et1));
        }

        uniaxial.commit(one_d_state, eps1);
        concrete.commit(three_d_state, eps3);
    }

    // Normal stress on the loaded axis matches the uniaxial law.
    CHECK(stress_matches);
    // The 3D tangent stays positive so the global Newton keeps a usable matrix.
    CHECK(positive_tangent_policy_holds);
    // Where the uniaxial tangent is positive it is reproduced exactly.
    CHECK(positive_exact_tangents_match);
    // Crack history is kept on the loaded axis.
    CHECK(three_d_state.normal_states[0].cracked);
    // Unloaded axes stay independent and uncracked.
    CHECK((!three_d_state.normal_states[1].cracked &&
           !three_d_state.normal_states[2].cracked));
    // The state exports one diagnostic crack.
    CHECK(three_d_state.num_cracks == 1);
}

TEST_CASE("pure shear gives an elastic shear response and no normal stress")
{
    ComponentwiseKentParkConcrete3D concrete{30.0, tension, 0.20};

    const auto shear = make_strain(0.0, 0.0, 0.0, 1.0e-3);
    const auto stress = concrete.compute_response(shear, {});
    CHECK(stress[3] > 0.0);
    CHECK((std::abs(stress[0]) < 1.0e-12 &&
           std::abs(stress[1]) < 1.0e-12 &&
           std::abs(stress[2]) < 1.0e-12));
}
