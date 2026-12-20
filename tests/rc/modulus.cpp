// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests rc::aci_modulus, rc::nsr10_modulus and rc::bar_modulus_MPa against hand values of
// ACI 318-19 §19.2.2.1 and NSR-10 C.8.5.1, CR8.5.1 and C.8.5.2.
//
// f'c = 25 MPa gives √f'c = 5, and w_c = 2304 kg/m³ = 48² gives w_c^1.5 = 110 592, so every
// expected value below is a product of exact numbers.

#include "check.hh"
#include "doctest.h"

#include <fall_n/rc/modulus.hh>

namespace {

using fall_n::rc::Aggregate;
using fall_n::rc::aci_modulus;
using fall_n::rc::nsr10_modulus;

constexpr double fc = 25.0;   // MPa, √fc = 5
constexpr double wc = 2304.0; // kg/m³, wc^1.5 = 110 592

} // namespace

TEST_CASE("aci_modulus follows ACI 318-19 19.2.2.1")
{
    CHECK(aci_modulus(fc) == doctest::Approx(23'500.0).epsilon(1e-14));
    CHECK(aci_modulus(fc, wc) == doctest::Approx(110'592.0 * 0.043 * 5.0).epsilon(1e-14));
    // the density form at the end of its range
    CHECK(aci_modulus(fc, 1440.0) > 0.0);
    CHECK(aci_modulus(fc, 2560.0) > 0.0);
}

TEST_CASE("nsr10_modulus follows the NSR-10 commentary CR8.5.1")
{
    CHECK(nsr10_modulus(fc, Aggregate::igneous) == doctest::Approx(27'500.0).epsilon(1e-14));
    CHECK(nsr10_modulus(fc, Aggregate::metamorphic) == doctest::Approx(23'500.0).epsilon(1e-14));
    CHECK(nsr10_modulus(fc, Aggregate::sedimentary) == doctest::Approx(18'000.0).epsilon(1e-14));
    CHECK(nsr10_modulus(fc, Aggregate::unspecified) == doctest::Approx(19'500.0).epsilon(1e-14));

    const double w = 110'592.0 * 5.0; // wc^1.5 √fc
    CHECK(nsr10_modulus(fc, wc, Aggregate::igneous) == doctest::Approx(w * 0.047).epsilon(1e-14));
    CHECK(nsr10_modulus(fc, wc, Aggregate::metamorphic) ==
          doctest::Approx(w * 0.041).epsilon(1e-14));
    CHECK(nsr10_modulus(fc, wc, Aggregate::sedimentary) ==
          doctest::Approx(w * 0.031).epsilon(1e-14));
    CHECK(nsr10_modulus(fc, wc, Aggregate::unspecified) ==
          doctest::Approx(w * 0.034).epsilon(1e-14));
}

TEST_CASE("the metamorphic NSR-10 value equals the ACI normal-density expression")
{
    for (double f : {17.0, 21.0, 28.0, 35.0, 42.0})
        CHECK(nsr10_modulus(f, Aggregate::metamorphic) == aci_modulus(f));
}

TEST_CASE("bar_modulus_MPa is the 200 000 MPa of ACI 318-19 and NSR-10 C.8.5.2")
{
    static_assert(fall_n::rc::bar_modulus_MPa == 200'000.0);
    CHECK(fall_n::rc::bar_modulus_MPa == 200'000.0);
}

TEST_CASE("arguments outside their range throw")
{
    CHECK_THROWS_KIND((void)aci_modulus(0.0), fall_n::ErrorKind::input);
    CHECK_THROWS_KIND((void)aci_modulus(-28.0), fall_n::ErrorKind::input);
    CHECK_THROWS_KIND((void)nsr10_modulus(0.0, Aggregate::igneous), fall_n::ErrorKind::input);

    // the code expression holds up to 2560 kg/m³, the NSR-10 correlation up to 2460
    CHECK_NOTHROW((void)aci_modulus(fc, 2500.0));
    CHECK_THROWS_KIND((void)nsr10_modulus(fc, 2500.0, Aggregate::metamorphic),
                      fall_n::ErrorKind::input);
    CHECK_THROWS_KIND((void)aci_modulus(fc, 1400.0), fall_n::ErrorKind::input);
    CHECK_THROWS_KIND((void)aci_modulus(fc, 2600.0), fall_n::ErrorKind::input);

    // a strength and a unit mass passed in the wrong order are caught by the ranges
    CHECK_THROWS_KIND((void)aci_modulus(2400.0, 28.0), fall_n::ErrorKind::input);
    CHECK_THROWS_KIND((void)nsr10_modulus(2400.0, 28.0, Aggregate::unspecified),
                      fall_n::ErrorKind::input);
}

TEST_CASE("Aggregate has a label for every enumerator")
{
    using fall_n::util::to_string;
    CHECK(to_string(Aggregate::igneous) == "igneous");
    CHECK(to_string(Aggregate::unspecified) == "unspecified");
    CHECK(fall_n::util::from_string<Aggregate>("sedimentary") == Aggregate::sedimentary);
}
