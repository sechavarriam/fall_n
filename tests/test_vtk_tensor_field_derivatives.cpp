// Tests for the scalar invariants derived from stress and strain tensors for VTK output.

#include <cmath>

#include "doctest.h"

#include "src/post-processing/VTK/VTKTensorFieldDerivatives.hh"

// Passes when |a - b| <= tol (default 1e-12).
#define CHECK_WITHIN_TOL(a, b, tol)                                               \
    do {                                                                          \
        const double within_a_ = (a);                                             \
        const double within_b_ = (b);                                             \
        INFO(#a " = " << within_a_ << ", " #b " = " << within_b_ << ", tol = " << (tol)); \
        CHECK(std::abs(within_a_ - within_b_) <= (tol));                          \
    } while (false)
#define CHECK_WITHIN(a, b) CHECK_WITHIN_TOL(a, b, 1.0e-12)

TEST_CASE("Voigt component suffixes") {
    constexpr auto suffixes3 =
        fall_n::vtk::detail::voigt_component_suffixes<3>();
    static_assert(suffixes3.size() == 6);
    static_assert(suffixes3[0] == "xx");
    static_assert(suffixes3[5] == "xy");

    constexpr auto suffixes2 =
        fall_n::vtk::detail::voigt_component_suffixes<2>();
    static_assert(suffixes2.size() == 3);
    static_assert(suffixes2[2] == "xy");
}

TEST_CASE("stress scalars for uniaxial stress") {
    const double sigma[6] = {100.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const auto scalars =
        fall_n::vtk::detail::derive_stress_field_scalars<3>(sigma);

    CHECK_WITHIN(scalars.trace, 100.0);
    CHECK_WITHIN(scalars.mean_stress, 100.0 / 3.0);
    CHECK_WITHIN(scalars.hydrostatic_stress, 100.0 / 3.0);
    CHECK_WITHIN(scalars.pressure, -100.0 / 3.0);
    CHECK_WITHIN(scalars.von_mises, 100.0);
    CHECK_WITHIN(scalars.beltrami_haigh, 100.0);
    CHECK_WITHIN(scalars.J2, 10000.0 / 3.0);
    CHECK_WITHIN(scalars.octahedral_shear_stress,
                 std::sqrt(2.0 / 9.0) * 100.0);
}

TEST_CASE("stress scalars for hydrostatic stress") {
    const double sigma[6] = {80.0, 80.0, 80.0, 0.0, 0.0, 0.0};
    const auto scalars =
        fall_n::vtk::detail::derive_stress_field_scalars<3>(sigma);

    CHECK_WITHIN(scalars.von_mises, 0.0);
    CHECK_WITHIN(scalars.beltrami_haigh, 0.0);
    CHECK_WITHIN(scalars.triaxiality, 0.0);
    CHECK_WITHIN(scalars.hydrostatic_stress, 80.0);
}

TEST_CASE("strain scalars use engineering Voigt notation") {
    const double strain[6] = {0.06, 0.00, 0.00, 0.00, 0.00, 0.00};
    const auto scalars =
        fall_n::vtk::detail::derive_strain_field_scalars<3>(strain);

    CHECK_WITHIN(scalars.trace, 0.06);
    CHECK_WITHIN(scalars.volumetric_strain, 0.06);
    CHECK_WITHIN(scalars.deviatoric_norm,
                 std::sqrt(2.0 / 3.0) * 0.06);
    CHECK_WITHIN(scalars.equivalent_strain, 0.04);
}

TEST_CASE("strain scalars for pure hydrostatic strain") {
    const double strain[6] = {0.02, 0.02, 0.02, 0.0, 0.0, 0.0};
    const auto scalars =
        fall_n::vtk::detail::derive_strain_field_scalars<3>(strain);

    CHECK_WITHIN(scalars.trace, 0.06);
    CHECK_WITHIN(scalars.deviatoric_norm, 0.0);
    CHECK_WITHIN(scalars.equivalent_strain, 0.0);
}
