// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the component access of VoigtVector and of Strain and Stress for N = 1, 3 and 6.

#include <fall_n/mat/spaces.hh>

#include <Eigen/Dense>

#include "doctest.h"

#include <cstddef>
#include <utility>

namespace {

template <class V>
concept ViewsTemporary = requires(V&& v) { std::move(v).vector(); };

// The N numbers 1, 2, ..., N.
template <std::size_t N>
Eigen::Matrix<double, N, 1> ramp()
{
    return Eigen::Matrix<double, N, 1>::LinSpaced(1.0, static_cast<double>(N));
}

} // namespace

TEST_CASE_TEMPLATE("vector() views the same components as components()",
                   V,
                   fall_n::mat::Strain<3>,
                   fall_n::mat::Strain<6>,
                   fall_n::mat::Stress<3>,
                   fall_n::mat::Stress<6>)
{
    V v;
    v.set_components(ramp<V::num_components>());
    CHECK(v.vector() == ramp<V::num_components>());
    CHECK(v.vector().data() == v.data());
    // A view of a temporary would dangle.
    CHECK_FALSE(ViewsTemporary<V>);
}

TEST_CASE_TEMPLATE("the three setters take an Eigen column for every N",
                   S,
                   fall_n::mat::Strain<1>,
                   fall_n::mat::Strain<3>,
                   fall_n::mat::Strain<6>)
{
    constexpr std::size_t N = S::num_components;
    const auto v = ramp<N>();
    S a, b, c;
    a.set_components(v);
    b.set_vector(v);
    c.set_strain(v);
    fall_n::mat::Stress<N> s;
    s.set_stress(v);
    // An expression of the same size works like a matrix.
    S d;
    d.set_strain(2.0 * v - v);
    for (std::size_t i = 0; i < N; ++i) {
        CHECK(a[i] == v[i]);
        CHECK(b[i] == v[i]);
        CHECK(c[i] == v[i]);
        CHECK(s[i] == v[i]);
        CHECK(d[i] == v[i]);
    }
}

TEST_CASE("the uniaxial carrier takes a scalar and a product of 1 x 1 size")
{
    fall_n::mat::Strain<1> e;
    e.set_components(2.0);
    CHECK(e.components() == 2.0);

    const Eigen::Vector3d a{1.0, 2.0, 3.0};
    e.set_strain(a.transpose() * a);
    CHECK(e.components() == 14.0);
}
