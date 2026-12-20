// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Self-test of the test support headers.
#include "check.hh"
#include "fd.hh"
#include "paths.hh"
#include "rng.hh"

#include <Eigen/Dense>

#include <cmath>
#include <filesystem>
#include <fstream>

using fall_n::test::nearly_equal;

TEST_CASE("near uses the larger magnitude and an absolute floor")
{
    CHECK(nearly_equal(1.0, 1.0 + 1e-12, 1e-11));
    CHECK_FALSE(nearly_equal(1.0, 1.0 + 1e-9, 1e-11));
    CHECK(nearly_equal(0.0, 1e-14, 0.0, 1e-13));
    CHECK_FALSE(nearly_equal(0.0, std::nan(""), 1.0, 1.0));
    CHECK_NEAR(2.0, 2.0 * (1.0 + 1e-13), 1e-12);
}

TEST_CASE("worst_entry finds the largest relative difference")
{
    Eigen::Matrix2d a;
    a << 1.0, 2.0, 3.0, 4.0;
    Eigen::Matrix2d b = a;
    b(1, 0) = 3.3;
    const auto w = fall_n::test::worst_entry(a, b);
    CHECK(w.row == 1);
    CHECK(w.col == 0);
    CHECK_NEAR(w.err, 0.3 / 3.3, 1e-14);
    CHECK_MATRIX_NEAR(a, a, 0.0);
}

TEST_CASE("observed order of a second-order error")
{
    // e(h) = c h^2 on h and h/2
    CHECK_NEAR(fall_n::test::observed_order(4.0e-2, 1.0e-2, 2.0), 2.0, 1e-14);
}

TEST_CASE("SplitMix64 gives the reference sequence")
{
    // first outputs for seed 0, from the reference implementation
    fall_n::test::Rng rng(0);
    CHECK(rng.next() == 0xE220A8397B1DCDAFull);
    CHECK(rng.next() == 0x6E789E6AA1B965F4ull);
    CHECK(rng.next() == 0x06C45D188009454Full);
    fall_n::test::Rng r2(42);
    for (int k = 0; k < 1000; ++k) {
        const double u = r2.uniform();
        REQUIRE(u >= 0.0);
        REQUIRE(u < 1.0);
    }
}

TEST_CASE("fd_jacobian reproduces an analytical Jacobian")
{
    auto f = [](const Eigen::VectorXd& x) {
        Eigen::VectorXd y(2);
        y << x(0) * x(0) * x(1), std::sin(x(0)) + 3.0 * x(1);
        return y;
    };
    Eigen::VectorXd x(2);
    x << 0.7, -1.3;
    Eigen::MatrixXd exact(2, 2);
    exact << 2.0 * x(0) * x(1), x(0) * x(0), std::cos(x(0)), 3.0;
    CHECK_MATRIX_NEAR(fall_n::test::fd_jacobian(f, x), exact, 1e-8);
}

TEST_CASE("out_dir starts empty once per process and stays under the working directory")
{
    const auto dir = fall_n::test::out_dir("support.self_test");
    CHECK(dir.is_relative());
    CHECK(std::filesystem::is_empty(dir));
    std::ofstream(dir / "kept.txt") << "kept\n";
    // A later call in the same process keeps what the test wrote.
    CHECK(fall_n::test::out_dir("support.self_test") == dir);
    CHECK(std::filesystem::exists(dir / "kept.txt"));
}

TEST_CASE("data resolves the shipped inputs")
{
    CHECK(std::filesystem::exists(fall_n::test::data("schema.txt")));
}
