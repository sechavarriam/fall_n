// Unit tests for the parameterised triangular cyclic displacement protocol.

#include "../src/utils/CyclicProtocol.hh"

#include "doctest.h"

#include <cmath>
#include <span>

namespace {

bool approx(double a, double b, double tol = 1e-10) {
    return std::abs(a - b) < tol;
}

template <typename Fn>
void check_endpoints(Fn&& fn) {
    CHECK(approx(fn(0.0), 0.0));
    CHECK(approx(fn(1.0), 0.0));
}

template <typename Fn>
void check_peak_amplitudes(std::span<const double> amps, Fn&& fn) {
    const int n_seg = fall_n::cyclic_segment_count(amps.size());
    for (std::size_t k = 0; k < amps.size(); ++k) {
        const double A = amps[k];
        const double p_pos = static_cast<double>(3 * static_cast<int>(k) + 1) / n_seg;
        const double p_neg = static_cast<double>(3 * static_cast<int>(k) + 2) / n_seg;
        const double p_zero = static_cast<double>(3 * static_cast<int>(k) + 3) / n_seg;
        CHECK(approx(fn(p_pos), +A, 1e-12));
        CHECK(approx(fn(p_neg), -A, 1e-12));
        CHECK(approx(fn(p_zero), 0.0, 1e-12));
    }
}

template <typename Fn>
void check_cycle_symmetry(std::span<const double> amps, Fn&& fn) {
    const int n_seg = fall_n::cyclic_segment_count(amps.size());
    for (std::size_t k = 0; k < amps.size(); ++k) {
        const double p_asc = (3.0 * static_cast<double>(k) + 0.5) / static_cast<double>(n_seg);
        const double p_desc = (3.0 * static_cast<double>(k) + 1.25) / static_cast<double>(n_seg);
        CHECK(approx(fn(p_asc), fn(p_desc), 1e-12));
    }
}

template <typename Fn>
void check_monotonicity(std::span<const double> amps, Fn&& fn) {
    constexpr int N = 4000;
    const int n_seg = fall_n::cyclic_segment_count(amps.size());
    // ascending, descending and returning branch of each cycle
    for (std::size_t k = 0; k < amps.size(); ++k) {
        for (int branch = 0; branch < 3; ++branch) {
            bool ok = true;
            for (int i = 0; i < N; ++i) {
                const double p0 = (3.0 * static_cast<double>(k) + branch
                                   + static_cast<double>(i) / N) / static_cast<double>(n_seg);
                const double p1 = (3.0 * static_cast<double>(k) + branch
                                   + static_cast<double>(i + 1) / N) / static_cast<double>(n_seg);
                ok = ok && (branch == 1 ? fn(p1) < fn(p0) + 1e-15 : fn(p1) > fn(p0) - 1e-15);
            }
            INFO("cycle " << k << ", branch " << branch);
            CHECK(ok);
        }
    }
}

constexpr auto legacy = std::span<const double>{fall_n::kLegacyCyclicAmplitudesM};
constexpr auto extended = std::span<const double>{fall_n::kExtendedValidationAmplitudesM};

}  // namespace

TEST_CASE("default overload equals the 20-amplitude protocol") {
    for (int i = 0; i <= 200; ++i) {
        const double p = static_cast<double>(i) / 200.0;
        CHECK(approx(fall_n::cyclic_displacement(p), fall_n::cyclic_displacement(p, legacy), 1e-15));
    }
}

TEST_CASE("protocol shape") {
    auto legacy_fn = [](double p) { return fall_n::cyclic_displacement(p); };
    auto extended_fn = [](double p) { return fall_n::cyclic_displacement(p, extended); };

    SUBCASE("20 amplitudes") {
        check_endpoints(legacy_fn);
        check_peak_amplitudes(legacy, legacy_fn);
        check_cycle_symmetry(legacy, legacy_fn);
        check_monotonicity(legacy, legacy_fn);
    }
    SUBCASE("50 amplitudes") {
        check_endpoints(extended_fn);
        check_peak_amplitudes(extended, extended_fn);
        check_cycle_symmetry(extended, extended_fn);
        check_monotonicity(extended, extended_fn);
    }
}

TEST_CASE("known values") {
    CHECK(approx(fall_n::cyclic_displacement(1.0 / 24.0), 0.00125));
    CHECK(approx(fall_n::cyclic_displacement(1.0 / 12.0), 0.0025));
    CHECK(approx(fall_n::cyclic_displacement(11.0 / 12.0), -0.020));

    const int n_seg = fall_n::cyclic_segment_count(extended.size());
    const double p_pos_50 = static_cast<double>(3 * 5 + 1) / n_seg;
    const double p_neg_50 = static_cast<double>(3 * 5 + 2) / n_seg;
    CHECK(approx(fall_n::cyclic_displacement(p_pos_50, extended), 0.050));
    CHECK(approx(fall_n::cyclic_displacement(p_neg_50, extended), -0.050));
}
