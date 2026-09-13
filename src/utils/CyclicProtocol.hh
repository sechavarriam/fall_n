#pragma once
// =============================================================================
//  CyclicProtocol.hh
//
//  Triangular cyclic displacement protocol utilities.
//
//  Default overload:
//    Legacy geometric amplitudes {±2.5, ±5, ±10, ±20} mm.
//
//  Parameterised overload:
//    Any monotonically increasing set of absolute amplitudes expressed in
//    metres, e.g. {0.0025, 0.005, 0.010, 0.020, 0.035, 0.050}.
//
//  Each amplitude level has 3 segments: 0 → +A, +A → −A, −A → 0.
// =============================================================================

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>

namespace fall_n {

inline constexpr std::array<double, 4> kLegacyCyclicAmplitudesM{
    0.0025, 0.0050, 0.0100, 0.0200
};

inline constexpr std::array<double, 6> kExtendedValidationAmplitudesM{
    0.0025, 0.0050, 0.0100, 0.0200, 0.0350, 0.0500
};

inline constexpr std::array<double, 9> kExtended100ValidationAmplitudesM{
    0.0025, 0.0050, 0.0100, 0.0200, 0.0350, 0.0500, 0.0650, 0.0800, 0.1000
};

[[nodiscard]] inline constexpr int cyclic_segment_count(
    std::size_t num_levels) noexcept
{
    return static_cast<int>(3 * num_levels);
}

[[nodiscard]] inline constexpr int cyclic_step_count(
    std::size_t num_levels,
    int steps_per_segment) noexcept
{
    return cyclic_segment_count(num_levels)
         * ((steps_per_segment > 0) ? steps_per_segment : 1);
}

/// Cyclic displacement protocol for an explicit amplitude sequence.
/// @param p             Normalised pseudo-time in [0,1].
/// @param amplitudes_m  Absolute amplitude levels in metres.
/// @return              Prescribed displacement in metres.
inline double cyclic_displacement(double p, std::span<const double> amplitudes_m)
{
    if (amplitudes_m.empty()) {
        return 0.0;
    }

    const int n_seg = cyclic_segment_count(amplitudes_m.size());
    const double t = std::clamp(p, 0.0, 1.0) * static_cast<double>(n_seg);
    const int seg = std::clamp(static_cast<int>(t), 0, n_seg - 1);
    const double f = t - static_cast<double>(seg);

    const int level = seg / 3;
    const int phase = seg % 3;
    const double A = amplitudes_m[static_cast<std::size_t>(level)];

    switch (phase) {
    case 0:  return  f * A;                 // 0 → +A
    case 1:  return  A * (1.0 - 2.0 * f);  // +A → −A
    case 2:  return -A * (1.0 - f);        // −A → 0
    default: return 0.0;
    }
}

/// Backward-compatible legacy overload.
inline double cyclic_displacement(double p)
{
    return cyclic_displacement(p, std::span<const double>{kLegacyCyclicAmplitudesM});
}

/// Prescribed displacement history sampled uniformly in protocol time.
/// Linear interpolation between consecutive samples, so p = i/(n-1) hits
/// sample i exactly and every sample is a runtime target when the caller
/// uses (n-1) protocol steps.
/// @param p          Normalised pseudo-time in [0,1].
/// @param samples_m  Displacement samples in metres (n >= 2).
/// @return           Prescribed displacement in metres.
inline double sampled_displacement(double p, std::span<const double> samples_m)
{
    if (samples_m.empty()) {
        return 0.0;
    }
    if (samples_m.size() == 1u) {
        return samples_m.front();
    }

    const double n_seg = static_cast<double>(samples_m.size()) - 1.0;
    const double t = std::clamp(p, 0.0, 1.0) * n_seg;
    const auto seg = std::clamp<std::size_t>(
        static_cast<std::size_t>(t), 0u, samples_m.size() - 2u);
    const double f = t - static_cast<double>(seg);

    return samples_m[seg] + f * (samples_m[seg + 1u] - samples_m[seg]);
}

} // namespace fall_n
