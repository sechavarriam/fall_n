// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Displacement protocols of quasi-static cyclic tests, in namespace fall_n::bc: the triangular
/// protocol cyclic_displacement, one or more full cycles per amplitude level, with its counters
/// cyclic_segment_count and cyclic_step_count; the sampled history sampled_displacement; and
/// three tables of amplitude levels in meters. Both protocols map the normalized protocol
/// coordinate p ∈ [0, 1] to a prescribed displacement.

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>

namespace fall_n::bc {

/// Amplitude levels of the cyclic protocol with a peak of 20 mm, in meters [L].
///
/// The four levels are 2.5, 5, 10 and 20 mm, each twice the one before. They ascend, so every
/// cycle goes past the peak of the cycle before it. The table holds the first four levels of
/// cyclic_amplitudes_50mm and of cyclic_amplitudes_100mm, so a run under a longer table
/// repeats this protocol before it goes further, and the runs compare on the shared levels.
inline constexpr std::array<double, 4> cyclic_amplitudes_20mm{0.0025, 0.0050, 0.0100, 0.0200};

/// Amplitude levels of the cyclic protocol with a peak of 50 mm, in meters [L].
///
/// The six levels are 2.5, 5, 10, 20, 35 and 50 mm: the four levels of the 20 mm table above,
/// then two steps of 15 mm. They ascend for the same reason, and the table holds the first six
/// levels of cyclic_amplitudes_100mm.
inline constexpr std::array<double, 6> cyclic_amplitudes_50mm{0.0025, 0.0050, 0.0100,
                                                              0.0200, 0.0350, 0.0500};

/// Amplitude levels of the cyclic protocol with a peak of 100 mm, in meters [L].
///
/// The nine levels are 2.5, 5, 10, 20, 35, 50, 65, 80 and 100 mm: the six levels of
/// cyclic_amplitudes_50mm, two more steps of 15 mm and a last step of 20 mm.
inline constexpr std::array<double, 9> cyclic_amplitudes_100mm{
    0.0025, 0.0050, 0.0100, 0.0200, 0.0350, 0.0500, 0.0650, 0.0800, 0.1000};

/// Number of linear segments of the triangular protocol, three per cycle [-].
///
/// \param num_levels  number of amplitude levels n [-]
/// \param num_cycles  cycles c per level [-]; 1 by default, and a value below 1 counts as 1
/// \return 3 n · max(c, 1), as an int
[[nodiscard]] inline constexpr int cyclic_segment_count(std::size_t num_levels,
                                                        std::size_t num_cycles = 1) noexcept
{
    return static_cast<int>(3 * num_levels * std::max<std::size_t>(num_cycles, 1));
}

/// Number of steps of the triangular protocol, the segments times the steps per segment [-].
///
/// A runner that advances p by 1/(3 n c m) per step lands on every turning point of the
/// protocol.
///
/// \param num_levels         number of amplitude levels n [-]
/// \param steps_per_segment  steps m per segment [-]; a value below 1 counts as 1
/// \param num_cycles         cycles c per level [-]; 1 by default, and a value below 1 counts
///                           as 1
/// \return 3 n · max(c, 1) · max(m, 1)
[[nodiscard]] inline constexpr int cyclic_step_count(std::size_t num_levels,
                                                     int steps_per_segment,
                                                     std::size_t num_cycles = 1) noexcept
{
    return cyclic_segment_count(num_levels, num_cycles) *
           ((steps_per_segment > 0) ? steps_per_segment : 1);
}

/// Triangular cyclic displacement protocol: c full cycles 0 → +A_k → −A_k → 0 per level k.
///
/// With n levels and c cycles per level the protocol has 3 n c segments, each 1/(3 n c) long
/// in p. With s = 3 n c · clamp(p, 0, 1), the segment is j = min(⌊s⌋, 3 n c − 1), the local
/// coordinate f = s − j ∈ [0, 1], the level k = ⌊j/(3 c)⌋ and A = A_k:
///
///     u(p) = f A            on the first segment of a cycle    (0 → +A)
///     u(p) = A (1 − 2 f)    on the second segment              (+A → −A)
///     u(p) = −A (1 − f)     on the third segment               (−A → 0)
///
/// u is continuous and piecewise linear. It is zero at p = 0, at p = 1 and at the end of every
/// cycle, and the peaks ±A_k of cycle i of level k (i = 0, …, c − 1) lie at
/// p = (3 (k c + i) + 1)/(3 n c) and p = (3 (k c + i) + 2)/(3 n c). The second segment covers
/// 2 A in the same length of p, so u moves twice as fast there. The function clamps p to
/// [0, 1], does not require ascending levels and is linear in them, so it works in any length
/// unit. With c = 1, the default, it is the protocol of one cycle per level.
///
/// \param p             normalized protocol coordinate [-], clamped to [0, 1]
/// \param amplitudes_m  amplitude levels A_k [L], meters in the tables of this file; positive
///                      levels give the cycle shape above
/// \param num_cycles    cycles c per level [-]; 1 by default, and a value below 1 counts as 1
/// \return the prescribed displacement u(p) [L], in the unit of the levels; 0 when
///         amplitudes_m is empty
inline double
cyclic_displacement(double p, std::span<const double> amplitudes_m, std::size_t num_cycles = 1)
{
    if (amplitudes_m.empty()) {
        return 0.0;
    }

    const auto cycles = static_cast<int>(std::max<std::size_t>(num_cycles, 1));
    const int n_seg = cyclic_segment_count(amplitudes_m.size(), num_cycles);
    const double t = std::clamp(p, 0.0, 1.0) * static_cast<double>(n_seg);
    const int seg = std::clamp(static_cast<int>(t), 0, n_seg - 1);
    const double f = t - static_cast<double>(seg);

    const int level = seg / (3 * cycles);
    const int phase = seg % 3;
    const double A = amplitudes_m[static_cast<std::size_t>(level)];

    switch (phase) {
    case 0:
        return f * A; // 0 → +A
    case 1:
        return A * (1.0 - 2.0 * f); // +A → −A
    case 2:
        return -A * (1.0 - f); // −A → 0
    default:
        return 0.0;
    }
}

/// Displacement history given by samples spaced uniformly in the protocol coordinate p.
///
/// With n samples, sample i sits at p_i = i/(n − 1) and the history is linear between samples:
/// with s = (n − 1) · clamp(p, 0, 1), i = min(⌊s⌋, n − 2) and f = s − i,
///
///     u(p) = u_i + f (u_{i+1} − u_i).
///
/// So p = i/(n − 1) returns sample i up to round-off, and a runner that takes n − 1 steps of
/// 1/(n − 1) in p reaches every sample as a step target.
///
/// \param p          normalized protocol coordinate [-], clamped to [0, 1]
/// \param samples_m  displacement samples u_i [L], meters by convention; n ≥ 2 for a history
/// \return u(p) [L], in the unit of the samples; 0 when samples_m is empty and the single
///         sample when n = 1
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
    const auto seg =
        std::clamp<std::size_t>(static_cast<std::size_t>(t), 0u, samples_m.size() - 2u);
    const double f = t - static_cast<double>(seg);

    return samples_m[seg] + f * (samples_m[seg + 1u] - samples_m[seg]);
}

} // namespace fall_n::bc
