// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// mat::BandLength, the length that a softening law reads from the host of its points: the width
/// of the band over which the fracture energy is spread [BazantOh1983_CrackBandConcrete]. It is
/// the host context of the laws with a crack band. The sources that compute it from a mesh cell
/// are in <fall_n/mat/band_sources.hh>.

namespace fall_n::mat {

/// Length of the band over which a softening law spreads its fracture energy, at one point.
///
/// It belongs to the place of the point, not to the material: a law declares it as its
/// host_context_type and reads in.host_context.value, and a source computes it for each point
/// from the host, such as mat::LargestSideBand from the cell. A point without a source reads the
/// neutral context of its law, which the law takes from its parameters.
///
/// The value is in the length unit of the law: the one in which its fracture energy over its
/// tensile strength is a length, G_f / f_t [L].
struct BandLength {
    /// The length [L], in the length unit of the law.
    double value{0.0};

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const BandLength&) const = default;
};

} // namespace fall_n::mat
