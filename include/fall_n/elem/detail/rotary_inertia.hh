// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// elem::detail::section_inertia and elem::detail::rotary_inertia, the second moments of area of
/// a beam section and its rotary inertia in global axes, with which the beam elements give the
/// lumped mass of their rotations.

#include <algorithm>

#include <Eigen/Core>

#include <fall_n/mat/SectionSnapshot.hh>

namespace fall_n::elem::detail {

/// Second moments of area (I_y, I_z) of a beam section about its local axes [L⁴].
///
/// They are the ones that the section reports. A section of fibers reports its area alone, and
/// its moments are then the sums of its fibers, I_y = Σ_f A_f z_f² and I_z = Σ_f A_f y_f², scaled
/// to the area that the section reports. Both are zero for a section with neither. The moment of
/// a 2D section is their sum, since it reports I_y alone and its fibers have z_f = 0.
///
/// \param section  snapshot of the section, with its beam block
/// \pre section.beam has a value (not checked)
[[nodiscard]] inline Eigen::Vector2d section_inertia(const mat::SectionSnapshot& section)
{
    const mat::BeamSnapshot& beam = *section.beam;
    Eigen::Vector2d inertia{beam.inertia_y, beam.inertia_z};
    if (!inertia.isZero(0.0)) {
        return inertia;
    }
    double area = 0.0;
    for (const mat::FiberSample& fiber : section.fibers) {
        area += fiber.area;
        inertia[0] += fiber.area * fiber.z * fiber.z;
        inertia[1] += fiber.area * fiber.y * fiber.y;
    }
    if (area > 0.0) {
        inertia *= beam.area / area;
    }
    return inertia;
}

/// Diagonal in global axes of the inertia tensor of a beam section, for the rotations of a node
/// [L⁴].
///
/// The tensor is diag(I_y + I_z, I_y, I_z) in the local axes of the beam, and entry k of the
/// result is Σ_j R_jk² D_j. It is exact for a beam along a global axis and keeps the trace of the
/// tensor for any other. The bending entries I_y and I_z are raised to least · A where they are
/// smaller, and the entry of the torsion keeps the inertia of the section.
///
/// \param section  snapshot of the section, with its beam block
/// \param R        frame of the beam, with the local axes in its rows [-]
/// \param least    least squared radius of gyration of the bending rotations [L²], 0 for none
/// \pre section.beam has a value (not checked)
[[nodiscard]] inline Eigen::Vector3d
rotary_inertia(const mat::SectionSnapshot& section, const Eigen::Matrix3d& R, double least)
{
    const Eigen::Vector2d area_moments = section_inertia(section);
    const double floor = least * section.beam->area;
    const Eigen::Vector3d inertia{area_moments.sum(), std::max(area_moments[0], floor),
                                  std::max(area_moments[1], floor)};
    return R.cwiseAbs2().transpose() * inertia;
}

} // namespace fall_n::elem::detail
