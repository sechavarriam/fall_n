// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// elem::PointSnapshot, a copy of the state of one integration point.

#include <array>

#include <Eigen/Core>

namespace fall_n::elem {

/// Read-only copy of the state of one integration point, for crack and damage queries.
///
/// Element::point_snapshots and ElementRef::point_snapshots return one per material point, so a
/// model that mixes element types reports crack and damage data without typed access to its
/// elements. The copy holds
/// values only and stays valid when the element changes or is destroyed. A field that the
/// material does not report keeps the default given here. The sizes are those of a
/// three-dimensional point, six Voigt components and three crack slots, and a point of a one- or
/// two-dimensional element fills the entries of its own components.
struct PointSnapshot {
    /// Position x of the integration point in global coordinates [L], as the cell placed it
    /// when it set up its integration points; the coordinates that the cell does not have, and
    /// all three when the element exposes no cell, are zero.
    Eigen::Vector3d position{Eigen::Vector3d::Zero()};
    /// Stress in the Voigt order [σ_xx, σ_yy, σ_zz, σ_yz, σ_xz, σ_xy] [F/L²]. A
    /// three-dimensional point fills all six entries, a plane point (σ_xx, σ_yy, σ_xy) the
    /// entries 0, 1 and 5, and a uniaxial point σ_xx the entry 0; the other entries are zero.
    Eigen::Vector<double, 6> stress{Eigen::Vector<double, 6>::Zero()};
    /// Strain in the Voigt order of stress, with engineering shear [-], filled the same way.
    Eigen::Vector<double, 6> strain{Eigen::Vector<double, 6>::Zero()};

    /// Scalar damage d of the material [-]; 0 when the material reports none.
    double damage{0.0};
    /// True when the material reports a scalar damage, so that damage is meaningful.
    bool has_damage{false};
    /// Number of smeared cracks at the point, 0 to 3.
    int num_cracks{0};
    /// True when the material reports the fracturing history invariants peak_normal and
    /// peak_shear (mat::FieldSnapshot::has_fracture_history).
    bool has_history{false};
    /// First fracturing history invariant [F/L²], mat::FieldSnapshot::peak_normal; its
    /// peak_measure says which invariant it is. 0 when absent.
    double peak_normal{0.0};
    /// Second fracturing history invariant [F/L²], mat::FieldSnapshot::peak_shear; 0 when absent.
    double peak_shear{0.0};

    /// Unit normal of each crack, in the frame of the strain components; zero for a crack that
    /// does not exist.
    std::array<Eigen::Vector3d, 3> crack_normals{Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                                                 Eigen::Vector3d::Zero()};
    /// Opening strain of each crack, normal to its faces [-]: a strain, not a displacement.
    /// Zero for a crack that does not exist.
    std::array<double, 3> crack_openings{0.0, 0.0, 0.0};
    /// Largest opening strain that each crack has reached [-]; the current opening strain when
    /// the material does not report it.
    std::array<double, 3> crack_opening_max{0.0, 0.0, 0.0};
    /// Closure state of each crack: true when closed, and also when the material reports no
    /// closure flag.
    std::array<bool, 3> crack_closed{true, true, true};
};

} // namespace fall_n::elem
