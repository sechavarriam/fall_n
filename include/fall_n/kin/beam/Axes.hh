// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Element frame of the 2-node beam element, kin::beam::Axes: the triad of local axes and the
/// chord length.

#include <cstddef>

#include <Eigen/Dense>

namespace fall_n::kin::beam {

/// Element frame of a beam: the triad of local axes and the chord length.
///
/// Row i of R is the local axis e_i in global components, so R is orthogonal and maps global to
/// local components, v_local = R v_global. A reference frame has length L₀; the current frame of
/// the corotational beam has the current chord length l.
/// \tparam Dim space dimension, 2 or 3.
template <std::size_t Dim>
struct Axes {
    Eigen::Matrix<double, Dim, Dim> R; ///< rows: local axes e_i in global components [-]
    double length{0.0};                ///< chord length between the two nodes [L]
};

} // namespace fall_n::kin::beam
