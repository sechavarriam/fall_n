#ifndef FALL_N_XFEM_CRACK_KINEMATICS_HH
#define FALL_N_XFEM_CRACK_KINEMATICS_HH

// =============================================================================
//  CrackKinematics.hh — interface (crack) kinematics for the cohesive stack
// =============================================================================
//
//  Decomposes a displacement jump across a crack into normal/tangential parts
//  and derives the scalar measures the cohesive law consumes.
//
//  Conventions:
//    - effective_mixed_mode_separation uses `mode_mixity_weight` as the β
//      factor in  δ_eff = sqrt(⟨δ_n⟩² + β² |δ_t|²)  with a Macaulay bracket
//      ⟨·⟩ on the normal opening: compression (δ_n < 0) contributes no
//      effective separation.  Larger β weights sliding relative to opening.
//    - UNITS: crack_band_opening_mm takes and returns millimetres, whereas the
//      rest of the cohesive stack (CohesiveCrackLaw.hh) works in metres.  Do
//      not mix them — a metre/mm confusion is a 1000× error.
//
// =============================================================================

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace fall_n::xfem {

struct CrackJumpKinematics {
    Eigen::Vector3d normal = Eigen::Vector3d::UnitX();
    Eigen::Vector3d jump = Eigen::Vector3d::Zero();
    double normal_opening{0.0};
    Eigen::Vector3d tangential_jump = Eigen::Vector3d::Zero();
};

}  // namespace fall_n::xfem

namespace fall_n::xfem::detail {

[[nodiscard]] inline Eigen::Vector3d normalized_crack_normal(
    const Eigen::Vector3d& crack_normal)
{
    const double n_norm = crack_normal.norm();
    if (n_norm <= 1.0e-14) {
        throw std::invalid_argument("Crack kinematics requires a non-zero normal.");
    }
    return crack_normal / n_norm;
}

}  // namespace fall_n::xfem::detail

namespace fall_n::xfem {

[[nodiscard]] inline CrackJumpKinematics split_crack_jump(
    const Eigen::Vector3d& crack_normal,
    const Eigen::Vector3d& jump)
{
    CrackJumpKinematics out{};
    out.normal = detail::normalized_crack_normal(crack_normal);
    out.jump = jump;
    out.normal_opening = out.normal.dot(jump);
    out.tangential_jump = jump - out.normal_opening * out.normal;
    return out;
}

[[nodiscard]] inline double effective_mixed_mode_separation(
    double normal_opening,
    const Eigen::Vector3d& tangential_jump,
    double mode_mixity_weight)
{
    const double opening = std::max(normal_opening, 0.0);
    const double slip = tangential_jump.norm();
    return std::sqrt(opening * opening +
                     mode_mixity_weight * mode_mixity_weight * slip * slip);
}

[[nodiscard]] inline double crack_band_opening_mm(
    double equivalent_crack_strain,
    double characteristic_length_mm) noexcept
{
    return std::max(equivalent_crack_strain, 0.0) *
           std::max(characteristic_length_mm, 0.0);
}

} // namespace fall_n::xfem

#endif // FALL_N_XFEM_CRACK_KINEMATICS_HH
