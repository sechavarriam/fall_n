#ifndef FALL_N_STRUCTURAL_MASS_POLICY_HH
#define FALL_N_STRUCTURAL_MASS_POLICY_HH

#include <string_view>

namespace fall_n::elem {

/// Mass representation used by structural elements in dynamic analyses.
///
/// The policy is deliberately separated from the element kinematics: the same
/// Timoshenko interpolation may be audited with a consistent mass, a classical
/// row-sum lumping, or a positive nodal lumping.  This is essential when
/// comparing against external solvers whose default inertial carriers are
/// often nodal rather than high-order element-consistent.
enum class Lumping {
    consistent,
    row_sum,
    nodal,
};

[[nodiscard]] inline constexpr std::string_view
to_string(Lumping policy) noexcept
{
    switch (policy) {
    case Lumping::consistent:
        return "consistent";
    case Lumping::row_sum:
        return "row_sum_lumped";
    case Lumping::nodal:
        return "positive_nodal_lumped";
    }
    return "unknown";
}

[[nodiscard]] inline constexpr bool
is_lumped(Lumping policy) noexcept
{
    return policy == Lumping::row_sum ||
           policy == Lumping::nodal;
}

}  // namespace fall_n::elem

#endif // FALL_N_STRUCTURAL_MASS_POLICY_HH
