// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// RadialReturn, the default return algorithm of mat::Plasticity, is the closed form for a
// hardening law with a constant modulus. A law whose modulus varies, here a saturating one,
// needs NewtonReturn<>, and its evaluation through RadialReturn is rejected.

#include <cmath>

#include <fall_n/mat/spaces.hh>
#include <fall_n/mat/Plasticity.hh>

namespace fall_n_test {

// sigma_y = s_inf - (s_inf - s_0) exp(-b eps_bar_p), with s_0 = 1, s_inf = 2 and b = 10.
struct SaturatingHardening {
    using variables_type = fall_n::mat::IsotropicVariables;

    [[nodiscard]] double yield_stress(const variables_type& state) const
    {
        return 2.0 - std::exp(-10.0 * state.eps_bar_p);
    }
    [[nodiscard]] double modulus(const variables_type& state) const
    {
        return 10.0 * std::exp(-10.0 * state.eps_bar_p);
    }
    [[nodiscard]] variables_type evolve(const variables_type& state, double delta_gamma) const
    {
        return variables_type{state.eps_bar_p + std::sqrt(2.0 / 3.0) * delta_gamma};
    }
};

using Law =
    fall_n::mat::Plasticity<fall_n::mat::Solid3D, fall_n::mat::VonMises, SaturatingHardening>;

Law::stress_type
evaluate(const Law& law, const Law::strain_type& strain, const Law::variables_type& alpha)
{
    Law::stress_type stress{};
    Law::variables_type next{};
    fall_n::mat::TrialDataOf<Law> unused{};
    fall_n::mat::LawOutput<Law> out{stress, next, unused, nullptr};
    (void)law.respond(fall_n::mat::LawInput<Law>{strain, alpha, fall_n::mat::Absent{}}, out);
    return stress;
}

} // namespace fall_n_test
