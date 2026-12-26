// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Positive control of the constitutive checks, one accepted counterpart for each rejection of
// tests/mat/rejects: J2 plasticity in 3D and uniaxial stress, a saturating hardening law through
// NewtonReturn<>, a self-committing law that provides initial_tangent(), a site with commit(k)
// and a strain type with set_strain(v).

#include <cmath>
#include <cstddef>

#include <fall_n/kin/Measures.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mat/DeformationLaw.hh>
#include <fall_n/mat/Law.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mat/Strain.hh>
#include <fall_n/mat/sample_curve.hh>

namespace fall_n_test {

namespace mat = fall_n::mat;

static_assert(sizeof(mat::J2Plasticity<mat::Solid3D>) > 0);
static_assert(sizeof(mat::J2Plasticity<mat::Uniaxial>) > 0);

// sigma_y = s_inf - (s_inf - s_0) exp(-b eps_bar_p), with s_0 = 1, s_inf = 2 and b = 10.
struct SaturatingHardening {
    using state_type = fall_n::mat::IsotropicHardeningState;

    [[nodiscard]] double yield_stress(const state_type& state) const
    {
        return 2.0 - std::exp(-10.0 * state.eps_bar_p);
    }
    [[nodiscard]] double modulus(const state_type& state) const
    {
        return 10.0 * std::exp(-10.0 * state.eps_bar_p);
    }
    [[nodiscard]] state_type evolve(const state_type& state, double delta_gamma) const
    {
        return state_type{state.eps_bar_p + std::sqrt(2.0 / 3.0) * delta_gamma};
    }
};

using SaturatingLaw = mat::Plasticity<mat::Solid3D,
                                      mat::VonMises,
                                      SaturatingHardening,
                                      mat::AssociatedFlow,
                                      mat::EquivalentYield,
                                      mat::NewtonReturn<>>;

SaturatingLaw::stress_type evaluate(const SaturatingLaw& law,
                                    const SaturatingLaw::strain_type& strain,
                                    const SaturatingLaw::state_type& alpha)
{
    return law.stress(strain, alpha);
}

struct SelfCommitting : mat::LinearElastic3D {
    using LinearElastic3D::LinearElastic3D;
    void commit(const strain_type&) {}
    [[nodiscard]] tangent_type initial_tangent() const { return tangent(); }
};

SelfCommitting::tangent_type virgin_tangent(const SelfCommitting& law)
{
    return mat::initial_tangent(law);
}

struct CommittingSite {
    double committed{0.0};
    void commit(double k) { committed = k; }
};

void advance(CommittingSite& site)
{
    mat::commit_protocol_step(site, 1.0e-3);
}

double axial_strain(const fall_n::kin::Measures<1>& measures)
{
    return mat::make_strain<mat::Strain<1>>(measures)[0];
}

} // namespace fall_n_test
