// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// A driven law that reads kin::Measures itself has to answer stress(kin, alpha),
// tangent(kin, alpha) and commit(alpha, kin) together, or the point would read the measures in
// one operation and the strain in another. This law has stress(kin, alpha) only.

#include <fall_n/kin/Measures.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mat/StressUpdate.hh>

namespace fall_n_test {

struct StressOnly : fall_n::mat::J2Plasticity<fall_n::mat::Solid3D> {
    using Plasticity::stress;
    [[nodiscard]] stress_type stress(const fall_n::kin::Measures<3>&, const state_type&) const
    {
        return {};
    }
};

StressOnly::stress_type evaluate(const fall_n::mat::InelasticMaterial<StressOnly>& site,
                                 const fall_n::kin::Measures<3>& measures)
{
    return fall_n::mat::InelasticUpdate{}.stress(site, measures);
}

} // namespace fall_n_test
