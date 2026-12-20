// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// A law that reads kin::Measures itself has to answer both stress(kin) and tangent(kin), or the
// point would evaluate the stress and its tangent from different strains. This law has
// stress(kin) only.

#include <fall_n/kin/Measures.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/StressUpdate.hh>

namespace fall_n_test {

struct StressOnly : fall_n::mat::LinearElastic3D {
    using LinearElastic3D::LinearElastic3D;
    using LinearElastic3D::stress;
    [[nodiscard]] stress_type stress(const fall_n::kin::Measures<3>&) const { return {}; }
};

StressOnly::stress_type evaluate(const fall_n::mat::ElasticMaterial<StressOnly>& site,
                                 const fall_n::kin::Measures<3>& measures)
{
    return fall_n::mat::ElasticUpdate{}.stress(site, measures);
}

} // namespace fall_n_test
