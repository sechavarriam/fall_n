// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// mat::initial_tangent evaluates the virgin tangent of a law. A law that commits its history
// inside itself cannot be evaluated without that history from outside, so it has to provide
// initial_tangent(); this one does not.

#include <fall_n/mat/Law.hh>
#include <fall_n/mat/LinearElastic3D.hh>

namespace fall_n_test {

struct SelfCommitting : fall_n::mat::LinearElastic3D {
    using LinearElastic3D::LinearElastic3D;
    void commit(const strain_type&) {}
};

SelfCommitting::tangent_type virgin_tangent(const SelfCommitting& law)
{
    return fall_n::mat::initial_tangent(law);
}

} // namespace fall_n_test
