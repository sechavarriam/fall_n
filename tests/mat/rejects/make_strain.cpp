// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// mat::make_strain builds a strain object from the measures of a continuum point and writes it
// through set_strain(v) or set_components(v). A strain type with neither is rejected.

#include <cstddef>

#include <fall_n/kin/Measures.hh>
#include <fall_n/mat/DeformationLaw.hh>

namespace fall_n_test {

// Models mat::KinematicMeasure, read only.
struct ReadOnlyStrain {
    static constexpr std::size_t num_components = 1;
    static constexpr std::size_t dim = 1;
    double value{0.0};

    [[nodiscard]] double operator[](std::size_t) const { return value; }
    [[nodiscard]] double components() const { return value; }
};

double axial_strain(const fall_n::kin::Measures<1>& measures)
{
    return fall_n::mat::make_strain<ReadOnlyStrain>(measures)[0];
}

} // namespace fall_n_test
