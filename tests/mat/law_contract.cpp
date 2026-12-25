// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests that the laws of the library keep the contract of mat::ConstitutiveLaw, and that respond
// gives the bits of the stress, the tangent and the commit that a law evaluates from an external
// history. The strain paths join random steps with the cases that a random path does not reach: a
// commit at zero of a virgin point, a hold, a change of sign and a return to a committed strain.

#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "doctest.h"

#include <fall_n/mat/KentPark.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/check_law.hh>

namespace {

using namespace fall_n;
using Strain1 = mat::Strain<1>;

/// Values in [-1, 1] from a linear congruential generator, the same on every platform.
class Sequence {
public:
    double next()
    {
        state_ = 6364136223846793005ULL * state_ + 1442695040888963407ULL;
        return static_cast<double>(state_ >> 11U) * 0x1.0p-52 - 1.0;
    }

private:
    std::uint64_t state_{20251225};
};

std::vector<Strain1> uniaxial_path(double low, double high, std::size_t num_random)
{
    std::vector<double> values{0.0, 0.0, 0.1 * high, 0.1 * high, -0.0, 0.1 * low, 0.0};
    for (const double peak : {0.3 * low, 0.5 * high, 0.7 * low, 0.05 * low, 0.6 * low, high, low}) {
        const double start = values.back();
        for (int i = 1; i <= 12; ++i) {
            values.push_back(start + (peak - start) * i / 12.0);
        }
        values.push_back(peak);
    }
    Sequence sequence;
    for (std::size_t i = 0; i < num_random; ++i) {
        const double r = sequence.next();
        values.push_back(r > 0.0 ? r * high : -r * low);
    }
    std::vector<Strain1> path;
    for (const double value : values) {
        path.emplace_back().set_components(value);
    }
    return path;
}

template <class First, class Second>
bool same_bits(const First& a, const Second& b, std::size_t n)
{
    for (std::size_t i = 0; i < n; ++i) {
        if (std::bit_cast<std::uint64_t>(double{a[i]}) !=
            std::bit_cast<std::uint64_t>(double{b[i]})) {
            return false;
        }
    }
    return true;
}

/// Steps where respond differs from the separate stress, tangent and commit of the same law.
template <class LawType>
std::size_t count_differences(const LawType& law,
                              const std::vector<typename LawType::strain_type>& path)
{
    using Space = typename LawType::space_type;
    typename LawType::state_type alpha{};
    std::size_t num_different = 0;
    for (const auto& k : path) {
        // A trial elsewhere, which must not be seen.
        (void)law.stress(path.front(), alpha);
        const auto stress = law.stress(k, alpha);
        const auto tangent = law.tangent(k, alpha);
        auto committed = alpha;
        law.commit(committed, k);

        typename LawType::stress_type T;
        mat::SpaceTangent<Space> D;
        mat::VariablesOf<LawType> next{};
        mat::TrialDataOf<LawType> trial_data{};
        mat::LawOutput<LawType> out{T, next, trial_data, &D};
        const mat::LawCause<Space> cause{k};
        const auto status = law.respond({cause, alpha, mat::Absent{}}, out);

        const bool same = status == mat::LawStatus::solved && next == committed &&
                          same_bits(T, stress, LawType::num_components) &&
                          same_bits(D.data(), tangent.data(), static_cast<std::size_t>(D.size()));
        num_different += same ? 0U : 1U;
        alpha = committed;
    }
    return num_different;
}

template <class LawType>
void check_contract(const LawType& law,
                    const std::vector<typename LawType::strain_type>& path,
                    const mat::LawCheckOptions& options = {})
{
    CHECK(count_differences(law, path) == 0);
    const auto report = mat::check_law(law, path, options);
    CHECK_MESSAGE(report.passed(), report.message());
    CHECK(report.num_tangents > path.size() / 2);
}

} // namespace

TEST_CASE("Menegotto-Pinto keeps the contract")
{
    const auto path = uniaxial_path(-0.03, 0.04, 2000);
    check_contract(mat::MenegottoPinto{{.E = 200000.0, .fy = 420.0, .b = 0.01}}, path);
    check_contract(
        mat::MenegottoPinto{{.E = 200000.0, .fy = 420.0, .b = 0.02, .a1 = 0.4, .a2 = 0.05}}, path);
}

TEST_CASE("Kent-Park keeps the contract")
{
    const auto path = uniaxial_path(-0.012, 0.0006, 2000);
    check_contract(mat::KentPark{{.fc = 30.0}}, path);
    check_contract(
        mat::KentPark{
            {.fc = 37.3, .rho_s = 0.02, .fy_hoop = 425.0, .h_core = 290.0, .s_hoop = 65.0}},
        path);
    check_contract(mat::KentPark{{.fc = 30.0, .ft = 3.0, .softening = 5.0, .transition = 0.5}},
                   path);
}
