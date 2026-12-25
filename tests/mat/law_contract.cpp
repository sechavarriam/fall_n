// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests that the laws of the library keep the contract of mat::ConstitutiveLaw, and that respond
// and linearize give the bits of the stress, the tangent and the commit that a law evaluates
// through its separate members. The strain paths join random steps with the cases that a random
// path does not reach: a commit at zero of a virgin point, a hold, a change of sign and a return
// to a committed strain.

#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "doctest.h"

#include <Eigen/Dense>

#include <fall_n/Error.hh>
#include <fall_n/kin/Measures.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mat/CyclicCrackBand3D.hh>
#include <fall_n/mat/ElasticShellSection.hh>
#include <fall_n/mat/FiniteStrainDamage.hh>
#include <fall_n/mat/FixedCrackBand3D.hh>
#include <fall_n/mat/Hyperelastic.hh>
#include <fall_n/mat/KentPark.hh>
#include <fall_n/mat/KoBathe3D.hh>
#include <fall_n/mat/KoBathePlaneStress.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mat/check_law.hh>

namespace {

using namespace fall_n;

template <class LawType>
using StrainOf = typename LawType::space_type::strain_type;

template <class LawType>
constexpr bool has_memory = !std::same_as<mat::VariablesOf<LawType>, mat::Absent>;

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

/// A strain from its components.
template <class StrainType>
StrainType
strain_of(const Eigen::Vector<double, static_cast<int>(StrainType::num_components)>& components)
{
    StrainType k;
    if constexpr (StrainType::num_components == 1) {
        k.set_components(components[0]);
    } else {
        k.set_components(components);
    }
    return k;
}

/// Strains with every component between low and high: the directed cases along one direction and
/// then random strains.
template <class StrainType>
std::vector<StrainType> strain_path(double low, double high, std::size_t num_random)
{
    constexpr auto n = static_cast<int>(StrainType::num_components);
    Eigen::Vector<double, n> direction;
    for (int i = 0; i < n; ++i) {
        direction[i] = i == 0 ? 1.0 : (i % 2 == 0 ? 0.6 : -0.6) / i;
    }
    std::vector<double> factors{0.0, 0.0, 0.1 * high, 0.1 * high, -0.0, 0.1 * low, 0.0};
    for (const double peak : {0.3 * low, 0.5 * high, 0.7 * low, 0.05 * low, 0.6 * low, high, low}) {
        const double start = factors.back();
        for (int i = 1; i <= 12; ++i) {
            factors.push_back(start + (peak - start) * i / 12.0);
        }
        factors.push_back(peak);
    }
    std::vector<StrainType> path;
    for (const double factor : factors) {
        path.push_back(strain_of<StrainType>(factor * direction));
    }
    Sequence sequence;
    for (std::size_t i = 0; i < num_random; ++i) {
        Eigen::Vector<double, n> components;
        for (int c = 0; c < n; ++c) {
            const double r = sequence.next();
            components[c] = r > 0.0 ? r * high : -r * low;
        }
        path.push_back(strain_of<StrainType>(components));
    }
    return path;
}

template <class LawType>
std::vector<StrainOf<LawType>> law_path(double low, double high, std::size_t num_random)
{
    return strain_path<StrainOf<LawType>>(low, high, num_random);
}

/// Total Lagrangian measures of random displacement gradients, half of them asking for the
/// Cauchy stress.
std::vector<kin::Measures<3>> measures_path(double amplitude, std::size_t num_steps)
{
    std::vector<kin::Measures<3>> path;
    Sequence sequence;
    for (std::size_t step = 0; step < num_steps; ++step) {
        Eigen::Matrix3d H;
        for (int i = 0; i < 9; ++i) {
            H(i / 3, i % 3) = step == 0 ? 0.0 : amplitude * sequence.next();
        }
        const Eigen::Matrix3d F = Eigen::Matrix3d::Identity() + H;
        const Eigen::Matrix3d E = 0.5 * (F.transpose() * F - Eigen::Matrix3d::Identity());
        Eigen::Vector<double, 6> voigt;
        voigt << E(0, 0), E(1, 1), E(2, 2), 2.0 * E(1, 2), 2.0 * E(0, 2), 2.0 * E(0, 1);

        kin::Measures<3> m;
        m.strain_measure = kin::StrainMeasure::green_lagrange;
        m.stress_measure =
            step % 2 == 0 ? kin::StressMeasure::second_piola : kin::StressMeasure::cauchy;
        m.strain = voigt;
        m.green_lagrange.set_voigt_engineering(voigt);
        m.F = math::Tensor2<3>{F};
        m.detF = F.determinant();
        path.push_back(m);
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

/// Steps where respond or linearize differ from the separate stress, tangent and commit of the
/// same law. A cause is a strain or the kinematic measures of a point.
template <class LawType, class Cause>
std::size_t count_differences(const LawType& law, const std::vector<Cause>& path)
{
    using Space = typename LawType::space_type;
    using Stress = typename Space::stress_type;
    using Tangent = mat::SpaceTangent<Space>;
    const auto num_entries = static_cast<std::size_t>(Tangent::SizeAtCompileTime);

    const auto context = mat::neutral_host_context(law);
    mat::VariablesOf<LawType> alpha{};
    std::size_t num_different = 0;
    for (const Cause& k : path) {
        // The separate members throw where they have no response or no state to give.
        Stress stress;
        Tangent tangent;
        auto committed = alpha;
        bool has_response = true;
        bool has_state = true;
        try {
            if constexpr (has_memory<LawType>) {
                stress = law.stress(k, alpha);
                tangent = law.tangent(k, alpha);
            } else {
                stress = law.stress(k);
                tangent = law.tangent(k);
            }
        } catch (const DomainError&) {
            has_response = false;
        }
        if constexpr (has_memory<LawType>) {
            try {
                law.commit(committed, k);
            } catch (const DomainError&) {
                has_state = false;
                committed = alpha;
            }
        }

        Stress T;
        Tangent D;
        mat::VariablesOf<LawType> next{};
        mat::TrialDataOf<LawType> trial_data{};
        mat::LawOutput<LawType> out{T, next, trial_data, &D};
        const mat::LawCause<Space> cause{k};
        const mat::LawInput<LawType> in{cause, alpha, context};
        mat::LawStatus status{};
        bool threw = false;
        try {
            status = law.respond(in, out);
        } catch (const DomainError&) {
            threw = true;
        }

        bool equal = false;
        if (threw) {
            equal = !has_state;
        } else if (!has_response) {
            equal = status == mat::LawStatus::no_solution && (!has_state || next == committed);
        } else {
            equal = status == mat::LawStatus::solved && next == committed &&
                    same_bits(T, stress, Stress::num_components) &&
                    same_bits(D.data(), tangent.data(), num_entries);
            if constexpr (mat::LinearizableLaw<LawType>) {
                Tangent linearized;
                law.linearize(in, mat::LawTrial<LawType>{next, trial_data}, linearized);
                equal = equal && same_bits(linearized.data(), tangent.data(), num_entries);
            }
        }
        num_different += equal ? 0U : 1U;
        alpha = committed;
    }
    return num_different;
}

template <class LawType>
void check_contract(const LawType& law,
                    const std::vector<StrainOf<LawType>>& path,
                    const mat::LawCheckOptions& options = {})
{
    CHECK(count_differences(law, path) == 0);
    const auto report = mat::check_law(law, path, options);
    CHECK_MESSAGE(report.passed(), report.message());
    CHECK(report.num_solved > path.size() / 2);
    if (options.tangent_rtol) {
        CHECK(report.num_tangents > path.size() / 2);
    }
}

} // namespace

TEST_CASE("Menegotto-Pinto keeps the contract")
{
    const auto path = law_path<mat::MenegottoPinto>(-0.03, 0.04, 2000);
    check_contract(mat::MenegottoPinto{{.E = 200000.0, .fy = 420.0, .b = 0.01}}, path);
    check_contract(
        mat::MenegottoPinto{{.E = 200000.0, .fy = 420.0, .b = 0.02, .a1 = 0.4, .a2 = 0.05}}, path);
}

TEST_CASE("Kent-Park keeps the contract")
{
    const auto path = law_path<mat::KentPark>(-0.012, 0.0006, 2000);
    check_contract(mat::KentPark{{.fc = 30.0}}, path);
    check_contract(
        mat::KentPark{
            {.fc = 37.3, .rho_s = 0.02, .fy_hoop = 425.0, .h_core = 290.0, .s_hoop = 65.0}},
        path);
    check_contract(mat::KentPark{{.fc = 30.0, .ft = 3.0, .softening = 5.0, .transition = 0.5}},
                   path);
}

TEST_CASE("the linear elastic laws keep the contract in every space")
{
    check_contract(mat::LinearElastic1D{200000.0},
                   law_path<mat::LinearElastic1D>(-0.01, 0.01, 200));
    check_contract(mat::LinearElastic3D{30000.0, 0.2},
                   law_path<mat::LinearElastic3D>(-0.002, 0.002, 200));
    check_contract(
        mat::ElasticSection3D{
            {.E = 30000.0, .G = 12500.0, .A = 0.09, .Iy = 6.75e-4, .Iz = 6.75e-4, .J = 1.1e-3}},
        law_path<mat::ElasticSection3D>(-0.01, 0.01, 200));
    check_contract(mat::ElasticSection2D{{.E = 30000.0, .G = 12500.0, .A = 0.09, .I = 6.75e-4}},
                   law_path<mat::ElasticSection2D>(-0.01, 0.01, 200));
    check_contract(mat::ElasticShellSection{{.E = 30000.0, .nu = 0.2, .t = 0.2}},
                   law_path<mat::ElasticShellSection>(-0.01, 0.01, 200));
}

TEST_CASE("the hyperelastic laws keep the contract through the strain and through the measures")
{
    const mat::SvkElastic<3> svk{mat::SaintVenantKirchhoff<3>::from_E_nu(200.0, 0.3)};
    const mat::NeoHookeanElastic<3> neo{mat::NeoHookean<3>::from_E_nu(200.0, 0.3)};
    const auto strains = law_path<mat::SvkElastic<3>>(-0.05, 0.05, 200);
    check_contract(svk, strains);
    check_contract(neo, strains);

    const auto measures = measures_path(0.05, 200);
    CHECK(count_differences(svk, measures) == 0);
    CHECK(count_differences(neo, measures) == 0);
}

TEST_CASE("J2 plasticity keeps the contract with both return algorithms")
{
    const mat::PlasticityParameters steel{.E = 200000.0, .nu = 0.3, .sigma_y = 250.0, .H = 2000.0};
    using Radial3D = mat::J2Plasticity<mat::Solid3D>;
    using Radial1D = mat::J2Plasticity<mat::Uniaxial>;
    using Newton3D =
        mat::Plasticity<mat::Solid3D, mat::VonMises, mat::LinearIsotropicHardening,
                        mat::AssociatedFlow, mat::EquivalentYield, mat::NewtonReturn<>>;
    check_contract(Radial3D{steel}, law_path<Radial3D>(-0.004, 0.004, 400));
    check_contract(Radial1D{steel}, law_path<Radial1D>(-0.01, 0.01, 400));
    check_contract(Newton3D{steel}, law_path<Newton3D>(-0.004, 0.004, 400));
}

TEST_CASE("the damage law of finite strain keeps the contract through both causes")
{
    const auto model = mat::NeoHookean<3>::from_E_nu(30000.0, 0.20);
    const mat::ExponentialDamage evolution{{.kappa0 = 0.020, .kappa_f = 0.050, .residual = 1.0e-6}};
    const mat::NeoHookeanDamage<3> law{model, {}, evolution};
    check_contract(law, law_path<mat::NeoHookeanDamage<3>>(-0.05, 0.05, 300));
    CHECK(count_differences(law, measures_path(0.05, 300)) == 0);
}

TEST_CASE("the crack band laws keep the contract in every tangent mode")
{
    const mat::CrackBandParameters concrete{
        .fc = 30.0, .E = 30000.0, .nu = 0.20, .ft = 2.0, .Gf = 0.06, .band_width = 100.0};
    // The tangent of these laws is a secant matrix or a difference that the law takes itself.
    const mat::LawCheckOptions not_a_derivative{.tangent_rtol = std::nullopt};
    const auto path = law_path<mat::FixedCrackBand3D>(-0.003, 0.001, 400);
    check_contract(mat::FixedCrackBand3D{concrete}, path, not_a_derivative);
    for (const auto mode : {mat::CrackBandTangent::secant, mat::CrackBandTangent::central_fd,
                            mat::CrackBandTangent::central_fallback}) {
        check_contract(mat::CyclicCrackBand3D{concrete, {.tangent = mode}}, path, not_a_derivative);
    }
}

TEST_CASE("Ko-Bathe keeps the contract in every tangent mode")
{
    // The secant and the difference modes do not give the derivative of the stress.
    const mat::LawCheckOptions not_a_derivative{.tangent_rtol = std::nullopt};
    const auto path = law_path<mat::KoBathe3D>(-0.0015, 0.0003, 150);
    for (const auto mode :
         {mat::Tangent::secant, mat::Tangent::consistent, mat::Tangent::forward_fd,
          mat::Tangent::central_fd, mat::Tangent::central_fallback}) {
        mat::KoBathe3D law{30.0};
        law.set_tangent_mode(mode);
        check_contract(law, path, not_a_derivative);
    }
}

TEST_CASE("Ko-Bathe in plane stress keeps the contract")
{
    const mat::LawCheckOptions not_a_derivative{.tangent_rtol = std::nullopt};
    const auto path = law_path<mat::KoBathePlaneStress>(-0.0015, 0.0003, 20);
    for (const auto mode : {mat::Tangent::secant, mat::Tangent::central_fd}) {
        mat::KoBathePlaneStress law{30.0};
        law.set_tangent_mode(mode);
        check_contract(law, path, not_a_derivative);
    }
}
