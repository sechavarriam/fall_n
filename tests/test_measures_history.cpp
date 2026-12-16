// Tests that a continuum point and a continuum element answer from the committed history of the
// material when they evaluate it through kin::Measures.
//
// A Material has two evaluation routes. The strain route receives the strain object of the law,
// and the Measures route receives the kinematic carrier that ContinuumElement builds. Both read
// one set of internal variables, the one the instance owns, so after the same commits they must
// return the same stress and the same tangent.
//
// Point: the two routes are compared along load, unload and reversal, with a commit at every
// strain, for every driven continuum law.
//
// Element: one trilinear hexahedron on the unit cube under the displacement u = ε x, which gives
// the uniform strain ε. The internal forces of a uniform stress σ have a closed form,
//   f_I = ∫ σ ∇N_I dV = σ s_I / 4,   s_I = 2 x_I − 1 = (±1, ±1, ±1),
// evaluated here with the stress of a material point driven by the strain route. Two statements
// do not depend on the law: a solid that has flowed and returns to u = 0 keeps a residual
// stress, so its nodal forces do not vanish, and a closed displacement cycle takes positive work
// W = ∮ f · du. A path-independent material gives zero in both.

#include <algorithm>
#include <array>
#include <cmath>
#include <string_view>
#include <vector>

#include <petsc.h>

#include "doctest.h"

#include "header_files.hh"
#include <fall_n/mat/KoBathePlaneStress.hh>

using namespace fall_n;

namespace {

using Vector6 = Eigen::Vector<double, 6>;

// Load, unload, reversal and reload beyond the first peak, as factors of the amplitude.
constexpr std::array<double, 14> cycle{0.3, 0.6, 1.0, 0.6, 0.2, 0.0, -0.5,
                                       -1.0, -0.6, 0.0, 0.4, 0.8, 1.2, 0.5};

// Small-strain carrier of the strain e in engineering Voigt form.
template <std::size_t dim>
kin::Measures<dim> small_strain(const typename kin::Measures<dim>::voigt_type& e)
{
    kin::Measures<dim> m;
    m.strain = e;
    return m;
}

// Total Lagrangian carrier of the displacement gradient H: E = (Fᵀ F − I)/2 with F = I + H.
kin::Measures<3> total_lagrangian(const Eigen::Matrix3d& H)
{
    const Eigen::Matrix3d F = Eigen::Matrix3d::Identity() + H;
    const Eigen::Matrix3d E = 0.5 * (F.transpose() * F - Eigen::Matrix3d::Identity());
    Vector6 voigt;
    voigt << E(0, 0), E(1, 1), E(2, 2), 2.0 * E(1, 2), 2.0 * E(0, 2), 2.0 * E(0, 1);

    kin::Measures<3> m;
    m.strain_measure = kin::StrainMeasure::green_lagrange;
    m.stress_measure = kin::StressMeasure::second_piola;
    m.strain = voigt;
    m.green_lagrange.set_voigt_engineering(voigt);
    m.F = math::Tensor2<3>{F};
    m.detF = F.determinant();
    return m;
}

struct RouteGap {
    double stress{0.0};        // largest |σ_Measures − σ_strain|
    double tangent{0.0};       // largest |D_Measures − D_strain|
    double history{0.0};       // largest |σ_strain − σ_virgin|, how much the history matters
    double stress_scale{0.0};  // largest |σ_strain|
    double tangent_scale{0.0}; // largest |D_strain|
};

// Drives two copies of material along path, one through each route, and commits every step.
template <typename Space, std::size_t dim>
RouteGap drive_both_routes(const Material<Space>& material,
                           const std::vector<kin::Measures<dim>>& path)
{
    using strain_type = typename Space::StateVariableT;
    Material<Space> by_measures = material;
    Material<Space> by_strain = material;

    RouteGap gap;
    for (const auto& m : path) {
        const auto k = mat::make_strain<strain_type>(m);
        const auto sigma_m = by_measures.stress(m);
        const auto sigma_k = by_strain.stress(k);
        const auto sigma_0 = material.stress(k);
        const auto D_m = by_measures.tangent(m);
        const auto D_k = by_strain.tangent(k);

        gap.stress = std::max(gap.stress, (sigma_m.components() - sigma_k.components()).norm());
        gap.tangent = std::max(gap.tangent, (D_m - D_k).norm());
        gap.history = std::max(gap.history, (sigma_k.components() - sigma_0.components()).norm());
        gap.stress_scale = std::max(gap.stress_scale, sigma_k.components().norm());
        gap.tangent_scale = std::max(gap.tangent_scale, D_k.norm());

        by_measures.commit(m);
        by_strain.commit(k);
    }
    return gap;
}

template <typename Space, std::size_t dim>
void check_routes(std::string_view name, const Material<Space>& material,
                  const std::vector<kin::Measures<dim>>& path)
{
    const RouteGap gap = drive_both_routes(material, path);
    INFO(name << ": |dσ| " << gap.stress << " of " << gap.stress_scale << ", |dD| "
              << gap.tangent << " of " << gap.tangent_scale << ", effect of the history "
              << gap.history);
    // Without an effect of the history the comparison would say nothing.
    REQUIRE(gap.history > 1.0e-2 * gap.stress_scale);
    CHECK(gap.stress <= 1.0e-12 * gap.stress_scale);
    CHECK(gap.tangent <= 1.0e-12 * gap.tangent_scale);
}

// Cycle along one direction with normal and shear components.
std::vector<kin::Measures<3>> strain_cycle(double amplitude)
{
    Vector6 direction;
    direction << 1.0, -0.3, -0.2, 0.1, 0.0, 0.3;
    std::vector<kin::Measures<3>> path;
    for (const double factor : cycle) {
        path.push_back(small_strain<3>(factor * amplitude * direction));
    }
    return path;
}

Material<mat::Solid3D> j2_solid()
{
    return Material<mat::Solid3D>{mat::J2PlasticMaterial3D{200.0, 0.3, 0.250, 10.0},
                                  mat::InelasticUpdate{}};
}

Material<mat::Solid3D> ko_bathe_solid()
{
    return Material<mat::Solid3D>{mat::InelasticMaterial<mat::KoBathe3D>{30.0},
                                  mat::InelasticUpdate{}};
}

}  // namespace

// =============================================================================
//  Material point
// =============================================================================

TEST_CASE("both evaluation routes read the committed history: small-strain 3D laws")
{
    check_routes("J2", j2_solid(), strain_cycle(5.0e-3));
    check_routes("Ko-Bathe 3D, cracking", ko_bathe_solid(), strain_cycle(1.0e-3));
    check_routes("Ko-Bathe 3D, crushing", ko_bathe_solid(), strain_cycle(-2.0e-3));
    check_routes("cyclic crack band",
                 Material<mat::Solid3D>{mat::ContinuumCyclicCrackBandConcreteMaterial{
                                            30.0, 25000.0, 0.2, 3.0, 0.1, 100.0},
                                        mat::InelasticUpdate{}},
                 strain_cycle(1.0e-3));
    check_routes("fixed crack band",
                 Material<mat::Solid3D>{mat::ContinuumFixedCrackBandConcreteMaterial{
                                            30.0, 25000.0, 0.2, 3.0, 0.1, 100.0},
                                        mat::InelasticUpdate{}},
                 strain_cycle(1.0e-3));
    check_routes("componentwise Kent-Park",
                 Material<mat::Solid3D>{mat::ContinuumComponentwiseKentParkConcreteMaterial{
                                            30.0, mat::KentParkParameters{.ft = 3.0}, 0.2},
                                        mat::InelasticUpdate{}},
                 strain_cycle(-2.0e-3));
    check_routes("tensile crack band",
                 Material<mat::Solid3D>{mat::ContinuumTensileCrackBandDamageConcreteProxyMaterial{
                                            25000.0, 1.0, 0.2, 3.0, 0.1, 100.0},
                                        mat::InelasticUpdate{}},
                 strain_cycle(1.0e-3));
}

TEST_CASE("both evaluation routes read the committed history: plane laws")
{
    Eigen::Vector3d direction{1.0, -0.3, 0.2};
    std::vector<kin::Measures<2>> path;
    for (const double factor : cycle) {
        path.push_back(small_strain<2>(-2.0e-3 * factor * direction));
    }
    check_routes("Ko-Bathe plane stress",
                 Material<mat::Plane2D>{mat::InelasticMaterial<mat::KoBathePlaneStress>{30.0},
                                        mat::InelasticUpdate{}},
                 path);
}

TEST_CASE("both evaluation routes read the committed history: finite-strain damage laws")
{
    Eigen::Matrix3d H;
    H << 0.10, 0.03, 0.00,
         0.00, -0.04, 0.02,
         0.01, 0.00, -0.03;
    std::vector<kin::Measures<3>> path;
    for (const double factor : cycle) {
        path.push_back(total_lagrangian(factor * H));
    }
    check_routes("neo-Hookean damage",
                 Material<mat::Solid3D>{mat::NeoHookeanDamageMaterial3D{
                                            mat::NeoHookean<3>::from_E_nu(200.0, 0.3)},
                                        mat::InelasticUpdate{}},
                 path);
    check_routes("Saint Venant-Kirchhoff damage",
                 Material<mat::Solid3D>{mat::SVKDamageMaterial3D{
                                            mat::SaintVenantKirchhoff<3>::from_E_nu(200.0, 0.3)},
                                        mat::InelasticUpdate{}},
                 path);
}

// ProblemUpdate evaluates the law directly when its local problem is not a problem of that law.
TEST_CASE("both evaluation routes read the committed history: direct evaluation of ProblemUpdate")
{
    const Material<mat::Solid3D> material{mat::J2PlasticMaterial3D{200.0, 0.3, 0.250, 10.0},
                                          mat::ProblemUpdate<mat::DamageProblem>{}};
    check_routes("J2 under ProblemUpdate", material, strain_cycle(5.0e-3));
}

// FE² state transfer writes the internal variables of one point into another one.
TEST_CASE("an injected history answers through both evaluation routes")
{
    mat::KoBathe3D source{30.0};
    for (const double factor : {0.5, 1.0}) {
        source.commit(mat::make_strain<mat::Strain<6>>(
            small_strain<3>(Vector6{-2.0e-3 * factor, 4.0e-4 * factor, 4.0e-4 * factor, 0.0, 0.0, 0.0})));
    }

    Material<mat::Solid3D> target = ko_bathe_solid();
    target.set_state(mat::StateRef::from(source.state()));
    const auto m = small_strain<3>(Vector6::Zero());
    const auto expected = source.stress(mat::Strain<6>{});
    const auto by_measures = target.stress(m);
    const auto by_strain = target.stress(mat::Strain<6>{});
    REQUIRE(expected.components().norm() > 0.1);
    CHECK((by_measures.components() - expected.components()).norm() == 0.0);
    CHECK((by_strain.components() - expected.components()).norm() == 0.0);
}

// =============================================================================
//  Continuum element
// =============================================================================

namespace {

struct CycleResult {
    double force_gap{0.0};       // largest |f_element − f(σ of the strain route)|
    double force_scale{0.0};     // largest |f_element|
    double residual_force{0.0};  // |f_element| at u = 0 after the last commit away from it
    double residual_gap{0.0};    // |f_element − f(σ of the strain route)| at that state
    double work{0.0};            // ∮ f · du of the element, trapezoidal rule
    double reference_work{0.0};  // ∮ σ : dε of the point on the strain route, unit volume
};

// Nodal forces of the uniform stress sigma on the unit cube, f_I = σ s_I / 4.
Eigen::VectorXd uniform_stress_forces(const Vector6& sigma)
{
    Eigen::Matrix3d S;
    S << sigma[0], sigma[5], sigma[4],
         sigma[5], sigma[1], sigma[3],
         sigma[4], sigma[3], sigma[2];
    Eigen::VectorXd f(24);
    for (int node = 0; node < 8; ++node) {
        const Eigen::Vector3d s{node % 2 == 0 ? -1.0 : 1.0, (node / 2) % 2 == 0 ? -1.0 : 1.0,
                                node < 4 ? -1.0 : 1.0};
        f.segment<3>(3 * node) = 0.25 * S * s;
    }
    return f;
}

// One hexahedron through factors × amplitude × direction, with a commit at every step.
CycleResult drive_element(const Material<mat::Solid3D>& material, double amplitude,
                          const std::vector<double>& factors)
{
    Domain<3> domain;
    domain.preallocate_node_capacity(8);
    for (int node = 0; node < 8; ++node) {
        domain.add_node(node, node % 2 == 0 ? 0.0 : 1.0, (node / 2) % 2 == 0 ? 0.0 : 1.0,
                        node < 4 ? 0.0 : 1.0);
    }
    std::array<PetscInt, 8> conn{0, 1, 2, 3, 4, 5, 6, 7};
    domain.make_element<mesh::Lagrange<3, 2, 2, 2>>(gauss::Legendre<2, 2, 2>{}, 0, conn.data());
    domain.build();

    Model<mat::Solid3D, kin::SmallStrain, 3> model{domain, material};
    model.setup();
    auto& element = model.elements()[0];

    const Vector6 direction{1.0, -0.3, -0.3, 0.0, 0.0, 0.2};
    Eigen::Matrix3d strain_direction;
    strain_direction << direction[0], 0.5 * direction[5], 0.0,
                        0.5 * direction[5], direction[1], 0.0,
                        0.0, 0.0, direction[2];

    Vec u = nullptr;
    VecDuplicate(model.state_vector(), &u);
    const auto impose = [&](double factor) {
        for (std::size_t n = 0; n < 8; ++n) {
            const auto& node = model.get_domain().node(n);
            const Eigen::Vector3d x{node.coord(0), node.coord(1), node.coord(2)};
            const Eigen::Vector3d value = factor * amplitude * strain_direction * x;
            for (std::size_t c = 0; c < 3; ++c) {
                VecSetValue(u, node.dofs()[c], value[static_cast<Eigen::Index>(c)], INSERT_VALUES);
            }
        }
        VecAssemblyBegin(u);
        VecAssemblyEnd(u);
        return element.extract_element_dofs(u);
    };

    CycleResult result;
    Material<mat::Solid3D> point = material;
    Eigen::VectorXd previous_u = Eigen::VectorXd::Zero(24);
    Eigen::VectorXd previous_f = Eigen::VectorXd::Zero(24);
    Vector6 previous_strain = Vector6::Zero();
    Vector6 previous_stress = Vector6::Zero();
    for (const double factor : factors) {
        const Eigen::VectorXd u_e = impose(factor);
        const Vector6 strain = factor * amplitude * direction;
        mat::Strain<6> k;
        k.set_strain(strain);
        const auto sigma = point.stress(k);
        const Vector6 stress = sigma.components();
        const Eigen::VectorXd f = element.compute_internal_force_vector(u_e);

        const double gap = (f - uniform_stress_forces(stress)).norm();
        result.force_gap = std::max(result.force_gap, gap);
        result.force_scale = std::max(result.force_scale, f.norm());
        if (factor == 0.0) {
            result.residual_force = f.norm();
            result.residual_gap = gap;
        }
        result.work += 0.5 * (f + previous_f).dot(u_e - previous_u);
        result.reference_work += 0.5 * (stress + previous_stress).dot(strain - previous_strain);

        element.commit_material_state(u);
        point.commit(k);
        previous_u = u_e;
        previous_f = f;
        previous_strain = strain;
        previous_stress = stress;
    }
    VecDestroy(&u);
    return result;
}

void check_element(std::string_view name, const Material<mat::Solid3D>& material,
                   double amplitude)
{
    const CycleResult unloaded = drive_element(material, amplitude, {0.25, 0.5, 0.75, 1.0, 0.0});
    INFO(name << ": |f| at u = 0 " << unloaded.residual_force << " of "
              << unloaded.force_scale << ", gap to the strain route " << unloaded.residual_gap);
    CHECK(unloaded.residual_force > 1.0e-2 * unloaded.force_scale);
    CHECK(unloaded.residual_gap <= 1.0e-12 * unloaded.force_scale);

    std::vector<double> closed_cycle;
    for (const double peak : {1.0, -1.0}) {
        for (int step = 1; step <= 10; ++step) closed_cycle.push_back(0.1 * step * peak);
        for (int step = 9; step >= 0; --step) closed_cycle.push_back(0.1 * step * peak);
    }
    const CycleResult cycled = drive_element(material, amplitude, closed_cycle);
    INFO(name << ": work of the closed cycle " << cycled.work << ", strain route "
              << cycled.reference_work << ", force gap " << cycled.force_gap << " of "
              << cycled.force_scale);
    CHECK(cycled.force_gap <= 1.0e-12 * cycled.force_scale);
    CHECK(cycled.reference_work > 1.0e-2 * cycled.force_scale * std::abs(amplitude));
    CHECK(std::abs(cycled.work - cycled.reference_work) <= 1.0e-12 * cycled.force_scale);
}

}  // namespace

TEST_CASE("hexahedron: residual forces after yielding and work of a closed cycle")
{
    check_element("J2", j2_solid(), 1.0e-2);
}

TEST_CASE("hexahedron: residual forces after crushing and work of a closed cycle")
{
    check_element("Ko-Bathe 3D", ko_bathe_solid(), -2.0e-3);
}
