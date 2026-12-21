// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests that a continuum point and a continuum element answer from the committed history of the
// material when they evaluate it through kin::Measures.
//
// A Material has two evaluation routes. The strain route receives the strain object of the law,
// and the Measures route receives the kinematic carrier that elem::Continuum builds. Both read
// one set of internal variables, the one the instance owns, so after the same commits they must
// return the same stress and the same tangent.
//
// Point: the two routes are compared along load, unload and reversal, with a commit at every
// strain, for every driven continuum law.
//
// Element: one trilinear hexahedron on the unit cube, or one bilinear quadrilateral on the unit
// square, under the displacement u = ε x, which gives the uniform strain ε. The internal forces
// of a uniform stress σ have a closed form,
//   f_I = ∫ σ ∇N_I dV = σ s_I / 2^(dim − 1),   s_I = 2 x_I − 1 = (±1, ±1[, ±1]),
// evaluated here with the stress of a material point driven by the strain route. Two statements
// do not depend on the law: a solid that has flowed and returns to u = 0 keeps a residual
// stress, so its nodal forces do not vanish, and a closed displacement cycle takes positive work
// W = ∮ f · du. A path-independent material gives zero in both.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <string_view>
#include <vector>

#include <petsc.h>
#include <Eigen/Dense>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/Measures.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/kin/StrainMeasure.hh>
#include <fall_n/mat/CyclicCrackBand3D.hh>
#include <fall_n/mat/DamageProblem.hh>
#include <fall_n/mat/DeformationLaw.hh>
#include <fall_n/mat/FiniteStrainDamage.hh>
#include <fall_n/mat/FixedCrackBand3D.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/KoBathe3D.hh>
#include <fall_n/mat/StoredEnergy.hh>
#include <fall_n/mat/Strain.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/math/Tensor2.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mat/KoBathePlaneStress.hh>

using namespace fall_n;

namespace {

using Vector6 = Eigen::Vector<double, 6>;

// Load, unload, reversal and reload beyond the first peak, as factors of the amplitude.
constexpr std::array<double, 14> cycle{0.3,  0.6,  1.0, 0.6, 0.2, 0.0, -0.5,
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
    using strain_type = typename Space::strain_type;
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
void check_routes(std::string_view name,
                  const Material<Space>& material,
                  const std::vector<kin::Measures<dim>>& path)
{
    const RouteGap gap = drive_both_routes(material, path);
    INFO(name << ": |dσ| " << gap.stress << " of " << gap.stress_scale << ", |dD| " << gap.tangent
              << " of " << gap.tangent_scale << ", effect of the history " << gap.history);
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
    return Material<mat::Solid3D>{
        mat::J2Material3D{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}},
        mat::InelasticUpdate{}};
}

Material<mat::Solid3D> ko_bathe_solid()
{
    return Material<mat::Solid3D>{mat::InelasticMaterial<mat::KoBathe3D>{30.0},
                                  mat::InelasticUpdate{}};
}

} // namespace

// =============================================================================
//  Material point
// =============================================================================

TEST_CASE("both evaluation routes read the committed history: small-strain 3D laws")
{
    check_routes("J2", j2_solid(), strain_cycle(5.0e-3));
    check_routes("Ko-Bathe 3D, cracking", ko_bathe_solid(), strain_cycle(1.0e-3));
    check_routes("Ko-Bathe 3D, crushing", ko_bathe_solid(), strain_cycle(-2.0e-3));
    check_routes(
        "cyclic crack band",
        Material<mat::Solid3D>{
            mat::InelasticMaterial<mat::CyclicCrackBand3D>{
                {.fc = 30.0, .E = 25000.0, .nu = 0.2, .ft = 3.0, .Gf = 0.1, .band_width = 100.0}},
            mat::InelasticUpdate{}},
        strain_cycle(1.0e-3));
    check_routes(
        "fixed crack band",
        Material<mat::Solid3D>{
            mat::InelasticMaterial<mat::FixedCrackBand3D>{
                {.fc = 30.0, .E = 25000.0, .nu = 0.2, .ft = 3.0, .Gf = 0.1, .band_width = 100.0}},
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
    // clang-format off: one matrix row per line
    H << 0.10, 0.03, 0.00,
         0.00, -0.04, 0.02,
         0.01, 0.00, -0.03;
    // clang-format on
    std::vector<kin::Measures<3>> path;
    for (const double factor : cycle) {
        path.push_back(total_lagrangian(factor * H));
    }
    check_routes("neo-Hookean damage",
                 Material<mat::Solid3D>{mat::InelasticMaterial<mat::NeoHookeanDamage<3>>{
                                            mat::NeoHookean<3>::from_E_nu(200.0, 0.3)},
                                        mat::InelasticUpdate{}},
                 path);
    check_routes("Saint Venant-Kirchhoff damage",
                 Material<mat::Solid3D>{mat::InelasticMaterial<mat::SvkDamage<3>>{
                                            mat::SaintVenantKirchhoff<3>::from_E_nu(200.0, 0.3)},
                                        mat::InelasticUpdate{}},
                 path);
}

// ProblemUpdate evaluates the law directly when its local problem is not a problem of that law.
TEST_CASE("both evaluation routes read the committed history: direct evaluation of ProblemUpdate")
{
    const Material<mat::Solid3D> material{
        mat::J2Material3D{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}},
        mat::ProblemUpdate<mat::DamageProblem>{}};
    check_routes("J2 under ProblemUpdate", material, strain_cycle(5.0e-3));
}

// FE² state transfer writes the internal variables of one point into another one.
TEST_CASE("an injected history answers through both evaluation routes")
{
    mat::KoBathe3D source{30.0};
    for (const double factor : {0.5, 1.0}) {
        source.commit(mat::make_strain<mat::Strain<6>>(small_strain<3>(
            Vector6{-2.0e-3 * factor, 4.0e-4 * factor, 4.0e-4 * factor, 0.0, 0.0, 0.0})));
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
    double force_gap{0.0};      // largest |f_element − f(σ of the strain route)|
    double force_scale{0.0};    // largest |f_element|
    double residual_force{0.0}; // |f_element| at u = 0 after the last commit away from it
    double residual_gap{0.0};   // |f_element − f(σ of the strain route)| at that state
    double work{0.0};           // ∮ f · du of the element, trapezoidal rule
    double reference_work{0.0}; // ∮ σ : dε of the point on the strain route, unit volume
};

// Voigt vector of a symmetric tensor of dimension dim: (xx, yy, xy) or (xx, yy, zz, yz, xz, xy).
template <std::size_t dim>
using Voigt = Eigen::Vector<double, static_cast<int>(dim*(dim + 1) / 2)>;

// Corner `node` of the unit square or cube in the node order of mesh::Lagrange, x first: bit k
// of the index is coordinate k.
template <std::size_t dim>
Eigen::Vector<double, static_cast<int>(dim)> corner(int node)
{
    Eigen::Vector<double, static_cast<int>(dim)> x;
    for (std::size_t k = 0; k < dim; ++k)
        x[static_cast<Eigen::Index>(k)] = ((node >> k) & 1) != 0 ? 1.0 : 0.0;
    return x;
}

// Symmetric tensor of the Voigt vector v; shear_factor is 1 for a stress and 1/2 for a strain
// with engineering shear.
template <std::size_t dim>
Eigen::Matrix<double, static_cast<int>(dim), static_cast<int>(dim)> tensor(const Voigt<dim>& v,
                                                                           double shear_factor)
{
    Eigen::Matrix<double, static_cast<int>(dim), static_cast<int>(dim)> T;
    const double f = shear_factor;
    if constexpr (dim == 2) {
        // clang-format off: one matrix row per line
        T << v[0], f * v[2],
             f * v[2], v[1];
        // clang-format on
    } else {
        // clang-format off: one matrix row per line
        T << v[0], f * v[5], f * v[4],
             f * v[5], v[1], f * v[3],
             f * v[4], f * v[3], v[2];
        // clang-format on
    }
    return T;
}

// Nodal forces of the uniform stress sigma on the unit square or cube,
//   f_I = σ s_I / 2^(dim − 1),   s_I = 2 x_I − 1.
template <std::size_t dim>
Eigen::VectorXd uniform_stress_forces(const Voigt<dim>& sigma)
{
    constexpr int num_nodes = 1 << dim;
    const auto S = tensor<dim>(sigma, 1.0);
    Eigen::VectorXd f(static_cast<Eigen::Index>(dim) * num_nodes);
    for (int node = 0; node < num_nodes; ++node) {
        const Eigen::Vector<double, static_cast<int>(dim)> s =
            (2.0 * corner<dim>(node).array() - 1.0).matrix();
        f.template segment<static_cast<int>(dim)>(static_cast<Eigen::Index>(dim) * node) =
            S * s / static_cast<double>(num_nodes / 2);
    }
    return f;
}

// Built domain of one bilinear quadrilateral on the unit square or one trilinear hexahedron
// on the unit cube.
template <std::size_t dim>
void build_unit_cell(Domain<dim>& domain)
{
    constexpr int num_nodes = 1 << dim;
    domain.reserve_nodes(num_nodes);
    for (int node = 0; node < num_nodes; ++node) {
        const auto x = corner<dim>(node);
        if constexpr (dim == 2) {
            domain.add_node(node, x[0], x[1]);
        } else {
            domain.add_node(node, x[0], x[1], x[2]);
        }
    }
    std::array<PetscInt, num_nodes> conn{};
    for (int node = 0; node < num_nodes; ++node)
        conn[static_cast<std::size_t>(node)] = node;
    if constexpr (dim == 2) {
        domain.template add_cell<mesh::Lagrange<2, 2, 2>>(gauss::Legendre<2, 2>{}, 0, conn.data());
    } else {
        domain.template add_cell<mesh::Lagrange<3, 2, 2, 2>>(gauss::Legendre<2, 2, 2>{}, 0,
                                                             conn.data());
    }
    domain.build();
}

// Strain direction of the element cycles, with normal and shear components.
template <std::size_t dim>
Voigt<dim> strain_direction()
{
    if constexpr (dim == 2) {
        return Voigt<2>{1.0, -0.3, 0.2};
    } else {
        Voigt<3> direction;
        direction << 1.0, -0.3, -0.3, 0.0, 0.0, 0.2;
        return direction;
    }
}

// One element through factors × amplitude × strain_direction, with a commit at every step.
template <typename Space>
CycleResult
drive_element(const Material<Space>& material, double amplitude, const std::vector<double>& factors)
{
    constexpr std::size_t dim = Space::dim;
    constexpr auto num_dofs = static_cast<Eigen::Index>(dim) * (1 << dim);

    Domain<dim> domain;
    build_unit_cell(domain);

    Model<elem::Continuum<Space, kin::SmallStrain>> model{domain, material};
    model.setup();
    auto& element = model.elements()[0];

    const Voigt<dim> direction = strain_direction<dim>();
    const auto strain_tensor = tensor<dim>(direction, 0.5);

    Vec u = nullptr;
    VecDuplicate(model.displacement(), &u);
    const auto impose = [&](double factor) {
        for (const auto& node : model.domain().nodes()) {
            Eigen::Vector<double, static_cast<int>(dim)> x;
            for (std::size_t k = 0; k < dim; ++k)
                x[static_cast<Eigen::Index>(k)] = node.coord(k);
            const Eigen::Vector<double, static_cast<int>(dim)> value =
                factor * amplitude * strain_tensor * x;
            for (std::size_t c = 0; c < dim; ++c) {
                VecSetValue(u, node.dofs()[c], value[static_cast<Eigen::Index>(c)], INSERT_VALUES);
            }
        }
        VecAssemblyBegin(u);
        VecAssemblyEnd(u);
        return element.gather(u);
    };

    CycleResult result;
    Material<Space> point = material;
    Eigen::VectorXd previous_u = Eigen::VectorXd::Zero(num_dofs);
    Eigen::VectorXd previous_f = Eigen::VectorXd::Zero(num_dofs);
    Voigt<dim> previous_strain = Voigt<dim>::Zero();
    Voigt<dim> previous_stress = Voigt<dim>::Zero();
    for (const double factor : factors) {
        const Eigen::VectorXd u_e = impose(factor);
        const Voigt<dim> strain = factor * amplitude * direction;
        typename Space::strain_type k;
        k.set_strain(strain);
        const auto sigma = point.stress(k);
        const Voigt<dim> stress = sigma.components();
        const Eigen::VectorXd f = element.internal_force(u_e);

        const double gap = (f - uniform_stress_forces<dim>(stress)).norm();
        result.force_gap = std::max(result.force_gap, gap);
        result.force_scale = std::max(result.force_scale, f.norm());
        if (factor == 0.0) {
            result.residual_force = f.norm();
            result.residual_gap = gap;
        }
        result.work += 0.5 * (f + previous_f).dot(u_e - previous_u);
        result.reference_work += 0.5 * (stress + previous_stress).dot(strain - previous_strain);

        element.commit(u);
        point.commit(k);
        previous_u = u_e;
        previous_f = f;
        previous_strain = strain;
        previous_stress = stress;
    }
    VecDestroy(&u);
    return result;
}

template <typename Space>
void check_element(std::string_view name, const Material<Space>& material, double amplitude)
{
    const CycleResult unloaded = drive_element(material, amplitude, {0.25, 0.5, 0.75, 1.0, 0.0});
    INFO(name << ": |f| at u = 0 " << unloaded.residual_force << " of " << unloaded.force_scale
              << ", gap to the strain route " << unloaded.residual_gap);
    CHECK(unloaded.residual_force > 1.0e-2 * unloaded.force_scale);
    CHECK(unloaded.residual_gap <= 1.0e-12 * unloaded.force_scale);

    std::vector<double> closed_cycle;
    for (const double peak : {1.0, -1.0}) {
        for (int step = 1; step <= 10; ++step)
            closed_cycle.push_back(0.1 * step * peak);
        for (int step = 9; step >= 0; --step)
            closed_cycle.push_back(0.1 * step * peak);
    }
    const CycleResult cycled = drive_element(material, amplitude, closed_cycle);
    INFO(name << ": work of the closed cycle " << cycled.work << ", strain route "
              << cycled.reference_work << ", force gap " << cycled.force_gap << " of "
              << cycled.force_scale);
    CHECK(cycled.force_gap <= 1.0e-12 * cycled.force_scale);
    CHECK(cycled.reference_work > 1.0e-2 * cycled.force_scale * std::abs(amplitude));
    CHECK(std::abs(cycled.work - cycled.reference_work) <= 1.0e-12 * cycled.force_scale);
}

} // namespace

TEST_CASE("hexahedron: residual forces after yielding and work of a closed cycle")
{
    check_element("J2", j2_solid(), 1.0e-2);
}

TEST_CASE("hexahedron: residual forces after crushing and work of a closed cycle")
{
    check_element("Ko-Bathe 3D", ko_bathe_solid(), -2.0e-3);
}

TEST_CASE("quadrilateral: residual forces after crushing and work of a closed cycle")
{
    check_element("Ko-Bathe plane stress",
                  Material<mat::Plane2D>{mat::InelasticMaterial<mat::KoBathePlaneStress>{30.0},
                                         mat::InelasticUpdate{}},
                  -2.0e-3);
}
