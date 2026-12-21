// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests that the tangent without a strain is the stiffness of the virgin point, whatever the
// history of the material.
//
// The elements assemble their linear stiffness from it, and DynamicAnalysis takes that stiffness
// as the K₀ of the Rayleigh damping C = α M + β K₀. K₀ is a property of the undeformed,
// unloaded structure, so it cannot depend on a preload committed before the analysis starts.
//
// Section: every fiber contributes its initial modulus E_f, so at zero strain
//   EA = Σ E_f A_f,   EI_y = Σ E_f A_f z_f²,   EI_z = Σ E_f A_f y_f²,
// with E_c = 2 f'c / 0.002 for the unconfined Kent-Park concrete and E_s for Menegotto-Pinto.
// A Kent-Park fiber that has committed a compressive strain has no stiffness at zero strain
// (the gap behind the residual strain), so reading the tangent there loses the concrete.
//
// Elements: the stiffness that add_K adds is compared before and after a commit, entry by
// entry. A corotational element also has to return to its reference frame.

#include <array>
#include <cmath>
#include <cstddef>
#include <string_view>
#include <utility>
#include <vector>

#include <petsc.h>
#include <Eigen/Dense>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/DynamicAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/Shell.hh>
#include <fall_n/elem/TimoshenkoBeam.hh>
#include <fall_n/elem/Truss.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/beam/Corotational.hh>
#include <fall_n/kin/shell/Corotational.hh>
#include <fall_n/mat/BeamStrain.hh>
#include <fall_n/mat/CyclicCrackBand3D.hh>
#include <fall_n/mat/FiberSection.hh>
#include <fall_n/mat/FiniteStrainDamage.hh>
#include <fall_n/mat/FixedCrackBand3D.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/KentPark.hh>
#include <fall_n/mat/KoBathe3D.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/StoredEnergy.hh>
#include <fall_n/mat/Strain.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/rc/ColumnSpec.hh>
#include <fall_n/solve/Damping.hh>
#include <fall_n/xfem/PlaneLevelSet.hh>
#include <fall_n/xfem/cohesive_law.hh>
#include <fall_n/rc/sections.hh>
#include <fall_n/xfem/RebarBridge.hh>
#include <fall_n/xfem/Continuum.hh>

using namespace fall_n;

namespace {

using Vector6 = Eigen::Vector<double, 6>;

constexpr double fpc = 30.0; // MPa
constexpr double concrete_modulus = 2.0 * fpc / 0.002;
constexpr double steel_modulus = 200000.0; // MPa

Material<mat::Uniaxial> concrete()
{
    return Material<mat::Uniaxial>{mat::InelasticMaterial<mat::KentPark>{{.fc = fpc}},
                                   mat::InelasticUpdate{}};
}

Material<mat::Uniaxial> steel()
{
    return Material<mat::Uniaxial>{
        mat::InelasticMaterial<mat::MenegottoPinto>{{.E = steel_modulus, .fy = 420.0, .b = 0.01}},
        mat::InelasticUpdate{}};
}

mat::BeamStrain<6, 3> section_strain(double axial, double curvature_y, double curvature_z)
{
    Vector6 v;
    v << axial, curvature_y, curvature_z, 0.0, 0.0, 0.0;
    mat::BeamStrain<6, 3> e;
    e.set_components(v);
    return e;
}

Material<mat::Timoshenko3D> rc_column()
{
    return rc::make_section(rc::ColumnSpec{.b = 0.5,
                                           .h = 0.5,
                                           .cover = 0.04,
                                           .bar_diameter = 0.020,
                                           .tie_spacing = 0.10,
                                           .fpc = 35.0,
                                           .nu = 0.20,
                                           .steel = {.E = steel_modulus, .fy = 420.0, .b = 0.01},
                                           .tie_fy = 420.0});
}

} // namespace

// =============================================================================
//  Section
// =============================================================================

TEST_CASE("fiber section: the tangent without a strain is the sum of the initial fiber moduli")
{
    // Four concrete fibers and two bars, not symmetric about z, so that EI_z and the coupling
    // terms enter the comparison too.
    struct Layout {
        double y, z, area, modulus;
    };
    const std::array<Layout, 6> layout{{{-0.10, -0.15, 0.030, concrete_modulus},
                                        {0.10, -0.15, 0.030, concrete_modulus},
                                        {-0.10, 0.15, 0.030, concrete_modulus},
                                        {0.10, 0.15, 0.030, concrete_modulus},
                                        {0.05, -0.20, 4.0e-4, steel_modulus},
                                        {0.05, 0.20, 6.0e-4, steel_modulus}}};
    constexpr double G = 12500.0, ky = 5.0 / 6.0, kz = 5.0 / 6.0, J = 1.0e-3;

    mat::FiberSection3D law{{.G = G, .ky = ky, .kz = kz, .J = J}};
    Eigen::Matrix<double, 6, 6> expected = Eigen::Matrix<double, 6, 6>::Zero();
    double area = 0.0;
    for (const auto& f : layout) {
        law.add_fiber(
            mat::Fiber{{f.y, f.z}, f.area, f.modulus == steel_modulus ? steel() : concrete()});
        Eigen::RowVector<double, 6> b;
        b << 1.0, -f.z, f.y, 0.0, 0.0, 0.0;
        expected += f.modulus * f.area * b.transpose() * b;
        area += f.area;
    }
    expected(3, 3) = ky * G * area;
    expected(4, 4) = kz * G * area;
    expected(5, 5) = G * J;

    const Material<mat::Timoshenko3D> virgin{
        mat::InelasticMaterial<mat::FiberSection3D>{std::move(law)}, mat::InelasticUpdate{}};
    const double tol = 1.0e-12 * expected.norm();
    REQUIRE((virgin.tangent() - expected).norm() <= tol);

    struct History {
        std::string_view name;
        mat::BeamStrain<6, 3> strain;
    };
    for (const auto& [name, strain] :
         {History{"compression", section_strain(-3.0e-4, 0.0, 0.0)},
          History{"crushing", section_strain(-3.0e-3, 0.0, 0.0)},
          History{"cracking and yielding in bending", section_strain(0.0, 2.0e-2, 0.0)}}) {
        Material<mat::Timoshenko3D> section = virgin;
        section.commit(strain);
        const double EA = section.tangent()(0, 0);
        INFO(name << ": EA " << EA << " of " << expected(0, 0) << ", EI_y "
                  << section.tangent()(1, 1) << " of " << expected(1, 1));
        // The history changes the tangent at zero strain, so the two are different questions.
        REQUIRE((section.tangent(mat::BeamStrain<6, 3>{}) - expected).norm() >
                0.1 * expected.norm());
        CHECK((section.tangent() - expected).norm() <= tol);
        CHECK((section.ref().tangent() - expected).norm() <= tol);
        CHECK((section.cref().tangent() - expected).norm() <= tol);
    }
}

// =============================================================================
//  Laws
// =============================================================================

namespace {

// Commits the strain and requires the tangent without a strain of the untouched copy.
template <typename Space, typename StrainType>
void check_law(std::string_view name, const Material<Space>& virgin, const StrainType& strain)
{
    Material<Space> loaded = virgin;
    loaded.commit(strain);
    INFO(name << ": |D₀| " << virgin.tangent().norm() << ", after the commit "
              << loaded.tangent().norm());
    CHECK((virgin.tangent() - virgin.tangent(StrainType{})).norm() == 0.0);
    CHECK((loaded.tangent() - virgin.tangent()).norm() == 0.0);
}

} // namespace

TEST_CASE("the tangent without a strain does not change with the history of the law")
{
    const mat::Strain<6> tension = [] {
        mat::Strain<6> k;
        k.set_strain(Vector6{1.0e-3, -2.0e-4, -2.0e-4, 0.0, 0.0, 3.0e-4});
        return k;
    }();
    const mat::Strain<6> compression = [] {
        mat::Strain<6> k;
        k.set_strain(Vector6{-2.0e-3, 4.0e-4, 4.0e-4, 0.0, 0.0, 3.0e-4});
        return k;
    }();
    using Solid = Material<mat::Solid3D>;
    check_law("J2",
              Solid{mat::J2Material3D{{.E = 200.0, .nu = 0.3, .sigma_y = 0.1, .H = 10.0}},
                    mat::InelasticUpdate{}},
              tension);
    for (const auto& strain : {tension, compression}) {
        check_law("Ko-Bathe 3D",
                  Solid{mat::InelasticMaterial<mat::KoBathe3D>{30.0}, mat::InelasticUpdate{}},
                  strain);
        check_law("cyclic crack band",
                  Solid{mat::InelasticMaterial<mat::CyclicCrackBand3D>{{.fc = 30.0,
                                                                        .E = 25000.0,
                                                                        .nu = 0.2,
                                                                        .ft = 3.0,
                                                                        .Gf = 0.1,
                                                                        .band_width = 100.0}},
                        mat::InelasticUpdate{}},
                  strain);
        check_law("fixed crack band",
                  Solid{mat::InelasticMaterial<mat::FixedCrackBand3D>{{.fc = 30.0,
                                                                       .E = 25000.0,
                                                                       .nu = 0.2,
                                                                       .ft = 3.0,
                                                                       .Gf = 0.1,
                                                                       .band_width = 100.0}},
                        mat::InelasticUpdate{}},
                  strain);
    }
    check_law("neo-Hookean damage",
              Solid{mat::InelasticMaterial<mat::NeoHookeanDamage<3>>{
                        mat::NeoHookean<3>::from_E_nu(200.0, 0.3)},
                    mat::InelasticUpdate{}},
              tension);
    check_law("linear elastic", Solid{mat::ElasticMaterial3D{200.0, 0.3}, mat::ElasticUpdate{}},
              tension);
    for (const double strain : {-1.0e-4, -2.0e-3, -8.0e-3, 1.0e-2}) {
        check_law("Kent-Park", concrete(), mat::Strain<1>{strain});
        check_law("Menegotto-Pinto", steel(), mat::Strain<1>{strain});
    }
}

// =============================================================================
//  Elements
// =============================================================================

namespace {

// Numbers the DOFs that the element declares in its nodes, 0, 1, 2, ... in node order.
template <typename ElementType>
PetscInt number_dofs(Domain<3>& domain, ElementType& element)
{
    element.declare_dofs();
    PetscInt next = 0;
    for (auto& node : domain.nodes()) {
        std::vector<PetscInt> dofs(node.num_dofs());
        for (auto& dof : dofs)
            dof = next++;
        node.set_dof_index(dofs);
    }
    return next;
}

// Stiffness that the element adds to a linear analysis, over the n nodal DOFs.
template <typename ElementType>
Eigen::MatrixXd linear_stiffness(ElementType& element, PetscInt n)
{
    Mat K = nullptr;
    MatCreateSeqDense(PETSC_COMM_SELF, n, n, nullptr, &K);
    std::vector<PetscInt> identity(static_cast<std::size_t>(n));
    for (PetscInt i = 0; i < n; ++i)
        identity[static_cast<std::size_t>(i)] = i;
    ISLocalToGlobalMapping map = nullptr;
    ISLocalToGlobalMappingCreate(PETSC_COMM_SELF, 1, n, identity.data(), PETSC_COPY_VALUES, &map);
    MatSetLocalToGlobalMapping(K, map, map);
    ISLocalToGlobalMappingDestroy(&map);

    element.add_K(K);
    MatAssemblyBegin(K, MAT_FINAL_ASSEMBLY);
    MatAssemblyEnd(K, MAT_FINAL_ASSEMBLY);
    Eigen::MatrixXd dense(n, n);
    MatGetValues(K, n, identity.data(), n, identity.data(), dense.data());
    MatDestroy(&K);
    return dense.transpose(); // MatGetValues writes by rows
}

// Evaluates and commits the element at the nodal DOF values u.
template <typename ElementType>
void commit_at(ElementType& element, const Eigen::VectorXd& u)
{
    Vec v = nullptr;
    VecCreateSeq(PETSC_COMM_SELF, static_cast<PetscInt>(u.size()), &v);
    for (Eigen::Index i = 0; i < u.size(); ++i) {
        VecSetValue(v, static_cast<PetscInt>(i), u[i], INSERT_VALUES);
    }
    VecAssemblyBegin(v);
    VecAssemblyEnd(v);
    (void)element.K_T(element.gather(v));
    element.commit(v);
    VecDestroy(&v);
}

template <typename ElementType>
void check_element(std::string_view name,
                   Domain<3>& domain,
                   ElementType& element,
                   const std::vector<Eigen::VectorXd>& history)
{
    const PetscInt n = number_dofs(domain, element);
    const Eigen::MatrixXd virgin = linear_stiffness(element, n);
    for (const auto& u : history) {
        REQUIRE(u.size() == n);
        commit_at(element, u);
    }
    const Eigen::MatrixXd loaded = linear_stiffness(element, n);
    INFO(name << ": |K₀| " << virgin.norm() << ", change after the commits "
              << (loaded - virgin).norm());
    REQUIRE(virgin.norm() > 0.0);
    CHECK((loaded - virgin).norm() == 0.0);
}

void build_line(Domain<3>& domain, std::size_t nodes, double length)
{
    for (std::size_t i = 0; i < nodes; ++i) {
        domain.add_node(static_cast<PetscInt>(i), 0.0, 0.0,
                        length * static_cast<double>(i) / static_cast<double>(nodes - 1));
    }
    std::array<PetscInt, 4> conn{0, 1, 2, 3};
    if (nodes == 2) {
        domain.add_cell<mesh::Lagrange<3, 2>>(gauss::Legendre<2>{}, 0, conn.data());
    } else {
        domain.add_cell<mesh::Lagrange<3, 4>>(gauss::Legendre<3>{}, 0, conn.data());
    }
    domain.build();
}

void build_hexahedron(Domain<3>& domain)
{
    domain.reserve_nodes(8);
    for (int node = 0; node < 8; ++node) {
        domain.add_node(node, node % 2 == 0 ? 0.0 : 1.0, (node / 2) % 2 == 0 ? 0.0 : 1.0,
                        node < 4 ? 0.0 : 1.0);
    }
    std::array<PetscInt, 8> conn{0, 1, 2, 3, 4, 5, 6, 7};
    domain.add_cell<mesh::Lagrange<3, 2, 2, 2>>(gauss::Legendre<2, 2, 2>{}, 0, conn.data());
    domain.build();
}

// Nodal values of u_z = e z, with the other DOFs at zero.
Eigen::VectorXd axial_field(const Domain<3>& domain, int dofs_per_node, double e)
{
    Eigen::VectorXd u =
        Eigen::VectorXd::Zero(static_cast<Eigen::Index>(dofs_per_node * domain.num_nodes()));
    for (std::size_t i = 0; i < domain.num_nodes(); ++i) {
        u[dofs_per_node * static_cast<Eigen::Index>(i) + 2] = e * domain.node(i).coord(2);
    }
    return u;
}

// Rigid rotation by the rotation vector w: u_I = (R − I) x_I, θ_I = w.
Eigen::VectorXd rigid_rotation(const Domain<3>& domain, const Eigen::Vector3d& w)
{
    const Eigen::Matrix3d R = Eigen::AngleAxisd{w.norm(), w.normalized()}.toRotationMatrix();
    Eigen::VectorXd u(static_cast<Eigen::Index>(6 * domain.num_nodes()));
    for (std::size_t i = 0; i < domain.num_nodes(); ++i) {
        const auto& node = domain.node(i);
        const Eigen::Vector3d x{node.coord(0), node.coord(1), node.coord(2)};
        u.segment<3>(6 * static_cast<Eigen::Index>(i)) = R * x - x;
        u.segment<3>(6 * static_cast<Eigen::Index>(i) + 3) = w;
    }
    return u;
}

} // namespace

TEST_CASE("the linear stiffness of an element does not change with its history")
{
    SUBCASE("hexahedron, Ko-Bathe concrete")
    {
        Domain<3> domain;
        build_hexahedron(domain);
        elem::Continuum<mat::Solid3D> element{
            &domain.cell(0), Material<mat::Solid3D>{mat::InelasticMaterial<mat::KoBathe3D>{30.0},
                                                    mat::InelasticUpdate{}}};
        check_element("hexahedron", domain, element, {axial_field(domain, 3, -2.0e-3)});
    }
    SUBCASE("truss, Kent-Park concrete")
    {
        Domain<3> domain;
        build_line(domain, 2, 2.0);
        elem::Truss<3> element{&domain.cell(0), concrete(), 0.04};
        check_element("truss", domain, element, {axial_field(domain, 3, -3.0e-4)});
    }
    SUBCASE("two-node beam, RC column section")
    {
        Domain<3> domain;
        build_line(domain, 2, 3.2);
        elem::Beam<mat::Timoshenko3D, 3> element{&domain.cell(0), rc_column()};
        check_element("beam", domain, element, {axial_field(domain, 6, -3.0e-4)});
    }
    SUBCASE("four-node beam, RC column section")
    {
        Domain<3> domain;
        build_line(domain, 4, 3.2);
        elem::TimoshenkoBeam<4> element{&domain.cell(0), rc_column()};
        check_element("four-node beam", domain, element, {axial_field(domain, 6, -3.0e-4)});
    }
    SUBCASE("corotational beam, elastic section after two rotations about different axes")
    {
        Domain<3> domain;
        build_line(domain, 2, 3.2);
        const Material<mat::Timoshenko3D> section{mat::TimoshenkoMaterial3D{{.E = 30000.0,
                                                                             .G = 12500.0,
                                                                             .A = 0.25,
                                                                             .Iy = 5.2e-3,
                                                                             .Iz = 5.2e-3,
                                                                             .J = 8.8e-3,
                                                                             .ky = 5.0 / 6.0,
                                                                             .kz = 5.0 / 6.0}},
                                                  mat::ElasticUpdate{}};
        elem::Beam<mat::Timoshenko3D, 3, kin::beam::Corotational> element{&domain.cell(0), section};
        check_element("corotational beam", domain, element,
                      {rigid_rotation(domain, Eigen::Vector3d{0.6, 0.0, 0.0}),
                       rigid_rotation(domain, Eigen::Vector3d{0.6, 0.5, 0.0})});
    }
    SUBCASE("corotational shell, elastic section after a rotation")
    {
        Domain<3> domain;
        domain.add_node(0, 0.0, 0.0, 0.0);
        domain.add_node(1, 1.0, 0.0, 0.0);
        domain.add_node(2, 0.0, 1.0, 0.0);
        domain.add_node(3, 1.0, 1.0, 0.0);
        std::array<PetscInt, 4> conn{0, 1, 2, 3};
        domain.add_cell<mesh::Lagrange<3, 2, 2>>(gauss::Legendre<2, 2>{}, 0, conn.data());
        domain.build();
        elem::MITC4<mat::Shell3D, kin::shell::detail::Corotational> element{
            &domain.cell(0),
            Material<mat::Shell3D>{mat::MindlinShellMaterial{{.E = 30000.0, .nu = 0.2, .t = 0.1}},
                                   mat::ElasticUpdate{}}};
        check_element("corotational shell", domain, element,
                      {rigid_rotation(domain, Eigen::Vector3d{0.4, 0.0, 0.0})});
    }
    SUBCASE("cut hexahedron, Ko-Bathe concrete and an opened cohesive crack")
    {
        Domain<3> domain;
        build_hexahedron(domain);
        xfem::Continuum<mat::Solid3D> element{
            &domain.cell(0),
            Material<mat::Solid3D>{mat::InelasticMaterial<mat::KoBathe3D>{30.0},
                                   mat::InelasticUpdate{}},
            xfem::PlaneLevelSet{Eigen::Vector3d{0.0, 0.0, 0.5}, Eigen::Vector3d::UnitZ()},
            xfem::CohesiveParameters{.normal_stiffness = 1.0e5,
                                     .shear_stiffness = 5.0e4,
                                     .tensile_strength = 3.0,
                                     .fracture_energy = 1.0e-4,
                                     .mode_mixity_weight = 1.0,
                                     .contact_stiffness = 1.0e5,
                                     .residual_shear = 0.10}};
        Eigen::VectorXd u = Eigen::VectorXd::Zero(48);
        for (Eigen::Index node = 0; node < 8; ++node) {
            u[6 * node + 2] = node < 4 ? 0.0 : -2.0e-3; // compression of the solid
            u[6 * node + 5] = 5.0e-5;                   // opening of the crack
        }
        check_element("cut hexahedron", domain, element, {u});
    }
    SUBCASE("crack-crossing bar, yielded steel")
    {
        Domain<3> domain;
        build_hexahedron(domain);
        xfem::RebarBridge element{
            &domain.cell(0),          steel(), std::array<double, 3>{0.0, 0.0, 0.0},
            Eigen::Vector3d::UnitZ(), 1.0e-4,  0.10};
        element.declare_dofs();
        const Eigen::VectorXd u = Eigen::VectorXd::Constant(48, 5.0e-4);
        check_element("crack-crossing bar", domain, element, {u});
    }
    SUBCASE("crack-crossing bar, bounded slip past its yield force")
    {
        Domain<3> domain;
        build_hexahedron(domain);
        xfem::RebarBridge element{
            &domain.cell(0),
            std::array<double, 3>{0.0, 0.0, 0.0},
            Eigen::Vector3d::UnitZ(),
            1.0e-4,
            0.10,
            xfem::SlipParameters{
                .stiffness = 2.0, .yield_force = 1.0e-4, .hardening_ratio = 0.1, .force_cap = 1.0}};
        const Eigen::VectorXd u = Eigen::VectorXd::Constant(48, 1.0e-3);
        check_element("bounded slip", domain, element, {u});
    }
}

// =============================================================================
//  Damping matrix of a preloaded model
// =============================================================================

namespace {

// C = K₀ of a one-element RC column of 3.2 m, after a converged static step with the axial
// force P at the top when P ≠ 0.
Eigen::MatrixXd stiffness_damping(double P)
{
    Domain<3> domain;
    build_line(domain, 2, 3.2);
    FrameModel::container_type elements;
    elements.emplace_back(elem::Beam<mat::Timoshenko3D, 3>{&domain.cell(0), rc_column()});
    FrameModel model{domain, std::move(elements)};
    model.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
    model.setup();

    if (P != 0.0) {
        model.add_load(1, 0.0, 0.0, P, 0.0, 0.0, 0.0);
        NonlinearAnalysis preload{model};
        REQUIRE(preload.solve_incremental({.count = 4, .max_bisections = 4}));
    }

    DynamicAnalysis dynamics{model};
    dynamics.set_density(2.4e-3);
    dynamics.set_damping(fall_n::solve::Rayleigh{.alpha_M = 0.0, .beta_K = 1.0});
    dynamics.setup();

    Mat dense = nullptr;
    MatConvert(dynamics.damping_matrix(), MATSEQDENSE, MAT_INITIAL_MATRIX, &dense);
    PetscInt n = 0;
    MatGetSize(dense, &n, nullptr);
    Eigen::MatrixXd C(n, n);
    for (PetscInt i = 0; i < n; ++i) {
        for (PetscInt j = 0; j < n; ++j) {
            PetscScalar value = 0.0;
            MatGetValue(dense, i, j, &value);
            C(i, j) = value;
        }
    }
    MatDestroy(&dense);
    return C;
}

} // namespace

TEST_CASE("the stiffness-proportional damping does not depend on a static preload")
{
    const Eigen::MatrixXd virgin = stiffness_damping(0.0);
    const Eigen::MatrixXd preloaded = stiffness_damping(-1.0);
    INFO("axial entry of K0: virgin " << virgin(2, 2) << ", after 1 MN of compression "
                                      << preloaded(2, 2));
    REQUIRE(virgin.norm() > 0.0);
    CHECK((preloaded - virgin).norm() == 0.0);
}
