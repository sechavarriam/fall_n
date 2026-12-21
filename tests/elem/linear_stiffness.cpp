// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests that the linear stiffness an element adds to a linear analysis does not change with the
// history of its materials. The elements assemble it from the tangent without a strain, the
// stiffness of the virgin point (mat.initial_tangent), and DynamicAnalysis takes it as the K₀ of
// the Rayleigh damping C = α M + β K₀, a property of the undeformed, unloaded structure.
//
// The stiffness that add_K adds is compared before and after a commit, entry by entry. A
// corotational element also has to return to its reference frame. xfem.linear_stiffness checks
// the elements of xfem.

#include <array>
#include <cstddef>
#include <string_view>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/Shell.hh>
#include <fall_n/elem/TimoshenkoBeam.hh>
#include <fall_n/elem/Truss.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/beam/Corotational.hh>
#include <fall_n/kin/shell/Corotational.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/KentPark.hh>
#include <fall_n/mat/KoBathe3D.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/rc/ColumnSpec.hh>
#include <fall_n/rc/sections.hh>

using namespace fall_n;

namespace {

constexpr double fpc = 30.0;               // MPa
constexpr double steel_modulus = 200000.0; // MPa

Material<mat::Uniaxial> concrete()
{
    return Material<mat::Uniaxial>{mat::InelasticMaterial<mat::KentPark>{{.fc = fpc}},
                                   mat::InelasticUpdate{}};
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
}
