// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests that the linear stiffness an element of xfem adds to a linear analysis does not change
// with the history of its materials, its cohesive crack and its bars, as elem.linear_stiffness
// checks for the elements of elem: the stiffness that add_K adds is compared before and after a
// commit, entry by entry.

#include <array>
#include <cstddef>
#include <string_view>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/KoBathe3D.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/xfem/Continuum.hh>
#include <fall_n/xfem/PlaneLevelSet.hh>
#include <fall_n/xfem/RebarBridge.hh>
#include <fall_n/xfem/cohesive_law.hh>

using namespace fall_n;

namespace {

constexpr double steel_modulus = 200000.0; // MPa

Material<mat::Uniaxial> steel()
{
    return Material<mat::Uniaxial>{
        mat::InelasticMaterial<mat::MenegottoPinto>{{.E = steel_modulus, .fy = 420.0, .b = 0.01}},
        mat::InelasticUpdate{}};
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

} // namespace

TEST_CASE("the linear stiffness of an element does not change with its history")
{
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
