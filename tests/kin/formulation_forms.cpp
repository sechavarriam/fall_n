// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the two forms of a continuum formulation written outside the library: one that reads a
// point through its gradients and one that reads it through its cell. An element takes the one
// that the formulation offers, and gives the same bits as the formulation of the library that
// both of them call.

#include <array>
#include <cstddef>

#include <Eigen/Dense>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/Formulation.hh>
#include <fall_n/kin/TotalLagrangian.hh>
#include <fall_n/mat/Hyperelastic.hh>
#include <fall_n/mat/StoredEnergy.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>

namespace {

namespace elem = fall_n::elem;
namespace kin = fall_n::kin;
namespace mat = fall_n::mat;
namespace mesh = fall_n::mesh;

template <std::size_t dim>
using Gradients = Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>;
template <std::size_t dim>
using Tensor = Eigen::Matrix<double, static_cast<int>(dim), static_cast<int>(dim)>;

// The total Lagrangian formulation, on the gradients of the point.
struct OnGradients {
    static constexpr bool is_spatial = false;
    static constexpr bool has_geometric_stiffness = true;

    template <std::size_t dim>
    static auto b_matrix(const Gradients<dim>& dN_dX, std::size_t ndof)
    {
        return kin::TotalLagrangian::b_matrix<dim>(dN_dX, ndof);
    }
    template <std::size_t dim>
    static kin::Evaluation<dim>
    evaluate(const Gradients<dim>& dN_dX, std::size_t ndof, const Eigen::VectorXd& u_e)
    {
        return kin::TotalLagrangian::evaluate<dim>(dN_dX, ndof, u_e);
    }
    template <std::size_t dim>
    static Eigen::MatrixXd
    geometric_stiffness(const Gradients<dim>& dN_dX, std::size_t ndof, const Tensor<dim>& S)
    {
        return kin::TotalLagrangian::geometric_stiffness<dim>(dN_dX, ndof, S);
    }
};

// The same formulation, on the cell and the natural coordinates of the point.
struct OnCell {
    static constexpr bool is_spatial = false;
    static constexpr bool has_geometric_stiffness = true;

    template <std::size_t dim>
    static auto b_matrix(mesh::Cell<dim>* cell,
                         std::size_t num_nodes,
                         std::size_t ndof,
                         const std::array<double, dim>& xi)
    {
        return kin::TotalLagrangian::b_matrix<dim>(cell, num_nodes, ndof, xi);
    }
    template <std::size_t dim>
    static kin::Evaluation<dim> evaluate(mesh::Cell<dim>* cell,
                                         std::size_t num_nodes,
                                         std::size_t ndof,
                                         const std::array<double, dim>& xi,
                                         const Eigen::VectorXd& u_e)
    {
        return kin::TotalLagrangian::evaluate<dim>(cell, num_nodes, ndof, xi, u_e);
    }
    template <std::size_t dim>
    static Eigen::MatrixXd geometric_stiffness(mesh::Cell<dim>* cell,
                                               std::size_t num_nodes,
                                               std::size_t ndof,
                                               const std::array<double, dim>& xi,
                                               const Tensor<dim>& S)
    {
        return kin::TotalLagrangian::geometric_stiffness<dim>(cell, num_nodes, ndof, xi, S);
    }
};

// It announces a stiffness K_σ that it does not offer.
struct Unfinished : OnGradients {
    static void geometric_stiffness() {}
};

} // namespace

template <>
struct fall_n::kin::FormulationTraits<OnGradients>
    : fall_n::kin::FormulationTraits<fall_n::kin::TotalLagrangian> {};
template <>
struct fall_n::kin::FormulationTraits<OnCell>
    : fall_n::kin::FormulationTraits<fall_n::kin::TotalLagrangian> {};
template <>
struct fall_n::kin::FormulationTraits<Unfinished>
    : fall_n::kin::FormulationTraits<fall_n::kin::TotalLagrangian> {};

namespace {

static_assert(kin::Formulation<OnGradients> && kin::Formulation<OnCell>);
static_assert(kin::GradientFormulation<OnGradients> && !kin::CellFormulation<OnGradients>);
static_assert(kin::CellFormulation<OnCell> && !kin::GradientFormulation<OnCell>);
static_assert(!kin::Formulation<Unfinished>);

// A distorted hexahedron, so that J differs from point to point.
void build_hexahedron(fall_n::Domain<3>& domain)
{
    domain.add_node(0, 0.05, -0.03, 0.02);
    domain.add_node(1, 0.92, 0.04, -0.05);
    domain.add_node(2, 0.06, 0.87, 0.03);
    domain.add_node(3, 0.96, 0.74, 0.08);
    domain.add_node(4, 0.07, 0.02, 1.14);
    domain.add_node(5, 0.97, 0.05, 1.24);
    domain.add_node(6, 0.04, 0.73, 1.17);
    domain.add_node(7, 0.94, 0.83, 1.32);
    std::array<PetscInt, 8> nodes{0, 1, 2, 3, 4, 5, 6, 7};
    domain.add_cell<mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{}, 0,
                                                nodes.data());
    domain.build();
}

// Every operation of the element that calls its formulation.
template <typename KinematicPolicy>
struct Response {
    Eigen::MatrixXd K;
    Eigen::MatrixXd K_sigma;
    Eigen::VectorXd f;
    Eigen::MatrixXd K_T;
    Eigen::VectorXd strain;
    Eigen::MatrixXd B;

    Response(mesh::Cell<3>& cell, const Eigen::VectorXd& u_e)
    {
        const mat::NeoHookeanElastic<3> law{mat::NeoHookean<3>{115.0, 77.0}};
        elem::Continuum<mat::Solid3D, KinematicPolicy> element{&cell,
                                                               fall_n::Material<mat::Solid3D>{law}};
        K = element.K();
        K_sigma = element.K_sigma(u_e);
        f = element.internal_force(u_e);
        K_T = element.K_T(u_e);
        const auto E = element.strain_at(3, u_e);
        strain = E.components();
        B = element.B({0.2, -0.4, 0.6});
    }
};

template <typename KinematicPolicy>
void check_same_bits(mesh::Cell<3>& cell, const Eigen::VectorXd& u_e)
{
    const Response<kin::TotalLagrangian> reference{cell, u_e};
    const Response<KinematicPolicy> response{cell, u_e};
    CHECK(response.K == reference.K);
    CHECK(response.K_sigma == reference.K_sigma);
    CHECK(response.f == reference.f);
    CHECK(response.K_T == reference.K_T);
    CHECK(response.strain == reference.strain);
    CHECK(response.B == reference.B);
}

} // namespace

TEST_CASE("an element takes the form that its formulation offers")
{
    fall_n::Domain<3> domain;
    build_hexahedron(domain);
    auto& cell = domain.cells()[0];

    Eigen::VectorXd u_e(24);
    for (Eigen::Index i = 0; i < u_e.size(); ++i) {
        u_e[i] = 0.02 * static_cast<double>((7 * i) % 11) - 0.1;
    }
    SUBCASE("on the gradients of the point")
    {
        check_same_bits<OnGradients>(cell, u_e);
    }
    SUBCASE("on the cell")
    {
        check_same_bits<OnCell>(cell, u_e);
    }
}
