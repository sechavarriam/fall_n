// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the assembly of a continuum point by nodes: the forces and the blocks are Bᵀσ and BᵀCB of
// the matrix B of kin::SmallStrain in one, two and three dimensions, and an element assembles
// them where its formulation allows it.

#include <array>
#include <cstddef>

#include <Eigen/Dense>

#include "doctest.h"
#include "rng.hh"

#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/detail/node_blocks.hh>
#include <fall_n/kin/Formulation.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/kin/TotalLagrangian.hh>
#include <fall_n/kin/UpdatedLagrangian.hh>
#include <fall_n/kin/assembly.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/math/SymmetricTensor2.hh>
#include <fall_n/mesh/Cell.hh>

namespace {

namespace kin = fall_n::kin;
namespace detail = fall_n::elem::detail;

// Largest entry of the difference, relative to the largest entry of the reference.
double gap(const Eigen::MatrixXd& value, const Eigen::MatrixXd& reference)
{
    return (value - reference).cwiseAbs().maxCoeff() / reference.cwiseAbs().maxCoeff();
}

template <std::size_t dim>
void check_point(std::size_t num_nodes)
{
    CAPTURE(dim);
    constexpr auto NV = static_cast<int>(fall_n::math::voigt_size<dim>());
    const auto n = static_cast<Eigen::Index>(num_nodes);
    const Eigen::Index size = static_cast<Eigen::Index>(dim) * n;

    fall_n::test::Rng rng{20261229};
    const auto draw = [&] { return rng.uniform(-1.0, 1.0); };
    const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)> dN_dX =
        Eigen::MatrixXd::NullaryExpr(n, static_cast<Eigen::Index>(dim), draw);
    const Eigen::VectorXd u_e = Eigen::VectorXd::NullaryExpr(size, draw);
    const Eigen::Vector<double, NV> stress = Eigen::VectorXd::NullaryExpr(NV, draw);
    // The tangent of a law with cracks or with damage is not symmetric.
    const kin::VoigtTangent<dim> C = Eigen::MatrixXd::NullaryExpr(NV, NV, draw);
    const double dV = 0.37;

    const auto B = kin::SmallStrain::b_matrix<dim>(dN_dX, dim);

    Eigen::VectorXd f_e = Eigen::VectorXd::Constant(size, 0.5);
    detail::add_node_forces<dim>(dN_dX, stress, dV, f_e);
    CHECK(gap(f_e, Eigen::VectorXd::Constant(size, 0.5) + dV * B.transpose() * stress) < 1e-14);

    Eigen::MatrixXd K_e = Eigen::MatrixXd::Constant(size, size, 0.5);
    detail::add_node_blocks<dim>(dN_dX, C, dV, K_e);
    CHECK(gap(K_e, Eigen::MatrixXd::Constant(size, size, 0.5) + dV * B.transpose() * C * B) <
          1e-14);

    const auto point = kin::SmallStrain::evaluate_strain<dim>(dN_dX, u_e);
    CHECK(point.B.size() == 0);
    CHECK(point.detF == 1.0);
    CHECK(gap(point.strain, B * u_e) < 1e-14);
    // The strain with B is the same one, bit by bit: a commit finds the trial of the residual.
    CHECK(point.strain == kin::SmallStrain::evaluate<dim>(dN_dX, dim, u_e).strain);
}

// A formulation written outside the library that keeps the strain of its base and halves its B.
struct Halved : kin::SmallStrain {
    template <std::size_t dim>
    static kin::Evaluation<dim> evaluate(fall_n::mesh::Cell<dim>* cell,
                                         std::size_t num_nodes,
                                         std::size_t ndof,
                                         const std::array<double, dim>& xi,
                                         const Eigen::VectorXd& u_e)
    {
        auto point = kin::SmallStrain::evaluate<dim>(cell, num_nodes, ndof, xi, u_e);
        point.B *= 0.5;
        return point;
    }
};

} // namespace

template <>
struct fall_n::kin::FormulationTraits<Halved>
    : fall_n::kin::FormulationTraits<fall_n::kin::SmallStrain> {};

namespace {

// It is a formulation, and the element has to read its B.
static_assert(kin::Formulation<Halved>);
static_assert(!kin::GradientFormulation<Halved>);
static_assert(!kin::NodewiseFormulation<Halved>);

// Only the formulation whose B is the symmetric gradient on ∂N/∂X at every displacement.
static_assert(kin::NodewiseFormulation<kin::SmallStrain, 1>);
static_assert(kin::NodewiseFormulation<kin::SmallStrain, 2>);
static_assert(!kin::NodewiseFormulation<kin::TotalLagrangian>);
static_assert(!kin::NodewiseFormulation<kin::UpdatedLagrangian>);

} // namespace

TEST_CASE("forces and blocks by nodes are those of the matrix B")
{
    check_point<1>(3);
    check_point<2>(4);
    check_point<2>(9);
    check_point<3>(8);
    check_point<3>(27);
}
