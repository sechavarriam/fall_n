// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the kinematic formulations of elem::Truss and the views of its material points: the
// measures of kin::truss against their derivatives, a rigid motion that leaves no strain, the
// force of a stretched bar in closed form, the tangent against the differences of the force for
// every formulation, on a straight and on a curved axis and with a law that keeps a history,
// the views at a displacement, and a two-bar arch whose force follows the closed form through
// its limit point and that a model solves on its rising branch.

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Element.hh>
#include <fall_n/Error.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/elem/Truss.hh>
#include <fall_n/elem/capabilities.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/kin/truss/Corotational.hh>
#include <fall_n/kin/truss/Formulation.hh>
#include <fall_n/kin/truss/Logarithmic.hh>
#include <fall_n/kin/truss/SmallStrain.hh>
#include <fall_n/kin/truss/TotalLagrangian.hh>
#include <fall_n/kin/truss/UpdatedLagrangian.hh>
#include <fall_n/mat/LawMaterial.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/PointBlock.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>

namespace {

using namespace fall_n;
namespace truss = fall_n::kin::truss;

constexpr double young = 200000.0;
constexpr double area = 2.5e-4;

// The formulations of the library model the concept, and so does a measure written outside it.
struct Hencky2 {
    static constexpr bool is_linear = false;
    static truss::Measure measure(const truss::Stretch& at)
    {
        const double lambda = at.lambda;
        const double e = std::log(lambda);
        // s = e + e², with s(1) = 0 and s′(1) = 1.
        return {.strain = e + e * e,
                .slope = (1.0 + 2.0 * e) / lambda,
                .curvature = (1.0 - 2.0 * e) / (lambda * lambda)};
    }
};
struct NoMeasure {
    static constexpr bool is_linear = false;
};
// A type that only says it is linear is not the small strain of a bar.
struct OnlyLinear {
    static constexpr bool is_linear = true;
};

static_assert(truss::Formulation<truss::SmallStrain>);
static_assert(truss::Formulation<truss::Corotational>);
static_assert(truss::Formulation<truss::TotalLagrangian>);
static_assert(truss::Formulation<truss::Logarithmic>);
static_assert(truss::Formulation<truss::UpdatedLagrangian>);
static_assert(truss::Formulation<Hencky2>);
static_assert(!truss::Formulation<NoMeasure>);
static_assert(!truss::Formulation<OnlyLinear>);
static_assert(!truss::Formulation<kin::SmallStrain>);
static_assert(!truss::Formulation<int>);

// The default formulation is the small strain, and the set of points comes last.
static_assert(std::same_as<elem::Truss<3>, elem::Truss<3, 2, truss::SmallStrain>>);
static_assert(std::same_as<elem::Truss<3>::kinematics_type, truss::SmallStrain>);
static_assert(elem::MaterialPointed<const elem::Truss<3>>);
static_assert(elem::DisplacementPointed<const elem::Truss<2, 3, truss::Corotational>>);
static_assert(elem::CellBound<const elem::Truss<3>>);
static_assert(FiniteElement<elem::Truss<3, 2, truss::Corotational>>);
static_assert(FiniteElement<elem::Truss<2, 3, truss::UpdatedLagrangian>>);

// The stretch λ of an axis as a formulation receives it.
truss::Stretch stretch_of(double lambda)
{
    return {.lambda = lambda, .green = 0.5 * (lambda * lambda - 1.0)};
}

Material<mat::Uniaxial> steel()
{
    return Material<mat::Uniaxial>{mat::LinearElastic1D{young}};
}

// One line cell with its nodes on a straight axis from p0 to p1.
template <std::size_t Dim, std::size_t NNodes>
struct Line {
    Domain<Dim> domain;

    Line(const Eigen::Vector<double, static_cast<int>(Dim)>& p0,
         const Eigen::Vector<double, static_cast<int>(Dim)>& p1)
    {
        std::array<PetscInt, NNodes> nodes{};
        for (std::size_t i = 0; i < NNodes; ++i) {
            const double s = static_cast<double>(i) / static_cast<double>(NNodes - 1);
            const Eigen::Vector<double, static_cast<int>(Dim)> x = p0 + s * (p1 - p0);
            if constexpr (Dim == 2) {
                domain.add_node(i, x[0], x[1]);
            } else {
                domain.add_node(i, x[0], x[1], x[2]);
            }
            nodes[i] = static_cast<PetscInt>(i);
        }
        domain.template add_cell<mesh::Lagrange<Dim, NNodes>>(gauss::Legendre<NNodes>{}, 0,
                                                              nodes.data());
        domain.build();
    }
};

// Displacements of the nodes of a line that carry it by the map x ↦ Q (x − p0) λ-stretched along
// its axis, plus a translation: u = c + F x − x with F = Q (I + (λ − 1) t tᵀ).
template <std::size_t Dim, std::size_t NNodes>
Eigen::VectorXd mapped(const Line<Dim, NNodes>& line,
                       const Eigen::Matrix<double, static_cast<int>(Dim), static_cast<int>(Dim)>& F,
                       const Eigen::Vector<double, static_cast<int>(Dim)>& shift)
{
    Eigen::VectorXd u(static_cast<Eigen::Index>(Dim * NNodes));
    for (std::size_t i = 0; i < NNodes; ++i) {
        const auto& node = line.domain.vertex(i);
        Eigen::Vector<double, static_cast<int>(Dim)> x;
        for (std::size_t c = 0; c < Dim; ++c) {
            x[static_cast<Eigen::Index>(c)] = node.coord(c);
        }
        u.segment(static_cast<Eigen::Index>(i * Dim), static_cast<Eigen::Index>(Dim)) =
            shift + F * x - x;
    }
    return u;
}

// A rotation of 3D space about a skew axis, and its plane counterpart.
Eigen::Matrix3d rotation_3d()
{
    return Eigen::AngleAxisd{0.9, Eigen::Vector3d{0.3, -0.5, 0.8}.normalized()}.toRotationMatrix();
}
Eigen::Matrix2d rotation_2d()
{
    return Eigen::Rotation2Dd{0.7}.toRotationMatrix();
}

// Largest entry of |K − (f(u + h e_j) − f(u − h e_j))/2h| over the entries, relative to the
// largest entry of K.
template <class Bar>
double tangent_gap(Bar& bar, const Eigen::VectorXd& u)
{
    const Eigen::MatrixXd K = bar.K_T(u);
    const double h = 1.0e-7;
    Eigen::MatrixXd numerical(K.rows(), K.cols());
    for (Eigen::Index j = 0; j < u.size(); ++j) {
        Eigen::VectorXd plus = u;
        Eigen::VectorXd minus = u;
        plus[j] += h;
        minus[j] -= h;
        numerical.col(j) = (bar.internal_force(plus) - bar.internal_force(minus)) / (2.0 * h);
    }
    return (K - numerical).cwiseAbs().maxCoeff() / K.cwiseAbs().maxCoeff();
}

// The checks that every exact formulation passes on one bar: no strain under a rigid motion, the
// closed-form force of a stretched and rotated bar, and a tangent that is the derivative of the
// force and is symmetric.
template <class Policy, std::size_t Dim, std::size_t NNodes>
void check_formulation()
{
    using Coordinates = Eigen::Vector<double, static_cast<int>(Dim)>;
    using Gradient = Eigen::Matrix<double, static_cast<int>(Dim), static_cast<int>(Dim)>;
    Coordinates p0 = Coordinates::Zero();
    Coordinates p1 = Coordinates::Zero();
    p0[0] = 0.2;
    p1[0] = 1.4;
    p1[1] = 0.9;
    if constexpr (Dim == 3) {
        p1[2] = -0.5;
    }
    Line<Dim, NNodes> line{p0, p1};
    const double length = (p1 - p0).norm();
    const Coordinates t = (p1 - p0) / length;
    Gradient Q;
    if constexpr (Dim == 2) {
        Q = rotation_2d();
    } else {
        Q = rotation_3d();
    }
    const Coordinates shift = Coordinates::Constant(0.35);

    elem::Truss<Dim, NNodes, Policy> bar{&line.domain.cell(0), steel(), area};

    // A rigid motion leaves the bar without strain and without force.
    const Eigen::VectorXd rigid = mapped<Dim, NNodes>(line, Q, shift);
    CHECK(bar.internal_force(rigid).cwiseAbs().maxCoeff() <= 1.0e-9 * young * area);
    for (const auto& point : bar.material_points(rigid)) {
        CHECK(std::abs(point.strain()[0]) <= 1.0e-13);
    }

    // Stretched by λ along its axis and then rotated, the bar has the strain of the measure at
    // every point and the axial force N = A c σ s′ along the rotated axis at its ends.
    const double lambda = 1.08;
    const Gradient F = Q * (Gradient::Identity() + (lambda - 1.0) * (t * t.transpose()));
    const Eigen::VectorXd stretched = mapped<Dim, NNodes>(line, F, shift);
    const truss::Measure measure = Policy::measure(stretch_of(lambda));
    const double force = area * measure.stress_factor * young * measure.strain * measure.slope;
    const Coordinates n = Q * t;
    const Eigen::VectorXd f = bar.internal_force(stretched);
    const auto last = static_cast<Eigen::Index>((NNodes - 1) * Dim);
    CHECK((f.head(static_cast<Eigen::Index>(Dim)) + force * n).cwiseAbs().maxCoeff() <=
          1.0e-9 * std::abs(force));
    CHECK((f.segment(last, static_cast<Eigen::Index>(Dim)) - force * n).cwiseAbs().maxCoeff() <=
          1.0e-9 * std::abs(force));
    if constexpr (NNodes == 3) {
        // The middle node of a bar under a uniform stretch carries no force.
        CHECK(f.segment(static_cast<Eigen::Index>(Dim), static_cast<Eigen::Index>(Dim))
                  .cwiseAbs()
                  .maxCoeff() <= 1.0e-9 * std::abs(force));
    }
    for (const auto& point : bar.material_points(stretched)) {
        CHECK(point.strain()[0] == doctest::Approx(measure.strain).epsilon(1.0e-12));
        CHECK(point.stress(point.strain())[0] ==
              doctest::Approx(young * measure.strain).epsilon(1.0e-12));
    }

    // The tangent is the derivative of the force at a state without symmetry, and it is
    // symmetric: the force derives from the strain energy of the bar.
    Eigen::VectorXd bent = stretched;
    for (Eigen::Index i = 0; i < bent.size(); ++i) {
        bent[i] += 0.03 * std::sin(1.7 * static_cast<double>(i + 1));
    }
    (void)bar.internal_force(bent);
    const Eigen::MatrixXd K = bar.K_T(bent);
    CHECK((K - K.transpose()).cwiseAbs().maxCoeff() <= 1.0e-10 * K.cwiseAbs().maxCoeff());
    CHECK(tangent_gap(bar, bent) <= 2.0e-6);

    // At the reference configuration every formulation has the stiffness of the small strain.
    elem::Truss<Dim, NNodes> linear_bar{&line.domain.cell(0), steel(), area};
    const Eigen::VectorXd zero = Eigen::VectorXd::Zero(bent.size());
    const Eigen::MatrixXd K_linear = linear_bar.K_T(zero);
    CHECK((bar.K_T(zero) - K_linear).cwiseAbs().maxCoeff() <=
          1.0e-12 * K_linear.cwiseAbs().maxCoeff());
}

// A three-node bar on a curved axis, with its middle node off the centre and off the chord, so
// that the tangent and the length density change from one integration point to the next.
struct Curved {
    Domain<3> domain;

    Curved()
    {
        domain.add_node(0, 0.0, 0.0, 0.0);
        domain.add_node(1, 1.1, 0.3, 0.1);
        domain.add_node(2, 2.0, 0.0, 0.2);
        std::array<PetscInt, 3> nodes{0, 1, 2};
        domain.add_cell<mesh::Lagrange<3, 3>>(gauss::Legendre<3>{}, 0, nodes.data());
        domain.build();
    }

    // Displacements of the nodes under the map x ↦ shift + F x.
    [[nodiscard]] Eigen::VectorXd carried(const Eigen::Matrix3d& F) const
    {
        Eigen::VectorXd u(9);
        for (std::size_t i = 0; i < 3; ++i) {
            const auto& node = domain.vertex(i);
            const Eigen::Vector3d x{node.coord(0), node.coord(1), node.coord(2)};
            u.segment<3>(static_cast<Eigen::Index>(3 * i)) =
                Eigen::Vector3d{0.2, -0.1, 0.4} + F * x - x;
        }
        return u;
    }
};

// The checks of an exact formulation on the curved bar.
template <class Policy>
void check_curved()
{
    Curved line;
    elem::Truss<3, 3, Policy> bar{&line.domain.cell(0), steel(), area};
    const Eigen::Matrix3d Q = rotation_3d();

    // A rigid motion leaves no strain and no force.
    const Eigen::VectorXd rigid = line.carried(Q);
    CHECK(bar.internal_force(rigid).cwiseAbs().maxCoeff() <= 1.0e-9 * young * area);
    for (const auto& point : bar.material_points(rigid)) {
        CHECK(std::abs(point.strain()[0]) <= 1.0e-13);
    }

    // A rotation with a uniform dilation by λ stretches every tangent of the axis by λ.
    const double lambda = 1.08;
    const Eigen::VectorXd dilated = line.carried(lambda * Q);
    for (const auto& point : bar.material_points(dilated)) {
        CHECK(point.strain()[0] ==
              doctest::Approx(Policy::measure(stretch_of(lambda)).strain).epsilon(1.0e-12));
    }

    // At a state without symmetry the forces of the nodes have no resultant and no moment
    // about the origin, the tangent is symmetric and it is the derivative of the force.
    Eigen::VectorXd bent = dilated;
    for (Eigen::Index i = 0; i < bent.size(); ++i) {
        bent[i] += 0.03 * std::sin(1.7 * static_cast<double>(i + 1));
    }
    const Eigen::VectorXd f = bar.internal_force(bent);
    Eigen::Vector3d resultant = Eigen::Vector3d::Zero();
    Eigen::Vector3d moment = Eigen::Vector3d::Zero();
    for (std::size_t i = 0; i < 3; ++i) {
        const auto& node = line.domain.vertex(i);
        const auto at = static_cast<Eigen::Index>(3 * i);
        const Eigen::Vector3d x =
            Eigen::Vector3d{node.coord(0), node.coord(1), node.coord(2)} + bent.segment<3>(at);
        resultant += f.segment<3>(at);
        moment += x.cross(Eigen::Vector3d{f.segment<3>(at)});
    }
    const double scale = f.cwiseAbs().maxCoeff();
    REQUIRE(scale > 1.0e-3 * young * area);
    CHECK(resultant.cwiseAbs().maxCoeff() <= 1.0e-12 * scale);
    CHECK(moment.cwiseAbs().maxCoeff() <= 1.0e-11 * scale);
    const Eigen::MatrixXd K = bar.K_T(bent);
    CHECK((K - K.transpose()).cwiseAbs().maxCoeff() <= 1.0e-10 * K.cwiseAbs().maxCoeff());
    CHECK(tangent_gap(bar, bent) <= 2.0e-6);
}

// A bar of steel that yields, under an exact formulation: the tangent with the tangent of
// the law, and the three ways of reaching a committed state.
template <class Policy>
void check_history()
{
    const Eigen::Vector3d p0{0.2, 0.0, 0.0};
    const Eigen::Vector3d p1{1.4, 0.9, -0.5};
    Line<3, 2> line{p0, p1};
    const Eigen::Vector3d t = (p1 - p0).normalized();
    const Eigen::Matrix3d Q = rotation_3d();
    const auto stretched = [&](double lambda) {
        const Eigen::Matrix3d F =
            Q * (Eigen::Matrix3d::Identity() + (lambda - 1.0) * (t * t.transpose()));
        return mapped<3, 2>(line, F, Eigen::Vector3d{0.35, 0.35, 0.35});
    };
    const Material<mat::Uniaxial> yielding{
        mat::MenegottoPinto{{.E = young, .fy = 420.0, .b = 0.01}}};
    using Bar = elem::Truss<3, 2, Policy>;

    // Past yield, at 1.5 % of stretch from the virgin state.
    const Eigen::VectorXd loaded = stretched(1.015);
    Bar accepted{&line.domain.cell(0), yielding, area};
    const Eigen::VectorXd f_loaded = accepted.internal_force(loaded);
    for (const auto& point : accepted.material_points(loaded)) {
        CHECK(point.stress(point.strain())[0] > 420.0);
    }
    CHECK(tangent_gap(accepted, loaded) <= 2.0e-6);

    // The commit that accepts the trial of the last evaluation, the commit that has to
    // evaluate, and the commit after a discarded trial leave the same history: the force of
    // the next displacement, an unloading, is the same to the last bit.
    CHECK((accepted.internal_force(loaded) - f_loaded).cwiseAbs().maxCoeff() == 0.0);
    (void)accepted.K_T(loaded);
    accepted.commit(loaded);
    Bar evaluated{&line.domain.cell(0), yielding, area};
    evaluated.commit(loaded);
    Bar reverted{&line.domain.cell(0), yielding, area};
    (void)reverted.internal_force(stretched(1.05));
    reverted.revert();
    reverted.commit(loaded);

    const Eigen::VectorXd unloaded = stretched(1.011);
    const Eigen::VectorXd f_accepted = accepted.internal_force(unloaded);
    CHECK((evaluated.internal_force(unloaded) - f_accepted).cwiseAbs().maxCoeff() == 0.0);
    CHECK((reverted.internal_force(unloaded) - f_accepted).cwiseAbs().maxCoeff() == 0.0);
    // The stress turned back, so the force fell below the one of the loaded state.
    CHECK(f_accepted.cwiseAbs().maxCoeff() < f_loaded.cwiseAbs().maxCoeff());
    CHECK(tangent_gap(accepted, unloaded) <= 2.0e-6);
}

// The strain that a bar on a skew axis reads when its second node moves by ε times the
// vector of the axis, so that the axis stretches by ε without turning.
template <class Policy>
double strain_of_pull(double epsilon)
{
    const Eigen::Vector3d p0{0.2, 0.0, 0.0};
    const Eigen::Vector3d p1{1.4, 0.9, -0.5};
    Line<3, 2> line{p0, p1};
    elem::Truss<3, 2, Policy> bar{&line.domain.cell(0), steel(), area};
    Eigen::VectorXd u = Eigen::VectorXd::Zero(6);
    u.tail<3>() = epsilon * (p1 - p0);
    return bar.material_points(u)[0].strain()[0];
}

// The largest entry of the force of that bar at rest, and its strain there.
template <class Policy>
std::pair<double, double> at_rest()
{
    Line<3, 2> line{Eigen::Vector3d{0.2, 0.0, 0.0}, Eigen::Vector3d{1.4, 0.9, -0.5}};
    elem::Truss<3, 2, Policy> bar{&line.domain.cell(0), steel(), area};
    const Eigen::VectorXd zero = Eigen::VectorXd::Zero(6);
    return {bar.internal_force(zero).cwiseAbs().maxCoeff(),
            bar.material_points(zero)[0].strain()[0]};
}

// Reads one translation of a node of a model.
template <class ModelType>
double displacement(const ModelType& model, std::size_t node, std::size_t component)
{
    const PetscInt dof = model.node(node).dofs()[component];
    PetscScalar value = 0.0;
    REQUIRE(VecGetValues(model.displacement(), 1, &dof, &value) == 0);
    return value;
}

} // namespace

TEST_CASE("the measures of a bar are consistent with their derivatives and agree at rest")
{
    const auto check = [](const char* name, auto measure) {
        INFO(name);
        const truss::Measure rest = measure(1.0);
        CHECK(rest.strain == doctest::Approx(0.0).epsilon(1.0e-15));
        CHECK(rest.slope == doctest::Approx(1.0).epsilon(1.0e-15));
        CHECK(rest.stress_factor == doctest::Approx(1.0).epsilon(1.0e-15));
        const double h = 1.0e-6;
        for (const double lambda : {0.6, 0.95, 1.0, 1.3, 2.5}) {
            const truss::Measure at = measure(lambda);
            const truss::Measure plus = measure(lambda + h);
            const truss::Measure minus = measure(lambda - h);
            CHECK(at.slope ==
                  doctest::Approx((plus.strain - minus.strain) / (2.0 * h)).epsilon(1e-7));
            CHECK(at.curvature ==
                  doctest::Approx((plus.slope - minus.slope) / (2.0 * h)).epsilon(1e-7));
            CHECK(at.factor_slope ==
                  doctest::Approx((plus.stress_factor - minus.stress_factor) / (2.0 * h))
                      .epsilon(1e-7));
        }
    };
    check("Corotational", [](double l) { return truss::Corotational::measure(stretch_of(l)); });
    check("TotalLagrangian",
          [](double l) { return truss::TotalLagrangian::measure(stretch_of(l)); });
    check("Logarithmic", [](double l) { return truss::Logarithmic::measure(stretch_of(l)); });
    check("UpdatedLagrangian",
          [](double l) { return truss::UpdatedLagrangian::measure(stretch_of(l)); });
    check("a measure of the test", [](double l) { return Hencky2::measure(stretch_of(l)); });

    // With the constant volume that it supposes, the updated Lagrangian force N = σ A/λ is the
    // one of a law in the true strain with the same Cauchy stress.
    const double lambda = 1.2;
    const truss::Measure almansi = truss::UpdatedLagrangian::measure(stretch_of(lambda));
    const truss::Measure true_strain = truss::Logarithmic::measure(stretch_of(lambda));
    const double sigma = 310.0;
    CHECK(almansi.stress_factor * sigma * almansi.slope ==
          doctest::Approx(sigma * true_strain.slope).epsilon(1.0e-14));
}

TEST_CASE("every exact formulation follows a bar through rotation and stretch")
{
    SUBCASE("corotational")
    {
        check_formulation<truss::Corotational, 3, 2>();
        check_formulation<truss::Corotational, 3, 3>();
        check_formulation<truss::Corotational, 2, 2>();
    }
    SUBCASE("total Lagrangian")
    {
        check_formulation<truss::TotalLagrangian, 3, 2>();
        check_formulation<truss::TotalLagrangian, 2, 3>();
    }
    SUBCASE("logarithmic")
    {
        check_formulation<truss::Logarithmic, 3, 2>();
        check_formulation<truss::Logarithmic, 3, 3>();
    }
    SUBCASE("updated Lagrangian")
    {
        check_formulation<truss::UpdatedLagrangian, 3, 2>();
        check_formulation<truss::UpdatedLagrangian, 3, 3>();
        check_formulation<truss::UpdatedLagrangian, 2, 2>();
    }
    SUBCASE("a measure written outside the library")
    {
        check_formulation<Hencky2, 3, 2>();
    }
}

TEST_CASE("the measures of a bar have their closed-form values")
{
    // At λ = 1.2, written out by hand, so that a measure that is consistent with its own
    // derivatives and is another one does not pass.
    const double lambda = 1.2;
    const truss::Measure nominal = truss::Corotational::measure(stretch_of(lambda));
    CHECK(nominal.strain == doctest::Approx(0.2).epsilon(1.0e-14));
    CHECK(nominal.slope == 1.0);
    CHECK(nominal.curvature == 0.0);
    CHECK(nominal.stress_factor == 1.0);
    CHECK(nominal.factor_slope == 0.0);

    const truss::Measure green = truss::TotalLagrangian::measure(stretch_of(lambda));
    CHECK(green.strain == doctest::Approx(0.22).epsilon(1.0e-14));
    CHECK(green.slope == doctest::Approx(1.2).epsilon(1.0e-14));
    CHECK(green.curvature == doctest::Approx(1.0).epsilon(1.0e-14));
    CHECK(green.stress_factor == 1.0);
    CHECK(green.factor_slope == 0.0);

    const truss::Measure hencky = truss::Logarithmic::measure(stretch_of(lambda));
    CHECK(hencky.strain == doctest::Approx(0.1823215567939546).epsilon(1.0e-14));
    CHECK(hencky.slope == doctest::Approx(0.8333333333333334).epsilon(1.0e-14));
    CHECK(hencky.curvature == doctest::Approx(-0.6944444444444444).epsilon(1.0e-14));
    CHECK(hencky.stress_factor == 1.0);
    CHECK(hencky.factor_slope == 0.0);

    const truss::Measure almansi = truss::UpdatedLagrangian::measure(stretch_of(lambda));
    CHECK(almansi.strain == doctest::Approx(0.1527777777777778).epsilon(1.0e-14));
    CHECK(almansi.slope == doctest::Approx(0.5787037037037037).epsilon(1.0e-14));
    CHECK(almansi.curvature == doctest::Approx(-1.4467592592592593).epsilon(1.0e-14));
    CHECK(almansi.stress_factor == doctest::Approx(1.44).epsilon(1.0e-14));
    CHECK(almansi.factor_slope == doctest::Approx(2.4).epsilon(1.0e-14));

    // One linear law of modulus E gives a different bar under each formulation. The axial
    // force over the reference area, c σ s′ with σ = E s, at this stretch [MPa]:
    const auto pull = [](const truss::Measure& m) {
        return m.stress_factor * young * m.strain * m.slope;
    };
    CHECK(pull(nominal) == doctest::Approx(40000.0).epsilon(1.0e-12));
    CHECK(pull(green) == doctest::Approx(52800.0).epsilon(1.0e-12));
    CHECK(pull(hencky) == doctest::Approx(30386.926132325767).epsilon(1.0e-12));
    CHECK(pull(almansi) == doctest::Approx(25462.962962962964).epsilon(1.0e-12));
}

TEST_CASE("the exact formulations keep the digits of a small strain and are at rest without "
          "force")
{
    // A stretch of 1e-10: the strain formed from λ would be right to six digits only.
    const double epsilon = 1.0e-10;
    const double q = epsilon + 0.5 * epsilon * epsilon;
    const auto agrees = [](double value, double expected) {
        return std::abs(value - expected) <= 1.0e-12 * std::abs(expected);
    };
    CHECK(agrees(strain_of_pull<truss::Corotational>(epsilon), epsilon));
    CHECK(agrees(strain_of_pull<truss::TotalLagrangian>(epsilon), q));
    CHECK(agrees(strain_of_pull<truss::Logarithmic>(epsilon), std::log1p(epsilon)));
    CHECK(agrees(strain_of_pull<truss::UpdatedLagrangian>(epsilon),
                 q / ((1.0 + epsilon) * (1.0 + epsilon))));

    // At rest a bar that is not along an axis has no strain and no force, to the last bit.
    const auto rests = [](const std::pair<double, double>& force_and_strain) {
        return force_and_strain.first == 0.0 && force_and_strain.second == 0.0;
    };
    CHECK(rests(at_rest<truss::Corotational>()));
    CHECK(rests(at_rest<truss::TotalLagrangian>()));
    CHECK(rests(at_rest<truss::Logarithmic>()));
    CHECK(rests(at_rest<truss::UpdatedLagrangian>()));
}

TEST_CASE("every exact formulation follows a curved bar of three nodes")
{
    SUBCASE("corotational")
    {
        check_curved<truss::Corotational>();
    }
    SUBCASE("total Lagrangian")
    {
        check_curved<truss::TotalLagrangian>();
    }
    SUBCASE("logarithmic")
    {
        check_curved<truss::Logarithmic>();
    }
    SUBCASE("updated Lagrangian")
    {
        check_curved<truss::UpdatedLagrangian>();
    }
}

TEST_CASE("a bar of a steel that yields keeps its history under an exact formulation")
{
    SUBCASE("corotational")
    {
        check_history<truss::Corotational>();
    }
    SUBCASE("total Lagrangian")
    {
        check_history<truss::TotalLagrangian>();
    }
    SUBCASE("updated Lagrangian")
    {
        check_history<truss::UpdatedLagrangian>();
    }
}

TEST_CASE("an exact formulation stops at a collapsed axis and at a displacement that is not "
          "a number")
{
    Line<3, 2> line{Eigen::Vector3d{0.0, 0.0, 0.0}, Eigen::Vector3d{2.0, 0.0, 0.0}};
    elem::Truss<3, 2, truss::Corotational> bar{&line.domain.cell(0), steel(), area};

    // The second node on top of the first: the axis has no direction left.
    Eigen::VectorXd collapsed = Eigen::VectorXd::Zero(6);
    collapsed[3] = -2.0;
    CHECK_THROWS_AS((void)bar.internal_force(collapsed), DomainError);
    CHECK_THROWS_AS((void)bar.K_T(collapsed), DomainError);

    Eigen::VectorXd lost = Eigen::VectorXd::Zero(6);
    lost[4] = std::numeric_limits<double>::quiet_NaN();
    CHECK_THROWS_AS((void)bar.internal_force(lost), DomainError);

    // The bar still answers afterwards.
    const Eigen::VectorXd zero = Eigen::VectorXd::Zero(6);
    CHECK(bar.internal_force(zero).cwiseAbs().maxCoeff() == 0.0);
}

TEST_CASE("the small strain does not follow a rotation, and the exact formulations agree with it "
          "for small displacements")
{
    Line<3, 2> line{Eigen::Vector3d{0.0, 0.0, 0.0}, Eigen::Vector3d{2.0, 0.0, 0.0}};
    elem::Truss<3> linear_bar{&line.domain.cell(0), steel(), area};
    elem::Truss<3, 2, truss::Corotational> exact{&line.domain.cell(0), steel(), area};

    // A rigid rotation strains the small-strain bar: its strain is t · g, which a rotation by θ
    // makes cos θ − 1.
    const Eigen::VectorXd rigid = mapped<3, 2>(line, rotation_3d(), Eigen::Vector3d{0.0, 0.0, 0.0});
    CHECK(std::abs(linear_bar.material_points(rigid)[0].strain()[0]) > 1.0e-2);
    CHECK(std::abs(exact.material_points(rigid)[0].strain()[0]) <= 1.0e-13);

    // Under displacements of the order of 10⁻⁶ of the length the two forces agree to second order.
    Eigen::VectorXd tiny(6);
    tiny << 0.0, 0.0, 0.0, 1.0e-6, -2.0e-6, 1.5e-6;
    const Eigen::VectorXd f_linear = linear_bar.internal_force(tiny);
    const Eigen::VectorXd f_exact = exact.internal_force(tiny);
    CHECK((f_linear - f_exact).cwiseAbs().maxCoeff() <= 1.0e-5 * f_linear.cwiseAbs().maxCoeff());
}

TEST_CASE("a bar gives views of its material points, with their history")
{
    Line<3, 3> line{Eigen::Vector3d{1.0, 2.0, 0.5}, Eigen::Vector3d{1.0, 2.0, 2.5}};
    const Material<mat::Uniaxial> yielding{
        mat::MenegottoPinto{{.E = young, .fy = 420.0, .b = 0.01}}};
    elem::Truss<3, 3> bar{&line.domain.cell(0), yielding, area};

    // Pulled along its axis past yield, 1 % of strain.
    Eigen::VectorXd u = Eigen::VectorXd::Zero(9);
    u[5] = 0.01;
    u[8] = 0.02;
    (void)bar.internal_force(u);
    bar.commit(u);

    const auto points = bar.material_points(u);
    REQUIRE(points.size() == bar.num_points());
    const auto records = bar.fields(u);
    REQUIRE(records.size() == points.size());
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto point = points[i];
        CHECK(point.index() == i);
        CHECK(point.strain()[0] == doctest::Approx(0.01).epsilon(1.0e-12));
        // The view and the record of the same point agree.
        CHECK(point.strain()[0] == records[i].strain[0]);
        CHECK(point.stress(point.strain())[0] == records[i].stress[0]);
        CHECK(point.stress(point.strain())[0] > 420.0);
        // The place is the integration point of the cell, in the space of the model.
        CHECK(point.coord(0) == doctest::Approx(1.0));
        CHECK(point.coord(1) == doctest::Approx(2.0));
        CHECK(point.coord(2) > 0.5);
        CHECK(point.coord(2) < 2.5);
        // The history of the point is the one of its law.
        REQUIRE(!!point.variables());
        CHECK(point.takes_variables());
        CHECK(!(point.variables().template as<mat::MenegottoPintoVariables>() ==
                mat::MenegottoPintoVariables{}));
    }

    // Behind the handle the bar gives the fields of its points as any other element.
    const Element<3> handle{bar};
    const auto fields = handle.field_snapshots();
    CHECK(fields.size() == bar.num_points());

    // A typed bar reads the same.
    const mat::LawMaterial typed_steel{mat::MenegottoPinto{{.E = young, .fy = 420.0, .b = 0.01}}};
    elem::Truss<3, 3, truss::SmallStrain, mat::PointBlock<mat::MenegottoPinto>> typed{
        &line.domain.cell(0), typed_steel, area};
    (void)typed.internal_force(u);
    typed.commit(u);
    for (std::size_t i = 0; i < points.size(); ++i) {
        CHECK(typed.material_points(u)[i].stress(points[i].strain())[0] ==
              points[i].stress(points[i].strain())[0]);
    }

    Eigen::VectorXd wrong(4);
    wrong.setZero();
    CHECK_THROWS_AS((void)bar.material_point(0, wrong), Error);
}

TEST_CASE("a model of bars is built from a material and an area")
{
    // Two bars in a line along x, fixed at the left and pulled at the right.
    Domain<3> domain;
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, 1.0, 0.0, 0.0);
    domain.add_node(2, 2.0, 0.0, 0.0);
    for (PetscInt c = 0; c < 2; ++c) {
        std::array<PetscInt, 2> nodes{c, c + 1};
        domain.add_cell<mesh::Lagrange<3, 2>>(gauss::Legendre<2>{}, c, nodes.data());
    }
    domain.build();

    Model model{domain, steel(), area};
    static_assert(std::same_as<decltype(model), Model<elem::Truss<3>>>);
    CHECK(model.elements().size() == 2);
    model.fix(0);
    for (const std::size_t node : {std::size_t{1}, std::size_t{2}}) {
        model.prescribe(node, 1, 0.0);
        model.prescribe(node, 2, 0.0);
    }
    model.setup();
    const double load = 5.0;
    model.add_load(2, load, 0.0, 0.0);

    NonlinearAnalysis analysis{model};
    analysis.set_log(solve::Trace::off);
    REQUIRE(analysis.solve());
    CHECK(displacement(model, 2, 0) == doctest::Approx(load * 2.0 / (young * area)).epsilon(1e-10));

    // The bars give their views at the displacement of the model, and its snapshot has their
    // points.
    for (const auto& bar : model.elements()) {
        for (const auto& point : bar.material_points(model.displacement())) {
            CHECK(point.strain()[0] == doctest::Approx(load / (young * area)).epsilon(1e-10));
        }
    }
    const auto state = model.snapshot();
    REQUIRE(state.elements.size() == 2);
    for (const auto& element : state.elements) {
        REQUIRE(!element.points.empty());
        CHECK(element.points[0].stress[0] == doctest::Approx(load / area).epsilon(1e-10));
    }
}

TEST_CASE("a shallow two-bar arch follows its closed form up to large displacements")
{
    // Two bars from the supports (∓b, 0, 0) to the apex (0, 0, h), loaded downward at the apex.
    // With the engineering strain of the corotational bar, a descent v of the apex gives the
    // bar length l = √(b² + (h − v)²) and the load P = 2 E A (l − L)/L (h − v)/l, positive
    // downward when the bars are compressed.
    const double b = 1.0;
    const double h = 0.1;
    const double L = std::sqrt(b * b + h * h);
    Domain<3> domain;
    domain.add_node(0, -b, 0.0, 0.0);
    domain.add_node(1, 0.0, 0.0, h);
    domain.add_node(2, b, 0.0, 0.0);
    for (PetscInt c = 0; c < 2; ++c) {
        std::array<PetscInt, 2> nodes{c, c + 1};
        domain.add_cell<mesh::Lagrange<3, 2>>(gauss::Legendre<2>{}, c, nodes.data());
    }
    domain.build();

    const auto load_at = [&](double v) {
        const double l = std::sqrt(b * b + (h - v) * (h - v));
        return -2.0 * young * area * (l - L) / L * (h - v) / l;
    };

    // The apex is taken down through the limit point and the flat position, and the vertical
    // internal force of the two bars there is compared with the load of the closed form.
    Model<elem::Truss<3, 2, truss::Corotational>> model{domain, steel(), area};

    for (const double v : {0.02, 0.05, 0.1, 0.15, 0.2}) {
        INFO("descent of the apex " << v);
        Eigen::VectorXd u = Eigen::VectorXd::Zero(6);
        double reaction = 0.0;
        for (std::size_t e = 0; e < 2; ++e) {
            // Element e joins nodes e and e + 1; the apex is its node 1 − e.
            u.setZero();
            u[static_cast<Eigen::Index>((1 - e) * 3 + 2)] = -v;
            const Eigen::VectorXd f = model.elements()[e].internal_force(u);
            reaction += f[static_cast<Eigen::Index>((1 - e) * 3 + 2)];
        }
        // The internal force at the apex balances a downward load P: f_z = −P.
        CHECK(-reaction == doctest::Approx(load_at(v)).epsilon(1.0e-10));
    }

    // Load control below the limit load: the model finds the descent of the closed form.
    Domain<3> loaded_domain;
    loaded_domain.add_node(0, -b, 0.0, 0.0);
    loaded_domain.add_node(1, 0.0, 0.0, h);
    loaded_domain.add_node(2, b, 0.0, 0.0);
    for (PetscInt c = 0; c < 2; ++c) {
        std::array<PetscInt, 2> nodes{c, c + 1};
        loaded_domain.add_cell<mesh::Lagrange<3, 2>>(gauss::Legendre<2>{}, c, nodes.data());
    }
    loaded_domain.build();
    Model<elem::Truss<3, 2, truss::Corotational>> loaded{loaded_domain, steel(), area};
    loaded.fix(0);
    loaded.fix(2);
    loaded.prescribe(1, 0, 0.0);
    loaded.prescribe(1, 1, 0.0);
    loaded.setup();
    const double target = 0.03;
    loaded.add_load(1, 0.0, 0.0, -load_at(target));

    NonlinearAnalysis analysis{loaded};
    analysis.set_log(solve::Trace::off);
    REQUIRE(analysis.solve());
    CHECK(displacement(loaded, 1, 2) == doctest::Approx(-target).epsilon(1.0e-5));

    // The same load on small-strain bars gives the linear answer, which is stiffer than the arch.
    const double linear = load_at(target) / (2.0 * young * area * h * h / (L * L * L));
    CHECK(target > 1.2 * linear);
}
