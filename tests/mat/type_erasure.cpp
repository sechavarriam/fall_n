// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the erased material handle: a Material takes a law of its space, a copy of it is the same material, and the points that it makes evaluate the law and keep each its own history.

#include <cmath>
#include <concepts>
#include <type_traits>
#include <utility>

#include "check.hh"
#include "doctest.h"

#include <fall_n/Error.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/Plasticity.hh>

namespace {

using Solid3D = fall_n::mat::Solid3D;
using J2Solid = fall_n::mat::J2Plasticity<Solid3D>;

static_assert(std::same_as<Solid3D, fall_n::mat::ContinuumSpace<6>>);
static_assert(std::same_as<fall_n::mat::Timoshenko3D, fall_n::mat::BeamSpace<6, 3>>);

// A material always has a law that the caller chose, of the space of the handle.
static_assert(std::default_initializable<fall_n::mat::LinearElastic3D>);
static_assert(!std::default_initializable<fall_n::Material<Solid3D>>);
static_assert(std::constructible_from<fall_n::Material<Solid3D>, fall_n::mat::LinearElastic3D>);
static_assert(std::constructible_from<fall_n::Material<Solid3D>, J2Solid>);
static_assert(!std::constructible_from<fall_n::Material<Solid3D>, fall_n::mat::LinearElastic1D>);

// The handle deduces its space from the law.
static_assert(std::same_as<decltype(fall_n::Material{fall_n::mat::LinearElastic3D{200.0, 0.3}}),
                           fall_n::Material<Solid3D>>);
static_assert(std::same_as<decltype(fall_n::Material{fall_n::mat::LinearElastic1D{200.0}}),
                           fall_n::Material<fall_n::mat::Uniaxial>>);

// A copy of the handle shares the law and cannot fail.
static_assert(std::is_nothrow_copy_constructible_v<fall_n::Material<Solid3D>>);
static_assert(std::is_nothrow_copy_assignable_v<fall_n::Material<Solid3D>>);

// A point is a value: it is copied with its history.
static_assert(std::copyable<fall_n::mat::MaterialPoint<Solid3D>>);

template <typename D1, typename D2>
bool approx_equal(const Eigen::MatrixBase<D1>& a,
                  const Eigen::MatrixBase<D2>& b,
                  double tol = 1e-10)
{
    return (a - b).norm() < tol;
}

fall_n::mat::Strain<6> strain(double xx, double yy, double zz)
{
    fall_n::mat::Strain<6> eps;
    eps.set_strain((Eigen::Vector<double, 6>() << xx, yy, zz, 0.0, 0.0, 0.0).finished());
    return eps;
}

const fall_n::mat::PlasticityParameters j2_constants{
    .E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0};

} // namespace

TEST_CASE("a point of an elastic material gives the stress of its law")
{
    const fall_n::Material material{fall_n::mat::LinearElastic3D{200.0, 0.3}};
    auto point = material.point();

    const auto eps = strain(0.001, -0.0003, -0.0003);
    const auto sigma = point.stress(eps);

    // sigma = D0 eps, and the tangent at any strain is D0.
    const auto D0 = material.initial_tangent();
    const Eigen::Vector<double, 6> sigma_expected = D0 * eps.components();
    CHECK(approx_equal(sigma.components(), sigma_expected));
    CHECK(approx_equal(D0, point.tangent(eps)));
    CHECK(approx_equal(D0, point.initial_tangent()));

    // An elastic law keeps no variables: nothing to read and nothing to replace.
    CHECK_FALSE(point.variables());
    CHECK_FALSE(point.takes_variables());

    // The point shows the strain of its last commit or set_strain.
    CHECK(point.strain().components().norm() == 0.0);
    CHECK(point.commit(eps) == fall_n::mat::LawStatus::solved);
    CHECK(approx_equal(point.strain().components(), eps.components()));
    const auto other = strain(0.002, 0.0, 0.0);
    point.set_strain(other);
    CHECK(approx_equal(point.strain().components(), other.components()));
}

TEST_CASE("a point of a J2 material keeps the history of its commits")
{
    const fall_n::Material material{J2Solid{j2_constants}};
    auto point = material.point();
    const auto elastic_tangent = material.initial_tangent();

    // Below yield the tangent is the elastic one.
    const auto eps_small = strain(1e-6, -3e-7, -3e-7);
    CHECK(approx_equal(point.tangent(eps_small), elastic_tangent, 1e-6));

    // Above yield the consistent tangent differs from it.
    const auto eps_large = strain(0.01, -0.003, -0.003);
    CHECK((point.tangent(eps_large) - elastic_tangent).norm() > 1e-6);

    // After the commit, the same total strain gives the same stress: the return is idempotent
    // for normal strains, where Ce n = 2G n exactly.
    const auto sigma_before = point.stress(eps_large);
    CHECK(point.commit(eps_large) == fall_n::mat::LawStatus::solved);
    const auto sigma_after = point.stress(eps_large);
    CHECK((sigma_after.components() - sigma_before.components()).norm() < 1e-10);

    // The variables evolved. With proportional loading and linear isotropic hardening the
    // return does not depend on the path, so the probe changes the deviatoric direction.
    CHECK(point.takes_variables());
    CHECK(point.variables().as<typename J2Solid::variables_type>().eps_bar_p() > 1e-6);
    const auto eps_np = strain(0.005, 0.005, -0.010);
    const auto fresh = material.point();
    const auto sigma_fresh = fresh.stress(eps_np);
    const auto sigma_committed = point.stress(eps_np);
    CHECK((sigma_committed.components() - sigma_fresh.components()).norm() > 1e-10);

    // A second commit is again consistent with itself.
    const auto eps_larger = strain(0.02, -0.006, -0.006);
    const auto sigma_step2_a = point.stress(eps_larger);
    CHECK(point.commit(eps_larger) == fall_n::mat::LawStatus::solved);
    const auto sigma_step2_b = point.stress(eps_larger);
    CHECK((sigma_step2_b.components() - sigma_step2_a.components()).norm() < 1e-10);

    // The initial tangent is D0 with any history.
    CHECK(approx_equal(point.initial_tangent(), elastic_tangent));

    // A revert after a commit has no trial to discard and leaves the committed history: the
    // point answers as one that made the same two commits.
    point.revert();
    auto reference = material.point();
    (void)reference.commit(eps_large);
    (void)reference.commit(eps_larger);
    const auto sigma_reverted = point.stress(eps_np);
    const auto sigma_reference = reference.stress(eps_np);
    CHECK(sigma_reverted.components() == sigma_reference.components());
}

TEST_CASE("a copy of a material is the same material")
{
    const fall_n::Material steel{J2Solid{j2_constants}};
    const fall_n::Material<Solid3D> copy = steel;
    const fall_n::Material twin{J2Solid{j2_constants}};

    // Same object or a copy of it: the same material. A material built again from an equal law
    // is another one.
    CHECK(copy == steel);
    CHECK_FALSE(twin == steel);

    // The points of a material and of its copy start virgin and give the same bits.
    const auto eps = strain(0.01, -0.003, -0.003);
    const auto a = steel.point().stress(eps);
    const auto b = copy.point().stress(eps);
    CHECK(a.components() == b.components());

    // An assignment rebinds the handle to the other material.
    fall_n::Material<Solid3D> handle{fall_n::mat::LinearElastic3D{200.0, 0.3}};
    CHECK_FALSE(handle == steel);
    CHECK_FALSE(handle.point().takes_variables());
    handle = steel;
    CHECK(handle == steel);
    CHECK(handle.point().takes_variables());
}

TEST_CASE("a copy of a point is an independent state")
{
    const fall_n::Material material{J2Solid{j2_constants}};
    const auto eps = strain(0.01, -0.003, -0.003);
    const auto eps2 = strain(0.02, -0.006, -0.006);
    const auto eps_np = strain(0.005, 0.005, -0.010);

    auto first = material.point();
    (void)first.commit(eps);
    const auto sigma_first = first.stress(eps_np);

    // The copy starts from the history of its source.
    auto second = first;
    const auto sigma_second = second.stress(eps_np);
    CHECK(sigma_second.components() == sigma_first.components());
    CHECK(approx_equal(second.strain().components(), eps.components()));

    // What the copy commits and stores does not reach the source.
    (void)second.commit(eps2);
    second.set_strain(eps_np);
    const auto first_after = first.stress(eps_np);
    const auto second_after = second.stress(eps_np);
    CHECK(first_after.components() == sigma_first.components());
    CHECK((second_after.components() - sigma_first.components()).norm() > 1e-10);
    CHECK(approx_equal(first.strain().components(), eps.components()));

    // The variables of one point seed another point of the same material, and a point of a law
    // without variables rejects them.
    auto seeded = material.point();
    seeded.set_variables(second.variables());
    const auto sigma_seeded = seeded.stress(eps_np);
    CHECK(sigma_seeded.components() == second_after.components());
    auto elastic = fall_n::Material{fall_n::mat::LinearElastic3D{200.0, 0.3}}.point();
    CHECK_THROWS_AS(elastic.set_variables(second.variables()), fall_n::Error);
}
