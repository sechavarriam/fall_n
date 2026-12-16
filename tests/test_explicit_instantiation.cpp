// Explicit instantiation of the element and model templates for every dimension they support.
//
// An explicit instantiation definition compiles every member whose constraints hold, also the
// members no other unit calls. A name that a rename left stale in such a member (a call through
// a dependent expression, which the compiler checks only at instantiation) fails here at compile
// time instead of waiting for the first caller. The test cases run the members that motivated
// the unit: the interpolation matrix of the 1D and 2D continuum elements, through their
// consistent mass, and the model constructor that takes one material per physical group.

#include <array>
#include <map>
#include <string>

#include <petsc.h>

#include "doctest.h"

#include "header_files.hh"

#include <fall_n/mat/KoBathePlaneStress.hh>

namespace fall_n::elem {

// The 1D continuum element is not instantiated whole: its internal force passes a scalar
// stress to kin::assembly_stress_voigt, which takes a Voigt vector (known limitation; the
// bar element covers 1D). Its interpolation matrix and mass are checked below.
template class ContinuumElement<fall_n::mat::Plane2D, 2>;
template class ContinuumElement<fall_n::mat::Solid3D, 3>;
template class TrussElement<2, 2>;
template class TrussElement<3, 2>;
}  // namespace fall_n::elem

namespace fall_n {

template class Model<fall_n::mat::Solid3D>;

}  // namespace fall_n

// Material side: the type-erased wrapper and its references, the instance of one law of each
// family with its default storage, and the holders that the wrapper builds.
template class fall_n::Material<fall_n::mat::Solid3D>;
template class fall_n::Material<fall_n::mat::Uniaxial>;
template class fall_n::MaterialRef<fall_n::mat::Solid3D>;
template class fall_n::MaterialConstRef<fall_n::mat::Solid3D>;
template class fall_n::mat::Instance<fall_n::mat::LinearElastic3D>;
template class fall_n::mat::Instance<fall_n::mat::ElasticSection3D>;
template class fall_n::mat::Instance<fall_n::mat::ElasticShellSection>;
template class fall_n::mat::Instance<fall_n::mat::KoBathe3D>;
template class fall_n::mat::Instance<fall_n::mat::KentPark>;
template class fall_n::mat::Instance<fall_n::mat::MenegottoPinto>;
template class fall_n::mat::Instance<::fall_n::mat::J2Plasticity<fall_n::mat::Solid3D>>;
template class fall_n::mat::detail::Holder<fall_n::mat::Instance<fall_n::mat::LinearElastic3D>,
                                           fall_n::mat::ElasticUpdate>;
template class fall_n::mat::detail::Holder<fall_n::mat::Instance<fall_n::mat::KoBathe3D>,
                                           fall_n::mat::InelasticUpdate>;
template class fall_n::mat::detail::Holder<fall_n::mat::Instance<fall_n::mat::MenegottoPinto>,
                                           fall_n::mat::InelasticUpdate>;

namespace {

// Uniaxial and plane-stress laws already used by the state tests (test_mat_state.cpp).
fall_n::Material<fall_n::mat::Uniaxial> steel_bar()
{
    return fall_n::Material<fall_n::mat::Uniaxial>{
        fall_n::mat::InelasticMaterial<fall_n::mat::MenegottoPinto>{200000.0, 420.0, 0.01},
        fall_n::mat::InelasticUpdate{}};
}

fall_n::Material<fall_n::mat::Plane2D> concrete_plane()
{
    return fall_n::Material<fall_n::mat::Plane2D>{
        fall_n::mat::InelasticMaterial<fall_n::mat::KoBathePlaneStress>{21.0},
        fall_n::mat::InelasticUpdate{}};
}

}  // namespace

// Σ_ij M_ij = ρ · V · dim, because the shape functions sum to one at every point.
TEST_CASE("1D continuum element: consistent mass of a bar of length 2") {
    fall_n::Domain<1> domain;
    domain.add_node(0, 0.0);
    domain.add_node(1, 2.0);
    std::array<PetscInt, 2> conn{0, 1};
    domain.add_cell<fall_n::mesh::Lagrange<1, 2>>(fall_n::gauss::Legendre<2>{}, 0, conn.data());
    domain.bind_points();

    fall_n::elem::ContinuumElement<fall_n::mat::Uniaxial, 1> bar{&domain.cell(0), steel_bar()};
    bar.set_density(3.0);
    CHECK(bar.compute_consistent_mass_matrix().sum() == doctest::Approx(3.0 * 2.0 * 1));
}

TEST_CASE("2D continuum element: consistent mass of a 2 x 1 quadrilateral") {
    fall_n::Domain<2> domain;
    domain.add_node(0, 0.0, 0.0);
    domain.add_node(1, 2.0, 0.0);
    domain.add_node(2, 0.0, 1.0);
    domain.add_node(3, 2.0, 1.0);
    std::array<PetscInt, 4> conn{0, 1, 2, 3};
    domain.add_cell<fall_n::mesh::Lagrange<2, 2, 2>>(
        fall_n::gauss::Legendre<2, 2>{}, 0, conn.data());
    domain.bind_points();

    fall_n::elem::ContinuumElement<fall_n::mat::Plane2D, 2> quad{&domain.cell(0), concrete_plane()};
    quad.set_density(3.0);
    CHECK(quad.compute_consistent_mass_matrix().sum() == doctest::Approx(3.0 * 2.0 * 2));
}

TEST_CASE("model: one material per physical group, with a default, and density per group") {
    fall_n::Domain<3> domain;
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, 1.0, 0.0, 0.0);
    domain.add_node(2, 0.0, 1.0, 0.0);
    domain.add_node(3, 1.0, 1.0, 0.0);
    domain.add_node(4, 0.0, 0.0, 1.0);
    domain.add_node(5, 1.0, 0.0, 1.0);
    domain.add_node(6, 0.0, 1.0, 1.0);
    domain.add_node(7, 1.0, 1.0, 1.0);
    std::array<PetscInt, 8> conn{0, 1, 2, 3, 4, 5, 6, 7};
    domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(
        fall_n::gauss::Legendre<2, 2, 2>{}, 0, conn.data());
    domain.build();

    using Solid = fall_n::Material<fall_n::mat::Solid3D>;
    const Solid steel{fall_n::mat::ContinuumIsotropicElasticMaterial{200.0, 0.3},
                      fall_n::mat::ElasticUpdate{}};
    const std::map<std::string, Solid> by_group{{"steel", steel}};

    // The cell belongs to no physical group, so it takes the default material.
    fall_n::Model<fall_n::mat::Solid3D> model{domain, by_group, steel};
    REQUIRE(model.num_elements() == 1);
    CHECK_FALSE(model.elements()[0].has_physical_group());

    model.set_density(std::map<std::string, double>{{"steel", 7.0}}, 2.5);
    CHECK(model.elements()[0].density() == doctest::Approx(2.5));
}
