// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests io::reaction, the internal force assembled at one node: the support reactions of a
// clamped cantilever of beam elements, which balance the tip load, and those of two bars held
// through type-erased handles that list no degrees of freedom, so that every element is
// evaluated. The value at the node of one element equals the entry of that element's own
// internal force.

#include <array>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

#include <petsc.h>
#include <Eigen/Dense>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Element.hh>
#include <fall_n/LinearAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/Truss.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/io/query.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/vec.hh>

namespace {

constexpr double L = 3.0;                 // span of the cantilever [m]
constexpr double P = 0.1;                 // tip load along z [MN]
constexpr std::size_t num_elements = 4;   // beam elements [-]
constexpr double tolerance = 1.0e-10 * P; // of a direct LU solve of a small system [MN]

using BeamElement = fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3>;

// A bar that does not list its degrees of freedom: it forwards the members of FiniteElement
// only, so its handle lists none.
class HiddenBar {
public:
    explicit HiddenBar(fall_n::elem::Truss<3> bar) : bar_{std::move(bar)} {}

    [[nodiscard]] std::size_t num_nodes() const { return bar_.num_nodes(); }
    [[nodiscard]] std::size_t num_points() const { return bar_.num_points(); }
    [[nodiscard]] PetscInt plex_id() const { return bar_.plex_id(); }
    void declare_dofs(fall_n::DofMap& map) { bar_.declare_dofs(map); }
    void index_dofs(const fall_n::DofMap& map) { bar_.index_dofs(map); }
    void add_K(Mat K) { bar_.add_K(K); }
    void add_internal_force(fall_n::petsc::DofField u, fall_n::petsc::DofField f)
    {
        bar_.add_internal_force(u, f);
    }
    void add_K_T(fall_n::petsc::DofField u, Mat K) { bar_.add_K_T(u, K); }
    void commit(fall_n::petsc::DofField u) { bar_.commit(u); }
    void revert() { bar_.revert(); }

private:
    fall_n::elem::Truss<3> bar_;
};

} // namespace

TEST_CASE("reactions of a clamped cantilever balance the tip load")
{
    fall_n::Domain<3> domain;
    for (std::size_t i = 0; i <= num_elements; ++i) {
        domain.add_node(i, L * static_cast<double>(i) / num_elements, 0.0, 0.0);
    }
    for (std::size_t e = 0; e < num_elements; ++e) {
        PetscInt nodes[2] = {static_cast<PetscInt>(e), static_cast<PetscInt>(e + 1)};
        domain.add_cell<fall_n::mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<1>{}, e, nodes);
    }
    domain.build();

    const fall_n::Material material{fall_n::mat::ElasticSection3D{{.E = 30000.0,
                                                                   .G = 12500.0,
                                                                   .A = 0.15,
                                                                   .Iy = 3.125e-3,
                                                                   .Iz = 1.125e-3,
                                                                   .J = 2.8e-3,
                                                                   .ky = 5.0 / 6.0,
                                                                   .kz = 5.0 / 6.0}}};
    fall_n::Model<BeamElement> model{domain, material};
    model.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    model.setup();
    model.add_load(num_elements, 0.0, 0.0, P, 0.0, 0.0, 0.0);

    fall_n::LinearAnalysis analysis{model};
    REQUIRE(analysis.solve());

    // The clamp holds the force −P along z and the moment of P about it, −(L e_x × P e_z) =
    // +P L about y. Order of the entries: u_x, u_y, u_z, θ_x, θ_y, θ_z.
    const Eigen::VectorXd base = fall_n::io::reaction(model, 0);
    REQUIRE(base.size() == 6);
    const Eigen::Vector<double, 6> expected{0.0, 0.0, -P, 0.0, P * L, 0.0};
    for (Eigen::Index d = 0; d < 6; ++d) {
        INFO("degree of freedom " << d << ": " << base[d] << " against " << expected[d]);
        CHECK(std::abs(base[d] - expected[d]) <= tolerance * (d >= 3 ? L : 1.0));
    }

    // At a free node of the equilibrium state, f_int is the applied load: P at the tip, zero
    // inside.
    const Eigen::VectorXd tip = fall_n::io::reaction(model, num_elements);
    CHECK(std::abs(tip[2] - P) <= tolerance);
    CHECK(fall_n::io::reaction(model, num_elements / 2).cwiseAbs().maxCoeff() <= tolerance * L);

    // The tip belongs to the last element only, so the value is the entry of its own force.
    auto& last = model.elements().back();
    const Eigen::VectorXd f_e = last.internal_force(last.gather(model.displacement()));
    CHECK(tip[2] == f_e[6 + 2]);
}

TEST_CASE("reactions through handles that list no degrees of freedom")
{
    // Two equal bars along x share node 0, which carries the load F; nodes 1 and 2 are fixed.
    // Each bar carries F/2, so each support holds −F/2 along x.
    constexpr double F = 2.0e-3; // [MN]
    fall_n::Domain<3> domain;
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, -1.0, 0.0, 0.0);
    domain.add_node(2, 1.0, 0.0, 0.0);
    std::array<PetscInt, 2> left{1, 0};
    std::array<PetscInt, 2> right{0, 2};
    domain.add_cell<fall_n::mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<2>{}, 0, left.data());
    domain.add_cell<fall_n::mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<2>{}, 1, right.data());
    domain.build();

    const fall_n::Material<fall_n::mat::Uniaxial> bar{fall_n::mat::LinearElastic1D{200000.0}};
    std::vector<fall_n::Element> elements;
    elements.emplace_back(HiddenBar{fall_n::elem::Truss<3>{&domain.cell(0), bar, 1.0e-4}});
    elements.emplace_back(HiddenBar{fall_n::elem::Truss<3>{&domain.cell(1), bar, 1.0e-4}});
    REQUIRE(elements.front().dofs().empty());

    fall_n::Model<fall_n::Element, fall_n::mat::Solid3D, 3> model{domain, std::move(elements)};
    model.fix(1);
    model.fix(2);
    model.prescribe(0, 1);
    model.prescribe(0, 2);
    model.setup();
    model.add_load(0, F, 0.0, 0.0);

    fall_n::LinearAnalysis analysis{model};
    REQUIRE(analysis.solve());

    for (const std::size_t support : {1u, 2u}) {
        const Eigen::VectorXd r = fall_n::io::reaction(model, support);
        REQUIRE(r.size() == 3);
        INFO("support " << support << ": " << r.transpose());
        CHECK(std::abs(r[0] + 0.5 * F) <= 1.0e-10 * F);
    }
    CHECK(std::abs(fall_n::io::reaction(model, 0)[0] - F) <= 1.0e-10 * F);
}
