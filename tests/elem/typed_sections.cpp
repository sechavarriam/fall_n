// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Differential test of the three ways a Timoshenko beam holds the fiber sections of one layout:
// a Material of the stateless section, the stateless section behind the type-erased block, and
// the section points typed by the layout. Internal force, tangent, section strain, resultants,
// section tangent and fiber samples must agree bit by bit along a cyclic path with trials that
// are discarded, reverts and commits at a displacement other than the last one evaluated.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <span>
#include <vector>

#include <petsc.h>
#include <Eigen/Dense>

#include "doctest.h"

#include <fall_n/Material.hh>
#include <fall_n/Node.hh>
#include <fall_n/elem/TimoshenkoBeam.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/mat/FiberSection.hh>
#include <fall_n/mat/KentPark.hh>
#include <fall_n/mat/LawMaterial.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/Prototype.hh>
#include <fall_n/mat/SectionPoints.hh>
#include <fall_n/mat/moduli.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/rc/SectionProperties.hh>
#include <fall_n/rc/sections.hh>

namespace {

namespace elem = fall_n::elem;
namespace mat = fall_n::mat;
namespace rc = fall_n::rc;

using Space = mat::Timoshenko3D;
using Layout = mat::SectionLayout<Space, mat::ShearTorsion, mat::AxialFibers>;
using Dofs = Eigen::Vector<double, 18>;

constexpr double length = 3.0;      // [m]
constexpr double side = 0.30;       // side of the square section [m]
constexpr double fpc = 25.0;        // f'c [MPa]
constexpr double concrete_nu = 0.2; // [-]

// A square column section: unconfined cover, confined core and eight bars.
Layout make_layout()
{
    const rc::ColumnSpec spec{
        .b = side,
        .h = side,
        .cover = 0.03,
        .bar_diameter = 0.016,
        .tie_spacing = 0.10,
        .fpc = fpc,
        .nu = concrete_nu,
        .steel = {.E = 200000.0, .fy = 420.0, .b = 0.01},
        .tie_fy = 420.0,
    };
    const mat::KentParkParameters cover{.fc = fpc};
    mat::KentParkParameters core = cover;
    core.rho_s = spec.rho_s;
    core.fy_hoop = spec.tie_fy;
    core.h_core = side - 2.0 * spec.cover;
    core.s_hoop = spec.tie_spacing;
    const mat::Prototype<mat::Uniaxial> cover_concrete{mat::KentPark{cover}};
    const mat::Prototype<mat::Uniaxial> core_concrete{mat::KentPark{core}};
    const mat::Prototype<mat::Uniaxial> steel{mat::MenegottoPinto{spec.steel}};
    const double Gc = mat::shear_modulus(rc::kent_park_modulus(fpc), concrete_nu);
    return Layout{{.G = Gc, .ky = spec.ky, .kz = spec.kz, .J = rc::torsion_constant(side, side)},
                  rc::make_fibers(spec, cover_concrete, core_concrete, steel)};
}

// A quadratic beam along z with two Gauss sections, its DOFs numbered node by node.
struct BeamFixture {
    fall_n::Node<3> n0{0, 0.0, 0.0, 0.0};
    fall_n::Node<3> n1{1, 0.0, 0.0, 0.5 * length};
    fall_n::Node<3> n2{2, 0.0, 0.0, length};
    fall_n::mesh::Lagrange<3, 3> line{std::array<fall_n::Node<3>*, 3>{&n0, &n1, &n2}};
    fall_n::gauss::Legendre<2> rule{};
    fall_n::mesh::Cell<3> cell{line, rule};

    BeamFixture()
    {
        cell.set_plex_id(0);
        PetscInt next = 0;
        for (auto* node : {&n0, &n1, &n2}) {
            node->set_num_dof(6);
            for (std::size_t i = 0; i < 6; ++i)
                node->set_dof_index(i, next++);
        }
    }
};

// Element displacements: the first node at rest, the end node with s times a displacement that
// shortens the bar and bends it about both axes, and the middle node with a share of it that
// is not the half, so that the two sections differ.
Dofs displacement(double s)
{
    Eigen::Vector<double, 6> tip;
    tip << 0.010, 0.004, -0.0015, 0.0020, -0.0040, 0.0010;
    Dofs u = Dofs::Zero();
    u.segment<6>(6) = 0.35 * tip;
    u.tail<6>() = tip;
    return s * u;
}

fall_n::petsc::OwnedVec as_vector(const Dofs& u)
{
    Vec v = nullptr;
    REQUIRE(VecCreateSeq(PETSC_COMM_SELF, static_cast<PetscInt>(u.size()), &v) == PETSC_SUCCESS);
    for (Eigen::Index i = 0; i < u.size(); ++i)
        REQUIRE(VecSetValue(v, static_cast<PetscInt>(i), u[i], INSERT_VALUES) == PETSC_SUCCESS);
    REQUIRE(VecAssemblyBegin(v) == PETSC_SUCCESS);
    REQUIRE(VecAssemblyEnd(v) == PETSC_SUCCESS);
    return fall_n::petsc::OwnedVec{v};
}

// True when two arrays of double have the same length and the same bytes.
template <class A, class B>
bool same_bits(const A& a, const B& b)
{
    const auto n = static_cast<std::size_t>(a.size());
    if (n != static_cast<std::size_t>(b.size()))
        return false;
    return n == 0 || std::memcmp(a.data(), b.data(), n * sizeof(double)) == 0;
}

bool same_bits(double a, double b)
{
    return std::memcmp(&a, &b, sizeof(double)) == 0;
}

// The three beams on one cell, each with its own sections of the same layout.
struct Routes {
    using Erased = elem::TimoshenkoBeam<3>;
    using Typed = elem::TimoshenkoBeam<3, Space, mat::PointsOf<Layout>>;

    Erased handle; // Material of the stateless section, as rc::make_section returns it
    Erased block;  // the stateless section behind the type-erased block
    Typed typed;   // the section points typed by the layout

    Routes(fall_n::mesh::Cell<3>* cell, const Layout& layout)
        : handle{cell, fall_n::Material<Space>{mat::Prototype<Space>{layout}}},
          block{cell, mat::Prototype<Space>{layout}},
          typed{cell, layout}
    {
    }

    void commit(Vec u)
    {
        handle.commit(u);
        block.commit(u);
        typed.commit(u);
    }

    void revert()
    {
        handle.revert();
        block.revert();
        typed.revert();
    }
};

void compare_response(Routes& r, const Dofs& u, const char* stage)
{
    CAPTURE(stage);
    const Eigen::VectorXd u_e = u;
    const Eigen::VectorXd f = r.handle.internal_force(u_e);
    CHECK(same_bits(r.block.internal_force(u_e), f));
    CHECK(same_bits(r.typed.internal_force(u_e), f));
    const Eigen::MatrixXd K = r.handle.K_T(u_e);
    CHECK(same_bits(r.block.K_T(u_e), K));
    CHECK(same_bits(r.typed.K_T(u_e), K));
}

template <class SectionA, class SectionB>
void compare_section(const SectionA& a, const SectionB& b)
{
    const auto& k = a.strain();
    CHECK(same_bits(b.strain().components(), k.components()));
    const auto stress_a = a.stress(k);
    const auto stress_b = b.stress(k);
    CHECK(same_bits(stress_b.components(), stress_a.components()));
    CHECK(same_bits(b.tangent(k), a.tangent(k)));
    const auto fibers_a = a.snapshot().fibers;
    const auto fibers_b = b.snapshot().fibers;
    REQUIRE(!fibers_a.empty());
    REQUIRE(fibers_b.size() == fibers_a.size());
    bool equal = true;
    for (std::size_t f = 0; f < fibers_a.size(); ++f) {
        equal = equal && same_bits(fibers_b[f].strain_xx, fibers_a[f].strain_xx) &&
                same_bits(fibers_b[f].stress_xx, fibers_a[f].stress_xx) &&
                same_bits(fibers_b[f].tangent_xx, fibers_a[f].tangent_xx);
    }
    CHECK(equal);
}

void compare_sections(const Routes& r, Vec u)
{
    const auto a = r.handle.sections(u);
    const auto b = r.block.sections(u);
    const auto c = r.typed.sections(u);
    REQUIRE(a.size() == r.handle.num_points());
    REQUIRE(b.size() == a.size());
    REQUIRE(c.size() == a.size());
    for (std::size_t g = 0; g < a.size(); ++g) {
        CAPTURE(g);
        compare_section(a[g], b[g]);
        compare_section(a[g], c[g]);
    }
}

} // namespace

TEST_CASE("a fiber beam gives the same bits with typed and with type-erased sections")
{
    BeamFixture fix;
    Routes r{&fix.cell, make_layout()};

    const Eigen::VectorXd rest = Dofs::Zero();
    const Eigen::MatrixXd virgin = r.typed.K_T(rest);

    // Cracks the cover in tension, yields the bars, comes back, reverses and reloads.
    constexpr std::array scales{0.5, 1.5, 3.0, 6.0, 9.0, 4.0, 0.0, -5.0, -9.0, 2.0};
    std::size_t step = 0;
    for (const double s : scales) {
        CAPTURE(step);
        const Dofs u = displacement(s);
        compare_response(r, displacement(1.25 * s + 0.05), "trial");
        if (step % 3 == 2)
            r.revert();
        if (step % 2 == 0)
            compare_response(r, u, "before the commit");
        const auto u_vec = as_vector(u);
        r.commit(u_vec.get());
        compare_sections(r, u_vec.get());
        compare_response(r, u, "after the commit");
        ++step;
    }

    // The path left the elastic range: the tangent at rest differs from the virgin one.
    const auto rest_vec = as_vector(Dofs::Zero());
    r.commit(rest_vec.get());
    compare_response(r, Dofs::Zero(), "back at rest");
    CHECK(!same_bits(r.typed.K_T(rest), virgin));
}
