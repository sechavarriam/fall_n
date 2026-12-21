// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// End-to-end check that an RC fiber-section Timoshenko cantilever converges under incremental SNES.
//
// Covers Beam<Timoshenko3D, 3> with a FiberSection3D of Menegotto-Pinto
// steel and Kent-Park concrete, solved by NonlinearAnalysis: the structurally
// relevant nonlinear path of the RC building example must converge on a small
// problem and give a non-zero displacement.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <utility>
#include <vector>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/mat/FiberSection.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/KentPark.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>

namespace {

using BeamElement = fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3>;
using BeamModel = fall_n::FrameModel;

constexpr double nu = 0.20;
constexpr double fc = 30.0;     // MPa = MN/m²
constexpr double Es = 200000.0; // MPa
constexpr double fy = 420.0;    // MPa
constexpr double hardening = 0.01;
constexpr double kappa = 5.0 / 6.0;

constexpr double B = 0.30;
constexpr double H = 0.50;
constexpr double cover = 0.05;
constexpr double bar_diameter = 0.020;
constexpr double length = 4.0;

constexpr double concrete_initial_modulus(double fpc) noexcept
{
    return 1000.0 * fpc;
}

constexpr double shear_modulus(double E, double nu) noexcept
{
    return E / (2.0 * (1.0 + nu));
}

constexpr double torsion_constant(double width, double height) noexcept
{
    const double b_min = std::min(width, height);
    const double h_max = std::max(width, height);
    return (b_min * b_min * b_min * h_max / 3.0) * (1.0 - 0.63 * b_min / h_max);
}

constexpr double bar_area(double d) noexcept
{
    return std::numbers::pi * d * d / 4.0;
}

fall_n::Material<fall_n::mat::Uniaxial> make_steel()
{
    return fall_n::Material<fall_n::mat::Uniaxial>{
        fall_n::mat::InelasticMaterial<fall_n::mat::MenegottoPinto>{
            {.E = Es, .fy = fy, .b = hardening}},
        fall_n::mat::InelasticUpdate{}};
}

fall_n::Material<fall_n::mat::Uniaxial> make_concrete()
{
    return fall_n::Material<fall_n::mat::Uniaxial>{
        fall_n::mat::InelasticMaterial<fall_n::mat::KentPark>{{.fc = fc, .ft = 0.10 * fc}},
        fall_n::mat::InelasticUpdate{}};
}

template <typename Factory>
void add_patch(std::vector<fall_n::mat::Fiber>& fibers,
               double y_min,
               double y_max,
               int ny,
               double z_min,
               double z_max,
               int nz,
               Factory&& material_factory)
{
    const double dy = (y_max - y_min) / static_cast<double>(ny);
    const double dz = (z_max - z_min) / static_cast<double>(nz);

    for (int iy = 0; iy < ny; ++iy) {
        for (int iz = 0; iz < nz; ++iz) {
            const double y = y_min + (static_cast<double>(iy) + 0.5) * dy;
            const double z = z_min + (static_cast<double>(iz) + 0.5) * dz;
            fibers.emplace_back(fall_n::mat::FiberPosition{y, z}, dy * dz, material_factory());
        }
    }
}

fall_n::Material<fall_n::mat::Timoshenko3D> make_rc_material()
{
    const double Ec = concrete_initial_modulus(fc);
    const double Gc = shear_modulus(Ec, nu);

    std::vector<fall_n::mat::Fiber> fibers;
    fibers.reserve(32);

    add_patch(fibers, -0.5 * B, 0.5 * B, 4, -0.5 * H, 0.5 * H, 6, [] { return make_concrete(); });

    const double y_bar = 0.5 * B - cover;
    const double z_bar = 0.5 * H - cover;
    const double A_bar = bar_area(bar_diameter);

    const std::array<std::pair<double, double>, 4> bars = {
        {{-y_bar, -z_bar}, {y_bar, -z_bar}, {-y_bar, z_bar}, {y_bar, z_bar}}};

    for (const auto& [y, z] : bars) {
        fibers.emplace_back(fall_n::mat::FiberPosition{y, z}, A_bar, make_steel());
    }

    fall_n::mat::FiberSection3D section{
        {.G = Gc, .ky = kappa, .kz = kappa, .J = torsion_constant(B, H)}, std::move(fibers)};
    return fall_n::Material<fall_n::mat::Timoshenko3D>{
        fall_n::mat::InelasticMaterial<fall_n::mat::FiberSection3D>{std::move(section)},
        fall_n::mat::InelasticUpdate{}};
}

double tip_uz(const BeamModel& model, std::size_t node_id)
{
    const auto& node = model.domain().node(node_id);
    const auto dofs = node.dofs();

    const PetscScalar* values = nullptr;
    VecGetArrayRead(model.displacement(), &values);
    const double uz = values[dofs[2]];
    VecRestoreArrayRead(model.displacement(), &values);
    return uz;
}

} // namespace

TEST_CASE("RC fiber cantilever converges with incremental SNES")
{
    fall_n::Domain<3> domain;
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, length, 0.0, 0.0);

    PetscInt conn[2] = {0, 1};
    auto& geom =
        domain.add_cell<fall_n::mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<2>{}, 0, conn);
    geom.set_group("RCBeam");
    domain.build();

    BeamModel::container_type elements;
    elements.emplace_back(BeamElement{&geom, make_rc_material()});

    BeamModel model{domain, std::move(elements)};
    model.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    model.setup();
    model.add_load(1, 0.0, 0.0, -0.05, 0.0, 0.0, 0.0);

    fall_n::NonlinearAnalysis solver{model};
    const bool ok = solver.solve_incremental({.count = 8, .max_bisections = 4});

    const double uz = tip_uz(model, 1);

    REQUIRE(ok);
    // The tip displacement is finite and non-zero, and the downward load gives a negative uz.
    CHECK(std::isfinite(uz));
    CHECK(std::abs(uz) > 1.0e-8);
    CHECK(uz < 0.0);
}
