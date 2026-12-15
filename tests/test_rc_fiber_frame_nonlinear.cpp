// End-to-end check that an RC fiber-section Timoshenko cantilever converges under incremental SNES.
//
// Covers BeamElement<TimoshenkoBeam3D,3> with a FiberSection3D of Menegotto-Pinto
// steel and Kent-Park concrete, solved by NonlinearAnalysis: the structurally
// relevant nonlinear path of the RC building example must converge on a small
// problem and give a non-zero displacement.

#include <cmath>
#include <numbers>
#include <vector>

#include "doctest.h"

#include "header_files.hh"

namespace {

constexpr std::size_t NDOF = 6;

using BeamElem = BeamElement<fall_n::mat::TimoshenkoBeam3D, 3>;
using StructuralPolicy = SingleElementPolicy<StructuralElement>;
using BeamModel = Model<fall_n::mat::TimoshenkoBeam3D, fall_n::kin::SmallStrain, NDOF, StructuralPolicy>;

constexpr double NU_RC = 0.20;
constexpr double FPC   = 30.0;      // MPa = MN/m²
constexpr double ES    = 200000.0;  // MPa
constexpr double FY    = 420.0;     // MPa
constexpr double BH    = 0.01;
constexpr double KAPPA = 5.0 / 6.0;

constexpr double B = 0.30;
constexpr double H = 0.50;
constexpr double COVER = 0.05;
constexpr double BAR_D = 0.020;
constexpr double LENGTH = 4.0;

constexpr double concrete_initial_modulus(double fpc) noexcept {
    return 1000.0 * fpc;
}

constexpr double shear_modulus(double E, double nu) noexcept {
    return E / (2.0 * (1.0 + nu));
}

constexpr double torsion_constant(double width, double height) noexcept {
    const double b_min = std::min(width, height);
    const double h_max = std::max(width, height);
    return (b_min * b_min * b_min * h_max / 3.0)
         * (1.0 - 0.63 * b_min / h_max);
}

constexpr double bar_area(double d) noexcept {
    return std::numbers::pi * d * d / 4.0;
}

fall_n::Material<fall_n::mat::UniaxialMaterial> make_steel() {
    return fall_n::Material<fall_n::mat::UniaxialMaterial>{
        fall_n::mat::InelasticMaterial<fall_n::mat::MenegottoPintoSteel>{ES, FY, BH},
        fall_n::mat::InelasticUpdate{}
    };
}

fall_n::Material<fall_n::mat::UniaxialMaterial> make_concrete() {
    return fall_n::Material<fall_n::mat::UniaxialMaterial>{
        fall_n::mat::InelasticMaterial<fall_n::mat::KentParkConcrete>{FPC, 0.10 * FPC},
        fall_n::mat::InelasticUpdate{}
    };
}

template <typename Factory>
void add_patch(
    std::vector<fall_n::mat::Fiber>& fibers,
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
            fibers.emplace_back(y, z, dy * dz, material_factory());
        }
    }
}

fall_n::Material<fall_n::mat::TimoshenkoBeam3D> make_rc_beam_material() {
    const double Ec = concrete_initial_modulus(FPC);
    const double Gc = shear_modulus(Ec, NU_RC);

    std::vector<fall_n::mat::Fiber> fibers;
    fibers.reserve(32);

    add_patch(
        fibers,
        -0.5 * B, 0.5 * B, 4,
        -0.5 * H, 0.5 * H, 6,
        [] { return make_concrete(); });

    const double y_bar = 0.5 * B - COVER;
    const double z_bar = 0.5 * H - COVER;
    const double A_bar = bar_area(BAR_D);

    const std::array<std::pair<double, double>, 4> bars = {{
        {-y_bar, -z_bar}, {y_bar, -z_bar},
        {-y_bar,  z_bar}, {y_bar,  z_bar}
    }};

    for (const auto& [y, z] : bars) {
        fibers.emplace_back(y, z, A_bar, make_steel());
    }

    fall_n::mat::FiberSection3D section(Gc, KAPPA, KAPPA, torsion_constant(B, H), std::move(fibers));
    return fall_n::Material<fall_n::mat::TimoshenkoBeam3D>{
        fall_n::mat::InelasticMaterial<fall_n::mat::FiberSection3D>{std::move(section)},
        fall_n::mat::InelasticUpdate{}
    };
}

double tip_uz(const BeamModel& model, std::size_t node_id) {
    const auto& node = model.get_domain().node(node_id);
    const auto dofs = node.dofs();

    const PetscScalar* values = nullptr;
    VecGetArrayRead(model.state_vector(), &values);
    const double uz = values[dofs[2]];
    VecRestoreArrayRead(model.state_vector(), &values);
    return uz;
}

} // namespace

TEST_CASE("RC fiber cantilever converges with incremental SNES") {
    PetscOptionsSetValue(nullptr, "-ksp_type", "preonly");
    PetscOptionsSetValue(nullptr, "-pc_type", "lu");
    PetscOptionsSetValue(nullptr, "-snes_type", "newtonls");
    PetscOptionsSetValue(nullptr, "-snes_linesearch_type", "bt");
    PetscOptionsSetValue(nullptr, "-snes_rtol", "1e-8");
    PetscOptionsSetValue(nullptr, "-snes_atol", "1e-9");
    PetscOptionsSetValue(nullptr, "-snes_max_it", "40");

    fall_n::Domain<3> domain;
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, LENGTH, 0.0, 0.0);

    PetscInt conn[2] = {0, 1};
    auto& geom = domain.make_element<fall_n::mesh::Lagrange<3, 2>>(
        fall_n::gauss::Legendre<2>{}, 0, conn);
    geom.set_group("RCBeam");
    domain.build();

    StructuralPolicy::container_type elements;
    elements.emplace_back(BeamElem{&geom, make_rc_beam_material()});

    BeamModel model{domain, std::move(elements)};
    model.fix_x(0.0);
    model.setup();
    model.apply_node_force(1, 0.0, 0.0, -0.05, 0.0, 0.0, 0.0);

    fall_n::NonlinearAnalysis<fall_n::mat::TimoshenkoBeam3D, fall_n::kin::SmallStrain, NDOF, StructuralPolicy>
        solver{&model};
    const bool ok = solver.solve_incremental(8, 4);

    const double uz = tip_uz(model, 1);

    REQUIRE(ok);
    // The tip displacement is finite and non-zero, and the downward load gives a negative uz.
    CHECK(std::isfinite(uz));
    CHECK(std::abs(uz) > 1.0e-8);
    CHECK(uz < 0.0);
}
