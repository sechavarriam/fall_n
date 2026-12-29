// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Differential test of the shell and of the enriched solid with their points typed by the law
// against the same elements with the type-erased block: internal force, tangent and stiffness
// must agree bit by bit, for the shell with small rotations and with the corotational
// kinematics, and for the enriched solid along a path that yields its bulk, with commits and a
// checkpoint that is restored.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

#include <petsc.h>
#include <Eigen/Dense>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/geom/Vertex.hh>
#include <fall_n/elem/Shell.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin.hh>
#include <fall_n/kin/shell/Corotational.hh>
#include <fall_n/mat/ElasticShellSection.hh>
#include <fall_n/mat/LawMaterial.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mat/PointBlock.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/xfem.hh>

namespace {

namespace elem = fall_n::elem;
namespace kin = fall_n::kin;
namespace mat = fall_n::mat;
namespace xfem = fall_n::xfem;

// True when two dense objects have the same shape and the same bytes.
bool same_bits(const Eigen::MatrixXd& a, const Eigen::MatrixXd& b)
{
    return a.rows() == b.rows() && a.cols() == b.cols() &&
           (a.size() == 0 || std::memcmp(a.data(), b.data(),
                                         static_cast<std::size_t>(a.size()) * sizeof(double)) == 0);
}

// A four-node shell cell that is sheared, tilted and warped.
struct ShellPatch {
    fall_n::geom::Vertex<3> n0{0, 0.00, 0.00, 0.00};
    fall_n::geom::Vertex<3> n1{1, 1.00, 0.08, 0.20};
    fall_n::geom::Vertex<3> n2{2, 0.10, 1.00, 0.10};
    fall_n::geom::Vertex<3> n3{3, 1.15, 1.08, 0.45};
    fall_n::mesh::Lagrange<3, 2, 2> shape{
        std::array<const fall_n::geom::Vertex<3>*, 4>{&n0, &n1, &n2, &n3}};
    fall_n::gauss::Legendre<2, 2> rule{};
    fall_n::mesh::Cell<3> cell{shape, rule};

    ShellPatch() { cell.set_plex_id(0); }
};

// Translations of millimetres and rotations of milliradians that differ from node to node.
Eigen::VectorXd shell_displacement(double scale)
{
    Eigen::VectorXd u(24);
    for (Eigen::Index i = 0; i < 24; ++i) {
        const double wave =
            std::sin(1.3 * static_cast<double>(i / 6) + 0.7 * static_cast<double>(i % 6) + 0.5);
        u[i] = scale * (i % 6 < 3 ? 2.0e-3 : 4.0e-3) * wave;
    }
    return u;
}

template <class KinematicPolicy>
void compare_shells()
{
    using Law = mat::ElasticShellSection;
    using Erased = elem::MITC4<mat::Shell3D, KinematicPolicy>;
    using Typed =
        elem::Shell<4, mat::Shell3D, kin::shell::MITC4Shear, KinematicPolicy, mat::PointBlock<Law>>;
    ShellPatch patch;
    const Law law{{.E = 200000.0, .nu = 0.3, .t = 0.1}};
    Erased erased{&patch.cell, fall_n::Material<mat::Shell3D>{law}};
    Typed typed{&patch.cell, mat::LawMaterial<Law>{law}};

    CHECK(same_bits(typed.K(), erased.K()));
    for (const double scale : {0.25, 1.0, 2.0, -1.5}) {
        CAPTURE(scale);
        const Eigen::VectorXd u = shell_displacement(scale);
        const Eigen::VectorXd f = erased.internal_force(u);
        CHECK(f.norm() > 0.0);
        CHECK(same_bits(typed.internal_force(u), f));
        CHECK(same_bits(typed.K_T(u), erased.K_T(u)));
    }
}

// One hexahedron cut at mid-height by a cohesive plane, in a model that numbers its DOFs.
template <class ElementType, class MaterialType>
struct CutCube {
    fall_n::Domain<3> domain;
    std::vector<ElementType> seed;
    fall_n::Model<ElementType> model;

    explicit CutCube(const MaterialType& material)
        : domain{make_domain()},
          seed{make_elements(domain, material)},
          model{domain, std::move(seed)}
    {
        model.setup();
    }

    ElementType& element() { return model.elements().front(); }

    // The element DOFs u_e in a vector of the model, for a commit.
    fall_n::petsc::OwnedDofField as_vector(const Eigen::VectorXd& u_e)
    {
        Vec v = nullptr;
        REQUIRE(VecDuplicate(model.displacement(), &v) == PETSC_SUCCESS);
        REQUIRE(VecSet(v, 0.0) == PETSC_SUCCESS);
        const auto& dofs = element().dofs();
        REQUIRE(static_cast<Eigen::Index>(dofs.size()) == u_e.size());
        REQUIRE(VecSetValues(v, static_cast<PetscInt>(dofs.size()), dofs.data(), u_e.data(),
                             INSERT_VALUES) == PETSC_SUCCESS);
        REQUIRE(VecAssemblyBegin(v) == PETSC_SUCCESS);
        REQUIRE(VecAssemblyEnd(v) == PETSC_SUCCESS);
        return fall_n::petsc::OwnedDofField{v};
    }

private:
    static fall_n::Domain<3> make_domain()
    {
        fall_n::Domain<3> d;
        for (std::size_t id = 0; id < 8; ++id)
            d.add_node(id, static_cast<double>(id % 2), static_cast<double>((id / 2) % 2),
                       static_cast<double>(id / 4));
        std::array<PetscInt, 8> nodes{0, 1, 2, 3, 4, 5, 6, 7};
        d.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{}, 0,
                                                       nodes.data());
        d.build();
        return d;
    }

    static std::vector<ElementType> make_elements(fall_n::Domain<3>& d,
                                                  const MaterialType& material)
    {
        const xfem::PlaneLevelSet crack{Eigen::Vector3d{0.0, 0.0, 0.5}, Eigen::Vector3d::UnitZ()};
        const xfem::CohesiveParameters cohesive{.normal_stiffness = 1000.0,
                                                .shear_stiffness = 500.0,
                                                .tensile_strength = 10.0,
                                                .fracture_energy = 0.10,
                                                .mode_mixity_weight = 1.0,
                                                .contact_stiffness = 2000.0,
                                                .residual_shear = 0.10};
        std::vector<ElementType> elements;
        for (auto& cell : d.cells())
            elements.emplace_back(&cell, material, crack, cohesive);
        return elements;
    }
};

// Element DOFs that stretch and shear the two halves of the cube and open the plane.
Eigen::VectorXd cube_displacement(Eigen::Index size, double scale)
{
    Eigen::VectorXd u(size);
    for (Eigen::Index i = 0; i < size; ++i)
        u[i] = scale * 1.0e-2 * std::sin(0.9 * static_cast<double>(i) + 0.3);
    return u;
}

} // namespace

TEST_CASE("a shell gives the same bits with typed and with type-erased sections")
{
    compare_shells<kin::shell::SmallRotation>();
    compare_shells<kin::shell::detail::Corotational>();
}

TEST_CASE("an enriched solid gives the same bits with typed and with type-erased bulk points")
{
    using Law = mat::J2Plasticity<mat::Solid3D>;
    using Erased = xfem::Continuum<mat::Solid3D>;
    using Typed = xfem::Continuum<mat::Solid3D, kin::SmallStrain, mat::PointBlock<Law>>;
    const Law law{{.E = 200.0, .nu = 0.25, .sigma_y = 0.5, .H = 20.0}};

    CutCube<Erased, fall_n::Material<mat::Solid3D>> erased{fall_n::Material<mat::Solid3D>{law}};
    CutCube<Typed, mat::LawMaterial<Law>> typed{mat::LawMaterial<Law>{law}};
    REQUIRE(typed.element().is_cut());
    const auto size = static_cast<Eigen::Index>(typed.element().dofs().size());
    REQUIRE(size == static_cast<Eigen::Index>(erased.element().dofs().size()));

    const auto compare = [&](const Eigen::VectorXd& u) {
        const Eigen::VectorXd f = erased.element().internal_force(u);
        CHECK(same_bits(typed.element().internal_force(u), f));
        CHECK(same_bits(typed.element().K_T(u), erased.element().K_T(u)));
    };

    // Loads past yield, comes back and reverses. Odd steps commit a displacement that was not
    // the last one evaluated.
    std::size_t step = 0;
    for (const double scale : {0.3, 1.0, 2.0, 0.5, -1.5, 1.2}) {
        CAPTURE(step);
        const Eigen::VectorXd u = cube_displacement(size, scale);
        compare(cube_displacement(size, 1.3 * scale));
        if (step % 2 == 0)
            compare(u);
        typed.element().commit(typed.as_vector(u));
        erased.element().commit(erased.as_vector(u));
        compare(u);
        ++step;
    }

    // The bulk yielded: some point of the typed element carries plastic strain.
    double largest = 0.0;
    for (std::size_t g = 0; g < typed.element().num_points(); ++g)
        largest = std::max(largest, typed.element().points().variables(g).eps_bar_p());
    CHECK(largest > 0.0);

    // A checkpoint brings the bulk points and the cohesive states back.
    const Eigen::VectorXd u_check = cube_displacement(size, 0.8);
    const Eigen::VectorXd before = typed.element().internal_force(u_check);
    const auto saved = typed.element().checkpoint();
    typed.element().commit(typed.as_vector(cube_displacement(size, 3.0)));
    CHECK(!same_bits(typed.element().internal_force(u_check), before));
    typed.element().restore(saved);
    CHECK(same_bits(typed.element().internal_force(u_check), before));
}
