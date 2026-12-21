// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Displacement that io::vtk::FrameExporter writes on the surface and the section rings of an
// elem::TimoshenkoBeam. A rigid motion u(x) = t + w × (x − x₀) of an inclined four-node beam with
// three Gauss–Lobatto sections must reach every point, and a zero state must give zero.

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <filesystem>
#include <string>
#include <type_traits>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include <vtkDataArray.h>
#include <vtkMultiBlockDataSet.h>
#include <vtkNew.h>
#include <vtkPointData.h>
#include <vtkPolyData.h>
#include <vtkXMLMultiBlockDataReader.h>

#include "doctest.h"
#include "paths.hh"

#include <fall_n/Element.hh>
#include <fall_n/Material.hh>
#include <fall_n/Node.hh>
#include <fall_n/elem/TimoshenkoBeam.hh>
#include <fall_n/gauss/Lobatto.hh>
#include <fall_n/io/vtk/FrameExporter.hh>
#include <fall_n/io/vtk/Outline.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>

namespace {

using BeamN4 = fall_n::elem::TimoshenkoBeam<4>;

struct InclinedFixture {
    fall_n::Node<3> n0, n1, n2, n3;
    fall_n::mesh::Lagrange<3, 4> element;
    fall_n::gauss::Lobatto<3> integrator; // xi = -1, 0, +1, as in the building
    fall_n::mesh::Cell<3> geom;
    fall_n::mat::TimoshenkoMaterial3D relation{{.E = 200.0,
                                                .G = 80.0,
                                                .A = 0.4 * 0.8,
                                                .Iy = 0.4 * 0.8 * 0.8 * 0.8 / 12.0,
                                                .Iz = 0.8 * 0.4 * 0.4 * 0.4 / 12.0,
                                                .J = 0.05,
                                                .ky = 5.0 / 6.0,
                                                .kz = 5.0 / 6.0}};
    fall_n::Material<fall_n::mat::Timoshenko3D> material{relation, fall_n::mat::ElasticUpdate{}};

    static constexpr double x0 = 1.0, y0 = 2.0, z0 = 0.5;
    static constexpr double dx = 1.2, dy = 0.9, dz = 2.4; // inclined axis

    InclinedFixture()
        : n0{0, x0, y0, z0},
          n1{1, x0 + dx / 3.0, y0 + dy / 3.0, z0 + dz / 3.0},
          n2{2, x0 + 2.0 * dx / 3.0, y0 + 2.0 * dy / 3.0, z0 + 2.0 * dz / 3.0},
          n3{3, x0 + dx, y0 + dy, z0 + dz},
          element{std::array<fall_n::Node<3>*, 4>{&n0, &n1, &n2, &n3}},
          geom{element, integrator}
    {
        geom.set_plex_id(0);
    }

    BeamN4 make_element() { return BeamN4{&geom, material}; }
};

struct SingleBeamModel {
    using element_type = fall_n::elem::StructuralElement;
    std::vector<fall_n::elem::StructuralElement> items{};
    const auto& elements() const noexcept { return items; }
    Vec displacement() const noexcept { return nullptr; }
};

// Local state of a rigid-body motion u(x) = t + w x (x - x_ref), theta = w.
Eigen::Vector<double, 24> rigid_local_state(const BeamN4& beam,
                                            const std::array<Eigen::Vector3d, 4>& nodes,
                                            const Eigen::Vector3d& t,
                                            const Eigen::Vector3d& w,
                                            const Eigen::Vector3d& x_ref)
{
    const Eigen::Matrix3d& R = beam.rotation(); // global -> local
    Eigen::Vector<double, 24> u = Eigen::Vector<double, 24>::Zero();
    for (std::size_t i = 0; i < 4; ++i) {
        const Eigen::Vector3d u_g = t + w.cross(nodes[i] - x_ref);
        u.segment<3>(6 * static_cast<Eigen::Index>(i)) = R * u_g;
        u.segment<3>(6 * static_cast<Eigen::Index>(i) + 3) = R * w;
    }
    return u;
}

vtkMultiBlockDataSet* read_multiblock(vtkXMLMultiBlockDataReader* reader,
                                      const std::filesystem::path& path)
{
    reader->SetFileName(path.string().c_str());
    reader->Update();
    return vtkMultiBlockDataSet::SafeDownCast(reader->GetOutputDataObject(0));
}

// Largest |u_written - u_expected| over the points of one piece.
double max_error(vtkPolyData* poly,
                 const Eigen::Vector3d& t,
                 const Eigen::Vector3d& w,
                 const Eigen::Vector3d& x_ref)
{
    auto* disp = poly->GetPointData()->GetArray("displacement");
    if (disp == nullptr || disp->GetNumberOfComponents() != 3)
        return 1.0e30;
    double worst = 0.0;
    for (vtkIdType i = 0; i < poly->GetNumberOfPoints(); ++i) {
        double x[3];
        poly->GetPoint(i, x);
        const Eigen::Vector3d xp{x[0], x[1], x[2]};
        const Eigen::Vector3d expected = t + w.cross(xp - x_ref);
        double u[3];
        disp->GetTuple(i, u);
        const Eigen::Vector3d up{u[0], u[1], u[2]};
        worst = std::max(worst, (up - expected).cwiseAbs().maxCoeff());
    }
    return worst;
}

void export_state(const SingleBeamModel& model,
                  const Eigen::Vector<double, 24>& u_loc,
                  const std::filesystem::path& path)
{
    fall_n::io::vtk::FrameExporter exporter(model, fall_n::io::vtk::RectangleOutline<2>{0.4, 0.8},
                                            fall_n::io::vtk::ThicknessSamples<5>{});
    // The dispatcher instantiates the accessor for every supported element
    // type; only BeamN4 is present in the model.
    exporter.write(path.string(), [&](const auto& element) {
        using ElementType = std::remove_cvref_t<decltype(element)>;
        if constexpr (std::same_as<ElementType, BeamN4>) {
            return u_loc;
        } else if constexpr (std::same_as<ElementType, fall_n::elem::TimoshenkoBeam<2>>) {
            return Eigen::Vector<double, 12>::Zero().eval();
        } else if constexpr (std::same_as<ElementType, fall_n::elem::TimoshenkoBeam<3>>) {
            return Eigen::Vector<double, 18>::Zero().eval();
        } else if constexpr (fall_n::io::vtk::detail::is_beam<ElementType>::value) {
            return Eigen::Vector<double, 12>::Zero().eval();
        } else {
            constexpr int N = ElementType::num_dofs;
            return Eigen::Vector<double, N>::Zero().eval();
        }
    });
}

} // namespace

TEST_CASE("beam surface and sections carry the displacement of the beam")
{
    InclinedFixture fx;
    SingleBeamModel model;
    model.items.emplace_back(fx.make_element());
    const auto beam = fx.make_element();

    const std::array<Eigen::Vector3d, 4> nodes{
        Eigen::Vector3d{fx.n0.coord(0), fx.n0.coord(1), fx.n0.coord(2)},
        Eigen::Vector3d{fx.n1.coord(0), fx.n1.coord(1), fx.n1.coord(2)},
        Eigen::Vector3d{fx.n2.coord(0), fx.n2.coord(1), fx.n2.coord(2)},
        Eigen::Vector3d{fx.n3.coord(0), fx.n3.coord(1), fx.n3.coord(2)}};
    const Eigen::Vector3d x_ref = nodes[0];
    const Eigen::Vector3d zero = Eigen::Vector3d::Zero();

    const auto dir = fall_n::test::out_dir("io.frame_displacement");

    struct Motion {
        std::string name;
        Eigen::Vector3d t, w;
        double tol;
    };
    // Points are written in single precision: |x| ~ 5 m rounds to 1e-6 m, times |w| ~ 4e-3.
    const std::array<Motion, 2> motions{
        Motion{"rigid", {0.010, -0.020, 0.030}, {0.002, -0.001, 0.003}, 1.0e-7},
        Motion{"zero", zero, zero, 0.0}};
    for (const auto& motion : motions) {
        const auto path = dir / (motion.name + ".vtm");
        export_state(model, rigid_local_state(beam, nodes, motion.t, motion.w, x_ref), path);
        vtkNew<vtkXMLMultiBlockDataReader> reader;
        auto* blocks = read_multiblock(reader, path);
        REQUIRE(blocks != nullptr);
        REQUIRE(blocks->GetNumberOfBlocks() >= 3);
        const std::array<std::string, 3> names{"axis", "surface", "sections"};
        for (unsigned b = 0; b < 3; ++b) {
            auto* poly = vtkPolyData::SafeDownCast(blocks->GetBlock(b));
            INFO(motion.name << " motion, " << names[b]);
            REQUIRE(poly != nullptr);
            CHECK(poly->GetNumberOfPoints() > 0);
            CHECK(max_error(poly, motion.t, motion.w, x_ref) <= motion.tol);
        }
    }
}
