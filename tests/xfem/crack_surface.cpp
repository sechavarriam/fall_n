// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Quadrature of the crack surface of xfem::Continuum: the surface points of a plane that cuts a
// hexahedron carry its whole area, on a regular and on a distorted cell, near the origin and in a
// frame far from it, and a point that the inverse map cannot place is counted and logged.
//
// The distorted cell is a frustum: its top face is the bottom quadrilateral scaled about a point,
// so the lateral faces are planar trapezoids, the section by a plane that crosses the four
// lateral edges is the quadrilateral of the four crossings, and its area is exact. The map of the
// cell is not affine, so the inverse map iterates.

#include <fall_n/xfem/Continuum.hh>
#include <fall_n/xfem/PlaneLevelSet.hh>
#include <fall_n/xfem/cohesive_law.hh>
#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/util/log.hh>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using Element = fall_n::xfem::Continuum<fall_n::mat::Solid3D>;
using Nodes = std::array<Eigen::Vector3d, 8>;

// Corners in the tensor order of mesh::Lagrange<3, 2, 2, 2>: x fastest, then y, then z.
[[nodiscard]] Nodes unit_cube()
{
    Nodes nodes;
    for (std::size_t i = 0; i < 8; ++i) {
        nodes[i] = Eigen::Vector3d{static_cast<double>(i & 1U), static_cast<double>((i >> 1U) & 1U),
                                   static_cast<double>((i >> 2U) & 1U)};
    }
    return nodes;
}

// A convex bottom quadrilateral at z = 0 and its image at z = 1 under the scaling by 0.6 about
// (0.45, 0.5).
[[nodiscard]] Nodes frustum()
{
    const std::array<Eigen::Vector3d, 4> bottom{
        Eigen::Vector3d{0.0, 0.0, 0.0}, Eigen::Vector3d{1.1, -0.1, 0.0},
        Eigen::Vector3d{-0.1, 0.9, 0.0}, Eigen::Vector3d{1.0, 1.2, 0.0}};
    const Eigen::Vector3d center{0.45, 0.5, 0.0};
    Nodes nodes;
    for (std::size_t i = 0; i < 4; ++i) {
        nodes[i] = bottom[i];
        nodes[i + 4] = center + 0.6 * (bottom[i] - center) + Eigen::Vector3d::UnitZ();
    }
    return nodes;
}

// The plane through (0.5, 0.5, 0.45) with normal (0.25, −0.15, 1) crosses the four lateral
// edges of both cells and neither the bottom nor the top face.
const Eigen::Vector3d plane_point{0.5, 0.5, 0.45};
const Eigen::Vector3d plane_normal{0.25, -0.15, 1.0};

// The cell and the plane moved by x ↦ offset + scale R x.
struct Frame {
    double scale{1.0};
    Eigen::Vector3d offset{Eigen::Vector3d::Zero()};
    Eigen::Matrix3d rotation{Eigen::Matrix3d::Identity()};

    [[nodiscard]] Eigen::Vector3d point(const Eigen::Vector3d& x) const
    {
        return offset + scale * (rotation * x);
    }
};

// Area of the section of the cell by the plane: the quadrilateral of the crossings of the four
// lateral edges, from its diagonals, in the frame of the unit cell, times scale².
[[nodiscard]] double section_area(const Nodes& nodes, double scale)
{
    const Eigen::Vector3d n = plane_normal.normalized();
    std::array<Eigen::Vector3d, 4> crossing;
    for (std::size_t i = 0; i < 4; ++i) {
        const Eigen::Vector3d& bottom = nodes[i];
        const Eigen::Vector3d& top = nodes[i + 4];
        const double t = n.dot(plane_point - bottom) / n.dot(top - bottom);
        crossing[i] = bottom + t * (top - bottom);
    }
    // Perimeter order 0, 1, 3, 2; the diagonals are 0–3 and 1–2.
    const double area = 0.5 * (crossing[3] - crossing[0]).cross(crossing[2] - crossing[1]).norm();
    return scale * scale * area;
}

// One hexahedron of the given corners in a frame, the plane in the same frame, and the element.
struct CutCell {
    fall_n::Domain<3> domain;
    std::vector<Element> elements;

    CutCell(const Nodes& nodes, const Frame& frame)
    {
        domain.reserve_nodes(8);
        for (std::size_t i = 0; i < 8; ++i) {
            const Eigen::Vector3d x = frame.point(nodes[i]);
            domain.add_node(i, x[0], x[1], x[2]);
        }
        std::array<PetscInt, 8> conn{0, 1, 2, 3, 4, 5, 6, 7};
        domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{}, 0,
                                                            conn.data());
        domain.build();

        fall_n::mat::ElasticMaterial3D site{30000.0, 0.2};
        fall_n::Material<fall_n::mat::Solid3D> material{site, fall_n::mat::ElasticUpdate{}};
        const fall_n::xfem::PlaneLevelSet plane{frame.point(plane_point),
                                                frame.rotation * plane_normal};
        elements.emplace_back(&domain.cells().front(), material, plane,
                              fall_n::xfem::CohesiveParameters{});
    }

    [[nodiscard]] Element& element() { return elements.front(); }
};

// Collects the warnings of the log while it lives, and restores the default sink after.
struct WarningLog {
    std::vector<std::string> sources;
    std::vector<std::string> texts;

    WarningLog()
    {
        fall_n::util::set_sink([this](const fall_n::util::Message& message) {
            if (message.level == fall_n::util::Level::warning) {
                sources.emplace_back(message.source);
                texts.emplace_back(message.text);
            }
        });
    }
    ~WarningLog() { fall_n::util::set_sink({}); }
    WarningLog(const WarningLog&) = delete;
    WarningLog& operator=(const WarningLog&) = delete;
};

[[nodiscard]] Eigen::Matrix3d tilt()
{
    return Eigen::AngleAxisd{0.7, Eigen::Vector3d{1.0, 2.0, 3.0}.normalized()}.toRotationMatrix();
}

void check_full_area(const Nodes& nodes, const Frame& frame)
{
    CutCell cell{nodes, frame};
    auto& element = cell.element();
    REQUIRE(element.is_cut());
    const auto report = element.cut_report(0);
    const double expected = section_area(nodes, frame.scale);
    INFO("crack area " << report.area << " against " << expected);
    CHECK(report.status == std::string_view{"cut"});
    CHECK(element.dropped_surface_points(0) == 0);
    CHECK(std::abs(report.area - expected) <= 1.0e-10 * expected);
}

} // namespace

TEST_CASE("the crack surface of a cut hexahedron carries the area of the section")
{
    const WarningLog warnings;
    SUBCASE("regular cell")
    {
        check_full_area(unit_cube(), Frame{});
    }
    SUBCASE("distorted cell")
    {
        check_full_area(frustum(), Frame{});
    }
    CHECK(warnings.texts.empty());
}

TEST_CASE("the inverse map of the crack surface scales its tolerances with the cell")
{
    // A cell of 10⁶ length units 3·10⁸ units from the origin: the rounding of positions there,
    // about 10⁻⁷, is far below the size of the cell and above an absolute tolerance of 10⁻⁸.
    const WarningLog warnings;
    const Frame distant{
        .scale = 1.0e6, .offset = Eigen::Vector3d{2.0e8, -1.5e8, 1.0e8}, .rotation = tilt()};
    SUBCASE("regular cell")
    {
        check_full_area(unit_cube(), distant);
    }
    SUBCASE("distorted cell")
    {
        check_full_area(frustum(), distant);
    }
    CHECK(warnings.texts.empty());
}

TEST_CASE("a crack-surface point that the inverse map cannot place is counted and logged")
{
    // At 10²⁰ units from the origin the positions are rounded to about 10⁴ units, two per cent of
    // the cell: the polygon of the section is still found, and its quadrature points cannot be
    // mapped back into the cell.
    const WarningLog warnings;
    const Frame lost{.scale = 1.0e6, .offset = Eigen::Vector3d{1.0e20, 0.0, 0.0}};
    CutCell cell{frustum(), lost};
    auto& element = cell.element();
    REQUIRE(element.is_cut());

    const std::size_t dropped = element.dropped_surface_points(0);
    const auto report = element.cut_report(0);
    MESSAGE(dropped << " points dropped, crack area " << report.area << " against "
                    << section_area(frustum(), lost.scale));
    CHECK(dropped > 0);
    CHECK(report.area < section_area(frustum(), lost.scale));

    // One warning per element and plane, however often the surface is evaluated.
    [[maybe_unused]] const auto again = element.cut_report(0);
    [[maybe_unused]] const bool surface = element.has_surface(0);
    REQUIRE(warnings.texts.size() == 1);
    CHECK(warnings.sources.front() == "xfem::Continuum");
    CHECK(warnings.texts.front().find("could not be mapped") != std::string::npos);
}
