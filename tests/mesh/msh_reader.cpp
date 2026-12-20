// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests for the Gmsh MSH 4.1 reader and the domain builder on small meshes that the
// test writes into its working directory: absent optional sections, a missing required
// section, a malformed number, a cell type the builder cannot build, inputs the reader
// rejects (binary or other versions, parametric nodes, unquoted names, short element
// records), CRLF line ends, physical groups that share a tag across dimensions, and the
// node order of the 20-node hexahedron and the 4-node boundary quadrilateral.

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>

#include "check.hh"
#include "doctest.h"
#include "paths.hh"

#include <fall_n/mesh/msh/DomainBuilder.hh>

namespace {

const std::string format_section = "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n";

// No physical groups, one volume entity with tag 1.
const std::string entities_section = "$PhysicalNames\n0\n$EndPhysicalNames\n"
                                     "$Entities\n0 0 0 1\n1 0 0 0 1 1 1 0 0\n$EndEntities\n";

// The eight corners of the unit cube in one block of volume entity 1.
const std::string nodes_section = "$Nodes\n"
                                  "1 8 1 8\n"
                                  "3 1 0 8\n"
                                  "1\n2\n3\n4\n5\n6\n7\n8\n"
                                  "0 0 0\n1 0 0\n1 1 0\n0 1 0\n0 0 1\n1 0 1\n1 1 1\n0 1 1\n"
                                  "$EndNodes\n";

// One element of Gmsh type `type` in volume entity 1.
std::string elements_section(int type, const std::string& nodes)
{
    return "$Elements\n1 1 1 1\n3 1 " + std::to_string(type) + " 1\n1 " + nodes +
           "\n$EndElements\n";
}

const std::string hexahedron = elements_section(5, "1 2 3 4 5 6 7 8");

std::string write_mesh(const std::string& name, const std::string& text)
{
    const auto dir = fall_n::test::out_dir("mesh.msh_reader");
    const auto path = dir / name;
    std::ofstream(path, std::ios::binary) << text;
    return path.string();
}

} // namespace

TEST_CASE("sections the file omits stay absent")
{
    const auto path = write_mesh("bare.msh", format_section + nodes_section + hexahedron);
    const fall_n::mesh::msh::detail::Reader reader(path);
    CHECK_FALSE(reader.names.has_value());
    CHECK_FALSE(reader.entities.has_value());
}

TEST_CASE("sections the file has are read")
{
    const auto path =
        write_mesh("full.msh", format_section + entities_section + nodes_section + hexahedron);
    const fall_n::mesh::msh::detail::Reader reader(path);
    REQUIRE(reader.names.has_value());
    REQUIRE(reader.entities.has_value());
    CHECK(reader.names->names.empty());
    CHECK(reader.entities->volumes.size() == 1);
}

TEST_CASE("a file without a required section is rejected")
{
    const auto no_elements = write_mesh("no_elements.msh", format_section + nodes_section);
    CHECK_THROWS_KIND(fall_n::mesh::msh::detail::Reader{no_elements}, fall_n::ErrorKind::input);
    const auto no_nodes = write_mesh("no_nodes.msh", format_section + hexahedron);
    CHECK_THROWS_KIND(fall_n::mesh::msh::detail::Reader{no_nodes}, fall_n::ErrorKind::input);
}

TEST_CASE("a malformed number is rejected instead of read as garbage")
{
    std::string bad_nodes = nodes_section;
    bad_nodes.replace(bad_nodes.find("1 0 0\n"), 6, "1 x 0\n");
    const auto path = write_mesh("bad_number.msh", format_section + bad_nodes + hexahedron);
    CHECK_THROWS_KIND(fall_n::mesh::msh::detail::Reader{path}, fall_n::ErrorKind::input);
}

TEST_CASE("the builder reads a hexahedron")
{
    const auto path = write_mesh("hexahedron.msh",
                                 format_section + entities_section + nodes_section + hexahedron);
    fall_n::Domain<3> domain;
    fall_n::mesh::msh::DomainBuilder builder(path, domain);
    CHECK(domain.num_cells() == 1);
    CHECK(domain.num_nodes() == 8);
}

TEST_CASE("the builder rejects a cell type it cannot build")
{
    // Gmsh type 6 is the six-node prism, which the builder has no element for.
    const auto path = write_mesh("prism.msh", format_section + entities_section + nodes_section +
                                                  elements_section(6, "1 2 3 5 6 7"));
    fall_n::Domain<3> domain;
    CHECK_THROWS_KIND(fall_n::mesh::msh::DomainBuilder(path, domain),
                      fall_n::ErrorKind::unsupported);
}

namespace {

// The unit cube [0,1]^3 as one 20-node hexahedron (Gmsh type 17) in volume entity 1 and one
// 4-node quadrilateral (Gmsh type 3) on its face z = 0 in surface entity 2. Node tags 1-8 are
// the corners in Gmsh order; tags 9-20 are the edge midpoints in Gmsh edge order (0,1),
// (0,3), (0,4), (1,2), (1,5), (2,3), (2,6), (3,7), (4,5), (4,7), (5,6), (6,7).
const std::array<std::array<double, 3>, 8> corner{
    {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}}};
const std::array<std::array<int, 2>, 12> gmsh_edge{{{0, 1},
                                                    {0, 3},
                                                    {0, 4},
                                                    {1, 2},
                                                    {1, 5},
                                                    {2, 3},
                                                    {2, 6},
                                                    {3, 7},
                                                    {4, 5},
                                                    {4, 7},
                                                    {5, 6},
                                                    {6, 7}}};

std::string cube20_mesh(const std::string& names)
{
    std::string nodes = "$Nodes\n1 20 1 20\n3 1 0 20\n";
    for (int t = 1; t <= 20; ++t)
        nodes += std::to_string(t) + "\n";
    auto coord = [](double v) { return std::to_string(v); };
    for (const auto& c : corner)
        nodes += coord(c[0]) + " " + coord(c[1]) + " " + coord(c[2]) + "\n";
    for (const auto& e : gmsh_edge) {
        const auto& a = corner[e[0]];
        const auto& b = corner[e[1]];
        nodes += coord(0.5 * (a[0] + b[0])) + " " + coord(0.5 * (a[1] + b[1])) + " " +
                 coord(0.5 * (a[2] + b[2])) + "\n";
    }
    nodes += "$EndNodes\n";
    const std::string entities =
        "$Entities\n0 0 1 1\n2 0 0 0 1 1 0 1 7 0\n1 0 0 0 1 1 1 1 7 0\n$EndEntities\n";
    const std::string elements = "$Elements\n2 2 1 2\n"
                                 "3 1 17 1\n1 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20\n"
                                 "2 2 3 1\n2 1 2 3 4\n"
                                 "$EndElements\n";
    return format_section + names + entities + nodes + elements;
}

} // namespace

TEST_CASE("the 20-node hexahedron maps the reference cube affinely onto the unit cube")
{
    const auto path =
        write_mesh("hex20.msh", cube20_mesh("$PhysicalNames\n0\n$EndPhysicalNames\n"));
    fall_n::Domain<3> domain;
    fall_n::mesh::msh::DomainBuilder builder(path, domain);
    REQUIRE(domain.num_cells() == 1);
    const auto& cell = domain.cell(0);
    // With every edge node on its own edge the map is x = (ξ + 1)/2.
    for (const auto& xi :
         {std::array{0.3, -0.2, 0.7}, std::array{-0.9, 0.5, -0.4}, std::array{0.0, 0.0, 0.0}}) {
        const auto x = cell.position(xi);
        for (std::size_t k = 0; k < 3; ++k)
            CHECK(x[k] == doctest::Approx(0.5 * (xi[k] + 1.0)));
    }
    CHECK(cell.integrate([](auto) { return 1.0; }) == doctest::Approx(1.0));
}

TEST_CASE("the 4-node boundary quadrilateral keeps its corners in place")
{
    const auto path =
        write_mesh("quad4.msh", cube20_mesh("$PhysicalNames\n0\n$EndPhysicalNames\n"));
    fall_n::Domain<3> domain;
    fall_n::mesh::msh::DomainBuilder builder(path, domain);
    auto faces = domain.faces("surface_2");
    REQUIRE(faces.size() == 1);
    const auto& face = faces[0];
    // Lexicographic reference corners map to (0,0,0), (1,0,0), (0,1,0), (1,1,0).
    const auto x = face.position(std::array{-1.0, 1.0});
    CHECK(x[0] == doctest::Approx(0.0));
    CHECK(x[1] == doctest::Approx(1.0));
    // A crossed map would give an area of one half; the face has area one.
    CHECK(face.integrate([](auto) { return 1.0; }) == doctest::Approx(1.0));
}

TEST_CASE("physical groups of different dimensions may share a tag")
{
    const auto path = write_mesh(
        "shared_tag.msh",
        cube20_mesh("$PhysicalNames\n2\n2 7 \"base\"\n3 7 \"solid\"\n$EndPhysicalNames\n"));
    fall_n::Domain<3> domain;
    fall_n::mesh::msh::DomainBuilder builder(path, domain);
    CHECK(domain.has_faces("base"));
    CHECK_FALSE(domain.has_faces("solid"));
    CHECK(domain.cell(0).group() == "solid");
}

TEST_CASE("CRLF line ends read like LF line ends")
{
    std::string text = format_section + entities_section + nodes_section + hexahedron;
    std::string crlf;
    for (char c : text) {
        if (c == '\n')
            crlf += '\r';
        crlf += c;
    }
    const auto path = write_mesh("crlf.msh", crlf);
    fall_n::Domain<3> domain;
    fall_n::mesh::msh::DomainBuilder builder(path, domain);
    CHECK(domain.num_cells() == 1);
    CHECK(domain.num_nodes() == 8);
}

TEST_CASE("files and records the reader cannot read are rejected")
{
    using fall_n::mesh::msh::detail::Reader;
    const std::string body = nodes_section + hexahedron;
    CHECK_THROWS_KIND(
        Reader{write_mesh("binary.msh", "$MeshFormat\n4.1 1 8\n$EndMeshFormat\n" + body)},
        fall_n::ErrorKind::unsupported);
    CHECK_THROWS_KIND(
        Reader{write_mesh("v22.msh", "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n" + body)},
        fall_n::ErrorKind::unsupported);
    std::string parametric = nodes_section;
    parametric.replace(parametric.find("3 1 0 8\n"), 8, "3 1 1 8\n");
    CHECK_THROWS_KIND(
        Reader{write_mesh("parametric.msh", format_section + parametric + hexahedron)},
        fall_n::ErrorKind::unsupported);
    CHECK_THROWS_KIND(
        Reader{write_mesh("unquoted.msh", format_section +
                                              "$PhysicalNames\n1\n3 1 solid\n$EndPhysicalNames\n" +
                                              body)},
        fall_n::ErrorKind::input);

    fall_n::Domain<3> domain;
    const auto short_record =
        write_mesh("short.msh", format_section + entities_section + nodes_section +
                                    elements_section(5, "1 2 3 4 5 6 7"));
    CHECK_THROWS_KIND(fall_n::mesh::msh::DomainBuilder(short_record, domain),
                      fall_n::ErrorKind::input);
}
