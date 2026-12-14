// Tests for the Gmsh MSH 4.1 reader and the domain builder on small meshes that the
// test writes into its working directory: absent optional sections, a missing required
// section, a malformed number and a cell type the builder cannot build.

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include "doctest.h"

#include "src/mesh/gmsh/GmshDomainBuilder.hh"

namespace {

const std::string format_section = "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n";

// No physical groups, one volume entity with tag 1.
const std::string names_and_entities =
    "$PhysicalNames\n0\n$EndPhysicalNames\n"
    "$Entities\n0 0 0 1\n1 0 0 0 1 1 1 0 0\n$EndEntities\n";

// The eight corners of the unit cube in one block of volume entity 1.
const std::string nodes_section =
    "$Nodes\n"
    "1 8 1 8\n"
    "3 1 0 8\n"
    "1\n2\n3\n4\n5\n6\n7\n8\n"
    "0 0 0\n1 0 0\n1 1 0\n0 1 0\n0 0 1\n1 0 1\n1 1 1\n0 1 1\n"
    "$EndNodes\n";

// One element of Gmsh type `type` in volume entity 1.
std::string elements_section(int type, const std::string& nodes) {
    return "$Elements\n1 1 1 1\n3 1 " + std::to_string(type) + " 1\n1 " + nodes
           + "\n$EndElements\n";
}

const std::string hexahedron = elements_section(5, "1 2 3 4 5 6 7 8");

std::string write_mesh(const std::string& name, const std::string& text) {
    const auto dir = std::filesystem::current_path() / "msh_reader_test";
    std::filesystem::create_directories(dir);
    const auto path = dir / name;
    std::ofstream(path, std::ios::binary) << text;
    return path.string();
}

} // namespace

TEST_CASE("sections the file omits stay absent") {
    const auto path =
        write_mesh("bare.msh", format_section + nodes_section + hexahedron);
    const fall_n::mesh::msh::detail::MSHReader reader(path);
    CHECK_FALSE(reader.physical_names_info_.has_value());
    CHECK_FALSE(reader.entities_info_.has_value());
}

TEST_CASE("sections the file has are read") {
    const auto path = write_mesh(
        "full.msh", format_section + names_and_entities + nodes_section + hexahedron);
    const fall_n::mesh::msh::detail::MSHReader reader(path);
    REQUIRE(reader.physical_names_info_.has_value());
    REQUIRE(reader.entities_info_.has_value());
    CHECK(reader.physical_names_info_->physical_entities.empty());
    CHECK(reader.entities_info_->volumes.size() == 1);
}

TEST_CASE("a file without a required section is rejected") {
    const auto no_elements = write_mesh("no_elements.msh", format_section + nodes_section);
    CHECK_THROWS_AS(fall_n::mesh::msh::detail::MSHReader{no_elements}, std::runtime_error);
    const auto no_nodes = write_mesh("no_nodes.msh", format_section + hexahedron);
    CHECK_THROWS_AS(fall_n::mesh::msh::detail::MSHReader{no_nodes}, std::runtime_error);
}

TEST_CASE("a malformed number is rejected instead of read as garbage") {
    std::string bad_nodes = nodes_section;
    bad_nodes.replace(bad_nodes.find("1 0 0\n"), 6, "1 x 0\n");
    const auto path = write_mesh("bad_number.msh", format_section + bad_nodes + hexahedron);
    CHECK_THROWS_AS(fall_n::mesh::msh::detail::MSHReader{path}, std::runtime_error);
}

TEST_CASE("the builder reads a hexahedron") {
    const auto path = write_mesh(
        "hexahedron.msh", format_section + names_and_entities + nodes_section + hexahedron);
    fall_n::Domain<3> domain;
    fall_n::mesh::msh::GmshDomainBuilder builder(path, domain);
    CHECK(domain.num_elements() == 1);
    CHECK(domain.num_nodes() == 8);
}

TEST_CASE("the builder rejects a cell type it cannot build") {
    // Gmsh type 6 is the six-node prism, which the builder has no element for.
    const auto path = write_mesh(
        "prism.msh", format_section + names_and_entities + nodes_section
                         + elements_section(6, "1 2 3 5 6 7"));
    fall_n::Domain<3> domain;
    CHECK_THROWS_AS(fall_n::mesh::msh::GmshDomainBuilder(path, domain), std::runtime_error);
}
