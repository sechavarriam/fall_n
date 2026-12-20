#pragma once

/// \file
/// msh::GmshDomainBuilder, which fills a Domain<3> from a Gmsh MSH 4.1 ASCII file. It reads
/// the file with msh::detail::Reader, adds a vertex per node of $Nodes, builds a volume cell
/// per element of each 3-dimensional block of $Elements and a boundary cell per element of
/// each 2-dimensional block, labels them with the names of their physical groups
/// ($PhysicalNames and $Entities), and builds the DMPlex topology of the domain.

#include <string>
#include <string_view>
#include <memory>
#include <vector>
#include <algorithm>
#include <ranges>
#include <array>
#include <concepts>
#include <map>

#include <fall_n/Error.hh>
#include <fall_n/Domain.hh>

#include <fall_n/mesh/Cell.hh>

#include <fall_n/gauss/detail/CellRule.hh>
#include <fall_n/gauss/detail/simplex.hh>
#include <fall_n/gauss/ConicalProduct.hh>

#include <fall_n/mesh/msh/detail/Reader.hh>
#include <fall_n/mesh/msh/CellType.hh>

namespace fall_n::mesh::msh {

/// Builder that fills a three-dimensional Domain with the nodes and cells of a Gmsh MSH 4.1 file.
///
/// All the work happens in the constructor. Afterwards the domain holds
/// - one vertex per node of $Nodes, with id nodeTag − 1 and the coordinates (x, y, z) of the
///   file, without unit conversion;
/// - one volume cell (Domain::cells) per element of each 3-dimensional block, with id
///   elementTag (the MSH tag, unchanged) and, when its volume entity belongs to a named
///   physical group, that name as group label (mesh::Cell::group);
/// - one boundary cell per element of each 2-dimensional block, in the face group
///   (Domain::faces) named after the physical group of its surface entity, or
///   "surface_<entityTag>" when the surface belongs to no named group.
/// Elements of 0- and 1-dimensional blocks are skipped. A Gmsh physical group is a named set
/// of model entities; in fall_n its name becomes the group label of the cells built on them.
///
/// The node order of a Gmsh element differs from that of the fall_n cell it becomes, so
/// add_cells permutes the node tags of each element (see add_cells).
///
/// The domain stores nodes in direct-address tables sized by the largest id, so sparse node
/// tags cost memory in proportion to the largest tag.
class GmshDomainBuilder
{
    /// Domain type that the builder fills: three spatial dimensions.
    using Domain3D = Domain<3>;
    /// Reader of the MSH file, msh::detail::Reader.
    using reader_type = detail::Reader;

    /// Reader that holds the parsed MSH file, one object per section; the constructor reads it.
    reader_type  reader_;
    /// The domain being filled; not owned. Set by the constructor from its domain argument.
    Domain3D* domain_;

    /// Physical-group name of each named surface and volume entity: groups_[entityDim][entityTag].
    ///
    /// Filled by map_groups from $PhysicalNames and $Entities. Only the keys 2 (surfaces) and
    /// 3 (volumes) are filled, and an entity in no named physical group has no entry. The name
    /// becomes the group label of volume cells and the face-group name of boundary cells.
    std::map<int, std::map<int, std::string>> groups_;

    /// Fills groups_ with the physical-group name of every surface and volume entity.
    ///
    /// Does nothing when the file has no $PhysicalNames or no $Entities section. For each
    /// surface and volume entity, every physical tag of the entity that has a record in
    /// $PhysicalNames gives the entity the name of that record; when several do, the last tag
    /// in the entity's list wins.
    ///
    /// The record is looked up by (dimension, physicalTag), the pair that identifies a physical
    /// group in Gmsh: a surface group and a volume group may share a tag.
    ///
    /// Known limitation: point and curve entities get no name.
    void map_groups() {
        if (!reader_.names.has_value()) return;
        if (!reader_.entities.has_value())       return;

        // (dimension, physical tag) → name
        std::map<std::pair<int, int>, std::string> phys_tag_map;
        for (const auto& [pdim, ptag, pname] : reader_.names->names) {
            phys_tag_map[{pdim, ptag}] = pname;
        }

        // Surfaces: entity tag → physical name
        for (const auto& surf : reader_.entities->surfaces) {
            for (int ptag : surf.physical_tags) {
                if (auto it = phys_tag_map.find({2, ptag}); it != phys_tag_map.end()) {
                    groups_[2][surf.tag] = it->second;
                }
            }
        }

        // Volumes: entity tag → physical name
        for (const auto& vol : reader_.entities->volumes) {
            for (int ptag : vol.physical_tags) {
                if (auto it = phys_tag_map.find({3, ptag}); it != phys_tag_map.end()) {
                    groups_[3][vol.tag] = it->second;
                }
            }
        }
    }

public:
    /// Adds one domain vertex per node of the $Nodes section.
    ///
    /// Node nodeTag of the file becomes the vertex with id nodeTag − 1 at the position
    /// (x, y, z) of the file. In fall_n every mesh node is a vertex (geom::Vertex, a depth-0
    /// point of the plex), including the edge, face and interior nodes of second-order cells.
    /// The constructor calls it once; a second call adds every node again.
    ///
    /// \throws fall_n::Error of kind input when a node tag is not positive (MSH node tags start at
    ///         1).
    /// \post the domain holds numNodes more vertices.
    void add_nodes(){
        // Reserve vertex storage for all numNodes nodes before the insertion loop.
        domain_->preallocate_node_capacity(reader_.nodes.num_nodes);

        for (auto &block : reader_.nodes.blocks)
        {
            for (std::size_t node = 0; node < block.num_nodes; node++)
            {
                if (block.tags[node] <= 0)
                    throw Error{ErrorKind::input,
                        "fall_n::mesh::msh::GmshDomainBuilder: node tag "
                        + std::to_string(block.tags[node]) + " is not positive"};
                domain_->add_node(
                    block.tags[node] - 1, // MSH node tags start at 1, fall_n node ids at 0.
                    block.coordinates[node][0],
                    block.coordinates[node][1],
                    block.coordinates[node][2]);
            }
        }
    };

    /// Builds one cell per element of the 3- and 2-dimensional blocks of $Elements.
    ///
    /// A 3-dimensional block gives volume cells (Domain::add_cell) with id elementTag and,
    /// when its volume entity has a name in groups_, that group label (mesh::Cell::set_group).
    /// A 2-dimensional block gives boundary cells (Domain::add_face) in the face
    /// group named after the physical group of its surface entity, or "surface_<entityTag>"
    /// when it has none. Blocks of dimension 0 and 1 are skipped. The cell connectivity holds
    /// node ids nodeTag − 1, the ids that add_nodes gives the vertices.
    ///
    /// | Gmsh type (code) | Block dim | fall_n cell              | Quadrature rule                      |
    /// |------------------|-----------|--------------------------|--------------------------------------|
    /// | tet4 (4)         | 3         | mesh::Simplex<3,3,1>     | gauss::SimplexRule<3,1>, 4 points    |
    /// | tet10 (11)       | 3         | mesh::Simplex<3,3,2>     | gauss::ConicalProduct<3,3>, 27 points|
    /// | hex8 (5)         | 3         | mesh::Lagrange<3,2,2,2>  | gauss::Legendre<2,2,2>               |
    /// | hex27 (12)       | 3         | mesh::Lagrange<3,3,3,3>  | gauss::Legendre<3,3,3>               |
    /// | hex20 (17)       | 3         | mesh::Serendipity<3,3,2> | gauss::Legendre<3,3,3>               |
    /// | quad4 (3)        | 2         | mesh::Lagrange<3,2,2>    | gauss::Legendre<2,2>                 |
    /// | quad9 (10)       | 2         | mesh::Lagrange<3,3,3>    | gauss::Legendre<3,3>                 |
    /// | quad8 (16)       | 2         | mesh::Serendipity<3,2,2> | gauss::Legendre<3,3>                 |
    /// | tri3 (2)         | 2         | mesh::Simplex<3,2,1>     | gauss::SimplexRule<2,1>, 3 points    |
    /// | tri6 (9)         | 2         | mesh::Simplex<3,2,2>     | gauss::SimplexRule<2,2>, 7 points    |
    ///
    /// The node order of a Gmsh element type differs from that of the fall_n cell, so each
    /// case passes the node tags through a permutation p: node k of the fall_n cell is the
    /// node that Gmsh lists at local position p[k]. The comment of each case states its
    /// permutation.
    ///
    /// \pre map_groups has run. The constructor ensures it.
    /// \pre every node tag of an element appears in $Nodes. Assumed, not checked.
    /// \throws fall_n::Error of kind input when an element record does not have exactly as many
    ///         node tags as its type has nodes, or has a node tag that is not positive.
    /// \throws fall_n::Error of kind unsupported when a 3- or 2-dimensional block has an element
    ///         type that the table above lacks; the message gives the type code and the entity tag.
    ///         The cells built before the throw stay in the domain.
    void add_cells()
    { // Processes both 3-dimensional (volume cells) and 2-dimensional (boundary cells) blocks.
        // Connectivity of a fall_n cell: entry k is the node id (nodeTag − 1) of the node that
        // Gmsh lists at local position i_k of the element. It throws fall_n::Error of kind input
        // when the record does not hold one node tag per index i_k, or holds the node tag 0.
        auto connectivity = [&](auto& tags, std::integral auto... i) {
            if (tags.size() != sizeof...(i))
                throw Error{ErrorKind::input,
                    "fall_n::mesh::msh::GmshDomainBuilder: element with "
                    + std::to_string(tags.size()) + " node tags where its type has "
                    + std::to_string(sizeof...(i))};
            for (auto t : tags)
                if (t == 0)
                    throw Error{ErrorKind::input,
                        "fall_n::mesh::msh::GmshDomainBuilder: node tag 0 in an element"};
            return std::array{static_cast<PetscInt>(tags[i] - 1)...};
        };

        for (auto &block : reader_.elements.blocks){
            if (block.entity_dim == 3){ // 3-dimensional block: volume cells
                // Physical-group name of the volume entity of the block; empty if it has none.
                std::string vol_group;
                if (auto it = groups_[3].find(block.entity_tag);
                    it != groups_[3].end()) {
                    vol_group = it->second;
                }

                for (auto &[element_tag, node_tags] : block.elements){
                    switch (block.elementType){
                    case 4: // CellType::tet4 → Simplex<3,3,1>; Gmsh and fall_n share the vertex order.
                        {
                        auto integrator = fall_n::gauss::SimplexRule<3,1>{};
                        auto& elem = domain_->add_cell<Simplex<3,3,1>, decltype(integrator)>(
                            std::move(integrator),
                            static_cast<std::size_t>(element_tag),
                            connectivity(node_tags, 0, 1, 2, 3).data()
                          );
                        if (!vol_group.empty()) elem.set_group(vol_group);
                        break;
                        }
                    case 11: // CellType::tet10 → Simplex<3,3,2>; vertices kept, edge nodes permuted.
                        {
                        auto integrator = fall_n::gauss::ConicalProduct<3,3>{}; // 27-point Stroud conical product: 3 points per direction, exact to degree 5, positive weights
                        // Gmsh edge midpoints: (0,1)=4, (1,2)=5, (0,2)=6, (0,3)=7, (2,3)=8, (1,3)=9
                        // fall_n edge midpoints (lexicographic): (0,1)=4, (0,2)=5, (0,3)=6, (1,2)=7, (1,3)=8, (2,3)=9
                        auto& elem = domain_->add_cell<Simplex<3,3,2>, decltype(integrator)>(
                            std::move(integrator),
                            static_cast<std::size_t>(element_tag),
                            connectivity(node_tags, 0, 1, 2, 3, 4, 6, 7, 5, 9, 8).data()
                          );
                        if (!vol_group.empty()) elem.set_group(vol_group);
                        break;
                        }
                    // CellType::hex8 (code 5) → Lagrange<3,2,2,2>.
                    // Entry k is the Gmsh local index of the node that becomes fall_n node k,
                    // in lexicographic order (flat = i0 + 2·i1 + 4·i2, first axis fastest).
                    // The permutation maps the Gmsh reference coordinates (u, v, w) to the
                    // fall_n reference coordinates ξ = (w, −u, −v), a proper rotation of the
                    // reference cube, so the Jacobian determinant keeps its sign. A wrong
                    // entry gives a node to the wrong shape function and changes the Jacobian
                    // and the strain–displacement matrix of the cell.
                    case 5:
                        {
                        auto integrator = fall_n::gauss::Legendre<2,2,2>{}; // 2×2×2 Gauss–Legendre points

                        auto& elem = domain_->add_cell<Lagrange<3,2,2,2>, decltype(integrator)>(
                            std::move(integrator),
                            static_cast<std::size_t>(element_tag),
                            connectivity(node_tags, 2, 6, 3, 7, 1, 5, 0, 4).data()
                          );
                        if (!vol_group.empty()) elem.set_group(vol_group);

                        break;
                        }
                    // CellType::hex27 (code 12) → Lagrange<3,3,3,3>.
                    // The 27 entries map Gmsh's local order (8 vertices, 12 edge nodes, 6 face
                    // nodes, 1 interior node) to fall_n's lexicographic order
                    // (flat = i0 + 3·i1 + 9·i2), with the same rotation ξ = (w, −u, −v) as
                    // hex8. A wrong entry gives a node to the wrong shape function.
                    case 12:
                        {
                        auto integrator = fall_n::gauss::Legendre<3,3,3>{};

                        auto& elem = domain_->add_cell<Lagrange<3,3,3,3>, decltype(integrator)>(
                            std::move(integrator),
                            static_cast<std::size_t>(element_tag),
                            connectivity(node_tags,
                              2,14, 6,13,24,19,3,15, 7,
                             11,23,18,20,26,25,9,22,17,
                              1,12, 5, 8,21,16,0,10, 4
                             ).data()
                          );
                        if (!vol_group.empty()) elem.set_group(vol_group);
                        break;
                        }
                    // CellType::hex20 (code 17) → Serendipity<3,3,2>. The vertices keep the order
                    // of Gmsh (geom::detail::serendipity_nodes). The edge nodes do not: fall_n
                    // places them on edges (0,1), (1,2), (2,3), (3,0), (4,5), (5,6), (6,7),
                    // (7,4), (0,4), (1,5), (2,6), (3,7), and Gmsh lists them on edges (0,1),
                    // (0,3), (0,4), (1,2), (1,5), (2,3), (2,6), (3,7), (4,5), (4,7), (5,6),
                    // (6,7), the order the hex27 permutation also assumes. Entry k is the Gmsh
                    // position of the node on fall_n's edge k − 8.
                    case 17:
                        {
                        auto integrator = fall_n::gauss::Legendre<3,3,3>{};

                        auto& elem = domain_->add_cell<Serendipity<3,3,2>, decltype(integrator)>(
                            std::move(integrator),
                            static_cast<std::size_t>(element_tag),
                            connectivity(node_tags,
                                0, 1, 2, 3, 4, 5, 6, 7,
                                8, 11, 13, 9, 16, 18, 19, 17,
                                10, 12, 14, 15).data()
                        );
                        if (!vol_group.empty()) elem.set_group(vol_group);
                        break;
                        }
                    default:
                        throw Error{ErrorKind::unsupported,
                            "fall_n::mesh::msh::GmshDomainBuilder: volume element type "
                            + std::to_string(block.elementType) + " (entity "
                            + std::to_string(block.entity_tag) + ") is not supported"};
                    }
                }
            }
            else if (block.entity_dim == 2) { // 2-dimensional block: boundary cells
                // Face-group name: the physical group of the surface entity, or surface_<entityTag>.
                std::string group_name;
                if (auto it = groups_[2].find(block.entity_tag);
                    it != groups_[2].end()) {
                    group_name = it->second;
                } else {
                    group_name = "surface_" + std::to_string(block.entity_tag);
                }

                for (auto &[element_tag, node_tags] : block.elements) {
                    switch (block.elementType) {
                    // CellType::quad4 (code 3) → Lagrange<3,2,2>. Lagrange<3,2,2> numbers its
                    // nodes lexicographically, (−1,−1), (1,−1), (−1,1), (1,1), and Gmsh
                    // counterclockwise, (−1,−1), (1,−1), (1,1), (−1,1), so nodes 2 and 3 swap.
                    case 3:
                        {
                        auto integrator = fall_n::gauss::Legendre<2,2>{};
                        domain_->add_face<Lagrange<3,2,2>, decltype(integrator)>(
                            group_name,
                            std::move(integrator),
                            static_cast<std::size_t>(element_tag),
                            connectivity(node_tags, 0, 1, 3, 2).data()
                        );
                        break;
                        }
                    // CellType::quad9 (code 10) → Lagrange<3,3,3>. The permutation maps Gmsh's
                    // order (4 vertices counterclockwise, 4 edge nodes, 1 face node) to
                    // fall_n's lexicographic order (flat = i0 + 3·i1), reference axes aligned.
                    case 10:
                        {
                        auto integrator = fall_n::gauss::Legendre<3,3>{};
                        domain_->add_face<Lagrange<3,3,3>, decltype(integrator)>(
                            group_name,
                            std::move(integrator),
                            static_cast<std::size_t>(element_tag),
                            connectivity(node_tags, 0, 4, 1, 7, 8, 5, 3, 6, 2).data()
                        );
                        break;
                        }
                    // CellType::quad8 (code 16) → Serendipity<3,2,2>, identity permutation:
                    // both number the vertices counterclockwise and then the edge nodes of
                    // edges (0,1), (1,2), (2,3), (3,0).
                    case 16:
                        {
                        auto integrator = fall_n::gauss::Legendre<3,3>{};
                        domain_->add_face<Serendipity<3,2,2>, decltype(integrator)>(
                            group_name,
                            std::move(integrator),
                            static_cast<std::size_t>(element_tag),
                            connectivity(node_tags, 0, 1, 2, 3, 4, 5, 6, 7).data()
                        );
                        break;
                        }
                    case 2: // CellType::tri3 → Simplex<3,2,1>; Gmsh and fall_n share the vertex order.
                        {
                        auto integrator = fall_n::gauss::SimplexRule<2,1>{};
                        domain_->add_face<Simplex<3,2,1>, decltype(integrator)>(
                            group_name,
                            std::move(integrator),
                            static_cast<std::size_t>(element_tag),
                            connectivity(node_tags, 0, 1, 2).data()
                        );
                        break;
                        }
                    case 9: // CellType::tri6 → Simplex<3,2,2>; vertices kept, edge nodes permuted.
                        {
                        auto integrator = fall_n::gauss::SimplexRule<2,2>{};
                        // Gmsh edge midpoints: (0,1)=3, (1,2)=4, (0,2)=5
                        // fall_n edge midpoints: (0,1)=3, (0,2)=4, (1,2)=5
                        domain_->add_face<Simplex<3,2,2>, decltype(integrator)>(
                            group_name,
                            std::move(integrator),
                            static_cast<std::size_t>(element_tag),
                            connectivity(node_tags, 0, 1, 2, 3, 5, 4).data()
                        );
                        break;
                        }
                    default:
                        throw Error{ErrorKind::unsupported,
                            "fall_n::mesh::msh::GmshDomainBuilder: boundary element type "
                            + std::to_string(block.elementType) + " (entity "
                            + std::to_string(block.entity_tag) + ") is not supported"};
                    }
                }
            }
        }
    };

    /// Reads the MSH file at `filename` and fills `domain` with its nodes and cells.
    ///
    /// Runs map_groups, add_nodes, add_cells, Domain::sort_vertices and Domain::build, in
    /// that order. The builder keeps the parsed file and a pointer to `domain`; it is not
    /// needed once the constructor returns.
    ///
    /// \param filename  path of the MSH 4.1 ASCII file
    /// \param domain    domain to fill
    /// \pre `domain` holds no vertices and no cells. Assumed, not checked: the ids of the
    ///      file would mix with the ids already present.
    /// \post `domain` holds the vertices and cells described for the class, and Domain::build
    ///       has bound the nodes to the volume and boundary cells, set up the integration
    ///       points of the volume cells, built the DMPlex of the volume cells and the nodes,
    ///       and stored an integer id of the group of each labeled volume cell in the DMPlex
    ///       label Domain::group_label.
    /// \throws fall_n::Error of kind io from msh::detail::Reader when the file cannot be
    ///         opened; of kind input when a section is missing or malformed, from add_nodes
    ///         for a node tag that is not positive, and from add_cells for a malformed element
    ///         record; of kind unsupported for an MSH version, a binary file, a parametric
    ///         block or an element type that it does not read.
    GmshDomainBuilder(std::string_view filename, Domain3D &domain) : reader_(filename), domain_(std::addressof(domain))
    {
        map_groups();   // entity → physical-group name
        add_nodes();
        add_cells();        // volume cells and boundary cells

        domain_->sort_vertices(); // order the vertices by id

        domain_->build(); // bind nodes to cells and build the DMPlex topology
    };
};

}  // namespace fall_n::mesh::msh
