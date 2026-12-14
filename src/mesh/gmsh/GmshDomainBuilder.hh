#ifndef GMSH_DOMAIN_BUILDER_HH
#define GMSH_DOMAIN_BUILDER_HH

// Your code goes here
#include <string>
#include <string_view>
#include <memory>
#include <vector>
#include <algorithm>
#include <ranges>
#include <stdexcept>

#include "../../domain/Domain.hh"

#include "../../elements/element_geometry/ElementGeometry.hh"

#include "../../numerics/numerical_integration/CellQuadrature.hh"
#include "../../numerics/numerical_integration/SimplexQuadrature.hh"
#include "../../numerics/numerical_integration/StroudConicalProduct.hh"

#include "ReadGmsh.hh"
#include "GmshElementTypes.hh"

class GmshDomainBuilder
{
    using Domain3D = Domain<3>;
    using GmshMesh = gmsh::MSHReader;

    GmshMesh  mesh_info_;
    Domain3D* domain_;

    bool are_elements_aggregated_{false};

    // ── Physical-group support ──────────────────────────────────────────
    // Map: entityDim → (entityTag → physical group name)
    // Built from $PhysicalNames + $Entities sections.
    std::map<int, std::map<int, std::string>> entity_to_physical_name_;

    void build_physical_name_map() {
        if (!mesh_info_.physical_names_info_.has_value()) return;
        if (!mesh_info_.entities_info_.has_value())       return;

        // physical tag → (dimension, name)
        std::map<int, std::pair<int, std::string>> phys_tag_map;
        for (const auto& [pdim, ptag, pname] : mesh_info_.physical_names_info_->physical_entities) {
            phys_tag_map[ptag] = {pdim, pname};
        }

        // Surfaces: entity tag → physical name
        for (const auto& surf : mesh_info_.entities_info_->surfaces) {
            for (int ptag : surf.physical_tags) {
                if (auto it = phys_tag_map.find(ptag); it != phys_tag_map.end()) {
                    entity_to_physical_name_[2][surf.tag] = it->second.second;
                }
            }
        }

        // Volumes: entity tag → physical name
        for (const auto& vol : mesh_info_.entities_info_->volumes) {
            for (int ptag : vol.physical_tags) {
                if (auto it = phys_tag_map.find(ptag); it != phys_tag_map.end()) {
                    entity_to_physical_name_[3][vol.tag] = it->second.second;
                }
            }
        }
    }

public:
    void aggregate_nodes(){
        domain_->preallocate_vertex_capacity(mesh_info_.nodes_info_.numNodes); // IMPORTANT!!!!

        for (auto &block : mesh_info_.nodes_info_.entityBlocks)
        {
            for (std::size_t node = 0; node < block.numNodesInBlock; node++)
            {
                domain_->add_vertex(
                    block.nodeTag[node] - 1, // Node tag starts at 1, but the vector starts at 0.
                    block.coordinates[node][0],
                    block.coordinates[node][1],
                    block.coordinates[node][2]);
            }
        }
    };

    void aggregate_elements()
    { // Processes both 3D (cells) and 2D (boundary facets) element blocks.
        auto index_ordering = [&](auto& tags, std::integral auto... i) {
            return std::array{static_cast<PetscInt>(tags[i] - 1)...};
             };

        for (auto &block : mesh_info_.elements_info_.entityBlocks){          
            if (block.entityDim == 3){ // 3D volume elements
                // Resolve physical group name for this volume entity
                std::string vol_group;
                if (auto it = entity_to_physical_name_[3].find(block.entityTag);
                    it != entity_to_physical_name_[3].end()) {
                    vol_group = it->second;
                }

                for (auto &[element_tag, node_tags] : block.elementTags){
                    switch (block.elementType){
                    case 4: // TET_4 — 4-node linear tetrahedron
                        {
                        auto integrator = fall_n::gauss::SimplexIntegrator<3,1>{};
                        auto& elem = domain_->make_element<SimplexElement<3,3,1>, decltype(integrator)>(
                            std::move(integrator),
                            static_cast<std::size_t>(element_tag),
                            index_ordering(node_tags, 0, 1, 2, 3).data()
                          );
                        if (!vol_group.empty()) elem.set_physical_group(vol_group);
                        break;
                        }
                    case 11: // TET_10 — 10-node quadratic tetrahedron
                        {
                        auto integrator = fall_n::gauss::ConicalProductIntegrator<3,3>{}; // 27-pt Stroud conical product (degree 5, all w>0)
                        // Gmsh edge midpoints: (0,1)=4, (1,2)=5, (0,2)=6, (0,3)=7, (2,3)=8, (1,3)=9
                        // fall_n edge midpoints (lexicographic): (0,1)=4, (0,2)=5, (0,3)=6, (1,2)=7, (1,3)=8, (2,3)=9
                        auto& elem = domain_->make_element<SimplexElement<3,3,2>, decltype(integrator)>(
                            std::move(integrator),
                            static_cast<std::size_t>(element_tag),
                            index_ordering(node_tags, 0, 1, 2, 3, 4, 6, 7, 5, 9, 8).data()
                          );
                        if (!vol_group.empty()) elem.set_physical_group(vol_group);
                        break;
                        }
                    // HEX_8 (Gmsh type 5) → fall_n LagrangeElement<3,2,2,2>.
                    // index_ordering permutes Gmsh's local corner numbering into
                    // fall_n's lexicographic node order (flat = i0 + 2·i1 + 4·i2).
                    // Correctness-critical: it fixes which physical vertex feeds
                    // each tensor-product shape function, hence the Jacobian and
                    // B-matrix of the element.
                    case 5:
                        {
                        auto integrator = fall_n::gauss::GaussLegendreCellIntegrator<2,2,2>{}; // 2×2×2 full integration for HEX8
                           
                        auto& elem = domain_->make_element<LagrangeElement<3,2,2,2>, decltype(integrator)>(
                            std::move(integrator),
                            static_cast<std::size_t>(element_tag),
                            index_ordering(node_tags, 2, 6, 3, 7, 1, 5, 0, 4).data() 
                          );
                        if (!vol_group.empty()) elem.set_physical_group(vol_group);
                        
                        break;
                        }
                    // HEX_27 (Gmsh type 12) → fall_n LagrangeElement<3,3,3,3>.
                    // 27-entry permutation from Gmsh's local numbering (8 corners,
                    // 12 edge mid-nodes, 6 face centers, 1 body center) into
                    // fall_n's lexicographic order (flat = i0 + 3·i1 + 9·i2).  As
                    // for HEX_8, a wrong entry silently mis-assigns a shape
                    // function.
                    case 12:
                        {
                        auto integrator = fall_n::gauss::GaussLegendreCellIntegrator<3,3,3>{};
                           
                        auto& elem = domain_->make_element<LagrangeElement<3,3,3,3>, decltype(integrator)>(
                            std::move(integrator),
                            static_cast<std::size_t>(element_tag),
                            index_ordering(node_tags, 
                              2,14, 6,13,24,19,3,15, 7,
                             11,23,18,20,26,25,9,22,17,
                              1,12, 5, 8,21,16,0,10, 4
                             ).data()
                          );
                        if (!vol_group.empty()) elem.set_physical_group(vol_group);
                        break;
                        }
                    case 17: // HEX_20 — 20-node quadratic serendipity hexahedron
                        {
                        auto integrator = fall_n::gauss::GaussLegendreCellIntegrator<3,3,3>{};

                        auto& elem = domain_->make_element<SerendipityElement<3,3,2>, decltype(integrator)>(
                            std::move(integrator),
                            static_cast<std::size_t>(element_tag),
                            index_ordering(node_tags,
                                0, 1, 2, 3, 4, 5, 6, 7,
                                8, 9, 10, 11, 12, 13, 14, 15,
                                16, 17, 18, 19).data()
                        );
                        if (!vol_group.empty()) elem.set_physical_group(vol_group);
                        break;
                        }
                    default:
                        throw std::runtime_error(
                            "GmshDomainBuilder: volume element type "
                            + std::to_string(block.elementType) + " (entity "
                            + std::to_string(block.entityTag) + ") is not supported");
                    }
                }
            }
            else if (block.entityDim == 2) { // 2D surface elements (boundary facets)
                // Resolve physical group name for this surface entity
                std::string group_name;
                if (auto it = entity_to_physical_name_[2].find(block.entityTag);
                    it != entity_to_physical_name_[2].end()) {
                    group_name = it->second;
                } else {
                    group_name = "surface_" + std::to_string(block.entityTag);
                }

                for (auto &[element_tag, node_tags] : block.elementTags) {
                    switch (block.elementType) {
                    case 3: // QUA_4 — 4-node quad surface in 3D
                        {
                        auto integrator = fall_n::gauss::GaussLegendreCellIntegrator<2,2>{};
                        domain_->make_boundary_element<LagrangeElement<3,2,2>, decltype(integrator)>(
                            group_name,
                            std::move(integrator),
                            static_cast<std::size_t>(element_tag),
                            index_ordering(node_tags, 0, 1, 2, 3).data()
                        );
                        break;
                        }
                    case 10: // QUA_9 — 9-node quad surface in 3D
                        {
                        auto integrator = fall_n::gauss::GaussLegendreCellIntegrator<3,3>{};
                        domain_->make_boundary_element<LagrangeElement<3,3,3>, decltype(integrator)>(
                            group_name,
                            std::move(integrator),
                            static_cast<std::size_t>(element_tag),
                            index_ordering(node_tags, 0, 4, 1, 7, 8, 5, 3, 6, 2).data()
                        );
                        break;
                        }
                    case 16: // QUA_8 — 8-node quadratic serendipity quadrilateral in 3D
                        {
                        auto integrator = fall_n::gauss::GaussLegendreCellIntegrator<3,3>{};
                        domain_->make_boundary_element<SerendipityElement<3,2,2>, decltype(integrator)>(
                            group_name,
                            std::move(integrator),
                            static_cast<std::size_t>(element_tag),
                            index_ordering(node_tags, 0, 1, 2, 3, 4, 5, 6, 7).data()
                        );
                        break;
                        }
                    case 2: // TRI_3 — 3-node triangle surface in 3D
                        {
                        auto integrator = fall_n::gauss::SimplexIntegrator<2,1>{};
                        domain_->make_boundary_element<SimplexElement<3,2,1>, decltype(integrator)>(
                            group_name,
                            std::move(integrator),
                            static_cast<std::size_t>(element_tag),
                            index_ordering(node_tags, 0, 1, 2).data()
                        );
                        break;
                        }
                    case 9: // TRI_6 — 6-node triangle surface in 3D
                        {
                        auto integrator = fall_n::gauss::SimplexIntegrator<2,2>{};
                        // Gmsh edge midpoints: (0,1)=3, (1,2)=4, (0,2)=5
                        // fall_n edge midpoints: (0,1)=3, (0,2)=4, (1,2)=5
                        domain_->make_boundary_element<SimplexElement<3,2,2>, decltype(integrator)>(
                            group_name,
                            std::move(integrator),
                            static_cast<std::size_t>(element_tag),
                            index_ordering(node_tags, 0, 1, 2, 3, 5, 4).data()
                        );
                        break;
                        }
                    default:
                        throw std::runtime_error(
                            "GmshDomainBuilder: boundary element type "
                            + std::to_string(block.elementType) + " (entity "
                            + std::to_string(block.entityTag) + ") is not supported");
                    }
                }
            }
        }
        are_elements_aggregated_ = true;
    };

    GmshDomainBuilder(std::string_view filename, Domain3D &domain) : mesh_info_(filename), domain_(std::addressof(domain))
    {
        build_physical_name_map();   // Resolve entity → physical group name
        aggregate_nodes();
        aggregate_elements();        // Now processes both 3D and 2D blocks

        domain_->sort_vertices_by_id();

        domain_->assemble_sieve(); // Assemble sieve (DAG) for the domain (DMPlex)
    };
};



#endif // GMSH_DOMAIN_BUILDER_HH
