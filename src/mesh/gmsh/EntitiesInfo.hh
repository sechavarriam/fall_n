#ifndef GMSH_ENTITIES_INFO
#define GMSH_ENTITIES_INFO

#include <string>
#include <fstream>
#include <iostream>
#include <string_view>

#include <cstdlib>
#include <charconv>

#include <array>
#include <map>
#include <vector>

#include "ReadNumber.hh"


/*
$Entities
  numPoints(size_t) numCurves(size_t)
    numSurfaces(size_t) numVolumes(size_t)
  pointTag(int) X(double) Y(double) Z(double)
    numPhysicalTags(size_t) physicalTag(int) ...
  ...
  curveTag(int) minX(double) minY(double) minZ(double)
    maxX(double) maxY(double) maxZ(double)
    numPhysicalTags(size_t) physicalTag(int) ...
    numBoundingPoints(size_t) pointTag(int; sign encodes orientation) ...
  ...
  surfaceTag(int) minX(double) minY(double) minZ(double)
    maxX(double) maxY(double) maxZ(double)
    numPhysicalTags(size_t) physicalTag(int) ...
    numBoundingCurves(size_t) curveTag(int; sign encodes orientation) ...
  ...
  volumeTag(int) minX(double) minY(double) minZ(double)
    maxX(double) maxY(double) maxZ(double)
    numPhysicalTags(size_t) physicalTag(int) ...
    numBoundngSurfaces(size_t) surfaceTag(int; sign encodes orientation) ...
  ...
$EndEntities
*/

namespace fall_n::mesh::msh::detail {
    struct EntityPoint
    {
        int tag{};
        double X{}, Y{}, Z{};
        std::size_t num_physical_tags{};
        std::vector<int> physical_tags;
    };

    struct Entity // Curve, Surface, Volume
    {
        int tag{};
        double minX{}, minY{}, minZ{};
        double maxX{}, maxY{}, maxZ{};

        std::size_t  num_physical_tags{};
        std::vector<int> physical_tags;
        std::size_t  num_bounding_entities{}; // numBoundingPoints, numBoundingCurves, numBoundingSurfaces
        std::vector<int> bounding_entities;
    };

    struct EntitiesInfo
    {
        std::array<std::size_t, 4> num_entities{0, 0, 0, 0}; // numPoints(size_t) numCurves(size_t) numSurfaces(size_t) numVolumes(size_t)

        std::vector<EntityPoint> points;
        std::vector<Entity>      curves;
        std::vector<Entity>      surfaces;
        std::vector<Entity>      volumes;

        EntitiesInfo(std::string_view keword_info)
        {
            std::size_t char_pos{0};
            auto line_limit = keword_info.find_first_of('\n');

            // first line: numPoints numCurves numSurfaces numVolumes
            for (auto& count : num_entities)
                read_number(keword_info, char_pos, count, "$Entities");

            auto [num_points, num_curves, num_surfaces, num_volumes] = num_entities;

            auto get_number = [&](auto &number)
            {
                return read_number(keword_info, char_pos, number, "$Entities");
            };
            
            auto parse_point = [&]()
            {
                int tag{};
                double X{}, Y{}, Z{};
                std::size_t  num_physical_tags{};
                std::vector<int> physical_tags;

                line_limit = keword_info.find_first_of('\n', char_pos);

                get_number(tag);
                get_number(X);
                get_number(Y);
                get_number(Z);
                get_number(num_physical_tags);
                for (std::size_t j = 0; j < num_physical_tags; ++j)
                {
                    int physical_tag{};
                    physical_tags.push_back(get_number(physical_tag));
                }
                //points.emplace_back(std::move(EntityPoint{tag, X, Y, Z, num_physical_tags, physical_tags}));
                points.emplace_back(EntityPoint{tag, X, Y, Z, num_physical_tags, physical_tags});
                char_pos = line_limit + 1;
            };

            auto parse_entity = [&](std::vector<Entity> &container)
            {
                int tag{};
                double minX{}, minY{}, minZ{};
                double maxX{}, maxY{}, maxZ{};

                std::size_t  num_physical_tags{};
                std::vector<int> physical_tags;

                std::size_t  num_bounding_entities{};
                std::vector<int> bounding_entities;

                auto line_limit = keword_info.find_first_of('\n', char_pos);

                get_number(tag);
                get_number(minX);
                get_number(minY);
                get_number(minZ);
                get_number(maxX);
                get_number(maxY);
                get_number(maxZ);
                get_number(num_physical_tags);
    
                for (std::size_t j = 0; j < num_physical_tags; ++j)
                {
                    int physical_tag{};
                    physical_tags.push_back(get_number(physical_tag));
                }

                get_number(num_bounding_entities);
                for (std::size_t j = 0; j < num_bounding_entities; ++j)
                {
                    int bounding_entity{};
                    bounding_entities.push_back(get_number(bounding_entity));
                }
                //container.emplace_back(std::move(Entity{tag, minX, minY, minZ, maxX, maxY, maxZ, num_physical_tags, physical_tags, num_bounding_entities, bounding_entities}));
                container.emplace_back(Entity{tag, minX, minY, minZ, maxX, maxY, maxZ, num_physical_tags, physical_tags, num_bounding_entities, bounding_entities});
                char_pos = line_limit + 1;
            };

            for (auto i= 0; i < int(num_points);   ++i) parse_point();
            for (auto i= 0; i < int(num_curves);   ++i) parse_entity(curves);
            for (auto i= 0; i < int(num_surfaces); ++i) parse_entity(surfaces);
            for (auto i= 0; i < int(num_volumes);  ++i) parse_entity(volumes);
        };
    };

}  // namespace fall_n::mesh::msh::detail


#endif // GMSH_ENTITIES_INFO