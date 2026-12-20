#pragma once

/// \file
/// msh::detail::EntitySection, the parser of the optional $Entities section of an MSH 4.1
/// file, with its records msh::detail::EntityPoint (points) and msh::detail::BoundedEntity
/// (curves, surfaces and volumes, which have a bounding box and bounding entities). Each record
/// gives an entity tag and the physical tags of the physical groups that contain the entity;
/// msh::GmshDomainBuilder uses them to name groups.

#include <string>
#include <fstream>
#include <iostream>
#include <string_view>

#include <cstdlib>
#include <charconv>

#include <array>
#include <map>
#include <vector>

#include <fall_n/mesh/msh/detail/read_number.hh>



namespace fall_n::mesh::msh::detail {
    /// One point entity (dimension 0) of the $Entities section.
    ///
    /// Holds the record pointTag X Y Z numPhysicalTags physicalTag ... of the format.
    struct EntityPoint
    {
        /// Entity tag of the point, the pointTag field; unique among the point entities.
        int tag{};
        /// Cartesian coordinates x, y, z of the point entity (fields X, Y, Z).
        ///
        /// The values are in the length unit of the file. They give the position of the point
        /// in the affine space of the model.
        double x{}, y{}, z{};
        /// Number of physical groups that contain the point, the numPhysicalTags field.
        std::size_t num_physical_tags{};
        /// Tags of the physical groups of dimension 0 that contain the point (physicalTag).
        ///
        /// physical_tags.size() == num_physical_tags.
        std::vector<int> physical_tags;
    };

    /// One curve, surface or volume entity of the $Entities section: an entity of dimension 1
    /// to 3, bounded by a bounding box and by bounding entities. Point entities use EntityPoint.
    ///
    /// Holds the record entityTag minX minY minZ maxX maxY maxZ numPhysicalTags physicalTag ...
    /// numBounding... boundingTag ... of the format. The entity dimension (1 for a curve, 2
    /// for a surface, 3 for a volume) is not stored; it is given by the member of
    /// EntitySection that holds the record. The camelCase names of the bounding-box members
    /// are the field names of the format.
    struct BoundedEntity
    {
        /// Entity tag, the curveTag, surfaceTag or volumeTag field.
        ///
        /// The tag is unique among the entities of the same dimension. The entityTag field of
        /// the $Nodes and $Elements blocks refers to it.
        int tag{};
        /// Lower corner of the axis-aligned bounding box of the entity (fields minX, minY, minZ).
        ///
        /// The values are in the length unit of the file.
        double minX{}, minY{}, minZ{};
        /// Upper corner of the axis-aligned bounding box of the entity (fields maxX, maxY, maxZ).
        ///
        /// The values are in the length unit of the file.
        double maxX{}, maxY{}, maxZ{};

        /// Number of physical groups that contain the entity, the numPhysicalTags field.
        std::size_t  num_physical_tags{};
        /// Tags of the physical groups that contain the entity, the physicalTag fields.
        ///
        /// physical_tags.size() == num_physical_tags. Each tag names a group of the same
        /// dimension as the entity, so a tag identifies a group only together with that
        /// dimension.
        std::vector<int> physical_tags;
        /// Number of bounding entities: numBoundingPoints, numBoundingCurves or numBoundingSurfaces.
        ///
        /// The field is numBoundingPoints for a curve, numBoundingCurves for a surface and
        /// numBoundingSurfaces for a volume.
        std::size_t  num_bounds{};
        /// Signed tags of the bounding entities; the sign gives the orientation.
        ///
        /// The bounding entities are one dimension lower than the entity: the points of a
        /// curve, the curves of a surface, the surfaces of a volume. bounds.size() ==
        /// num_bounds. msh::GmshDomainBuilder does not read them.
        std::vector<int> bounds;
    };

    /// Contents of the $Entities section: the model entities with their physical and bounding tags.
    ///
    /// Layout of the section in the MSH 4.1 format:
    ///
    ///     $Entities
    ///     numPoints(size_t) numCurves(size_t) numSurfaces(size_t) numVolumes(size_t)
    ///     pointTag(int) X(double) Y(double) Z(double)
    ///       numPhysicalTags(size_t) physicalTag(int) ...
    ///     ...
    ///     curveTag(int) minX(double) minY(double) minZ(double)
    ///       maxX(double) maxY(double) maxZ(double)
    ///       numPhysicalTags(size_t) physicalTag(int) ...
    ///       numBoundingPoints(size_t) pointTag(int; sign encodes orientation) ...
    ///     ...
    ///     surfaceTag(int) minX(double) ... maxZ(double)
    ///       numPhysicalTags(size_t) physicalTag(int) ...
    ///       numBoundingCurves(size_t) curveTag(int; sign encodes orientation) ...
    ///     ...
    ///     volumeTag(int) minX(double) ... maxZ(double)
    ///       numPhysicalTags(size_t) physicalTag(int) ...
    ///       numBoundingSurfaces(size_t) surfaceTag(int; sign encodes orientation) ...
    ///     ...
    ///     $EndEntities
    ///
    /// The type has no default constructor: msh::detail::Reader holds it in a std::optional,
    /// empty when the file has no $Entities section.
    struct EntitySection
    {
        /// Entity counts indexed by the entity dimension 0 to 3: the fields numPoints,
        /// numCurves, numSurfaces and numVolumes.
        std::array<std::size_t, 4> num_entities{0, 0, 0, 0};

        /// Point entities (dimension 0) in file order; size num_entities[0].
        std::vector<EntityPoint> points;
        /// Curve entities (dimension 1) in file order; size num_entities[1].
        std::vector<BoundedEntity>      curves;
        /// Surface entities (dimension 2) in file order; size num_entities[2].
        std::vector<BoundedEntity>      surfaces;
        /// Volume entities (dimension 3) in file order; size num_entities[3].
        std::vector<BoundedEntity>      volumes;

        /// Parses the text of an $Entities section.
        ///
        /// Reads the four counts, then each record field by field with read_number, and skips
        /// whatever follows the last field of a record up to the end of its line.
        ///
        /// \param text  text of the section, from the line after the $Entities keyword
        ///              to the $EndEntities keyword
        /// \pre the counts match the records that follow, and each record sits on one line.
        ///      Assumed, not checked.
        /// \throws fall_n::Error of kind input from read_number when a count or a field of a record
        ///         is not a number of its type.
        EntitySection(std::string_view text)
        {
            std::size_t char_pos{0};
            auto line_limit = text.find_first_of('\n');

            // first line: numPoints numCurves numSurfaces numVolumes
            for (auto& count : num_entities)
                read_number(text, char_pos, count, "$Entities");

            auto [num_points, num_curves, num_surfaces, num_volumes] = num_entities;

            auto get_number = [&](auto &number)
            {
                return read_number(text, char_pos, number, "$Entities");
            };

            // One point record; the local X, Y, Z carry the format field names.
            auto parse_point = [&]()
            {
                int tag{};
                double X{}, Y{}, Z{};
                std::size_t  num_physical_tags{};
                std::vector<int> physical_tags;

                line_limit = text.find_first_of('\n', char_pos);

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
                points.emplace_back(EntityPoint{tag, X, Y, Z, num_physical_tags, physical_tags});
                char_pos = line_limit + 1;
            };

            // One curve, surface or volume record, appended to `container`.
            auto parse_entity = [&](std::vector<BoundedEntity> &container)
            {
                int tag{};
                double minX{}, minY{}, minZ{};
                double maxX{}, maxY{}, maxZ{};

                std::size_t  num_physical_tags{};
                std::vector<int> physical_tags;

                std::size_t  num_bounding_entities{};
                std::vector<int> bounding_entities;

                auto line_limit = text.find_first_of('\n', char_pos);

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
                container.emplace_back(BoundedEntity{tag, minX, minY, minZ, maxX, maxY, maxZ, num_physical_tags, physical_tags, num_bounding_entities, bounding_entities});
                char_pos = line_limit + 1;
            };

            for (auto i= 0; i < int(num_points);   ++i) parse_point();
            for (auto i= 0; i < int(num_curves);   ++i) parse_entity(curves);
            for (auto i= 0; i < int(num_surfaces); ++i) parse_entity(surfaces);
            for (auto i= 0; i < int(num_volumes);  ++i) parse_entity(volumes);
        };
    };

}  // namespace fall_n::mesh::msh::detail
