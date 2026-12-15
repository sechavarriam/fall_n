#ifndef GMSH_ELEMENT_TYPES_HH
#define GMSH_ELEMENT_TYPES_HH


namespace fall_n::mesh::msh {
    enum class CellType
    {
        // Element types in .msh file format (numbers should not be changed)
        line2   = 1,  // 2-node line.
        tri3   = 2,  // 3-node triangle.
        quad4   = 3,  // 4-node quadrangle.
        tet4   = 4,  // 4-node tetrahedron.
        hex8   = 5,  // 8-node hexahedron.
        wedge6   = 6,  // 6-node prism.
        pyramid5   = 7,  // 5-node pyramid.
        line3   = 8,  // 3-node second order line (2 nodes associated with the vertices and 1 with the edge).
        tri6   = 9,  // 6-node second order triangle (3 nodes associated with the vertices and 3 with the edges).
        quad9   = 10, // 9-node second order quadrangle (4 nodes associated with the vertices, 4 with the edges and 1 with the face).
        tet10  = 11, // 10-node second order tetrahedron (4 nodes associated with the vertices and 6 with the edges).
        hex27  = 12, // 27-node second order hexahedron (8 nodes associated with the vertices, 12 with the edges, 6 with the faces and 1 with the volume).
        wedge18  = 13, // 18-node second order prism (6 nodes associated with the vertices, 9 with the edges and 3 with the quadrangular faces).
        pyramid14  = 14, // 14-node second order pyramid (5 nodes associated with the vertices, 8 with the edges and 1 with the face).
        point1     = 15, // 1-node point.
        quad8   = 16, // 8-node second order quadrangle (4 nodes associated with the vertices and 4 with the edges).
        hex20  = 17, // 20-node second order hexahedron (8 nodes associated with the vertices and 12 with the edges).
        wedge15  = 18, // 15-node second order prism (6 nodes associated with the vertices and 9 with the edges).
        pyramid13  = 19, // 13-node second order pyramid (5 nodes associated with the vertices and 8 with the edges).
    };
};

#endif // GMSH_ELEMENT_TYPES_HH