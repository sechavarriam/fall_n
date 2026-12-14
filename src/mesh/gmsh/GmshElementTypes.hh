#ifndef GMSH_ELEMENT_TYPES_HH
#define GMSH_ELEMENT_TYPES_HH


namespace fall_n::mesh::msh {
    enum class MSH_ElementType
    {
        // Element types in .msh file format (numbers should not be changed)
        MSH_LIN_2   = 1,  // 2-node line.
        MSH_TRI_3   = 2,  // 3-node triangle.
        MSH_QUA_4   = 3,  // 4-node quadrangle.
        MSH_TET_4   = 4,  // 4-node tetrahedron.
        MSH_HEX_8   = 5,  // 8-node hexahedron.
        MSH_PRI_6   = 6,  // 6-node prism.
        MSH_PYR_5   = 7,  // 5-node pyramid.
        MSH_LIN_3   = 8,  // 3-node second order line (2 nodes associated with the vertices and 1 with the edge).
        MSH_TRI_6   = 9,  // 6-node second order triangle (3 nodes associated with the vertices and 3 with the edges).
        MSH_QUA_9   = 10, // 9-node second order quadrangle (4 nodes associated with the vertices, 4 with the edges and 1 with the face).
        MSH_TET_10  = 11, // 10-node second order tetrahedron (4 nodes associated with the vertices and 6 with the edges).
        MSH_HEX_27  = 12, // 27-node second order hexahedron (8 nodes associated with the vertices, 12 with the edges, 6 with the faces and 1 with the volume).
        MSH_PRI_18  = 13, // 18-node second order prism (6 nodes associated with the vertices, 9 with the edges and 3 with the quadrangular faces).
        MSH_PYR_14  = 14, // 14-node second order pyramid (5 nodes associated with the vertices, 8 with the edges and 1 with the face).
        MSH_PNT     = 15, // 1-node point.
        MSH_QUA_8   = 16, // 8-node second order quadrangle (4 nodes associated with the vertices and 4 with the edges).
        MSH_HEX_20  = 17, // 20-node second order hexahedron (8 nodes associated with the vertices and 12 with the edges).
        MSH_PRI_15  = 18, // 15-node second order prism (6 nodes associated with the vertices and 9 with the edges).
        MSH_PYR_13  = 19, // 13-node second order pyramid (5 nodes associated with the vertices and 8 with the edges).
    };
};

#endif // GMSH_ELEMENT_TYPES_HH