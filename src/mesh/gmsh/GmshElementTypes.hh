#ifndef GMSH_ELEMENT_TYPES_HH
#define GMSH_ELEMENT_TYPES_HH

/// \file
/// msh::CellType, the element-type codes 1 to 19 of the Gmsh MSH 4.1 format. The $Elements
/// section gives one such code per entity block, in its elementType field
/// (msh::detail::ElementBlock::elementType). fall_n calls the elements of a mesh cells
/// (mesh::Cell), hence the name. The enumerator values are the codes of the format.


namespace fall_n::mesh::msh {
    /// Cell type of the MSH 4.1 format; the value of each enumerator is its elementType code.
    ///
    /// Each name gives the shape and the number of nodes: line, tri (triangle), quad
    /// (quadrilateral), tet (tetrahedron), hex (hexahedron), wedge (the six-node prism of the
    /// format and its second-order variants), pyramid and point. The node order of each type is
    /// the one of the MSH file format chapter of the Gmsh reference manual;
    /// msh::GmshDomainBuilder permutes it into the node order of the fall_n cell it builds.
    /// The values must stay equal to the codes of the format, so that
    /// static_cast<CellType>(block.elementType) names the cell type of an entity block.
    ///
    /// Known limitation: the codes above 19 (third- and higher-order cells) have no enumerator.
    /// msh::GmshDomainBuilder builds only tet4, tet10, hex8, hex20 and hex27 volume cells and
    /// tri3, tri6, quad4, quad8 and quad9 boundary cells; it compares the elementType field
    /// with these integer codes directly.
    enum class CellType
    {
        line2   = 1,  ///< 2-node line, first order.
        tri3   = 2,  ///< 3-node triangle, first order.
        quad4   = 3,  ///< 4-node quadrilateral, first order.
        tet4   = 4,  ///< 4-node tetrahedron, first order.
        hex8   = 5,  ///< 8-node hexahedron, first order.
        wedge6   = 6,  ///< 6-node prism (wedge), first order.
        pyramid5   = 7,  ///< 5-node pyramid, first order.
        line3   = 8,  ///< 3-node second-order line: 2 vertex nodes and 1 edge node.
        tri6   = 9,  ///< 6-node second-order triangle: 3 vertex nodes and 3 edge nodes.
        quad9   = 10, ///< 9-node second-order quadrilateral: 4 vertex, 4 edge and 1 face node.
        tet10  = 11, ///< 10-node second-order tetrahedron: 4 vertex nodes and 6 edge nodes.
        hex27  = 12, ///< 27-node second-order hexahedron: 8 vertex, 12 edge, 6 face, 1 interior node.
        wedge18  = 13, ///< 18-node second-order prism: 6 vertex, 9 edge and 3 quadrilateral-face nodes.
        pyramid14  = 14, ///< 14-node second-order pyramid: 5 vertex, 8 edge and 1 quadrilateral-face node.
        point1     = 15, ///< 1-node point.
        quad8   = 16, ///< 8-node second-order serendipity quadrilateral: 4 vertex and 4 edge nodes.
        hex20  = 17, ///< 20-node second-order serendipity hexahedron: 8 vertex and 12 edge nodes.
        wedge15  = 18, ///< 15-node second-order prism: 6 vertex nodes and 9 edge nodes.
        pyramid13  = 19, ///< 13-node second-order pyramid: 5 vertex nodes and 8 edge nodes.
    };
};

#endif // GMSH_ELEMENT_TYPES_HH