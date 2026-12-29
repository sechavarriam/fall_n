# fall_n::geom

`fall_n::geom` describes geometry without degrees of freedom: points of an affine space,
the vertices of a mesh, the integration points of a cell, the reference cells of the Lagrange,
spectral, serendipity and simplex families with their shape functions, and the shapes of beam
cross-sections. It is layer 5 of the layer table of {doc}`../../dev/style`. The umbrella
header is `<fall_n/geom.hh>`.

## Points

`Point<Dim>` holds the Cartesian coordinates of one point. Points are neither added nor
scaled, and the difference of two points is a vector {cite:p}`Reventos2011_AffineGeometry`.
The concepts `AffinePoint` (readable position) and `MutablePoint` (settable position) state
that contract. `Vertex` is a point with a tag: the geometric node of a mesh, without the
degrees of freedom that belong to `fall_n::Node`. `IntegrationPoint` holds the physical
position x_g = Φ_e(ξ_g) of a quadrature node, its weight w_g and an index. The material points
and sections of {doc}`elem` bind to it and keep the constitutive history there.

```{doxygenclass} fall_n::geom::Point
:members:
```

```{doxygenconcept} fall_n::geom::AffinePoint
```

```{doxygenconcept} fall_n::geom::MutablePoint
```

```{doxygenclass} fall_n::geom::Vertex
:members:
```

```{doxygenclass} fall_n::geom::IntegrationPoint
:members:
```

## Reference cells and bases

A reference cell gives the nodes, the shape functions N_i(ξ) and the faces of one cell
family on its reference domain. `LagrangeCell<n...>` is the tensor-product cell on
[−1, 1]^d with n_k equispaced nodes along axis k and the first axis fastest: `Line2`, `Quad4`,
`Quad9`, `Hex8` and `Hex27` are `LagrangeCell<2>`, `<2, 2>`, `<3, 3>`, `<2, 2, 2>` and
`<3, 3, 3>`. `SpectralCell<n...>` has the same shape functions on the Gauss–Lobatto points of each
axis {cite:p}`Patera1984_SpectralElement`. `SerendipityCell<TopDim, Order>` keeps the corner and mid-edge nodes of the
quadratic Lagrange cell, which gives `Quad8` and `Hex20` {cite:p}`Arnold2011_Serendipity`.
`SimplexCell<D, Order>` is the reference simplex of degree 1 (`Tri3`, `Tet4`) or 2 (`Tri6`,
`Tet10`) {cite:p}`Ciarlet1978_EllipticFEM`. The cells of {doc}`mesh` map these reference cells
into the physical space through their nodes. All of them model `ReferenceCell`, the concept that a
reference cell of a program models to become a mesh cell through `mesh::BoundCell`.

```{doxygenconcept} fall_n::geom::ReferenceCell
```

```{doxygenclass} fall_n::geom::LagrangeCell
:members:
```

```{doxygenclass} fall_n::geom::SpectralCell
:members:
```

```{doxygenclass} fall_n::geom::LagrangeBasis
:members:
```

```{doxygenclass} fall_n::geom::LagrangeInterpolator
:members:
```

```{doxygenclass} fall_n::geom::SerendipityCell
:members:
```

```{doxygenclass} fall_n::geom::SerendipityBasis
:members:
```

```{doxygenclass} fall_n::geom::SimplexCell
:members:
```

```{doxygenclass} fall_n::geom::SimplexBasis
:members:
```

## Section shapes

A section shape supplies the area A, the second moments of area I_y and I_z, the St-Venant
torsion constant J and the shear correction factors k_y and k_z of a beam cross-section,
referred to its centroidal principal axes y and z {cite:p}`Timoshenko1921`. It carries nothing
about the material: a section law of {doc}`mat` combines these numbers with E and G.
`Rectangle` and `Circle` compute them from their dimensions, and `GenericSection` takes values
that the user supplies, for I, L and other shapes.

```{doxygenconcept} fall_n::geom::SectionShape
```

```{doxygenclass} fall_n::geom::Rectangle
:members:
```

```{doxygenclass} fall_n::geom::Circle
:members:
```

```{doxygenclass} fall_n::geom::GenericSection
:members:
```
