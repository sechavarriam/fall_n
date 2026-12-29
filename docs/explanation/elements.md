# Elements and kinematics

An element of fall_n is a class template that models the concept `fall_n::FiniteElement`. It
declares the degrees of freedom of its nodes, adds its stiffness K, internal force f_int and
tangent K_T into the PETSc objects of the model, and commits or reverts the state of its
constitutive sites. Two template arguments fix what an element computes. The constitutive
space (`fall_n::mat::Solid3D`, `mat::Timoshenko3D`, `mat::Shell3D`, ...) fixes the strain and
stress that its constitutive sites exchange. The kinematic formulation fixes how displacements
become strains and how stresses become nodal forces. Each element family accepts a
formulation through a concept, so an unsupported pair fails to compile.

This page states the theory of each family and of each formulation. The members of every
type are in {doc}`../reference/api/elem`, {doc}`../reference/api/kin`,
{doc}`../reference/api/mesh` and {doc}`../reference/api/gauss`. The symbols follow
{doc}`../reference/notation`, and {doc}`../guides/add-element` shows how to write a family of
your own.

## Cells and interpolation

Every element sits on a cell, `fall_n::mesh::Cell<dim>`. A cell is a reference cell Ω̂ mapped
into the physical space by the isoparametric map {cite:p}`Hughes2000_FEMlinearStaticDynamic`

$$
x(\xi) = \sum_a N_a(\xi)\, x_a, \qquad J(\xi) = \frac{\partial x}{\partial \xi}
= \sum_a x_a \otimes \nabla_\xi N_a(\xi),
$$

where $x_a$ are the positions of its nodes and $N_a$ the shape functions of the reference cell.
`mesh::Cell` erases the type of the bound cell together with its quadrature rule
{cite:p}`Cleeland1997_ExternalPolymorphism`, so cells of different shape, degree and
topological dimension share one type. Four families of bound cells exist.

| Bound cell | Reference cell | Shape functions | Examples |
|---|---|---|---|
| `mesh::Lagrange<Dim, N...>` | $[-1, 1]^d$, `geom::LagrangeCell<N...>` | tensor products of one-dimensional Lagrange polynomials on $N_k$ equally spaced nodes per axis | Line2, Quad4, Quad9, Hex8, Hex27 |
| `mesh::Spectral<Dim, N...>` | $[-1, 1]^d$, `geom::SpectralCell<N...>` | tensor products of the same polynomials on the $N_k$ Gauss–Lobatto points of each axis {cite:p}`Patera1984_SpectralElement` | degree 3 and above |
| `mesh::Serendipity<Dim, TopDim, Order>` | $[-1, 1]^d$, `geom::SerendipityCell` | the corner nodes (order 1), plus the edge midpoints without face or interior nodes (order 2) {cite:p}`Arnold2011_Serendipity` | Quad8, Hex20 |
| `mesh::Simplex<Dim, TopDim, Order>` | unit simplex $\{\xi_k \ge 0,\ \sum_k \xi_k \le 1\}$, `geom::SimplexCell` | barycentric coordinates λ_a (order 1), λ_a(2λ_a − 1) and 4λ_aλ_b (order 2) {cite:p}`Ciarlet1978_EllipticFEM` | Tri3, Tri6, Tet4, Tet10 |

The first template argument of each bound cell is the dimension of the physical space, so a
line or a surface can live in 3D. A beam sits on a `mesh::Lagrange<3, 2>` and a four-node shell
on a `mesh::Lagrange<3, 2, 2>`. The nodes of a Lagrange cell are equally spaced and numbered
with the first axis fastest. The name `Lagrange` refers to the interpolation, not to a Lagrangian
description of the motion.

A spectral cell numbers its nodes in the same way and places them at the points of
`gauss::Lobatto<N...>`, which is its rule. With two or three nodes per axis these points are
equally spaced and the cell is the Lagrange one. From four nodes on, two properties set it apart.
The interpolation stays well conditioned as the degree grows, so one cell of high degree
replaces many of low degree where the solution is smooth. And $N_a(\xi_g) = \delta_{ag}$, so the
mass matrix of a continuum element,

$$
M_{ab} = \sum_g \rho\, w_g \lvert\det J(\xi_g)\rvert\, N_a(\xi_g)\, N_b(\xi_g),
$$

is diagonal with nothing lumped, which is what an explicit analysis of wave propagation needs
{cite:p}`KomatitschTromp1999_SpectralElement`. The rule is exact to degree $2N_k - 3$ per axis, one
less than the products of the mass matrix have. `mesh::make_box<mesh::Spectral<3, N, N, N>>`
meshes a box with these cells.

`mesh::BoundCell<Dim, Reference>` binds any reference cell that models `geom::ReferenceCell`, and
`mesh::Spectral` is that template over `geom::SpectralCell`. A program adds a family of its own in
the same way ({doc}`../guides/add-element`).

`mesh::Cell::gradients(g, dN_dX)` gives an element the geometry of integration point g in one
call: it writes the gradients ∂N_a/∂X in the memory of the caller and returns the volume
$w_g \lvert\det J(\xi_g)\rvert$ of the point. The natural derivatives ∂N_a/∂ξ at the points of a
rule are the same in every cell of a type, so the program computes them once for each pair of
cell type and rule, and a call costs J, its inverse and one product. A bound cell type gets the
table by modeling `mesh::BasisMapped`, that is, by naming the function of its reference basis
that each node takes. At any other natural point, `kin::material_gradients` gives ∂N/∂X.

## Quadrature

A quadrature rule models the concept `gauss::Rule`: a static number of points, the reference
coordinates ξ_g and the weights w_g. The rule integrates over the reference cell,

$$
\int_{\hat\Omega} f(\xi)\, \mathrm{d}\hat\Omega \approx \sum_g w_g\, f(\xi_g),
$$

and its weights exclude any Jacobian of the element map. They sum to the measure of the
reference cell, $2^d$ on $[-1, 1]^d$ and $1/D!$ on the unit $D$-simplex. The element applies
its own measure density $J_e(\xi)$, which `mesh::Cell::measure_density` returns.

| Cell | $J_e(\xi)$ |
|---|---|
| full-dimensional (tdim = dim) | $\lvert\det J\rvert$ |
| line (tdim = 1) | $\lVert J_1\rVert$, with $J_1 = \partial x/\partial\xi_1$ |
| surface in 3D | $\lVert J_1 \times J_2\rVert$ |

The rules of `fall_n::gauss` are these.

| Rule | Points | Exact degree ($n \ge 2$) |
|---|---|---|
| `gauss::Legendre<n...>` | tensor product, $n_k$ interior points on axis $k$, 1 to 20 per axis | $2n_k - 1$ in each coordinate |
| `gauss::Lobatto<n...>` | tensor product of line rules with both end points, 1 to 10 points per axis | $2n_k - 3$ in each coordinate |
| `gauss::Radau<n, gauss::Endpoint>` | line rule with the end point −1 (`left`) or +1 (`right`), 1 to 10 points | $2n - 2$ |
| `gauss::SimplexRule<TopDim, Order>` | fixed table for a simplex cell of order 1 or 2 | 1 to 5, by table |
| `gauss::ConicalProduct<TopDim, n>` | Stroud conical product, $n^D$ points with positive weights | total degree $2n - 1$ |

With one point every line family holds the midpoint rule. `gauss::Family` and
`gauss::FamilyRule<family, n>` select a line rule by family and number of points, which is
how a beam axis chooses its stations. A point count outside the tables fails to compile. The
tetrahedral tables of `gauss::SimplexRule` for order 1 and order 2 both have four points and
degree 2.

The MSH reader gives each cell type a rule. Hex8 takes `gauss::Legendre<2, 2, 2>`, Hex20 and
Hex27 take `gauss::Legendre<3, 3, 3>`, Tet4 takes `gauss::SimplexRule<3, 1>` and Tet10 takes
`gauss::ConicalProduct<3, 3>`. A cell built in code takes the rule passed to
`Domain::add_cell`.

## Continuum kinematics

### The concept and its record

A continuum formulation is a type `P` that models `kin::Formulation<P, dim>`. The element
calls `P::b_matrix` (the small-strain matrix B₀ of a point), `P::evaluate` (the kinematic state
of the point as a `kin::Evaluation`, with B, the strain, F, det F and R) and, when
`P::has_geometric_stiffness` is true, `P::geometric_stiffness`. `P::is_spatial` asks the element
to multiply the integrand by det F.

A formulation reads the point in one of two forms. A `kin::GradientFormulation` receives the
gradients ∂N/∂X of the shape functions there, a matrix with one row per node. It knows neither
the cell nor its rule, so a discretization without cells uses it too, and the element gives it
the gradients of `mesh::Cell::gradients`. A `kin::CellFormulation` receives the cell and the
natural coordinates ξ, and can use whatever the cell offers there. The formulations of the
library have the two forms, and an element takes the first when it finds both.

A specialization of `kin::FormulationTraits<P>` records the strain and stress measures of the
formulation, the configuration over which it integrates the internal virtual work and how that
work relates to the exact one. `kin::make_measures` copies the record into the `kin::Measures`
that a finite-strain law reads.

Strains are Voigt vectors with engineering shear. The order is {ε₁₁, ε₂₂, ε₃₃, γ₂₃, γ₁₃, γ₁₂}
with γ = 2ε in 3D, {ε₁₁, ε₂₂, γ₁₂} in 2D and {ε₁₁} in 1D. The rows of B follow the same order,
and its columns follow the element displacements u_e node by node. Stresses carry tensor
shear, without a factor 2. {doc}`materials` describes the Voigt conventions of the laws.

### The four formulations

| Formulation | Strain | Stress | B | K_σ | Volume | Internal work |
|---|---|---|---|---|---|---|
| `kin::SmallStrain` | ε = sym ∇u | σ | B₀ from ∂N/∂X | none | dV of Ω₀ | linear limit |
| `kin::TotalLagrangian` | E = ½(FᵀF − I) | S | B(F) = B₀ + B_NL(u) | ∫ Gᵀ Ŝ G dV | dV of Ω₀ | exact |
| `kin::UpdatedLagrangian` | e = ½(I − b⁻¹) | σ | B_x from ∂N/∂x = (∂N/∂X) F⁻¹ | ∫ Gᵀ diag(σ, …, σ) G dv | dv = det F dV of Ω | exact |
| `kin::Corotational` (experimental) | ε̂ = sym(RᵀF) − I | σ̂ in the corotated frame | B_R from R ∂N/∂X | none | dV of Ω₀ | unverified |

**Small strain.** With F = I and det F = 1 the reference and current configurations are
identified, and σ is the stress of the linearized theory
{cite:p}`bathe2014_FiniteElementProcedures`. It is the default of `elem::Continuum` and of
`xfem::Continuum`.

**Total Lagrangian.** With F = I + ∂u/∂X, the internal virtual work
$\int_{\Omega_0} S : \delta E\, \mathrm{d}V$ gives
{cite:p}`bathe2014_FiniteElementProcedures,BonetWood2008`

$$
\delta E = B(F)\,\delta u, \qquad
f_\mathrm{int} = \int_{\Omega_0} B(F)^\mathsf{T} S\, \mathrm{d}V, \qquad
K_T = \int_{\Omega_0} B(F)^\mathsf{T} D\, B(F)\, \mathrm{d}V + K_\sigma,
\qquad K_\sigma = \int_{\Omega_0} G^\mathsf{T} \hat S\, G\, \mathrm{d}V,
$$

where D = ∂S/∂E, G maps δu to the components ∂δu_a/∂X_j and Ŝ = diag(S, …, S) holds one copy
of S per displacement component. The material receives E and returns S and D.

**Updated Lagrangian.** The gradients are pushed to the current configuration, and B_x gives
the virtual rate of deformation δd = sym(∂δu/∂x) = B_x δu
{cite:p}`BonetWood2008,Belytschko2014_NonlinearFEM`:

$$
f_\mathrm{int} = \int_{\Omega} B_x^\mathsf{T} \sigma\, \mathrm{d}v, \qquad
K_T = \int_{\Omega} B_x^\mathsf{T}\, \mathbb{c}\, B_x\, \mathrm{d}v + K_\sigma,
$$

with $\mathbb{c} = (\det F)^{-1} \varphi_*(\partial S/\partial E)$ the spatial tangent. The
element runs the reference quadrature and multiplies each integrand by det F. The point stores
the Almansi strain e, and the stress that the element reports is σ = (det F)⁻¹ F S Fᵀ of the
current configuration, the stress it assembles.

**Corotational.** At each point R is the rotation of F = RU, and the material works in the
corotated frame with ε̂, σ̂ and D̂ {cite:p}`Crisfield1997_Vol2,Holzapfel2000`. For det F > 0
the strain ε̂ is the Biot strain U − I. With R held fixed, node I receives
$\int_{\Omega_0} R\hat\sigma\, \partial N_I/\partial X\, \mathrm{d}V$, and

$$
f_\mathrm{int} = \int_{\Omega_0} B_R^\mathsf{T} (R \hat\sigma R^\mathsf{T})\, \mathrm{d}V, \qquad
K_T = \int_{\Omega_0} B_R^\mathsf{T} (T_\sigma \hat D T_\varepsilon) B_R\, \mathrm{d}V,
$$

with T_σ and T_ε the Voigt rotations of stress and strain. The tangent freezes R, so it has no
∂R/∂u term and no K_σ, which the header declares as its deviation from the source. The
formulation is experimental, and no test compares it with a reference solution. The public
name `kin::Corotational` carries a `[[deprecated]]` attribute, so every use warns at compile
time, and `Model::setup` logs one warning for a model that holds such an element (test
`kin.experimental_warning`). Results that a test backs come from the other three
formulations. {doc}`limitations` lists the limitation.

For every formulation the linear stiffness K and the initial stiffness K_0 are
$\sum_g w_g\, J_e(\xi_g)\, B_0^\mathsf{T} D_0 B_0$, with the tangent D₀ of the virgin material
point. The committed history does not enter them.

The test `kin.finite_strain` drives homogeneous motions through a Hex8 element with the total
and updated Lagrangian formulations and both hyperelastic laws. It checks the stress against
closed forms, the equality of the force and tangent of the two formulations for one motion,
and zero stress and force under rigid rotations. {doc}`verification` lists the tests of the
release with their tolerances.

## Continuum elements

### `elem::Continuum`

`fall_n::elem::Continuum<Space, KinematicPolicy, PointsType>` is the isoparametric solid
element. Its space is a continuum space (`mat::Solid3D` in 3D, `mat::Plane2D` in 2D), whose
dimension is also the number of displacement DOFs per node. The element keeps the points of
all its integration points in one set of type `PointsType`, which the material that it receives
makes: a `mat::Block` of the space by default, or a `mat::PointBlock` with the type of the law
visible. The points keep the internal variables and no strain. The formulation defaults
to `kin::SmallStrain` and must model `kin::Formulation<KinematicPolicy, Space::dim>`. At the
points g of the cell the element integrates
{cite:p}`bathe2014_FiniteElementProcedures,BonetWood2008`

$$
f_\mathrm{int} = \sum_g w_g\, J_e(\xi_g)\, c_g\, B_g^\mathsf{T} \hat\sigma_g, \qquad
K_T = \sum_g w_g\, J_e(\xi_g)\, c_g \left( B_g^\mathsf{T} \hat D_g B_g + K_{\sigma,g} \right),
$$

where σ̂ and D̂ are the stress and tangent of the material point in the frame of assembly
(rotated by R under the corotational formulation, unchanged otherwise), c_g = det F_g for the
updated Lagrangian formulation and 1 otherwise. K_σ enters only for the formulations that have
one. The material point evaluates its law with the history it committed. Under small strain two
thirds of B are zeros, and the element assembles without forming it: it adds the force
$w_g J_e\, \sigma_g \nabla N_I$ of each node and the block $w_g J_e\, B_I^\mathsf{T} D_g B_J$ of each
pair of nodes. A formulation asks for this path by modeling `kin::NodewiseFormulation`. With
`mat::Uniaxial` the element does not compile its internal force, and a one-dimensional model
uses `elem::Truss`.

### `xfem::Continuum`

`fall_n::xfem::Continuum<Space, KinematicPolicy>` is the 3D solid with shifted-Heaviside
enrichment for one or more planar cohesive cracks
{cite:p}`XFEM_Original_Moes1999,XFEM_Moes2000,FriesBelytschko2010_XFEMreview`. It has the
protocol of `elem::Continuum` and can take its place in a model. Each plane p that cuts the
cell adds a vector a_{pI} at every node of the cell. The bulk field and the jump across plane p
are

$$
u_h = \sum_I N_I u_I + \sum_p \sum_I N_I \left( H_p(x) - H_p(x_I) \right) a_{pI}, \qquad
[\![u]\!]_p = 2 \sum_I N_I a_{pI},
$$

with H_p the signed Heaviside function of the plane. The crack surface carries a cohesive
traction with its own history at every surface point
{cite:p}`Wells2001_StrongDiscontinuityCohesive,HillerborgModeerPetersson1976_FictitiousCrack`.
The surface of a plane in a cell is the polygon where the plane cuts the cell edges, split into
triangles from its centroid with three points of weight A/3 each. The Gauss weights of a cut
cell are scaled so that each side gets its sampled volume. The cohesive states advance only in
commit.

Its formulation models `xfem::Formulation`, which admits `kin::SmallStrain`,
`kin::TotalLagrangian`, `kin::UpdatedLagrangian` and the corotational formulation, the four
whose enriched kinematics the element implements. With the three nonlinear formulations the
element is experimental. K_T includes K_σ under the total and updated Lagrangian formulations,
in the enriched columns too, and the frozen cohesive tangent omits the variation of the crack
frame.

## The truss element

`fall_n::elem::Truss<Dim, NNodes, KinematicPolicy, PointsType>` is a bar of constant area A on a
line cell of 2 or 3 nodes in 2D or 3D, by default 3D with two nodes. It is a structural element
of its own, for plane and space trusses, cables and the bars embedded in a solid, with any law
of the uniaxial space `mat::Uniaxial`. Every node carries Dim translations, and every
integration point carries one material point. With the unit tangent
t = J/‖J‖ of the reference axis, dN_I/ds = (dN_I/dξ)/‖J‖ and g = Σ_I (dN_I/ds) u_I, the axial
strain, the row of B of node I, the force and the tangent are

$$
\varepsilon = t \cdot g, \qquad B_I = \frac{\mathrm{d}N_I}{\mathrm{d}s}\, t^\mathsf{T},
\qquad
f_\mathrm{int} = \sum_g A\, \sigma_g\, w_g \lVert J(\xi_g)\rVert\, B^\mathsf{T}, \qquad
K_T = \sum_g A\, E_{t,g}\, w_g \lVert J(\xi_g)\rVert\, B^\mathsf{T} B,
$$

with E_t = dσ/dε. That is the default formulation, `kin::truss::SmallStrain`, which holds for
small displacements and rotations. Another dimension or node count fails a `static_assert`.

The other formulations follow the motion exactly. With the current tangent a = t + g, the
stretch λ = ‖a‖ and the current direction n = a/λ, a formulation chooses the strain s(λ) that
the law reads. The law returns σ(s), and T = c(λ) σ is the stress conjugate to s per unit
reference area. Then {cite:p}`Crisfield1991_NLFEA_Vol1`

$$
B_I = s' \frac{\mathrm{d}N_I}{\mathrm{d}s}\, n^\mathsf{T}, \qquad
f_\mathrm{int} = \sum_g A\, T_g\, w_g \lVert J(\xi_g)\rVert\, B^\mathsf{T}, \qquad
K_{T,IJ} = \sum_g A \left[ \frac{\mathrm{d}T}{\mathrm{d}s}\, s'^2\, n n^\mathsf{T}
  + T \left( s''\, n n^\mathsf{T} + \frac{s'}{\lambda} (I - n n^\mathsf{T}) \right) \right]
  \frac{\mathrm{d}N_I}{\mathrm{d}s} \frac{\mathrm{d}N_J}{\mathrm{d}s}\, w_g \lVert J(\xi_g)\rVert,
$$

with dT/ds = c E_t + (c′/s′) σ. The second term of K_T is the geometric stiffness.

| Formulation | Strain s(λ) | Stress that the law returns | c(λ) |
|---|---|---|---|
| `kin::truss::SmallStrain` | t · g, the linear part | engineering stress | 1 |
| `kin::truss::Corotational` | λ − 1 | nominal stress, the axial force over the reference area | 1 |
| `kin::truss::TotalLagrangian` | ½(λ² − 1), Green–Lagrange | second Piola–Kirchhoff | 1 |
| `kin::truss::Logarithmic` | ln λ, the true strain | Kirchhoff, the Cauchy stress times the volume ratio | 1 |
| `kin::truss::UpdatedLagrangian` | ½(1 − λ⁻²), Almansi | Cauchy, on the current area | λ² |

The four exact formulations describe the same motion. They differ in the pair of strain and
stress that the uniaxial law works with, so they give the same answer at small strains and a
law has to be calibrated in the measures of its formulation at large ones. A uniaxial law does
not give the contraction of the section. `UpdatedLagrangian` therefore supposes that the volume
of the bar does not change, a λ = A, the usual hypothesis for the plastic flow of metals, and
the other three work per unit reference volume and suppose nothing. A formulation of another
library is a struct with `is_linear` set to false and `measure(at)`, which returns a
`kin::truss::Measure` with s, s′, s″, c and c′ (`kin::truss::Formulation`). The small strain of
the bar is the only linear one, so a formulation of a continuum or of a beam is rejected.

The element hands a formulation the stretch as a `kin::truss::Stretch`: λ, and
q = ½(λ² − 1) = t · g + ½ g · g formed from the displacement gradient. A strain formed from λ
alone, such as λ − 1, loses the digits of a small strain to the difference of two numbers
close to one. The formulations of the library write their strain in q, 2q/(1 + λ) for the
corotational one, so a strain of 10⁻¹⁰ keeps its digits and a bar at rest has no strain at
all, whatever its direction {cite:p}`Crisfield1991_NLFEA_Vol1`.

A bar gives views of its material points as the other elements do, `material_points(u)`, with
the strain of its formulation at each point. `Model{domain, material, area}` makes one bar per
line cell of the domain.

## Beam elements

Beam elements keep the sections of their integration points in one set, which the material of
the section makes. A section law maps the generalized strains of the section to the stress
resultants that are their work conjugates (N, M, V and T). {doc}`materials` describes the
section laws.

### `elem::Beam`

`fall_n::elem::Beam<Space, Dim, KinematicPolicy>` is the two-node Timoshenko beam in 2D
(`mat::Timoshenko2D`, DOFs (u, v, θ) per node) and in 3D (`mat::Timoshenko3D`, DOFs
(u, v, w, θ_x, θ_y, θ_z)). It evaluates a linear element of reference length L₀ in a local
frame and lets the formulation relate it to the global DOFs. With (·)′ = d(·)/ds along the
axis, the generalized strains are {cite:p}`Timoshenko1921`

$$
\begin{aligned}
&\text{2D:} && \varepsilon = u', \quad \kappa = \theta', \quad \gamma = v' - \theta, \\
&\text{3D:} && \varepsilon = u', \quad \kappa_y = \theta_y', \quad \kappa_z = \theta_z', \quad
\gamma_y = v' - \theta_z, \quad \gamma_z = w' + \theta_y, \quad \theta_x',
\end{aligned}
$$

and with s the section resultants

$$
f_\mathrm{loc} = \sum_g w_g \det J_g\, B_g^\mathsf{T} s(B_g u_\mathrm{loc}), \qquad
K_{T,\mathrm{loc}} = \sum_g w_g \det J_g\, B_g^\mathsf{T} D_g B_g .
$$

The element integrates with the rule of its cell. A one-point rule integrates the shear energy
of the linear interpolation reduced and avoids shear locking
{cite:p}`bathe2014_FiniteElementProcedures`. The cantilever example declares its element type
and builds one-point cells:

```{literalinclude} ../../examples/cantilever_beam/main.cpp
:language: cpp
:start-after: constexpr double tolerance = 1.0e-3;
:end-before: // Closed-form Timoshenko deflection
```

```{literalinclude} ../../examples/cantilever_beam/main.cpp
:language: cpp
:start-after: // Nodes 0 to n on the x axis
:end-before: domain.build();
:dedent: 4
```

The reference frame comes from the two node positions. In 2D, e₁ = (x₁ − x₀)/L₀ and e₂ is e₁
turned by +90°. In 3D, e₁ is the unit chord, e₂ = (z × e₁)/‖z × e₁‖ with z the global z axis,
and e₃ = e₁ × e₂. When |e₁ · z| > 0.99, a chord within about 8° of z, the global x axis takes
the place of z. The local axes e₂ and e₃ are the section axes y and z, and the element takes no
orientation vector.

### Beam formulations

A beam formulation models `kin::beam::Formulation<P, Dim>`. The element calls
`P::make_axes`, `P::evaluate` (the current frame and the local DOFs), `P::global_force`,
`P::global_tangent` and `P::commit`, and keeps the history `P::State<Dim>` between converged
steps. `P::is_linear` tells the element whether the global tangent needs the local force.

**`kin::beam::SmallRotation`** keeps the reference frame at every state. The local DOFs are
u_loc = T u, with T the block-diagonal rotation of the frame, and the global force and tangent
are Tᵀ f_loc and Tᵀ K_T,loc T. Rigid rotations are not filtered, so the formulation holds for
small rotations. It keeps no history and is the default of `elem::Beam`.

**`kin::beam::Corotational`** splits the motion into the rigid motion of a frame that follows
the chord and a deformation measured in that frame. The local beam stays the linear element on
L₀, evaluated at the deformational quantities (ū, θ̄₁, θ̄₂). With f_l = (N, m̄₁, m̄₂) the
reduced local force and B the variation of (ū, θ̄₁, θ̄₂) with the global DOFs, the global force
is Bᵀ f_l. The tangent is the material part Bᵀ K_l B plus K_σ, the variation of Bᵀ at fixed
f_l. Rigid rotations of any size are filtered exactly. The strains in the corotated frame must
stay small, since the local element is linear.

- In 2D it follows {cite:t}`Crisfield1991_NLFEA_Vol1` (Sec. 7.3). The deformational quantities
  are ū = l − L₀ and θ̄_I = θ_I − α, with l the current chord length and α the rigid rotation
  of the chord. With c, s the direction cosines of the chord, r = (−c, −s, 0, c, s, 0) and
  z = (s, −c, 0, −s, c, 0),

  $$
  f_\mathrm{int} = r N + \left(e_{\theta_1} - \tfrac{z}{l}\right) M_1
  + \left(e_{\theta_2} - \tfrac{z}{l}\right) M_2,
  \qquad
  K_\sigma = \frac{N}{l}\, z z^\mathsf{T} + \frac{M_1 + M_2}{l^2}\left(r z^\mathsf{T} + z r^\mathsf{T}\right),
  $$

  with e_θI the unit vector of the rotational DOF of node I. The angle α is taken on the branch
  closest to the mean nodal rotation (θ₁ + θ₂)/2, so it stays continuous past ±π.
- In 3D it follows the formulation of Battini and Pacoste. The deformational quantities are
  ū = l − L₀ and θ̄_I = log(R_rᵀ R_I R₀), with R_I the rotation of node I, R₀ the reference
  frame and R_r the corotated frame. R_r has r₁ along the current chord,
  r₃ = (r₁ × q)/‖r₁ × q‖ with q = (R₁ + R₂) e₂⁰ / 2, and r₂ = r₃ × r₁. The solver keeps additive
  rotation DOFs θ_I, and within a step R_I = exp(θ_I − θ_c,I) R_c,I, where R_c,I and θ_c,I
  are the rotation and the DOF values at the last commit, kept in `State<3>`. The rotational
  entries of the internal force are spatial nodal moments. The tangent
  K_T = (Bᵀ K_l B + K_σ) D_t maps the spin tangent to the additive DOFs with
  D_t = blkdiag(I, T_s(Δθ₁), I, T_s(Δθ₂)), where T_s is the tangent operator of exp. It is not
  symmetric in general.

The test `kin.beam_corotational` checks the formulation alone. It compares the tangent with
central differences of the force at large rotations, checks zero local DOFs under rigid
motions (a rotation of 1.5π in 2D, a skew rotation beyond π in 3D), a commit that leaves the
force unchanged, and objectivity. The test `elem.big_rotation` rolls a cantilever into a full
circle under an end moment, in 2D and 3D, and compares the tip with the elastica.

### `elem::TimoshenkoBeam`

`fall_n::elem::TimoshenkoBeam<N, Space>` is the N-node isoparametric Timoshenko beam in 3D,
with N ≥ 2 and the section space `mat::Timoshenko3D` by default. The axis is the map of an
N-node Lagrange line cell, so ds/dξ = ‖J(ξ)‖ may vary along the element. The axial strain, the
curvatures and the twist use the full Lagrange basis h_I of order N − 1. The transverse shear
strains are tied at the N − 1 stations ξ_j of the quadrature rule and interpolated with the
Lagrange basis h̄_j of order N − 2 built on them
{cite:p}`bathe2014_FiniteElementProcedures,Hughes2000_FEMlinearStaticDynamic`,

$$
\gamma(\xi) = \sum_j \bar h_j(\xi)\, \gamma(\xi_j),
$$

the one-dimensional counterpart of the MITC shells, which removes shear locking. Since the
element integrates at the same stations, its stiffness equals that of the displacement-based
element integrated with N − 1 points. The rule must have exactly N − 1 points, and it may be
Gauss–Legendre, Gauss–Lobatto or Gauss–Radau. With Lobatto stations a section sits at each end
of the element, which the reinforced-concrete column example uses:

```{literalinclude} ../../examples/rc_column_cyclic/main.cpp
:language: cpp
:start-after: constexpr double nominal_shear
:end-before: using ColumnModel = Model<BeamElement>;
```

The kinematics are small rotations. The frame R is computed once at the element center, the
local DOFs are u_loc = T u and the tangent has no K_σ. For a curved cell the strains are taken
in the single frame of the center, so the split into axial and transverse components is exact
only where the axis is parallel to e₁. The element takes no formulation argument.

## Shell elements

`fall_n::elem::Shell<NNodes, Space, MITCPolicy, KinematicPolicy>` is the flat Mindlin–Reissner
shell with 4, 9 or 16 nodes {cite:p}`zienkiewicz2,Oñate2013_StructuralFEM2`. The aliases
`elem::MITC4`, `elem::MITC9` and `elem::MITC16` name it with the matching MITC policy and the
section space `mat::Shell3D` by default. The element works in a frame R built at the center of
the cell. With g_ξ and g_η the tangents of the cell there, e₁ = g_ξ/‖g_ξ‖,
e₃ = (g_ξ × g_η)/‖g_ξ × g_η‖ and e₂ = e₃ × e₁. The normal follows the orientation of the node
numbering. With the rotations of the director β₁ = θ₂ and β₂ = −θ₁, the eight generalized
strains are

$$
\begin{aligned}
&\text{membrane:} && \varepsilon_{11} = \partial u_1/\partial x_1,\quad
\varepsilon_{22} = \partial u_2/\partial x_2,\quad
\gamma_{12} = \partial u_1/\partial x_2 + \partial u_2/\partial x_1, \\
&\text{bending:} && \kappa_{11} = \partial \beta_1/\partial x_1,\quad
\kappa_{22} = \partial \beta_2/\partial x_2,\quad
\kappa_{12} = \partial \beta_1/\partial x_2 + \partial \beta_2/\partial x_1, \\
&\text{transverse shear:} && \gamma_{13},\ \gamma_{23} \ \text{from the assumed covariant strains,}
\end{aligned}
$$

so membrane and bending are uncoupled. With $J_e = \lVert J_1 \times J_2\rVert$,

$$
f_\mathrm{int} = T^\mathsf{T}\Big(\sum_g w_g J_e\, B_g^\mathsf{T} s_g + f_\mathrm{drill}\Big), \qquad
K_T = T^\mathsf{T}\Big(\sum_g w_g J_e\, B_g^\mathsf{T} D_g B_g + K_\mathrm{drill}\Big) T .
$$

### Assumed transverse shear

Only the transverse shear strains are assumed. The covariant strains e_ξ3 and e_η3 are
evaluated from the displacement interpolation at tying points and interpolated across the
element. The Cartesian strains are [γ₁₃, γ₂₃]ᵀ = j⁻ᵀ [e_ξ3, e_η3]ᵀ, with j the in-plane
Jacobian at the evaluation point {cite:p}`DvorkinBathe1984,bathe2014_FiniteElementProcedures`.

| Policy | Tying points of e_ξ3 (of e_η3 with ξ and η swapped) | Interpolation along / across its direction |
|---|---|---|
| `kin::shell::MITC4Shear` | (0, −1) and (0, +1) | constant / linear |
| `kin::shell::MITC9Shear` | ξ = ±1/√3, η = −1, 0, +1 | linear / quadratic |
| `kin::shell::MITC16Shear` | ξ = −√(3/5), 0, +√(3/5), η at the four points of the 4-point Gauss rule | quadratic / cubic |

The MITC9 and MITC16 schemes follow the elements of Bucalem and Bathe. Each policy header
declares its deviation from the source. The element is flat in the plane of the single frame
R, so the tangents of the cell enter through their projection on e₁ and e₂, where the sources
use the base vectors of a three-dimensional shell. MITC9 and MITC16 take the in-plane strains
from the displacement interpolation, where their sources also assume them.

### Drilling penalty

The drilling rotation θ₃ has no stiffness in the theory. A linear spring on the local θ₃ of
every node removes the zero pivot. Its stiffness is fixed at construction from the elastic
local stiffness of the virgin sections,

$$
k_\mathrm{drill} = \alpha \max_{i \in \{\theta_1, \theta_2\}} \lvert K_{\mathrm{loc},ii} \rvert,
\qquad \alpha = 10^{-3},
$$

where α is a constant of the element class, not an option. The same constant spring enters K,
K_T and the internal force, f(θ₃,I) = k_drill θ₃,I. The maximum runs over the diagonal entries
of the in-plane rotations θ₁ and θ₂ of every node, which are in [F·L] like the spring, so
k_drill scales with the units like a rotational stiffness. The spring acts on
the component of the nodal rotation about the shell normal, so at a node shared with a beam it
adds a small rotational restraint about that normal.

### Shell formulations

A shell formulation models `kin::shell::Formulation<P, NumDofs>`. The element calls
`P::make_axes` and, according to `P::is_linear`, either extracts the local DOFs u_loc = T u in
the reference frame or rebuilds the frame and removes the rigid motion.
`kin::shell::SmallRotation` keeps the frame at the reference configuration, with no removal of
rigid motion and no K_σ. It holds for small displacements and rotations and is the default.

`kin::shell::Corotational` is not available. Its tension stiffness is a tension-only heuristic
whose units do not match the rest of the element tangent. A `static_assert` of `elem::Shell`
rejects it with a message that names the limitation (compile check
`kin.rejects_shell_corotational`), and {doc}`limitations` lists it.

The test `elem.plate` compares the center deflection of a simply supported square plate meshed
with each MITC shell against the Navier series and checks that thin plates do not lock. The
test `elem.patch` runs the membrane and bending patch tests of the three shells.

## Mass

Every element assembles a translational mass from its density ρ, a mass per unit volume in the
consistent units of the model ({doc}`../reference/units`). `fall_n::elem::Lumping` names the
form of the matrix {cite:p}`Hughes2000_FEMlinearStaticDynamic`.

| `elem::Lumping` | Matrix | Output label |
|---|---|---|
| `consistent` | M_e = ∫ ρ Nᵀ N dV with the interpolation N of the element | `consistent` |
| `row_sum` | diagonal, M_ii = Σ_j M_ij of the consistent mass | `row_sum_lumped` |
| `nodal` | the total mass split among the nodes with positive weights, on the translations | `positive_nodal_lumped` |

`Model::set_lumping` sets the form on every element. `elem::TimoshenkoBeam` has the three. Its
nodal weights are those of the trapezoidal rule on equally spaced nodes, 1/2 and 1/2 for two
nodes, and h/4 at the ends and h/2 inside with h = 2/(N − 1) for more. The other elements of the
library have the consistent mass and one diagonal mass, which `row_sum` and `nodal` both give. An
element of a program may have the consistent mass alone. It keeps it, and the model logs a warning
with the number of such elements, because the matrix is then diagonal in a part of the unknowns
only.

| Element | Consistent mass of `add_mass` | Lumped mass of a node |
|---|---|---|
| `elem::Continuum` | M = ρ Σ_g w_g J_e Nᵀ N | the row sum, or the scaled diagonal where a row sum is not positive, as at the corners of a serendipity cell |
| `xfem::Continuum` | the same with the scaled weights of cut cells, and the enriched interpolation N_I (H_p(x) − H_p(x_I)) for the enriched DOFs | that of `elem::Continuum` for the displacement, and m/n for an enriched DOF, with m the mass of a cut cell and n its enriched nodes |
| `elem::Truss` | M_IJ = ρ A Σ_g w_g ‖J(ξ_g)‖ N_I N_J I | the row sum, or the scaled diagonal |
| `elem::Beam` | Tᵀ (Σ_g ρ A w_g det J_g N_gᵀ N_g) T, with A from the first section | ρ A L₀/2 |
| `elem::TimoshenkoBeam` | the same on its N − 1 stations | the row sum or the nodal share |
| `elem::Shell` | the same with the thickness t of the first section | ρ t ∫ N_a dA, or the scaled diagonal |

In the matrix of `add_mass` the rotational DOFs of beams and shells carry no inertia. The diagonal
mass of an explicit analysis (`add_lumped_mass`) divides by every entry, so it gives the rotations
the rotary inertia of the section: ρ I L_a for a beam, with L_a the length of the node, and
m_a t²/12 for a shell. A section of fibers takes the moments of area of its fibers.

`Model::set_rotary_inertia(elem::RotaryInertia::scaled)` raises the squared radius of gyration of
the bending rotations to h²/8 where it is smaller, with h the size of the element
{cite:p}`Hughes1978_ReducedSelectivePlates`. The stable step
of an explicit analysis then does not fall with the thickness. On a simply supported plate of
16 × 16 MITC4 shells with h = 10 t the step grows from 0.11 h/c to 1.31 h/c, with c the speed of a
membrane wave, and the first frequency falls by 0.5 %. In a slender beam the axial wave then sets
the step. The default is the inertia of the section (`physical`).

For the enriched DOFs of a crack, m/n is the share that keeps the kinetic energy of a velocity
equal to the step {cite:p}`Menouillard2006_ExplicitXFEM`. It leaves out the coupling with the
displacement, so the inertia of a part that a crack separates is off by a fraction of the mass of
the cut cells, a quarter of it too much when the crack cuts them in half. The error vanishes with
the size of the cells. The option `enriched_mass` of `xfem::ContinuumOptions` chooses
`EnrichedMass::kinetic_energy` in its place, the share that keeps the kinetic energy of the shifted
functions of the element. It has a smaller error, a twelfth of the mass of the cells in that case,
and a shorter stable step. On a cubic cell cut by 399 random planes the step stays above 0.61 of
that of the whole cell with m/n, and above 0.29 with the other.

Two rules of the literature are not in the library. Scheidt, Crété and Longère lump the same
shifted basis with a factor k on the enriched mass, written for a step of ±1/2
{cite:p}`Scheidt2026_ShiftedBasisLumping`. In their terms m/n is k = 1/4, and the other share is
k = 1/12 when the crack cuts the cell in half. They also divide the mass of the displacements by the
volume on each side of the crack. A mass with one 2 × 2 block per node keeps the kinetic energy of
both parts, and a linear simplex keeps the stable step that it had without the crack
{cite:p}`Menouillard2008_MassLumpingXFEM`. It is not a diagonal, which is what
`add_lumped_mass` gives.

The consistent masses of `elem::Beam`
and `elem::Truss` use the rule of the cell when it has as many points as N_I N_J needs on a
straight element (two for the beam, the number of nodes for the bar), and the Gauss–Legendre
rule with that many points otherwise, so a reduced stiffness rule still gives a full-rank mass.

## Which formulation each element accepts

| Element | Concept | Formulations | Default |
|---|---|---|---|
| `elem::Continuum` | `kin::Formulation` | `kin::SmallStrain`, `kin::TotalLagrangian`, `kin::UpdatedLagrangian`, `kin::Corotational` (warns) | `kin::SmallStrain` |
| `xfem::Continuum` | `xfem::Formulation` | the same four | `kin::SmallStrain` |
| `elem::Beam` | `kin::beam::Formulation` | `kin::beam::SmallRotation`, `kin::beam::Corotational` | `kin::beam::SmallRotation` |
| `elem::Shell` | `kin::shell::Formulation` | `kin::shell::SmallRotation` | `kin::shell::SmallRotation` |
| `elem::Truss` | `kin::truss::Formulation` | `kin::truss::SmallStrain`, `kin::truss::Corotational`, `kin::truss::TotalLagrangian`, `kin::truss::Logarithmic`, `kin::truss::UpdatedLagrangian` | `kin::truss::SmallStrain` |
| `elem::TimoshenkoBeam` | none | small strain and small rotations, fixed | |

A formulation of another family lacks the members that the element calls, so the pair fails to
compile. The compile checks of the label `compile` pin each rejection: a shell formulation in a
continuum element (`kin.rejects_continuum_shell_kin`), a continuum formulation or a foreign
type in a beam (`kin.rejects_beam_continuum_kin`, `kin.rejects_beam_not_kin`), a beam
formulation or a foreign type in a shell (`kin.rejects_shell_beam_kin`,
`kin.rejects_shell_not_kin`), a beam formulation in the XFEM solid (`kin.rejects_xfem_beam_kin`)
and the warning of the corotational continuum (`kin.rejects_corotational_warns`).
{doc}`../reference/tests` lists every check.

## Frame models

`fall_n::elem::FrameBuilder` makes the elements of a structural model from the physical groups
of a `Domain<3>`. Each group name is registered with a frame material (`set_frame_material`)
or a shell material (`set_shell_material`), and `build_elements` makes one element per cell, in
cell order, each wrapped in a `fall_n::Element<3>`. A group registered in both maps gets
a frame element, and a cell whose group has no material throws a `fall_n::Error` of kind
`input`. The template arguments default to these types.

| Template argument | Default |
|---|---|
| frame element | `elem::Beam<mat::Timoshenko3D, 3, kin::beam::Corotational>`, the two-node corotational beam |
| shell element | `elem::MITC4<mat::Shell3D>`, with small rotations |
| frame space | `mat::Timoshenko3D` |
| shell space | `mat::Shell3D` |

The resulting container is the one that `fall_n::FrameModel<3>` takes. The frame element uses the
rule of its cell, so the line cells of the domain decide how `elem::Beam` integrates its shear.
