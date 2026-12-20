# A frame: the Timoshenko cantilever

This tutorial walks through `examples/cantilever_beam/main.cpp`. The program builds a frame mesh
node by node, makes a model of two-node Timoshenko beam elements with an elastic section law, solves
it once under a tip load and checks the tip deflection against the closed form of Timoshenko beam
theory. It follows the steps of {doc}`the first tutorial <first-model>` and adds what a frame model
needs, a mesh of line cells, a section law and a model that names its element type.

The program works in m, MN and MPa.

## The problem

A prismatic cantilever lies on the $x$ axis, is clamped at $x = 0$ and carries a transverse load $P$
in $+z$ at its free end $x = L$.

| Quantity | Value |
|---|---|
| Span $L$ | 3.0 m along $x$, clamped at $x = 0$ |
| Section | solid rectangle, 0.30 m wide (along $y$) and 0.50 m deep (along $z$) |
| $E$, $\nu$ | 30 000 MPa and 0.2, so $G = E / (2 (1 + \nu)) = 12\,500$ MPa |
| Shear correction factor $k$ | 5/6 (the constant `kappa` of the program) |
| Tip load $P$ | 0.1 MN in $+z$, which bends the beam about its strong axis $y$ |
| Mesh | 20 elements of length $h = 0.15$ m |

Timoshenko beam theory adds the shear deformation of the section to the bending deflection
{cite:p}`Timoshenko1921`. With $I_y = \int z^2\,\mathrm dA$ and $A$ the area of the section,

$$
w(x) = \frac{P x^2 (3L - x)}{6 E I_y} + \frac{P x}{k G A}, \qquad
\delta = w(L) = \frac{P L^3}{3 E I_y} + \frac{P L}{k G A}.
$$

For this beam $\delta = 9.600 \times 10^{-3}$ m of bending plus $0.192 \times 10^{-3}$ m of shear,
$9.792 \times 10^{-3}$ m in all.

The element of the model integrates its single section at mid-length. Under a tip shear its nodal
deflections then fall short of $w(x)$ by $P x h^2 / (12 E I_y)$. At the tip this is $1/(4 n^2)$ of
the bending part for $n$ elements, so the 20 elements give $9.786 \times 10^{-3}$ m, a relative
error of $6.1 \times 10^{-4}$. The check allows $10^{-3}$.

## Headers and constants

```{literalinclude} ../../examples/cantilever_beam/main.cpp
:language: cpp
:start-after: 'Units: m, MN, MPa.'
:end-before: 'namespace {'
```

`using namespace fall_n;` is the one `using` directive that the naming norm allows, and only in a
`.cpp` file ({doc}`../dev/style`). The program then writes `Domain`, `Model` and `Material` without
the prefix, and the namespaces of the library as `mesh::`, `gauss::`, `mat::`, `elem::`, `bc::` and
`io::`.

```{literalinclude} ../../examples/cantilever_beam/main.cpp
:language: cpp
:start-after: 'namespace {'
:end-before: '// Two-node beam with small rotations;'
```

The section is a solid rectangle with its width along $y$ and its depth along $z$. `Iy` integrates
$z^2$ over the section and `Iz` integrates $y^2$, so a load along $z$ bends the beam about $y$ with
the stiffness $E I_y$. The torsion constant `J` is an approximation, and torsion does not enter the
result.

## The element type

```{literalinclude} ../../examples/cantilever_beam/main.cpp
:language: cpp
:start-after: 'constexpr double tolerance = 1.0e-3;'
:end-before: '// Builds and solves the model, writes the CSV'
```

`fall_n::elem::Beam<mat::Timoshenko3D, 3>` is the two-node Timoshenko beam element of the frame
models, in three dimensions. Its first argument is the constitutive space of its sections,
`fall_n::mat::Timoshenko3D`, with six generalized strains. Its kinematic formulation defaults to
`fall_n::kin::beam::SmallRotation`, which rotates the global degrees of freedom into the fixed frame
of the element. Each node has six degrees of freedom,
$(u_x, u_y, u_z, \theta_x, \theta_y, \theta_z)$. With $(\cdot)' = \mathrm d(\cdot)/\mathrm ds$ along
the axis and $(u, v, w)$ the local translations, the generalized strains of a section are

$$
\varepsilon = u', \quad \kappa_y = \theta_y', \quad \kappa_z = \theta_z', \quad
\gamma_y = v' - \theta_z, \quad \gamma_z = w' + \theta_y, \quad \theta_x' .
$$

The element integrates with the quadrature rule of its cell. A one-point rule integrates the shear
energy of the linear interpolation reduced, which keeps slender elements free of shear locking
({doc}`../explanation/elements`, {doc}`../reference/api/elem`). `reference_deflection` is the closed
form $w(x)$ above.

## The PETSc session

```{literalinclude} ../../examples/cantilever_beam/main.cpp
:language: cpp
:start-after: '} // namespace'
```

As in {doc}`the first tutorial <first-model>`, `fall_n::petsc::Session` starts PETSc and finalizes
it when `main` returns. Every PETSc object of the model lives in `run()`, so it is gone before the
session ends.

## Nodes and cells

```{literalinclude} ../../examples/cantilever_beam/main.cpp
:language: cpp
:start-after: '// Nodes 0 to n on the x axis: node 0 at the clamp, node n at the tip.'
:end-before: '// The same linear elastic section at every integration point.'
:dedent: 4
```

The program builds the `fall_n::Domain<3>` node by node. `Domain::add_node(id, x, y, z)` adds a node
with a user id and its coordinates. The cells refer to nodes by these ids, which need not be
contiguous. `Domain::add_cell<CellType>(rule, id, nodes)` adds a cell of the given type with a
quadrature rule and the ids of its nodes in the reference order of the cell.
`fall_n::mesh::Lagrange<3, 2>` is a two-node line in three-dimensional space, and
`fall_n::gauss::Legendre<1>` is the Gauss–Legendre rule with one point, at mid-length. The rule
belongs to the cell, so each cell may carry its own.

`Domain::build()` runs once, after the last node and the last cell. It binds every cell to its
nodes, places the integration points and assembles the PETSc DMPlex. A model accepts only a built
domain ({doc}`../reference/api/fall_n`, {doc}`../reference/api/mesh`,
{doc}`../reference/api/gauss`).

## The section law

```{literalinclude} ../../examples/cantilever_beam/main.cpp
:language: cpp
:start-after: 'domain.build();'
:end-before: '// One element per cell. A beam model names its element type'
:dedent: 4
```

`fall_n::mat::ElasticSection3D` is the elastic section law of a Timoshenko beam, built from
`fall_n::mat::Section3DParameters` (the moduli $E$ and $G$, the area, the two second moments of
area, the torsion constant and the two shear correction factors). It relates the generalized strains
to the resultants with a diagonal tangent,

$$
\mathbf D = \operatorname{diag}(EA,\; EI_y,\; EI_z,\; k_y GA,\; k_z GA,\; GJ),
$$

in the order $(\varepsilon, \kappa_y, \kappa_z, \gamma_y, \gamma_z, \theta_x')$ and
$(N, M_y, M_z, V_y, V_z, T)$. As in {doc}`the first tutorial <first-model>`, `Material` deduces its
space from the law, here `mat::Timoshenko3D`, and takes the elastic update because the law has no
internal variables.

## The model

```{literalinclude} ../../examples/cantilever_beam/main.cpp
:language: cpp
:start-after: '{.E = E, .G = G, .A = A, .Iy = Iy, .Iz = Iz, .J = J, .ky = kappa, .kz = kappa}}};'
:end-before: '// One assembly and one direct LU solve'
:dedent: 4
```

A model deduces its element type from the material only for continuum spaces. A beam space is not
one, so the program names the element type, `fall_n::Model<BeamElement>`. The constructor makes one
beam per cell, and each beam copies the section material into each of its integration points. The
model takes its six degrees of freedom per node from the element.

`Model::fix(where)` holds every degree of freedom of every node that the predicate accepts, here the
three translations and the three rotations of the node at $x = 0$. `setup()` follows the
constraints. `Model::add_load(node, ...)` takes one component per degree of freedom of the node, in
their order, forces in MN at the translations and moments in MN·m at the rotations. A count that
differs from the degrees of freedom of the node throws a `fall_n::Error`.

## The solve

```{literalinclude} ../../examples/cantilever_beam/main.cpp
:language: cpp
:start-after: 'model.add_load(num_elements, 0.0, 0.0, P, 0.0, 0.0, 0.0);'
:end-before: '// Deflection u_z along the axis'
:dedent: 4
```

`fall_n::LinearAnalysis` assembles $K$ once and solves $K u = f$ with a direct LU factorization, as
in {doc}`the first tutorial <first-model>`. The same analysis serves continuum and frame models,
since its template argument deduces from the model ({doc}`../explanation/solvers`).

## Results and check

```{literalinclude} ../../examples/cantilever_beam/main.cpp
:language: cpp
:start-after: '// Deflection u_z along the axis, next to the closed form, at every node.'
:end-before: 'return passed;'
:dedent: 4
```

`fall_n::io::translation(model, i)` returns the translations of node `i`, and component 2 is the
deflection $u_z$. The program writes it for every node next to $w(x)$, then computes the relative
error of the tip deflection, $|u_z(L) - \delta| / \delta$, and passes when it is at most
`tolerance`, $10^{-3}$. `run()` returns whether the check passed, and `main` turns that into the
exit code 0 or 1.

## Build and run

From the root of the repository, with the toolchain of
{doc}`the installation guide <../guides/install>`:

```bash
cmake --preset release -DFALL_N_BUILD_EXAMPLES=ON
cmake --build --preset release --target fall_n_example_cantilever_beam
ctest --test-dir build-release -R "^example.cantilever_beam$" --output-on-failure
```

CTest runs the program under the name `example.cantilever_beam` in `build-release/examples`, where
it writes `cantilever_beam.csv`. The executable `build-release/fall_n_example_cantilever_beam` also
runs on its own and writes the file to its working directory. The README of the example gives this
output:

```text
cantilever_beam: 20 two-node Timoshenko elements, L = 3 m, P = 0.1 MN
  tip deflection   9.786000e-03 m
  reference        9.792000e-03 m  (bending 9.600000e-03 m, shear 1.920000e-04 m)
  relative error   6.127e-04  (tolerance 1.0e-03)
  deflection along the axis in cantilever_beam.csv
  PASSED
```

`cantilever_beam.csv` has one row per node, from the clamp to the tip (21 rows).

| Column | Meaning | Unit |
|---|---|---|
| `x_m` | position of the node on the axis, 0 at the clamp | m |
| `w_m` | computed deflection $u_z$ of the node | m |
| `w_reference_m` | closed-form deflection $w(x)$ | m |

:::{dropdown} Full listing of `examples/cantilever_beam/main.cpp`
```{literalinclude} ../../examples/cantilever_beam/main.cpp
:language: cpp
```
:::

{doc}`The material-point tutorial <material-point>` looks inside a material handle, and
{doc}`the fiber-section tutorial <fiber-section>` replaces the elastic section with a fiber section
of reinforced concrete.
