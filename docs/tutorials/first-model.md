# First model: an elastic block

This tutorial walks through `examples/cube_linear/main.cpp`, the smallest complete linear analysis
of fall_n. The program builds a block of hexahedral cells in code, gives it an isotropic linear
elastic material, holds it on three planes of symmetry, pulls one face with a uniform traction,
solves $K u = f$ once and compares every nodal displacement with the exact solution. The later
tutorials reuse each of these steps.

The program works in m, MN and MPa (MN/m²). fall_n has no unit system of its own, so a program keeps
its inputs consistent ({doc}`../reference/units`).

## The problem

The block occupies $[0, W] \times [0, H] \times [0, L]$ with $W = H = L = 1$ m. Its material has
$E = 200\,000$ MPa and $\nu = 0.3$. A uniform traction $\bar{\mathbf t} = \sigma\,\mathbf e_z$ with
$\sigma = 100$ MPa acts on the face $z = L$. The faces $x = 0$, $y = 0$ and $z = 0$ are planes of
symmetry. Each one holds the displacement normal to it at zero and lets the block contract freely
across it.

The exact solution is a uniform uniaxial stress $\sigma_{zz} = \sigma$, with the displacement field

$$
u_x = -\frac{\nu\,\sigma\,x}{E}, \qquad u_y = -\frac{\nu\,\sigma\,y}{E}, \qquad
u_z = \frac{\sigma\,z}{E}.
$$

At the corner $(W, H, L)$ it gives $u_z = \sigma L / E = 5.0 \times 10^{-4}$ m and
$u_x = u_y = -\nu \sigma W / E = -1.5 \times 10^{-4}$ m. The field is linear in $x$, $y$ and $z$,
and the trilinear Hex8 cells contain every linear field, so the computed displacements differ from
the exact ones only by round-off.

## Headers and constants

```{literalinclude} ../../examples/cube_linear/main.cpp
:language: cpp
:start-after: 'Units: m, MN, MPa (MN/m²).'
:end-before: 'namespace {'
```

Every header of the library lives under `include/fall_n/`. The root headers hold the most used types
(`fall_n::Model`, `fall_n::Material`, `fall_n::LinearAnalysis`), and each namespace has a directory
of its own, here `mesh`, `mat`, `bc`, `io` and `petsc`. The umbrella header `fall_n/fall_n.hh`
includes them all. {doc}`The architecture page <../explanation/architecture>` describes the
namespaces and their layers.

```{literalinclude} ../../examples/cube_linear/main.cpp
:language: cpp
:start-after: 'namespace {'
:end-before: 'int run()'
```

The constants carry their units in comments. `exact_displacement` is the reference field above, and
`tolerance` bounds the error of the check at the end.

## The PETSc session

```{literalinclude} ../../examples/cube_linear/main.cpp
:language: cpp
:start-after: '} // namespace'
```

fall_n assembles and solves with PETSc, which must be initialized before the first PETSc object
exists and finalized after the last one is gone. `fall_n::petsc::Session` does both. Its constructor
calls `PetscInitialize` and its destructor `PetscFinalize`. The default constructor starts PETSc
without command-line arguments, so the options database holds only what the program sets. A program
that takes PETSc options from its command line, such as `-ksp_type` or `-snes_monitor`, builds the
session from `argc` and `argv` instead ({doc}`../reference/api/petsc`).

The domain, the model and the analysis own PETSc handles, and their destructors call PETSc. They
live in `run()`, which returns before `main` does, so they are gone before the session finalizes
PETSc. Every exception that the library throws is a `fall_n::Error`, derived from
`std::runtime_error`, and its message starts with the name of the function that threw. `main`
catches it as a `std::exception`, prints the message and returns 1.

## The mesh

```{literalinclude} ../../examples/cube_linear/main.cpp
:language: cpp
:start-after: '// [readme-begin]'
:end-before: '// Isotropic linear elastic material.'
:dedent: 4
```

`fall_n::mesh::make_box` builds a structured mesh of hexahedra from a `fall_n::mesh::BoxSpec` and
returns two objects. The `fall_n::Domain<3>` holds the nodes and the cells, and the
`fall_n::mesh::BoxGrid` indexes them by grid position. The specification gives the extents along the
local axes (`width` along x, `height` along y, `length` along z) and the number of cells along each.
The cell kind defaults to `fall_n::mesh::Hex::hex8`, the trilinear cell
`fall_n::mesh::Lagrange<3, 2, 2, 2>` with a 2 × 2 × 2 Gauss–Legendre rule. The section of the box is
centered on its local origin and the length runs from $z = 0$, so the origin $(W/2, H/2, 0)$ puts
the corner of the block at the global origin.

`make_box` ends with `Domain::build`, which binds every cell to its nodes, places the integration
points and assembles the PETSc DMPlex of the mesh. That is why the session must run first. A domain
built node by node, as in {doc}`the frame tutorial <frame>`, needs the same call before a model uses
it ({doc}`../reference/api/mesh`).

## The material

```{literalinclude} ../../examples/cube_linear/main.cpp
:language: cpp
:start-after: '.origin = {W / 2, H / 2, 0.0}});'
:end-before: '// One small-strain continuum element per cell'
:dedent: 4
```

A constitutive law describes the physics, here `fall_n::mat::LinearElastic3D` with $E$ and $\nu$,
which gives $\boldsymbol\sigma = \mathbf D\,\boldsymbol\varepsilon$ with the isotropic tangent
$\mathbf D$. `fall_n::Material` is the handle that the elements hold. It owns one instance of the
law, which keeps the state of the point, together with a stress update. Built from a law alone, it
deduces its constitutive space from the law, so `material` is a `Material<fall_n::mat::Solid3D>`. It
also picks the update from the tier of the law, `fall_n::mat::InelasticUpdate` for a law with
internal variables and `fall_n::mat::ElasticUpdate` for any other law. `LinearElastic3D` has no
internal variables, so the update is the elastic one.

A copy of a `Material` is deep, so two copies never share state.
{doc}`The material-point tutorial <material-point>` drives such handles without any element, and
{doc}`the page on state <../explanation/state>` describes the state that they keep and how it is
committed ({doc}`../reference/api/mat`).

## The model

```{literalinclude} ../../examples/cube_linear/main.cpp
:language: cpp
:start-after: 'fall_n::Material material{fall_n::mat::LinearElastic3D{E, nu}};'
:end-before: '// Symmetry planes'
:dedent: 4
```

`fall_n::Model` holds the elements on the domain, their constraints and loads, and the PETSc
section, vectors and matrix that the analyses solve with. Built from a domain and a material of a
continuum space, it deduces its element type, the small-strain continuum element
`fall_n::elem::Continuum<mat::Solid3D, kin::SmallStrain>`. The constructor makes one element per
cell, each with its own copy of the material, has the elements declare the degrees of freedom of
their nodes (three translations here) and lays them out on the DMPlex of the domain. The domain must
be built at this point. The model keeps a pointer to it, so the domain must outlive the model. A
model of beams or shells names its element type, as {doc}`the frame tutorial <frame>` shows
({doc}`../explanation/elements`, {doc}`../reference/api/fall_n`).

## Constraints, setup and load

```{literalinclude} ../../examples/cube_linear/main.cpp
:language: cpp
:start-after: 'fall_n::Model model{domain, material};'
:end-before: '// Assembles K u = f'
:dedent: 4
```

`Model::prescribe(where, dof)` constrains one degree of freedom of every node that the predicate
`where` accepts, to the value 0 by default. `fall_n::bc::OnPlane{axis, at}` accepts the nodes whose
coordinate along `axis` (0 for x, 1 for y, 2 for z) lies within $10^{-6}$ of `at`, an absolute
tolerance in the length unit of the model ({doc}`../reference/api/bc`). The three calls hold $u_x$
on $x = 0$, $u_y$ on $y = 0$ and $u_z$ on $z = 0$, the symmetry condition of each plane.
`Model::fix(where)` would hold every degree of freedom of the selected nodes instead.

`Model::setup()` completes the model. It adds the constraints to the PETSc section, creates the
vectors and the matrix and writes the prescribed values. It runs once, and a later call does
nothing. After it the set of constrained degrees of freedom is final. `fix` and `prescribe` may then
change only the values, and a call that would constrain another degree of freedom throws a
`fall_n::Error`. Constraints therefore come before `setup()`. A nodal load (`Model::add_load`) or a
surface traction may come before or after it, since `setup()` adds the loads that waited for it in
the order of the calls. The analyses call `setup()` themselves when the program has not.

The traction needs a group of boundary faces. `Domain::add_plane_faces("loaded", 2, L)` adds to the
group `loaded` every face of a cell whose nodes all lie on the plane $z = L$.
`Model::apply_surface_traction` integrates the traction over the faces of the group into consistent
nodal forces,

$$
f_a = \int_\Gamma N_a\,\bar{\mathbf t}\,\mathrm dA ,
$$

with the quadrature rule of each face, and adds them to the load vector of the model. Here the
traction comes after `setup()`, so the forces enter the vector at once.

## The solve

```{literalinclude} ../../examples/cube_linear/main.cpp
:language: cpp
:start-after: 'model.apply_surface_traction("loaded", 0.0, 0.0, sigma);'
:end-before: '// [readme-end]'
:dedent: 4
```

`fall_n::LinearAnalysis` assembles the stiffness $K$ and the load vector on the free degrees of
freedom and solves the system with a PETSc KSP. The PETSc section leaves the constrained degrees of
freedom out of the global vectors. With $u_f$ the free values and $u_c$ the prescribed ones, the
analysis solves

$$
K_{ff}\,u_f = f_f - K_{fc}\,u_c ,
$$

and here every prescribed value is zero. The KSP starts as a direct LU factorization. Options of the
PETSc options database (`-ksp_type`, `-pc_type`) replace it ({doc}`../guides/solver-options`).
`solve()` returns false when the KSP reports divergence. On convergence it copies the solution into
the displacement of the model and recomputes the strains of the material points. It commits no
material state ({doc}`../explanation/solvers`).

## Reading the result

```{literalinclude} ../../examples/cube_linear/main.cpp
:language: cpp
:start-after: '// [readme-end]'
:end-before: '// Displacement of the corner (W, H, L)'
:dedent: 4
```

`fall_n::io::translation(model, id)` returns the translation $(u_x, u_y, u_z)$ of a node in the
current displacement of the model. The first loop compares it with the exact field at every node and
keeps the largest difference over all nodes and components.
`BoxGrid::face_nodes(fall_n::mesh::BoxFace::z_max)` gives the ids of the nodes on the face $z = L$,
and the second loop writes their computed and exact displacements to `cube_linear.csv`
({doc}`../guides/results`, {doc}`../reference/api/io`).

## The check

```{literalinclude} ../../examples/cube_linear/main.cpp
:language: cpp
:start-after: '// Displacement of the corner (W, H, L)'
:end-before: 'return passed ? 0 : 1;'
:dedent: 4
```

`BoxGrid::node_id(ix, iy, iz)` gives the id of the node at a grid position, with x running fastest,
so the last index along each axis is the corner $(W, H, L)$. The check divides the largest nodal
error by the elongation $\sigma L / E$ of the block and passes when the ratio is at most
`tolerance`, $10^{-8}$. The README of the example reports a ratio of about $3 \times 10^{-15}$.
`run()` returns 0 when the check passes and 1 otherwise, and `main` returns that value.

## Build and run

The examples build when the CMake option `FALL_N_BUILD_EXAMPLES` is on, its default in a top-level
build. {doc}`The installation guide <../guides/install>` lists the toolchain. From the root of the
repository:

```bash
cmake --preset release -DFALL_N_BUILD_EXAMPLES=ON
cmake --build --preset release --target fall_n_example_cube_linear
ctest --test-dir build-release -R "^example.cube_linear$" --output-on-failure
```

CTest runs the program under the name `example.cube_linear` in `build-release/examples`, where it
writes `cube_linear.csv`. The executable `build-release/fall_n_example_cube_linear` also runs on its
own and writes the file to its working directory. The program prints the size of the mesh, the
elongation $u_z(W, H, L)$ and the contraction $u_x(W, H, L)$ next to their exact values, the ratio
of the check with its tolerance, the number of rows of the CSV file, and `PASSED` or `FAILED`.

`cube_linear.csv` has one row per node of the loaded face $z = L$, 25 rows for 4 × 4 cells.

| Column | Meaning | Unit |
|---|---|---|
| `node` | node id | - |
| `x`, `y`, `z` | node coordinates | m |
| `ux`, `uy`, `uz` | computed displacement | m |
| `ux_exact`, `uy_exact`, `uz_exact` | exact displacement | m |

:::{dropdown} Full listing of `examples/cube_linear/main.cpp`
```{literalinclude} ../../examples/cube_linear/main.cpp
:language: cpp
```
:::

{doc}`The frame tutorial <frame>` builds a mesh node by node and solves a cantilever of beam
elements with the same steps.
