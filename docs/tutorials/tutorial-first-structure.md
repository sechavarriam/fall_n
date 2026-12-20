# Tutorial 1 — Building a structure by hand

::: note
This tutorial mirrors compiled, in-tree tests you can read alongside. The hex model reproduces `create_unit_cube()` from `tests/test_snes_hyperelastic.cpp` together with the `LinearAnalysis` usage of Test 10 in `tests/test_benchmark.cpp`. The beam alternative reproduces Test 4 of `tests/test_timoshenko_cantilever_benchmark.cpp`. Every call shown here is taken from that code, with variables renamed for clarity.
:::

In this tutorial you build a complete finite-element model without any mesh file and without any builder class. You place every node yourself, create one hexahedral element by hand, choose its quadrature explicitly, wrap it in a `Model`, clamp one face, pull on the opposite face, solve, and read the displacements back out of PETSc.

The structure is deliberately tiny — a single 8-node hexahedron, a unit cube clamped at $x=0$ and loaded axially at $x=1$, a one-element cantilever block. Its value is that nothing is hidden. Once you can assemble this by hand you know exactly what `GmshDomainBuilder` and the other builders do for you on real meshes, and you know which pieces of the pipeline are interchangeable.

You will learn

- the geometry-first `Domain<dim>` workflow (`add_node`, `make_element`, `assemble_sieve`),
- how an element geometry and a quadrature rule are combined at creation time,
- how `Model<MaterialPolicy, KinematicPolicy, ndofs>` wires materials, DOFs and PETSc together,
- the boundary-condition and load API, and the order in which it must be called,
- how to run `fall_n::LinearAnalysis` (and, as a variation, a single `NonlinearAnalysis` Newton solve),
- how the same `Domain`/`Model`/analysis machinery drives a completely different element family (Timoshenko beams).

**Units.** The library is unit-agnostic — you are responsible for feeding it a consistent unit system. Throughout the continuum example we use the test suite's numbers and read them as GN, m and GPa. Then $E = 200$ means 200 GPa (structural steel), the cube is 1 m on each side, and the total load $F = 0.02$ means 20 MN.

## Step 0 — Program skeleton

Everything runs inside a PETSc session. The tests set a direct LU solver through the options database so results are deterministic and independent of iterative tolerances — a good habit for small problems.

```cpp
#include <array>
#include <iostream>

#include <petsc.h>

#include "header_files.hh"   // umbrella: Domain, Model, materials, analyses

int main(int argc, char** argv) {
    PetscInitialize(&argc, &argv, nullptr, nullptr);

    // Deterministic direct solve (KSP options are read by LinearAnalysis)
    PetscOptionsSetValue(nullptr, "-ksp_type", "preonly");
    PetscOptionsSetValue(nullptr, "-pc_type",  "lu");

    {
        // ... the model lives in this scope (Steps 1-6) ...
    }

    PetscFinalize();
    return 0;
}
```

::: warning
The inner brace scope is not decorative. `Domain`, `Model` and the analysis classes own PETSc handles through RAII wrappers (`petsc::OwnedVec`, `petsc::OwnedMat`, …). Their destructors call PETSc destroy functions, so they must run **before** `PetscFinalize()`. Every in-tree test uses this same scoping pattern.
:::

Link the `fall_n::fall_n` CMake target, which puts `include/` on the include path and links MPI, PETSc, Eigen and VTK, and include the headers of the namespaces the program uses. The programs in `examples/` show the includes of complete programs.

## Step 1 — A Domain and its nodes

`Domain<3>` is the geometry owner. Nodes are added one by one with an integer tag and coordinates — one `double` per spatial dimension, enforced at compile time by a variadic `requires` clause.

```cpp
Domain<3> domain;

domain.preallocate_node_capacity(8);      // reserve; avoids reallocation
domain.add_node(0, 0.0, 0.0, 0.0);        //  x=0 face
domain.add_node(1, 1.0, 0.0, 0.0);        //  x=1 face
domain.add_node(2, 0.0, 1.0, 0.0);
domain.add_node(3, 1.0, 1.0, 0.0);
domain.add_node(4, 0.0, 0.0, 1.0);
domain.add_node(5, 1.0, 0.0, 1.0);
domain.add_node(6, 0.0, 1.0, 1.0);
domain.add_node(7, 1.0, 1.0, 1.0);
```

Internally `add_node` stores a purely geometric `geometry::Vertex<3>`. The analysis-layer `Node<3>` objects — the ones that later carry DOF indices — are materialized lazily as a cache derived from the vertices. This split lets geometric operations (Jacobians, face detection) run without ever touching analysis state, and you can see it tested directly in `tests/test_domain_vertex.cpp`.

The tags you pass become the global node IDs used in element connectivity. They are yours to choose — the domain stores vertices in insertion order and builds an $O(1)$ id-to-pointer table on demand.

## Step 2 — One hex element, with an explicit quadrature

An element is created from three ingredients — a **geometry type**, an **integration strategy**, and a **connectivity list**.

```cpp
std::array<PetscInt, 8> connectivity{0, 1, 2, 3, 4, 5, 6, 7};

domain.make_element<LagrangeElement<3, 2, 2, 2>>(
    GaussLegendreCellIntegrator<2, 2, 2>{},   // 2x2x2 = 8 Gauss points
    0,                                        // element tag
    connectivity.data());
```

Unpacking the template arguments,

- `LagrangeElement<3, 2, 2, 2>` is a tensor-product Lagrangian cell embedded in 3D space with 2 nodes per axis — the trilinear hex8. The same template gives you `LagrangeElement<3, 3, 3, 3>` (triquadratic hex27, 27 nodes) or `LagrangeElement<3, 2>` (a 2-node line living in 3D — used for beams in Step 7) without touching anything else.
- `GaussLegendreCellIntegrator<2, 2, 2>` is the quadrature, chosen per axis. Two Gauss-Legendre points per direction integrate the hex8 stiffness exactly on an undistorted cell. The integrator object is passed by value and stored inside the type-erased `ElementGeometry<3>` next to the cell, so **the quadrature is a per-element decision**, not a global one. Gauss-Lobatto and Gauss-Radau integrators (`GaussLobattoCellIntegrator`, `GaussRadauCellIntegrator`) are drop-in alternatives, as are different orders per axis.

::: warning
`LagrangeElement` uses **tensor-product node ordering** — the $x$ index varies fastest, then $y$, then $z$. For the unit cube that means local node 0 is $(0,0,0)$, node 1 is $(1,0,0)$, node 2 is $(0,1,0)$, node 3 is $(1,1,0)$, and nodes 4–7 repeat the pattern at $z=1$. This is **not** the Gmsh/VTK hex ordering (which walks the bottom face counter-clockwise). Wire the connectivity in the wrong order and you get a tangled cell with a garbage Jacobian. When a mesh source uses another convention, `make_element` has an overload taking an extra `local_ordering` array that remaps it.
:::

`make_element` wraps the cell and the integrator into an `ElementGeometry<3>` — the type-erased seam through which the rest of the library (elements, surface loads, output writers) sees *any* cell family, Lagrangian or simplex, volume or surface, through one interface.

## Step 3 — Assemble the sieve

```cpp
domain.assemble_sieve();
```

One call, four jobs. It materializes the analysis-node cache, binds every element to its vertex and node pointers, sets up the integration points (one `MaterialPoint` slot per Gauss point, 8 in our case), and builds the PETSc DMPlex "sieve" — the cell-to-vertex graph PETSc uses to lay out DOFs and preallocate matrices. After this call the domain is frozen as far as topology is concerned, and everything downstream is bookkeeping on top of it.

## Step 4 — Material, then Model

Constitutive behavior enters through two small objects that get type-erased into a `Material<Policy>`.

```cpp
ContinuumIsotropicElasticMaterial steel{200.0, 0.3};             // E, nu
Material<ThreeDimensionalMaterial> material{steel, ElasticUpdate{}};
```

- `ContinuumIsotropicElasticMaterial` is linear isotropic elasticity in 3D Voigt form, built from $E$ and $\nu$.
- `ElasticUpdate{}` is the state-update strategy — for elastic materials the "update" is a pure evaluation. Path-dependent materials pair their relation with `InelasticUpdate{}` instead (e.g. `J2PlasticMaterial3D{E, nu, sigma_y, H}` for von Mises plasticity), and **nothing else in this tutorial changes**.
- `ThreeDimensionalMaterial` is the material policy — it fixes the constitutive space (3D, 6 Voigt components) and, through `MaterialPolicy::dim`, the spatial dimension of everything downstream.

Now the model,

```cpp
Model<ThreeDimensionalMaterial, continuum::SmallStrain, 3> model{domain, material};
```

The three template arguments are the model's axes of variation.

1. **MaterialPolicy** — `ThreeDimensionalMaterial` here.
2. **KinematicPolicy** — `continuum::SmallStrain` selects infinitesimal kinematics ($\boldsymbol{\varepsilon} = \nabla^s \mathbf{u}$). `continuum::TotalLagrangian` and `continuum::UpdatedLagrangian` are the finite-strain alternatives, selected by this one argument.
3. **ndofs** — DOFs per node, 3 displacements for a solid. Both trailing arguments default to exactly these values, so `Model<ThreeDimensionalMaterial>` is equivalent — the tests use both spellings.

The constructor walks `domain.elements()` and wraps each `ElementGeometry` in a `ContinuumElement` carrying a copy of the (cheap, type-erased) material handle, then registers the DOF layout with the DMPlex. A fourth, defaulted template parameter — the element policy — is what Step 7 overrides to put beams through this same class.

## Step 5 — Boundary conditions, setup, loads

Order matters here, and it is worth being explicit about why.

```cpp
// 1. Declare Dirichlet constraints  (BEFORE setup)
model.fix(bc::OnPlane{.axis = 0, .at = 0.0}); // clamp all 3 DOFs of every node on the plane x = 0

// 2. Freeze the DOF layout
model.setup();

// 3. Apply loads               (AFTER setup)
const double total_force = 0.02;                  // 20 MN in our unit reading
for (std::size_t id : {1ul, 3ul, 5ul, 7ul})       // the four x=1 corner nodes
    model.apply_node_force(id, total_force / 4.0, 0.0, 0.0);
```

Constraints must exist **before** `setup()` because `setup()` bakes them into the `PetscSection` that defines the DOF layout — PETSc needs to know which DOFs are constrained when it sizes vectors and matrices. After `setup()` only the values of constrained DOFs may change; a call that would constrain another DOF throws `fall_n::Error` of kind `usage`. Loads may come before or after `setup()`: a load added before it waits, and `setup()` adds it into the nodal force vector it creates, in call order. `setup()` runs once, and the analyses call it themselves when the program has not.

`fix(bc::OnPlane{.axis = 0, .at = val})` clamps *all* DOFs of every node on the plane $x = \text{val}$ (within the default $10^{-6}$ tolerance of `OnPlane`). Finer control is available at every granularity, all test-covered in `tests/test_boundary_conditions.cpp`:

```cpp
model.constrain_dof(node_id, 0, 0.0);               // one DOF of one node
model.constrain_node(node_id, {0.0, 0.0, 0.0});     // all DOFs, given values
model.constrain_dof_where(fn::bc::OnPlane{0, 0.0}, 0);  // roller: u_x only,
                                                          // whole x=0 plane
```

Selectors are plain predicates `f(const Node<3>&) -> bool` — `fn::bc::OnPlane`, `fn::BoxSelector`, `fn::SphereSelector`, or any lambda.

On the load side, splitting the total force equally among the four corner nodes is not a shortcut here — for a bilinear face under uniform traction the consistent nodal loads *are* four equal shares. On refined or higher-order meshes use the consistent Neumann route instead, which integrates $f_I = \int_\Gamma N_I\, \mathbf{t}\, dA$ by surface quadrature:

```cpp
domain.create_boundary_from_plane("Pull", 0, 1.0);   // find faces on x = 1
model.apply_surface_traction("Pull", 0.02, 0.0, 0.0); // traction, force/area
```

Imposed *non-zero* displacements are declared the same way (`constrain_dof(node, dof, value)` before `setup()`). `LinearAnalysis` moves their coupling to the free DOFs into the right-hand side, so a non-homogeneous Dirichlet problem needs no other solver.

## Step 6 — Solve and read displacements

```cpp
fall_n::LinearAnalysis<ThreeDimensionalMaterial> analysis{&model};
analysis.solve();
```

`LinearAnalysis` assembles $K$ from the elements (`model.inject_K`), builds the global RHS from the nodal force vector and the imposed displacements, solves $K\mathbf{u} = \mathbf{f}$ with a PETSc `KSP` that defaults to a direct LU factorization (the options in Step 0 state it explicitly, and any `-ksp_type` or `-pc_type` in the options database overrides it), and commits the solution back into the model's state vector. Its template parameters mirror `Model`'s, and the defaults match the model we built.

Displacements come back through each node's DOF indices,

```cpp
for (std::size_t id : {1ul, 3ul, 5ul, 7ul}) {
    const auto& node = model.get_domain().node(id);
    auto dofs = node.dof_index();          // span of this node's global indices

    PetscInt idx[3];
    for (std::size_t i = 0; i < 3; ++i) idx[i] = dofs[i];

    std::array<double, 3> u{};
    VecGetValues(model.state_vector(), 3, idx, u.data());

    std::cout << "node " << id << "  ux = " << u[0]
              << "  uy = " << u[1] << "  uz = " << u[2] << "\n";
}
```

**What to expect.** The 1D estimate is

$$
u_x \approx \frac{FL}{EA} = \frac{0.02 \times 1.0}{200 \times 1.0} = 1.0\times10^{-4},
$$

that is 0.1 mm of extension under 20 MN — a mean stress of 20 MPa, one ten-thousandth of $E$. The computed value lands close to this with a small deviation, because clamping all three DOFs on the $x=0$ face suppresses lateral (Poisson) contraction there and stiffens the block slightly. Two properties are exact and test-asserted — $u_x > 0$ (tension) and the four loaded corners displace identically (symmetry).

### Variation — the same problem through the nonlinear solver

`tests/test_snes_hyperelastic.cpp` solves this exact model with Newton's method instead. Swap Step 6 for

```cpp
fall_n::NonlinearAnalysis<ThreeDimensionalMaterial, continuum::SmallStrain> newton{&model};
newton.solve();                                    // returns true on convergence

std::cout << "converged reason " << newton.converged_reason()
          << " in " << newton.num_iterations() << " iteration(s)\n";
```

and add SNES tolerances to the options in Step 0 (`-snes_rtol 1e-12 -snes_atol 1e-14`). For a linear problem Newton converges in one iteration to the same solution — a useful sanity check, and the doorway to everything nonlinear. The same object offers `solve_incremental(n_steps)` for load stepping with automatic bisection, which becomes relevant the moment you switch the kinematic policy to `continuum::TotalLagrangian` or hand the model a plastic material.

## Step 7 — The beam alternative: same machinery, different element family

Nothing in Steps 1–6 was specific to solid mechanics. To prove it, here is a genuine cantilever — 10 m span, clamped end, unit tip load — built from 3D Timoshenko beam elements on the same `Domain`, driven by the same `Model` and the same `LinearAnalysis`. This is Test 4 of `tests/test_timoshenko_cantilever_benchmark.cpp`.

```cpp
// Geometry: 11 nodes on the x-axis, 10 two-node line elements
Domain<3> beam_domain;
beam_domain.preallocate_node_capacity(11);
const double dx = 10.0 / 10;                       // 1 m spacing
for (int i = 0; i <= 10; ++i)
    beam_domain.add_node(i, i * dx, 0.0, 0.0);

for (int e = 0; e < 10; ++e) {
    std::array<PetscInt, 2> conn{e, e + 1};
    beam_domain.make_element<LagrangeElement<3, 2>>(   // 2-node line in 3D
        GaussLegendreCellIntegrator<1>{},             // 1 Gauss point
        e, conn.data());
}
beam_domain.assemble_sieve();

// Section-resultant material: E, G, A, Iy, Iz, J, kappa_y, kappa_z
// (rectangular 0.40 x 0.80 section; kappa = 5/6)
TimoshenkoBeamMaterial3D section{200.0, 76.923, 0.32,
                                 0.0170667, 0.0042667, 0.011691,
                                 5.0/6.0, 5.0/6.0};
Material<TimoshenkoBeam3D> beam_material{section, ElasticUpdate{}};

// Model: 6 DOFs per node (u, v, w, tx, ty, tz), beam element policy
using BeamElemPolicy = SingleElementPolicy<TimoshenkoBeamN<2>>;
Model<TimoshenkoBeam3D, continuum::SmallStrain, 6, BeamElemPolicy>
    beam_model{beam_domain, beam_material};

beam_model.fix(bc::OnPlane{.axis = 0, .at = 0.0});  // clamp all 6 DOFs at x=0
beam_model.setup();
beam_model.apply_node_force(10, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0);  // P=1 in z, at tip

fall_n::LinearAnalysis<TimoshenkoBeam3D, continuum::SmallStrain, 6, BeamElemPolicy>
    beam_analysis{&beam_model};
beam_analysis.solve();
```

Note what changed and what did not. The *geometry* is still `make_element` with a `LagrangeElement` and a Gauss rule — a 1D cell embedded in 3D space. The *material policy* switched to `TimoshenkoBeam3D`, whose "stress" is the 6-vector of section forces and whose "material" is the section-stiffness object `TimoshenkoBeamMaterial3D`. The *element policy* — that fourth `Model` template parameter, defaulted until now — became `SingleElementPolicy<TimoshenkoBeamN<2>>`, wrapping each line geometry in a locking-free mixed-interpolation Timoshenko element with 6 DOFs per node. BCs, loads, setup and solve are literally the same calls with 6 components instead of 3.

The tip deflection (DOF 2 of node 10, read exactly as in Step 6) should match the closed form

$$
\delta_z = \frac{PL^3}{3EI_y} + \frac{PL}{\kappa G A} \approx 97.66 + 0.49 = 98.14
$$

to within about 0.25 % — linear elements cannot represent the cubic deflection exactly (a 3-node `TimoshenkoBeamN<3>` reproduces it to machine precision, Test 6 of the same file). These are the benchmark's normalized numbers, with $E=200$ read literally. Because the problem is linear, rescaling to steel ($E = 200\,\mathrm{GPa} = 2\times10^{11}\,\mathrm{Pa}$) divides the deflection by $10^9$ — about 0.1 μm under 1 N, as it should be for a beam this size.

## What is swappable — a map of the seams

| Seam | Used in this tutorial | Drop-in alternatives (all in-tree) |
|---|---|---|
| Cell geometry | `LagrangeElement<3,2,2,2>` (hex8) | `LagrangeElement<3,3,3,3>` (hex27), `LagrangeElement<3,2>` (line), simplex family |
| Quadrature | `GaussLegendreCellIntegrator<2,2,2>` | other orders per axis, `GaussLobattoCellIntegrator`, `GaussRadauCellIntegrator` |
| Constitutive relation | `ContinuumIsotropicElasticMaterial` | `MaterialInstance<continuum::SVKRelation<3>>`, `J2PlasticMaterial3D`, … |
| Update strategy | `ElasticUpdate` | `InelasticUpdate` (path-dependent state) |
| Kinematic policy | `continuum::SmallStrain` | `continuum::TotalLagrangian`, `continuum::UpdatedLagrangian` |
| Solver | `fall_n::LinearAnalysis` | `fall_n::NonlinearAnalysis` (`solve`, `solve_incremental`) |
| Element family | `ContinuumElement` (default policy) | `TimoshenkoBeamN<N>` via `SingleElementPolicy`, shells |

Each row is one template argument or one constructor argument away from the program you just wrote. That orthogonality is the design — the tests exercise these seams independently, and later tutorials walk them one at a time.

## Complete listing

```cpp
// tutorial1_by_hand.cpp — one-element cantilever block + beam alternative
//
// Build: link the fall_n::fall_n CMake target, which provides the include path
// and MPI + PETSc + Eigen + VTK.

#include <array>
#include <iostream>

#include <petsc.h>

#include "header_files.hh"

// ── A: single hex8 block, clamped at x=0, 20 MN axial pull at x=1 ──────────
static void run_hex_block() {
    // 1. Geometry by hand
    Domain<3> domain;
    domain.preallocate_node_capacity(8);
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, 1.0, 0.0, 0.0);
    domain.add_node(2, 0.0, 1.0, 0.0);
    domain.add_node(3, 1.0, 1.0, 0.0);
    domain.add_node(4, 0.0, 0.0, 1.0);
    domain.add_node(5, 1.0, 0.0, 1.0);
    domain.add_node(6, 0.0, 1.0, 1.0);
    domain.add_node(7, 1.0, 1.0, 1.0);

    std::array<PetscInt, 8> connectivity{0, 1, 2, 3, 4, 5, 6, 7};
    domain.make_element<LagrangeElement<3, 2, 2, 2>>(
        GaussLegendreCellIntegrator<2, 2, 2>{}, 0, connectivity.data());
    domain.assemble_sieve();

    // 2. Material (E = 200 GPa, nu = 0.3 in a GN-m-GPa unit system)
    ContinuumIsotropicElasticMaterial steel{200.0, 0.3};
    Material<ThreeDimensionalMaterial> material{steel, ElasticUpdate{}};

    // 3. Model: small-strain solid, 3 DOFs per node
    Model<ThreeDimensionalMaterial, continuum::SmallStrain, 3> model{domain, material};

    // 4. Constraints BEFORE setup, loads AFTER
    model.fix(bc::OnPlane{.axis = 0, .at = 0.0});
    model.setup();

    const double total_force = 0.02;                 // 20 MN
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul})
        model.apply_node_force(id, total_force / 4.0, 0.0, 0.0);

    // 5. Solve K u = f
    fall_n::LinearAnalysis<ThreeDimensionalMaterial> analysis{&model};
    analysis.solve();

    // 6. Read displacements (expect ux near 1.0e-4 on the loaded face)
    std::cout << "hex block, loaded-face displacements\n";
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul}) {
        const auto& node = model.get_domain().node(id);
        auto dofs = node.dof_index();
        PetscInt idx[3];
        for (std::size_t i = 0; i < 3; ++i) idx[i] = dofs[i];
        std::array<double, 3> u{};
        VecGetValues(model.state_vector(), 3, idx, u.data());
        std::cout << "  node " << id << "  ux = " << u[0]
                  << "  uy = " << u[1] << "  uz = " << u[2] << "\n";
    }
}

// ── B: 10-element Timoshenko cantilever, tip load in z ─────────────────────
static void run_beam_alternative() {
    Domain<3> beam_domain;
    beam_domain.preallocate_node_capacity(11);
    const double dx = 10.0 / 10;
    for (int i = 0; i <= 10; ++i)
        beam_domain.add_node(i, i * dx, 0.0, 0.0);

    for (int e = 0; e < 10; ++e) {
        std::array<PetscInt, 2> conn{e, e + 1};
        beam_domain.make_element<LagrangeElement<3, 2>>(
            GaussLegendreCellIntegrator<1>{}, e, conn.data());
    }
    beam_domain.assemble_sieve();

    // Section resultants: E, G, A, Iy, Iz, J, kappa_y, kappa_z
    TimoshenkoBeamMaterial3D section{200.0, 76.923, 0.32,
                                     0.0170667, 0.0042667, 0.011691,
                                     5.0/6.0, 5.0/6.0};
    Material<TimoshenkoBeam3D> beam_material{section, ElasticUpdate{}};

    using BeamElemPolicy = SingleElementPolicy<TimoshenkoBeamN<2>>;
    Model<TimoshenkoBeam3D, continuum::SmallStrain, 6, BeamElemPolicy>
        beam_model{beam_domain, beam_material};

    beam_model.fix(bc::OnPlane{.axis = 0, .at = 0.0});
    beam_model.setup();
    beam_model.apply_node_force(10, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0);

    fall_n::LinearAnalysis<TimoshenkoBeam3D, continuum::SmallStrain, 6, BeamElemPolicy>
        beam_analysis{&beam_model};
    beam_analysis.solve();

    // Tip deflection: DOF 2 (w) of node 10 — expect about 97.9 (analytical 98.14)
    const auto& tip = beam_model.get_domain().node(10);
    auto dofs = tip.dof_index();
    PetscInt idx = dofs[2];
    double w = 0.0;
    VecGetValues(beam_model.state_vector(), 1, &idx, &w);
    std::cout << "beam cantilever, tip deflection w = " << w << "\n";
}

int main(int argc, char** argv) {
    PetscInitialize(&argc, &argv, nullptr, nullptr);

    PetscOptionsSetValue(nullptr, "-ksp_type", "preonly");
    PetscOptionsSetValue(nullptr, "-pc_type",  "lu");

    {
        run_hex_block();
        run_beam_alternative();
    }   // RAII: all PETSc objects destroyed before PetscFinalize

    PetscFinalize();
    return 0;
}
```

## Where to go next

- **Materials tutorial** (`tutorial-materials`) — replace the elastic relation with Saint-Venant–Kirchhoff, Neo-Hookean and J2 plasticity on this same one-element model, and see why `Material<Policy>` type-erasure means the `Model` never notices.
- **Fiber sections tutorial** (`tutorial-fiber-sections`) — the beam path of Step 7 with a reinforced-concrete fiber section instead of an elastic one.
- **Modularity tutorial** (`tutorial-modularity`) — the seam table above, exercised one axis at a time on a fixed problem.
- **Meshing** (`mesh` page) — when hand-placing nodes stops scaling, `GmshDomainBuilder(path, domain)` produces exactly the state you built in Steps 1–3, including boundary physical groups for `apply_surface_traction`.
- **Ground truth** — read `tests/test_snes_hyperelastic.cpp` end to end. It is short, it is the origin of half of this tutorial, and its Tests 2–6 are precisely the material/kinematics swaps you will meet next.
