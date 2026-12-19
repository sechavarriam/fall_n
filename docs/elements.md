# Elements

Element formulations live in `src/elements/`. Each is a template
parameterised by its constitutive/material policy and, where relevant, a
kinematic policy; a type-erased `StructuralElement` wrapper lets a model hold a
heterogeneous mix.

## Families

| Element | Header | Notes |
|---|---|---|
| Continuum solid | `ContinuumElement.hh` | 3D Lagrangian / serendipity / simplex geometries (hex8/20/27, tet, …) |
| Timoshenko beam | `BeamElement.hh`, `TimoshenkoBeamN.hh` | configurable axis quadrature (Gauss–Legendre / Lobatto / Radau) |
| MITC shell | `MITCShellElement.hh` | assumed-strain shell, no shear locking {cite}`DvorkinBathe1984` |
| Truss | `TrussElement.hh` | axial-only, used for embedded rebar |

The element geometry layer (`element_geometry/`) supplies shape functions and
the reference↔physical mapping for the Lagrange, serendipity and simplex node
layouts.

## Kinematic policies

The continuum and structural elements are further parameterised by a kinematic
policy that fixes the strain measure and its work-conjugate stress (see
{doc}`concepts`): `SmallStrain`, `TotalLagrangian`, `UpdatedLagrangian`,
`Corotational`. The policy is compile-time; an element family accepts a
formulation through a concept that checks the members the element calls
(`kin::Formulation`, `kin::beam::Formulation`, `kin::shell::Formulation`).

## Assembly

Each element assembles its internal force and tangent stiffness by integrating
over its quadrature points. The reference-configuration Jacobian and shape-
function gradients depend only on the mesh geometry, not on the current
solution — a fact the assembly relies on and that future caching can exploit.

## Gotchas worth knowing

:::{warning}
**`ContinuumElement` assumes `ndof == dim`.** The interpolation matrix `H()`
and the consistent-mass path write translational DOFs on a `dim`-strided
diagonal (`k += dim`). Instantiating the element with `ndof != dim` (for
example an enriched/XFEM DOF layout) silently produces a wrong
interpolation/mass matrix. If you extend it, add a `static_assert(ndof == dim)`
or generalise the striding. The consistent mass is translational only (no
rotary inertia); the lumped option uses row-sum, not HRZ.
:::

:::{note}
**MITC shell drilling penalty.** `MITCShellElement` applies a
small penalty spring on the drilling rotation $\theta_3$ of every node. Its
stiffness is `drill_penalty_factor_ = 1e-3` times the largest diagonal entry of
the element's reference elastic stiffness, fixed at construction, and the same
spring enters `K()`, the tangent and the internal force. It is a numerical
stabilization and not a material property, since flat-facet shell elements have
no physical drilling stiffness. With small-rotation kinematics it acts on the
nodal drilling rotation itself, so at nodes shared with beams or columns it adds
a small rotational restraint about the shell normal. The corotational kinematics
measures $\theta_3$ from the in-plane rotation of the element frame.
:::

```{todo}
Expand into per-family sections (continuum B-matrix and geometric stiffness,
Timoshenko reduced shear, MITC tying scheme) as the public surface stabilises.
```
