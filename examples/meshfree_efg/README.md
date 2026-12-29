# meshfree_efg

A plane-strain solid discretized by the element-free Galerkin method and solved by the analyses
of the library. The program has no mesh, no `Domain` and no `Model`: it writes its own discrete
problem with public interfaces only.

## What it shows

- A problem of your own. The class `Body` offers the operations that `LinearAnalysis` and
  `NonlinearAnalysis` ask for: vectors and matrices of its unknowns, the residual r(u), the
  stiffness K and K_T(u), a state in two slots with its checkpoint, and a load factor. The
  `static_assert`s after the class name the concepts (`solve::ResidualAssembling` and the
  others).
- Material points whose host is not an element. `material.points(n, host)` gives a
  `mat::Block` with one point per integration zone, and `respond`, `linearize`, `commit` and
  `revert` drive them. Any law of the solid space enters: the program runs with
  `mat::LinearElastic3D` and with `mat::J2Plasticity`.
- A control law written as a lambda, `solve::make_control`, that unloads the solid from the
  converged state (`solve::Start::converged`).

## Method

The displacement is u(x) = Σ N_I(x) u_I over the nodes near x, with moving least squares shape
functions of linear basis and a cubic spline weight of radius 2.5 spacings (Belytschko, Lu and
Gu, 1994). With p_I = (1, x_I − x, y_I − y) and the weight w_I of node I at x,

    M(x) = Σ w_I p_I p_Iᵀ,    M c = (1, 0, 0)ᵀ,    N_I(x) = w_I c · p_I

These functions reproduce every linear field and are not 1 at their node, so the coefficients
u_I are not the displacements of the nodes. The displacement of a held side is imposed in the
weak form by the method of Nitsche (Fernández-Méndez and Huerta, 2004), with a penalty of 50 E
per size of a zone.

The integrals use a grid of rectangular zones, two per spacing of the nodes, that does not know
where the nodes are. Each zone has one material point, at the mean of the strain over the zone,
which the divergence theorem takes from its sides (Chen, Wu, Yoon and You, 2001):

    ε̄ = 1/A ∮ sym(u ⊗ n) ds

The integrals over the side that two zones share cancel in their sum, so a constant stress is in
equilibrium to round-off, and the shape functions need no derivatives.

## Checks

Units: m, MN, MPa. The solid is steel, E = 200 000 MPa and ν = 0.3, in plane strain and 1 m
thick. The inner nodes are moved off their grid by up to a fifth of the spacing.

1. **Patch.** A rectangle of 2 m by 1 m with a linear displacement field, held on its left side
   and loaded by the tractions of the field on the other three. The displacement and the stress
   of every zone are those of the field, within 10⁻¹⁰.
2. **Elastic cantilever.** Length L = 4 m, depth D = 1 m, end shear P = 15 MN. The closed form
   (Timoshenko and Goodier, Theory of Elasticity), with E' = E/(1 − ν²), ν' = ν/(1 − ν),
   I = D³/12 and x measured from the held end, is

       u_x = −P y/(6E'I) [(6L − 3x) x + (2 + ν')(y² − D²/4)]
       u_y =  P/(6E'I) [3ν' y² (L − x) + (4 + 5ν') D² x/4 + (3L − x) x²]
       σ_xx = −P (L − x) y/I,   σ_yy = 0,   σ_xy = P/(2I) (D²/4 − y²)

   The held end takes this displacement and the other sides these tractions. On clouds of
   spacing D/4, D/8 and D/16 the L² error of the displacement falls with the square of the
   spacing, the order of a linear basis. The program asks for an order above 1.8 and a tip
   deflection within 2·10⁻³ on the finest cloud.
3. **Elastoplastic cantilever.** The same solid with a yield stress of 250 MPa and a hardening
   modulus E/100, loaded to P in ten steps and unloaded in five. The unloading is elastic, so
   the tip recovers the deflection of the elastic solid on the same cloud, within 10⁻⁶. The
   check also asks for a permanent deflection above 1 % of the elastic one, which tells that the
   solid yielded.

## How to run

From the root of the repository:

    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DFALL_N_BUILD_EXAMPLES=ON -DBUILD_TESTING=ON
    cmake --build build --target fall_n_example_meshfree_efg
    ctest --test-dir build -R "^example.meshfree_efg$" --output-on-failure

CTest runs the program in `build/examples`. The executable `build/fall_n_example_meshfree_efg`
also runs on its own and writes its CSV to the working directory. It returns 0 when every check
passes and 1 otherwise.

Expected output, where the round-off figures change with the platform:

    meshfree_efg: element-free Galerkin in plane strain, E = 2e+05 MPa, nu = 0.3
      patch: largest error of the displacement 2.0e-14, of the stress 1.2e-14 (tolerance 1e-10)  PASSED
      elastic cantilever: closed-form tip deflection 1.831050e-02 m
        spacing D/4   tip 1.858177e-02 m, relative error 1.48e-02; field error 1.47e-02
        spacing D/8   tip 1.837984e-02 m, relative error 3.79e-03; field error 3.79e-03, order 1.96
        spacing D/16  tip 1.832796e-02 m, relative error 9.54e-04; field error 9.52e-04, order 1.99
        tolerance 2e-03 at the tip, order above 1.8  PASSED
      elastoplastic cantilever: tip deflection 1.879845e-02 m under P, 4.186158e-04 m after the unloading
        recovered 1.837984e-02 m, elastic 1.837984e-02 m, relative difference 9.6e-12 (tolerance 1e-06)  PASSED
      displacement and stress of the finest cloud in meshfree_efg.csv

## Output file

`meshfree_efg.csv` has one row per zone of the finest elastic cantilever (4096 rows).

| Column | Meaning | Unit |
|---|---|---|
| `x_m`, `y_m` | center of the zone | m |
| `ux_m`, `uy_m` | computed displacement there | m |
| `ux_reference_m`, `uy_reference_m` | closed-form displacement | m |
| `sigma_xx_MPa` | computed axial stress of the zone | MPa |
| `sigma_xx_reference_MPa` | closed-form axial stress at its center | MPa |

## Runtime

About 4 s on one core (Release build).
