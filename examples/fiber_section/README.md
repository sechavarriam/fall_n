# fiber_section: moment–curvature of a reinforced-concrete section

The program builds a rectangular reinforced-concrete fiber section in code, loads it with a
constant axial compression, and then increases the curvature about one axis in equal steps.
At each step Newton's method finds the axial strain at the centroid that keeps the axial
force equal to the load, and the section commits that state to every fiber. The resulting
moment–curvature curve is written to `fiber_section.csv` and checked against three hand
calculations.

Units: m, MN, MPa. Moments are printed and written in kN·m.

## Section, materials and loads

| quantity | value | source |
|---|---|---|
| width b × depth h | 300 × 500 mm | a typical beam-column section, the geometry of the library test `tests/rc/section.cpp` |
| bars | four 20 mm bars at the top face and four at the bottom face, A_s = 1257 mm² per face | as above, with four bars per face instead of the test's eight bars around the perimeter |
| bar centres | 40 mm from each face, so d' = 40 mm and d = 460 mm | as above |
| f'c | 30 MPa | as above |
| ε_c0 | 0.002, strain at the peak stress | Kent and Park (1971), unconfined concrete |
| concrete tension | neglected | ACI 318-19, 22.2.2.2 (see below) |
| f_y | 420 MPa | Grade 420 bars (ASTM A615M) |
| E_s | 200 000 MPa | ACI 318-19, 20.2.2.2 (`rc::bar_modulus_MPa`) |
| Menegotto–Pinto b, R₀ | 0.01, 20 | hardening ratio of the library tests, default curvature of `mat::MenegottoPinto` |
| axial load P | 0.1 f'c A_g = 450 kN, compression | a light axial load ratio |

No textbook worked example is reproduced. The hand calculations follow the method of Park
and Paulay (1975, ch. 6).

## Model

The concrete is one patch over the whole b × h, split into 50 rows 10 mm deep
(`rc::add_patch`). The strain does not vary across the width for bending about y, so
one fiber per row is enough. The eight bars, four on each of the faces z = ±h/2, are placed by
`rc::place_bars` with an `rc::FaceBars` layout and added on top of the patch
(`rc::add_bars`). A `mat::SectionLayout` with `mat::AxialFibers` and the closure
`mat::ShearTorsion` holds them, as `rc::make_section` does, and one point of it is the section
whose fibers keep their histories. The concrete rows share one material and the bars another,
so the section evaluates each of the two over one law. The ready-made sections `rc::make_section(ColumnSpec)`
(8 or 12 bars around the perimeter and a confined core) and `rc::make_section(BeamSpec)`
(three bars per face) do not build this section, so the example composes it from the same
helpers.

Concrete follows the Kent–Park law (`rc::make_concrete`) and the bars the
Menegotto–Pinto law (`rc::make_steel`). The concrete has no tensile strength, as flexural
theory assumes. `KentParkParameters` reads an empty f_t as f_t = 0.10 f'c and f_t = 0 as
concrete without tension, with zero stress at every positive strain, so the example passes
f_t = 0. With the library default
f_t = 0.10 f'c and its cut-off, each 10 mm row drops its 3 MPa at once when it cracks. After
yield the moment rises slowly, and those releases show as small drops. There are six before
the top face reaches 0.002, the largest 0.48 kN·m, at curvatures that move with the row
depth and the step size, so the third check would test the discretization instead of the
section.

Step 0 applies P at zero curvature. Then 400 steps of 1e-4 1/m take the curvature to
0.04 1/m, where the top strain is 0.0035. Compression is negative, a positive κ_y compresses
the top face (z = +h/2), and M_y is the moment about the centroid of the gross section.

## Checks

The program returns 1 if any check fails.

**1. Initial flexural stiffness, tolerance 2 %.** The concrete patch fills the whole b × h
and the bars sit on top of it, so each bar enters with n A, not (n − 1) A:

    EI = E_c b h³/12 + E_s Σ A_i z_i² = 93.75 + 22.17 = 115.92 MN·m²

with z_i = ±210 mm. The section takes the Kent–Park modulus E_c = 2 f'c/ε_c0 = 1000 f'c =
30 000 MPa (`rc::kent_park_modulus`), not the ACI 318 value 4700 √f'c = 25 743 MPa
(`rc::aci_modulus`). The program reads E_c = 30 000 MPa back from the axial stiffness of the
section. The fiber EI is 115.88 MN·m², 0.03 % low. The midpoint rule over each row misses
the row's own b t³/12, which is exactly E_c b h t²/12 = 0.0375 MN·m² for t = 10 mm. With the
ACI modulus the hand value would be 102.61 MN·m² (11.5 % low), and with (n − 1) A it would
be 112.59 MN·m² (2.9 % low).

**2. First-yield moment, tolerance 5 %.** First yield is the point where the bottom bars
reach ε_y = f_y/E_s = 0.0021. The program interpolates the moment linearly in the bar strain
between the two steps that bracket ε_y. The hand value comes from strain compatibility with
the neutral axis at depth c below the top face:

    κ = ε_y/(d − c),   ε_top = κ c,   η = ε_top/ε_c0 ≤ 1
    C_c = b f'c c (η − η²/3)                              concrete, Kent–Park parabola
    M_c = C_c (h/2 − c) + b f'c c² (2η/3 − η²/4)          its moment about the centroid
    C_s = A_s E_s κ (c − d')                              top bars, elastic
    T   = A_s σ_s,  σ_s = f_y [b + (1 − b) 2^(−1/R₀)]     bottom bars at ε_y
    C_c + C_s − T = P,   M_y = M_c + (C_s + T)(h/2 − d')

The Menegotto–Pinto curve rounds the corner at yield, so at ε_y its stress is
σ_s = 0.966 f_y = 405.8 MPa. The equilibrium equation gives c = 167.9 mm, κ = 7.190e-3 1/m,
ε_top = 1.21e-3 (η = 0.60), C_c = 728.8 kN, C_s = 231.2 kN, T = 510.0 kN, and

    M_y = 138.8 + 155.6 = 294.5 kN·m.

The program solves the same equation for c by bisection. The fiber section reaches ε_y at
step 72 with κ = 7.19e-3 1/m and M_y = 294.2 kN·m, 0.09 % low. The rows and the loading path
make the difference: the bottom bars start in compression under P, and fibers near the axis
unload along the Kent–Park unloading line.

The linear cracked transformed section of Park and Paulay (concrete elastic with E_c in
compression, steel elastic up to f_y, the axial load added to the equilibrium) gives
c = 157.4 mm and M_y = 306.5 kN·m, 4.1 % above. Its top concrete strain is 1.09e-3, about
0.55 ε_c0, where the linear law gives 32.8 MPa, more than f'c, and the parabola 23.8 MPa.
That is why the program checks against strain compatibility.

**3. No softening before ε_c0.** The moment must not decrease at any step before the top
face reaches the strain 0.002. Up to that strain every fiber has a nonnegative tangent. The
Kent–Park parabola rises up to ε_c0, its unloading line has the slope E_c, a cracked fiber
carries nothing, and the Menegotto–Pinto curve always rises. The section tangent
D = Σ E_f A_f bbᵀ is then positive semidefinite. At constant axial force the moment grows
with the slope D₁₁ − D₀₁²/D₀₀ ≥ 0, and with no tensile strength no fiber drops its stress.
The top face passes 0.002 at step 178 (κ = 0.0178 1/m, M = 319.6 kN·m), and the moment is
nondecreasing up to it. Beyond it the moment still rises, to 330.3 kN·m at κ = 0.04 1/m.
Over this range the steel hardening and the deeper compression zone outweigh the descending
branch of the top fibers.

## Running it

Configure with `-DFALL_N_BUILD_EXAMPLES=ON`, then build and run through CTest:

```
cmake --build build --target fall_n_example_fiber_section
ctest --test-dir build -R "^example.fiber_section$" --output-on-failure
```

The program prints the three comparisons and PASSED or FAILED. It writes
`fiber_section.csv` in its working directory (`build/examples` under CTest).

Runtime: about 0.5 s on one core.

## Output: fiber_section.csv

One row per step, 401 rows. Row 0 is the section under P at zero curvature.

| column | meaning | unit |
|---|---|---|
| `step` | step number, 0 to 400 | - |
| `curvature` | curvature κ_y, positive with the top face in compression | 1/m |
| `moment` | bending moment M_y about the centroid | kN·m |
| `axial_strain` | axial strain ε₀ at the centroid, positive in tension | - |

## References

- ACI Committee 318 (2019). Building Code Requirements for Structural Concrete (ACI 318-19).
  American Concrete Institute.
- Kent, D. C. and Park, R. (1971). Flexural members with confined concrete. Journal of the
  Structural Division, ASCE, 97(ST7), 1969–1990.
- Menegotto, M. and Pinto, P. E. (1973). Method of analysis for cyclically loaded RC plane
  frames. IABSE Symposium, Lisbon.
- Park, R. and Paulay, T. (1975). Reinforced Concrete Structures. Wiley.
- Spacone, E., Filippou, F. C. and Taucer, F. F. (1996). Fibre beam–column model for
  non-linear analysis of R/C frames. Earthquake Engineering and Structural Dynamics, 25(7),
  711–725.
