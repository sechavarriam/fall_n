# material_point

Single material points driven through prescribed strain histories, with no finite element.

Each point is a `fall_n::Material`, the same handle that trusses, fibers and continuum
elements hold, built from a copy of its law (`fall_n::Material point{law}`). It wraps an
instance of the law (`fall_n::mat::Instance<Law>`), which keeps the committed history, and the
update that the tier of the law selects, `fall_n::mat::InelasticUpdate` for these laws with
internal variables. At every step the program asks the point for its stress and tangent at the
prescribed strain and then commits that strain. The example shows four points.

| Point | Law | Strain history |
|---|---|---|
| `menegotto_pinto` | Menegotto–Pinto steel, uniaxial | cycles to ±2, ±4 and ±6 ε_y, then back to 0, in steps of ε_y/10 |
| `menegotto_pinto_seeded` | the same steel, seeded with a history | the same path |
| `kent_park` | Kent–Park concrete, uniaxial | 0 → +3·10⁻⁴ → −2·10⁻³ → +6·10⁻⁴ → −4·10⁻³ → 0, steps of 2.5·10⁻⁵ |
| `ko_bathe_3d` | Ko–Bathe concrete, 3D | uniaxial compression to −8·10⁻³, steps of 2·10⁻⁵ |

The Ko–Bathe point is a 3D law, so uniaxial stress needs a driver, `fall_n::mat::uniaxial_stress`.
At each axial strain ε_xx it solves, by Newton's method from the strain of the step before, the
five other strain components that make their stresses vanish. Its tangent column is
dσ_xx/dε_xx with the other five stress components held at zero, condensed from the 6×6
consistent tangent (`fall_n::mat::Tangent::consistent`).

**Seeding.** A law's committed state can be injected into a point. This is the route of the
history transfer between scales. The program advances a `MenegottoPintoState` along
0 → 4 ε_y → 0 with the law alone, which gives a bar that yielded in tension and was pushed back
to its length. Then it passes that state to a fresh point with
`point.set_state(fall_n::mat::StateRef::from(state))` (`can_set_state()` tells whether the
point accepts it). Both bars then follow the same strain path. The seeded bar starts at
−356.7 MPa. It reaches only 271 MPa at +2 ε_y, against 424 MPa for the virgin bar, because the
branch it continues is already rounded by the Bauschinger effect. The two responses converge
once the cycles go well past the seeded excursion. The program prints both at every reversal.

Units: strain [-], stress [MPa]. Tension is positive.

## Parameters

- Menegotto–Pinto: E₀ = 200 000 MPa, f_y = 420 MPa, b = 0.01, R₀ = 20, c_R1 = 18.5,
  c_R2 = 0.15 (Filippou, Popov and Bertero 1983, Report UCB/EERC-83/19), so ε_y = 0.0021.
  There is no isotropic hardening.
- Kent–Park: f'c = 30 MPa, unconfined (ε₀ = −0.002, E_c = 2 f'c/ε₀ = 30 000 MPa), tensile
  strength f_t = 0.10 f'c = 3 MPa with linear softening to zero over 10 ε_cr (Kent and Park
  1971 for compression; the tension branch belongs to the law).
- Ko–Bathe 3D: f'c = 30 MPa and the coefficients that `KoBatheParameters({.fc_MPa = 30.0})`
  fits from it (E = 28 524 MPa, ν = 0.072), with the default crack policy (Ko and Bathe 2026,
  Computers & Structures 321, 108079).

## Checks

The program returns 0 when every check passes and 1 otherwise.

| Check | Reference | Tolerance | Result |
|---|---|---|---|
| Menegotto–Pinto stress at ε_y on the first branch | closed form at ε* = ε/ε_y = 1: σ = f_y [b + (1 − b) 2^(−1/R₀)] = 405.84 MPa | ±1 % of f_y | 405.84 MPa |
| Menegotto–Pinto, every branch | the stress never crosses the elastic line σ_r + E₀ (ε − ε_r) through the last reversal or the hardening asymptote d f_y + E_h (ε − d ε_y), with d = ±1 the direction of the strain | 10⁻⁶ MPa (round-off) | 7·10⁻¹⁵ MPa |
| Kent–Park peak compressive stress | −f'c at ε₀ = −0.002 (Kent and Park 1971) | ±1 % of f'c, strain ±10⁻⁵ | −30.000 MPa at −0.002 |
| Kent–Park tension after cracking | 0 ≤ σ ≤ f_t on every tensile step once ε ≥ ε_cr = f_t/E_c | none | 0.0625 to 2.925 MPa |
| Ko–Bathe 3D uniaxial compressive strength | f'c, the peak of the uniaxial curves of Ko and Bathe (2026, Fig. 9); the law stays within 8 % of f'c for f'c from 21 to 35 MPa | ±8 % of f'c | 30.69 MPa at ε = −0.0032 |

The Menegotto–Pinto curve does not pass through (ε_y, f_y). That point is the corner where its
two asymptotes meet, and the curve is tangent to both. At ε_y it lies a factor 2^(−1/R₀) of the
way from the corner, which gives 0.966 f_y for R₀ = 20. It reaches f_y a little past ε_y, near
1.2 ε_y. OpenSees Steel02 implements the same first branch.

## Run

From the repository root, with the toolchain of the top-level README:

```
cmake -S . -B build -G Ninja -DFALL_N_BUILD_EXAMPLES=ON
cmake --build build --target fall_n_example_material_point
ctest --test-dir build -R "^example.material_point$" --output-on-failure
```

CTest runs the program in `build/examples`, where it writes `material_point.csv`. Run directly
(`build/fall_n_example_material_point`), it writes the file to the current directory. It takes
about 0.5 s on one core.

## Output

`material_point.csv` holds one row per step and point. Step 0 is the point at zero strain
before the first increment, which for the seeded bar carries its seeded stress.

| Column | Meaning | Unit |
|---|---|---|
| `law` | point: `menegotto_pinto`, `menegotto_pinto_seeded`, `kent_park` or `ko_bathe_3d` | - |
| `step` | step index along the strain history of that point | - |
| `strain` | prescribed strain; the axial strain ε_xx for `ko_bathe_3d` | - |
| `stress` | stress at that strain; σ_xx for `ko_bathe_3d` | MPa |
| `tangent` | tangent dσ/dε returned by the point; for `ko_bathe_3d` the condensed dσ_xx/dε_xx | MPa |
