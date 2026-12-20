# Units

fall_n imposes no unit system. The finite-element operators, the elements and most laws take
their input in any consistent system, and the comments of the headers give dimensions
(`[L]`, `[F]`, `[F/L²]`, {doc}`notation`) instead of units. The examples use meters, meganewtons
and megapascals (MN/m²), which keeps the numbers of reinforced-concrete models near unity.

Some formulas come from codes and empirical fits that hold in one unit only. Each one names
the unit in its signature (a suffix such as `_MPa` or `_mm`, {doc}`../dev/style` rule N30) or
in its comment. The list below is every such place of the public headers.

## Functions and parameters tied to a unit

| Entity | Unit | Why |
|---|---|---|
| `rc::aci_modulus(fc_MPa)`, `rc::aci_modulus(fc_MPa, wc_kg_m3)` | f'c in MPa, w_c in kg/m³, E_c returned in MPa | E_c = 4700 √f'c and E_c = 0.043 w_c^1.5 √f'c of ACI 318-19 {cite:p}`ACI318_2019` |
| `rc::nsr10_modulus(fc_MPa, aggregate)`, `rc::nsr10_modulus(fc_MPa, wc_kg_m3, aggregate)` | f'c in MPa, w_c in kg/m³, E_c returned in MPa | coefficients of the NSR-10 commentary {cite:p}`NSR10_2010` |
| `rc::bar_modulus_MPa` | MPa | E_s = 200 000 MPa of ACI 318-19 and NSR-10 |
| `mat::KentPark` (`mat::KentParkParameters::fc`) and the fiber sections of `rc` | f'c in MPa | the descending slope uses ε_50u = (3 + 0.29 f'c)/(145 f'c − 1000), an empirical fit in MPa {cite:p}`KentPark1971_FlexuralMembersConfinedConcrete` |
| `mat::FixedCrackBand3D`, `mat::CyclicCrackBand3D` (`mat::CrackBandParameters`) | N, mm, MPa as the fields name them; f'c in MPa | the same ε_50u fit gives the softening slope Z |
| `mat::KoBathe3D`, `mat::KoBathePlaneStress`, `mat::KoBatheParameters` (`mat::KoBatheSpec::fc_MPa`, `Gf_Nmm`, `lb_mm`) | f'c and moduli in MPa, G_f in N/mm, l_b in mm | the fits of the coefficients take f'c in MPa {cite:p}`Ko-Bathe2026_NewConcreteMaterialModel` |
| `fe2::ContinuumLocal`, its default materials and `fe2::ContinuumLocal::band_length_mm` | lengths in m, stresses in MPa, forces in MN; the band length is converted to mm | the default concrete is the Ko–Bathe law, and the default bars have E_s = 200 000 MPa and f_y = 420 MPa |
| `fe2::SubModelSolver(fc_MPa, …)` | f'c in MPa | the concrete of its local model |
| `fe2::PatchSpec` and the XFEM local models | MN, m and MPa, with `_mm` fields in mm (for example `drift_mm`) | the field names carry the unit where it differs |
| `rc::ReferenceColumn`, `rc::ColumnSpec` | lengths in m, stresses in MPa | defaults of the reference column (f'c = 30 MPa, f_y = 420 MPa) |
| `bc::Accelerogram::from_knet`, `from_cosmos` | files in gal (cm/s²); the scale factor 0.01 by default gives m/s² | `bc::KnetOptions::scale` and the `scale` argument convert to the unit of the model |
| `bc::Accelerogram::from_file`, `from_auto` | the unit of the file; the scale is 1 by default | a record in g becomes m/s² with the scale 9.81 |

`rc::kent_park_modulus(fpc)` returns E_c = 1000 f'c, the initial slope 2 f'c/ε_c0 of the
Kent–Park parabola with ε_c0 = 0.002. The ratio itself holds in any unit. It is documented in
MPa because the Kent–Park law that uses it is.

## Fixed values in the output

The VTK output of the continuum local models writes a yield ratio of the reinforcement that
divides |σ| by a fixed 420. It is a yield ratio only for f_y = 420 MPa with stresses in MPa
({doc}`../explanation/limitations`). `io::Progress` prints the fixed texts "s" and "m" next to
the time and the displacements, whatever the units of the model.

## Inside the solvers

Tolerances of the solvers are relative where the library sets them: the local Newton solve of
a material converges relative to the scale of its residual and the plastic return relative to
the yield stress, so their iteration counts do not depend on the stress unit (see
{doc}`../explanation/materials`). An absolute tolerance that a profile or an options structure
exposes (an `atol`) is in the units of the quantity it bounds, and a program that changes
units changes it too.
