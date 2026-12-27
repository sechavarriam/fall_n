# fall_n::rc

`fall_n::rc` builds reinforced-concrete models from their physical description: the input and
fiber layout of rectangular column and beam sections, the fiber sections made from it, the
elastic moduli of concrete and steel given by design codes, the box meshes with embedded bars,
and the penalty ties between bars and their host concrete. It is layer 10 of the layer table of
{doc}`../../dev/style`. The umbrella header is `<fall_n/rc.hh>`, which `<fall_n/fall_n.hh>`
does not include.

## Column and beam sections

`ColumnSpec` describes a rectangular column section: its size, cover, longitudinal bars, the
concrete and steel parameters and the fiber subdivision `FiberGrid` of its five concrete patches
(four cover patches and the confined core). `BeamSpec` describes a rectangular beam section with
three bars at the bottom and three at the top. `make_section` returns the nonlinear Timoshenko
fiber section of either, with Kent–Park concrete and Menegotto–Pinto steel
{cite:p}`Spacone1996_FibreBeamColumnModel,KentPark1971_FlexuralMembersConfinedConcrete,MenegottoPinto1973_SteelHysteresis`,
and `make_elastic_section` the elastic section with the same layout. `ReferenceColumn`, with the
instance `reference_column`, holds a complete column (3.2 m tall, 0.25 m × 0.25 m, eight 16 mm
bars, f'c = 30 MPa, f_y = 420 MPa), and `column_spec` turns it into a `ColumnSpec`. The
lower-level helpers `make_patches`, `place_fibers`, `place_bars`, `make_fibers`, `add_patch` and
`add_bars` build the fibers one patch or bar set at a time, and `make_concrete`, `make_steel`
and `make_elastic` the uniaxial materials. `FaceBars` spaces a given number of bars evenly along
each face of a rectangle, and `place_bars` places them, for a section that neither `ColumnSpec`
nor `BeamSpec` describes.

```{doxygenstruct} fall_n::rc::ColumnSpec
:members:
```

```{doxygenstruct} fall_n::rc::FaceBars
:members:
```

```{doxygenfunction} fall_n::rc::place_bars(const FaceBars &s)
```

```{doxygenstruct} fall_n::rc::FiberGrid
:members:
```

```{doxygenstruct} fall_n::rc::ConcreteTension
:members:
```

```{doxygenstruct} fall_n::rc::BeamSpec
:members:
```

```{doxygenfunction} fall_n::rc::make_section(const ColumnSpec &s)
```

```{doxygenfunction} fall_n::rc::make_section(const BeamSpec &s)
```

```{doxygenstruct} fall_n::rc::OnsetStrains
:members:
```

```{doxygenfunction} fall_n::rc::make_section(const ColumnSpec &s, const OnsetStrains &onset)
```

```{doxygenfunction} fall_n::rc::make_section(const BeamSpec &s, const OnsetStrains &onset)
```

```{doxygenfunction} fall_n::rc::make_elastic_section(const ColumnSpec &s)
```

```{doxygenfunction} fall_n::rc::make_elastic_section(const BeamSpec &s)
```

```{doxygenstruct} fall_n::rc::ReferenceColumn
```

```{doxygenvariable} fall_n::rc::reference_column
```

```{doxygenfunction} fall_n::rc::column_spec
```

```{doxygenfunction} fall_n::rc::steel_area
```

```{doxygenstruct} fall_n::rc::FiberRecord
:members:
```

```{doxygenenum} fall_n::rc::Zone
```

## Moduli and section properties

`aci_modulus` gives the elastic modulus of concrete of ACI 318-19 {cite:p}`ACI318_2019`, and
`nsr10_modulus` the one of NSR-10, Title C, for the `Aggregate` of the concrete
{cite:p}`NSR10_2010`. Both take f'c in MPa and, when given, the unit mass in kg/m³, since the
expressions are empirical, and check their arguments. `bar_modulus_MPa` is the modulus of
reinforcing steel. `torsion_constant`, `bar_area` and `kent_park_modulus` give the St-Venant
constant of a solid rectangle, the area of a bar and the initial modulus E_c = 1000 f'c of
Kent–Park concrete.

```{doxygenfunction} fall_n::rc::aci_modulus(double fc_MPa)
```

```{doxygenfunction} fall_n::rc::aci_modulus(double fc_MPa, double wc_kg_m3)
```

```{doxygenfunction} fall_n::rc::nsr10_modulus(double fc_MPa, Aggregate aggregate)
```

```{doxygenfunction} fall_n::rc::nsr10_modulus(double fc_MPa, double wc_kg_m3, Aggregate aggregate)
```

```{doxygenenum} fall_n::rc::Aggregate
```

```{doxygenvariable} fall_n::rc::bar_modulus_MPa
```

```{doxygenfunction} fall_n::rc::torsion_constant
```

```{doxygenfunction} fall_n::rc::kent_park_modulus
```

## Box meshes with embedded bars

`make_reinforced_box` builds a hexahedral box mesh from a `mesh::BoxSpec` ({doc}`mesh`) and adds
the longitudinal bars (`LongitudinalBars`, `Bar`) and the transverse paths (`TransverseSpec`,
`BarPath`) as line cells at their exact positions. It locates every bar node in its host cell
(`Embedding`) and returns a `ReinforcedBox`. The bars keep nodes of their own, unlike the
embedded reinforcement of {cite:t}`ElwiHrudey1989_CurvedEmbeddedReinforcement`. `BarDegree`
chooses the number of nodes of the bar cells.

```{doxygenfunction} fall_n::rc::make_reinforced_box
```

```{doxygenstruct} fall_n::rc::ReinforcedBox
:members:
```

```{doxygenstruct} fall_n::rc::LongitudinalBars
:members:
```

```{doxygenstruct} fall_n::rc::Bar
:members:
```

```{doxygenstruct} fall_n::rc::TransverseSpec
:members:
```

```{doxygenstruct} fall_n::rc::BarPath
:members:
```

```{doxygenenum} fall_n::rc::BarDegree
```

## Bar ties

`RebarTie` ties the embedded bar nodes to the displacement interpolated by their hexahedral
host cells by a penalty {cite:p}`Wriggers2006_ComputationalContactMechanics`, through the bond
law `BondSlip`. `BondSlip` is a linear penalty by default, or a regularized law whose bond part
saturates. It regularizes the tie and is not a calibrated bond stress–slip relation. `DofTie`
ties one displacement component of several nodes to an anchor node.

Both classes are residual terms (`elem::ResidualTerm`, {doc}`elem`). `Model::add_term` registers
one in the model built on the domain given to its `setup`, and every analysis then evaluates
the ties with the elements.

```{doxygenclass} fall_n::rc::RebarTie
:members:
```

```{doxygenstruct} fall_n::rc::BondSlip
:members:
```

```{doxygenclass} fall_n::rc::DofTie
:members:
```
