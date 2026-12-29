# fall_n::gauss

`fall_n::gauss` provides the quadrature rules of the elements: tensor-product Gauss–Legendre
and Gauss–Lobatto rules on [−1, 1]^d, Gauss–Radau line rules, fixed simplex rules and the
Stroud conical product rule on the unit simplex. It is layer 4 of the layer table of
{doc}`../../dev/style`. The umbrella header is `<fall_n/gauss.hh>`.

## The rule concept

A rule integrates over its reference cell as Σ_i w_i f(ξ_i). Its points ξ_i and weights w_i
are static members, so a cell reads the number of points as a constant expression. The
weights exclude the Jacobian determinant of an element map and sum to the measure of the
reference cell, 2^d on [−1, 1]^d and 1/D! on the unit D-simplex.

```{doxygenconcept} fall_n::gauss::Rule
```

## Rules on the reference cube

`Legendre<n...>` places n_k Gauss–Legendre points on axis k, with the first axis fastest, and
integrates exactly every polynomial of degree at most 2 n_k − 1 in that coordinate
{cite:p}`Hughes2000_FEMlinearStaticDynamic`. `Lobatto<n...>` is the tensor product of the line
rules with both end points, exact to degree 2 n_k − 3, and the rule of the spectral cells of
{doc}`mesh`. `Radau<n, endpoint>` is the line rule with one end point. `Family` names the three
families as
a run-time or template value, `FamilyRule` maps a family and a point count to the rule type,
and `FamilyTraits` gives its end points and exact degree. Callers use them to choose a line
rule, for example along a beam axis.

```{doxygenclass} fall_n::gauss::Legendre
:members:
```

```{doxygentypedef} fall_n::gauss::Lobatto
```

```{doxygentypedef} fall_n::gauss::Radau
```

```{doxygenenum} fall_n::gauss::Family
```

```{doxygentypedef} fall_n::gauss::FamilyRule
```

```{doxygenstruct} fall_n::gauss::FamilyTraits
:members:
```

## Rules on the simplex

`SimplexRule<TopDim, Order>` selects a fixed table for a simplex element of order 1 or 2, all
built at compile time. `ConicalProduct<TopDim, NPerDir>` combines one Gauss–Jacobi rule per
direction through the collapsed-coordinate map, so its weights are positive for every number
of points. Its points are computed at run time by `make_conical`, which returns a
`DynamicRule`.

```{doxygenclass} fall_n::gauss::SimplexRule
:members:
```

```{doxygenclass} fall_n::gauss::ConicalProduct
:members:
```

```{doxygenstruct} fall_n::gauss::DynamicRule
:members:
```

```{doxygenfunction} fall_n::gauss::make_conical
```

```{doxygenfunction} fall_n::gauss::gauss_jacobi_01
```
