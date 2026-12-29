# A discontinuous Galerkin method

This tutorial walks through `examples/dg_interior_penalty/main.cpp`. The program solves an elastic
solid whose displacement may jump from one cell to the next. The cells are elements of the library.
The faces are a term that the program writes, and no part of the library knows that the method is
discontinuous. The README of the example has the derivation of the method and of its checks.

## The method

The displacement is trilinear in each cell. On a face with normal $n$ from cell 1 to cell 2 let
$[u] = u_1 - u_2$ be the jump and $t(u)$ the mean of the tractions of the two cells. The discrete
problem finds $u$ such that, for every $v$,

$$
\sum_{\text{cells}} \int \sigma(u) : \varepsilon(v)
- \sum_{\text{faces}} \int \bigl( t(u) \cdot [v] + t(v) \cdot [u] \bigr)
+ \sum_{\text{faces}} \int \frac{\gamma}{h}\, [u] \cdot [v] = 0 .
$$

This is the symmetric interior penalty method {cite:p}`Arnold1982_InteriorPenalty`, in the form for
elasticity of {cite:t}`Riviere2003_DiscontinuousElasticity`. The first sum is the one of any finite
element, and `elem::Continuum` evaluates it. The other two are the term of the program.

## Cells without common nodes

```{literalinclude} ../../examples/dg_interior_penalty/main.cpp
:language: cpp
:start-at: /// Unit cube of n x n x n hexahedra
:end-before: /// Natural coordinates of the point x
```

Each cell adds eight nodes of its own, so two nodes lie at the same place where two cells meet. A
`Domain` accepts them.

## The term of the faces

The class finds the pairs of faces that lie at the same place and integrates their stiffness once.
What the model asks of it is short:

```{literalinclude} ../../examples/dg_interior_penalty/main.cpp
:language: cpp
:start-at: /// Reads the indices of the unknowns
:end-before: 'private:'
:dedent: 4
```

`index_dofs(map)` finds the unknowns by the name of their field. `num_couplings()` and `dofs(i)`
tell the model which unknowns each face relates, so that the matrix has room for the blocks between
two cells, which no element writes. {doc}`../guides/add-term` goes through these operations.

## The model

```{literalinclude} ../../examples/dg_interior_penalty/main.cpp
:language: cpp
:start-at: 'const Material<mat::Solid3D> concrete{mat::LinearElastic3D{E, nu}};'
:end-before: 'const PetscScalar* u = nullptr;'
:dedent: 4
```

The term holds the displacement of the boundary, so the model has no fixed degree of freedom. The
linear analysis solves it as any other, and a nonlinear or a dynamic one would too.

## Checks and run

A linear displacement field on distorted cells comes back to round-off. A smooth field gives an
error that falls with the square of the size of the cells, the order of a trilinear displacement.

```bash
cmake --preset release -DFALL_N_BUILD_EXAMPLES=ON
cmake --build --preset release --target fall_n_example_dg_interior_penalty
ctest --test-dir build-release -R "^example.dg_interior_penalty$" --output-on-failure
```

```text
    cells          error    order       jump [m]
        8     2.4010e-02        -      1.070e-05
       64     6.3680e-03     1.91      2.957e-06
      512     1.6250e-03     1.97      7.673e-07
```

:::{dropdown} Full listing of `examples/dg_interior_penalty/main.cpp`
```{literalinclude} ../../examples/dg_interior_penalty/main.cpp
:language: cpp
```
:::
