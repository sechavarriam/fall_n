# dg_interior_penalty

An elastic solid discretized by a discontinuous Galerkin method, the symmetric interior penalty
method. The cells are elements of the library and the faces are one term of the program.

## What it shows

- A term of your own. The class `InteriorPenalty` models `elem::ResidualTerm`: it adds a
  stiffness, an internal force and a tangent, and `Model::add_term` makes it part of the problem
  that any analysis solves.
- Unknowns found by name. `index_dofs(map)` reads the indices of the field
  `elem::Displacement<3>` of each node from the `DofMap` of the model.
- Couplings declared. Each face lists the unknowns of its two cells with `num_couplings()` and
  `dofs(i)` (`elem::DofCoupling`), so the matrix of the model has room for blocks that no
  element writes. The program counts the entries that found no room, and there are none.
- A mesh whose cells share no node, on which `elem::Continuum` works as on any other.
- A displacement imposed weakly. The model has no fixed degree of freedom.

## Method

The displacement is trilinear in each cell and may jump between cells. On a face with normal n
from cell 1 to cell 2, let [u] = u₁ − u₂ be the jump and t(u) = ½ (σ(u₁) + σ(u₂)) n the mean
traction. The discrete problem finds u such that for every v

    Σ_cells ∫ σ(u) : ε(v) − Σ_faces ∫ (t(u) · [v] + t(v) · [u]) + Σ_faces ∫ (γ/h) [u] · [v] = 0

On the boundary there is one cell, t is its traction and the jump is u − g, with g the given
displacement. The first integral on the faces makes the form consistent, the second one
symmetric, and the third one stable for a large enough γ (Arnold, 1982; Rivière, Shaw, Wheeler
and Whiteman, 2003, for elasticity). The program takes γ = 40 (λ + 2μ) and h the volume of the
first cell over the area of the face.

`elem::Continuum` evaluates the integral over the cells and `InteriorPenalty` the others, with
the integration rule of the faces of the library.

## Checks

Units: m, MN, MPa. The solid is a unit cube of concrete, E = 30 000 MPa and ν = 0.2.

1. **Patch.** A linear displacement field on 3 × 3 × 3 cells whose inner corners are moved by
   6.6 % of the side of the cube. The method holds the field: the relative L² error is below
   10⁻¹⁰ and the cells do not separate by more than 10⁻¹² m.
2. **Order.** The displacement is the gradient of a harmonic function,

       u = 10⁻³ ∇φ/k,   φ = exp(k (x − 1)) cos(m y) cos(m z),   k = π/2,   m = k/√2

   Its strain has no volume change and its stress 2μ ∇u is in equilibrium without a body force,
   so the boundary data is the only action. On meshes of 2, 4 and 8 cells per side the L² error
   falls with the square of the size, the order of a trilinear displacement. The program asks
   for an order above 1.9 between the two finest meshes.

The factor of the penalty changes the error of the coarse meshes and not the order. With 10 in
place of 40 the errors are smaller and the order comes later: 1.68, 1.75 and 1.83 up to 16
cells per side, against 1.91, 1.97 and 1.97.

## How to run

From the root of the repository:

    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DFALL_N_BUILD_EXAMPLES=ON -DBUILD_TESTING=ON
    cmake --build build --target fall_n_example_dg_interior_penalty
    ctest --test-dir build -R "^example.dg_interior_penalty$" --output-on-failure

The executable `build/fall_n_example_dg_interior_penalty` also runs on its own. It returns 0 when
every check passes and 1 otherwise.

Expected output, where the round-off figures change with the platform:

    patch, relative error                         5.155e-15   limit  1.00e-10   ok
    patch, largest jump [m]                       1.024e-17   limit  1.00e-12   ok
    patch, entries of K without room              0.000e+00   limit  0.00e+00   ok

    cells          error    order       jump [m]
        8     2.4010e-02        -      1.070e-05
       64     6.3680e-03     1.91      2.957e-06
      512     1.6250e-03     1.97      7.673e-07

    2 minus the order of the error                2.956e-02   limit  1.00e-01   ok

## Runtime

About 14 s on one core (Release build).
