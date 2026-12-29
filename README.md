# fall_n

fall_n is a C++23 finite-element library for the nonlinear analysis of structures, with a
focus on reinforced concrete. It provides continuum, truss, beam and shell elements, fiber
sections, constitutive laws for concrete and steel, static, dynamic and continuation
solvers on PETSc, VTK output, and two-scale (FE²) analysis that couples a frame model with
continuum models of its critical regions.

## Statement of need

Frame models of reinforced-concrete structures describe each member by a beam with fiber
sections. They cannot follow cracking, bond and confinement inside a joint or a plastic
hinge, and continuum models that can are too costly for a whole structure. fall_n holds both
scales in one program: the section response at chosen points of a frame comes from a
continuum model of the local region, with the same element, material and solver abstractions
at both scales. Concepts state at compile time which element accepts which kinematic
formulation and constitutive space, so an unsupported combination does not compile.

## Status

Version 0.1.0. The API is unstable: any 0.y release may change it, and
[CHANGELOG.md](CHANGELOG.md) lists the changes, the experimental parts and the known
limitations of each release.

The history of this repository was rewritten on 2026-12-11; [docs/history.md](docs/history.md)
says what changed and maps the old commit identifiers to the new ones.

The branch `master` is frozen. It keeps the research code as it was before this release, as
does the tag `campaigns-2026-09`. Development happens on `main`.

## Installation

fall_n is header-only. It needs CMake 3.25 or newer, Ninja, GCC 14 or newer, an MPI
implementation, PETSc 3.22 or newer, Eigen 3.4 and VTK 9. OpenMP is used when found, and so is
SLEPc, which the modal and buckling analyses need.

**Windows (MSYS2 UCRT64).** Install the packages from an MSYS2 UCRT64 shell, and the
Microsoft MPI runtime (`msmpi.dll`), for example with `winget install Microsoft.msmpi`:

```bash
pacman -S --needed mingw-w64-ucrt-x86_64-{toolchain,cmake,ninja,pkgconf,msmpi,eigen3,fast_float,nlohmann-json,vtk,tbb,petsc}
```

Then build and run the unit tests from PowerShell:

```powershell
$env:Path = "C:\msys64\ucrt64\bin;" + $env:Path
cmake --preset release
cmake --build --preset release --target fall_n_unit_tests
ctest --test-dir build-release -L unit --output-on-failure
```

**Linux.** A distribution with GCC 14 and PETSc 3.22 or newer, such as Debian 13:

```bash
sudo apt-get install g++-14 cmake ninja-build pkg-config libopenmpi-dev openmpi-bin \
  libeigen3-dev libvtk9-dev petsc-dev
export PETSC_DIR=/usr/lib/petsc
cmake --preset release -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14
cmake --build --preset release --target fall_n_unit_tests
ctest --test-dir build-release -L unit --output-on-failure
```

**Use from CMake.** Install with `cmake --install build-release --prefix <dir>`, put `<dir>`
in `CMAKE_PREFIX_PATH` and link `fall_n::fall_n`:

```cmake
find_package(fall_n 0.1 REQUIRED)
target_link_libraries(app PRIVATE fall_n::fall_n)
vtk_module_autoinit(TARGETS app MODULES ${VTK_LIBRARIES})
```

## Example

Uniaxial tension of an elastic block of Hex8 cells, from
[examples/cube_linear/main.cpp](examples/cube_linear/main.cpp). The file also holds the
headers, the constants `W`, `H`, `L`, `E`, `nu` and `sigma`, the comparison with the exact
solution and the CSV output.

<!-- readme-example: examples/cube_linear/main.cpp -->
```cpp
// Hex8 mesh of the block, 4 x 4 x 4 cells. make_box centers the section on its origin,
// so the origin (W/2, H/2, 0) puts the corner of the block at (0, 0, 0).
auto [domain, grid] = fall_n::mesh::make_box({.width = W,
                                              .height = H,
                                              .length = L,
                                              .num_cells_x = 4,
                                              .num_cells_y = 4,
                                              .num_cells_z = 4,
                                              .origin = {W / 2, H / 2, 0.0}});

// Isotropic linear elastic material. Its space, mat::Solid3D, comes from the law, and so
// does its stress update: the law has no internal variables, so it is the elastic one.
fall_n::Material material{fall_n::mat::LinearElastic3D{E, nu}};

// One small-strain continuum element per cell, all with the same material; the element
// type, elem::Continuum<mat::Solid3D>, comes from the material.
fall_n::Model model{domain, material};

// Symmetry planes: each one holds only the displacement normal to it.
model.prescribe(fall_n::bc::OnPlane{0, 0.0}, 0); // u_x = 0 on x = 0
model.prescribe(fall_n::bc::OnPlane{1, 0.0}, 1); // u_y = 0 on y = 0
model.prescribe(fall_n::bc::OnPlane{2, 0.0}, 2); // u_z = 0 on z = 0
model.setup();

// Uniform traction σ e_z on the face z = L, integrated into consistent nodal forces.
domain.add_plane_faces("loaded", 2, L);
model.apply_surface_traction("loaded", 0.0, 0.0, sigma);

// Assembles K u = f on the free degrees of freedom and solves it (direct LU).
fall_n::LinearAnalysis analysis{model};
if (!analysis.solve()) {
    std::cerr << "cube_linear: the linear solve did not converge\n";
    return 1;
}
```

Each program in [examples/](examples/) builds its model in code, checks its result against a
reference and writes a CSV file. A top-level build compiles them (`FALL_N_BUILD_EXAMPLES`),
and `ctest -L example` runs them.

## Documentation

[docs/](docs/) holds the tutorials, the guides and the decision records and builds with
Sphinx; the API reference comes from the comments of `include/` through Doxygen. See also
[CONTRIBUTING.md](CONTRIBUTING.md), the naming and comment norm
[docs/dev/style.md](docs/dev/style.md), [SUPPORT.md](SUPPORT.md), [SECURITY.md](SECURITY.md)
and the [code of conduct](CODE_OF_CONDUCT.md).

## Citation

If you use fall_n in your work, please cite it with the metadata in
[CITATION.cff](CITATION.cff). GitHub shows it under "Cite this repository".

## License

Copyright (C) 2022–2026 Sebastián Echavarría Montaña.

- The code is distributed under the Mozilla Public License 2.0 ([LICENSE](LICENSE)),
  WITHOUT ANY WARRANTY.
- The evidence data under `doc/figures/validation_reboot/`, JSON and CSV tables written by
  programs of this repository, is licensed under CC-BY-4.0.
- [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) is adapted from the Contributor Covenant 2.1,
  CC-BY-4.0, and the vendored `tests/support/doctest.h` is MIT.
- Every file states its license in SPDX lines or in [REUSE.toml](REUSE.toml), with the
  texts in [LICENSES/](LICENSES/).
- The versions before this release (the branch `master` and the tag `campaigns-2026-09`)
  remain under the GNU General Public License, version 3 or later.
- fall_n uses PETSc (BSD-2-Clause), Eigen (MPL-2.0), VTK (BSD-3-Clause) and, when it is found,
  SLEPc (BSD-2-Clause) under their own licenses. They are not distributed with it.
