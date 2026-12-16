# Installation

`fall_n` is header-first: most of the library is consumed by adding the
repository root to your include path. A build is still needed for the
executable drivers and the test suite.

## Requirements

| Component | Notes |
|---|---|
| CMake ≥ 3.25 | Ninja is the reference generator |
| C++23 compiler | GCC 14+ is the reference toolchain |
| MPI | MS-MPI on Windows, OpenMPI/MPICH on Linux |
| [PETSc](https://petsc.org) ≥ 3.22 | with TAO (used by the energy-continuation solver) |
| [Eigen3](https://eigen.tuxfamily.org) | dense linear algebra |
| [VTK](https://vtk.org) | IO/XML and filter modules, for post-processing |
| OpenMP | optional; used when available |

Warnings are treated as errors by default. When building with a third-party
compiler that emits its own diagnostics, pass:

```bash
cmake -S . -B build -G Ninja -DFALL_N_WERROR=OFF
```

## Windows (MSYS2 / UCRT64)

Install the toolchain and dependencies from an MSYS2 shell:

```bash
pacman -S mingw-w64-ucrt-x86_64-{gcc,cmake,ninja,eigen3,vtk,petsc,msmpi}
```

Configure and build from PowerShell (or any shell with `C:\msys64\ucrt64\bin`
on `PATH`):

```powershell
$env:PATH = "C:\msys64\ucrt64\bin;" + $env:PATH
cmake -S . -B build -G Ninja
cmake --build build
```

:::{note}
The CI workflow in `.github/workflows/multiscale-stability.yml` documents the
exact dependency set and the runtime-DLL staging needed on Windows runners.
:::

## Linux

With PETSc discoverable through `pkg-config` (set `PETSC_DIR` / `PETSC_ARCH`
if you use a custom build):

```bash
cmake -S . -B build -G Ninja
cmake --build build
```

## Running the tests

The suite registers 145 CTest cases, labelled by cost:

```bash
ctest --test-dir build -L unit                 # fast feedback (seconds)
ctest --test-dir build -L 'unit|integration'   # adds solver-level tests
ctest --test-dir build                         # full suite
```

The heaviest cases (sensitivity studies, FE² frontier probes) benefit from an
otherwise idle machine or an increased `--timeout`.

## Building this documentation

```bash
py -3 -m pip install -r docs/requirements.txt
doxygen docs/Doxyfile                          # XML for the API reference
sphinx-build -b html docs docs/_build/html
```

Doxygen is a native binary, not a pip package
(`pacman -S mingw-w64-ucrt-x86_64-doxygen`, or `apt install doxygen graphviz`).
If it is missing, the narrative pages still build and the API pages come out
empty.
