# Install on Windows and Linux

fall_n is header-only. A build compiles the tests and the examples, and an installation
copies the headers and the CMake package files that another project reads
({doc}`cmake`).

## Requirements

| Component | Version | Notes |
|---|---|---|
| CMake | 3.25 or newer | |
| Ninja | | the generator of every preset |
| GCC | 14 or newer | the code is ISO C++23 without GNU extensions |
| MPI | | MS-MPI on Windows, Open MPI on Linux |
| PETSc | 3.22 or newer | found through `pkg-config`, with TAO for `fall_n::solve::EnergyMinimizer` |
| Eigen | 3.4 | |
| VTK | 9 | the modules of the writers, from `CommonCore` to `FiltersGeneral` |
| OpenMP | | used when found |
| SLEPc | the release of PETSc | optional: `fall_n::ModalAnalysis` and `fall_n::BucklingAnalysis` need it. Found through `pkg-config` |

The configure step stops with an error when PETSc is older than 3.22. The tolerance
setters of older releases read `PETSC_DETERMINE` and `PETSC_UNLIMITED` differently from the
way the solver profiles use them.

SLEPc {cite:p}`HernandezRomanVidal2005_SLEPc` is optional. Its release must be the one of
PETSc, 3.24 with 3.24, and the configure step reports the one it found and whether it is used.
Without it the library builds and installs whole, `<fall_n/fall_n.hh>` leaves the two
analyses out, and a program that includes the header of one stops with an `#error` that says so.
The packages are `mingw-w64-ucrt-x86_64-slepc` in MSYS2 and `slepc-dev` in Debian. `SLEPC_DIR`
names an installation in another place, and `-DFALL_N_USE_SLEPC=OFF` leaves SLEPc out.

## Windows with MSYS2 UCRT64

Install the toolchain and the dependencies from an MSYS2 UCRT64 shell.

```bash
pacman -S --needed mingw-w64-ucrt-x86_64-{toolchain,cmake,ninja,pkgconf,msmpi,eigen3,fast_float,nlohmann-json,vtk,tbb,petsc}
```

The `msmpi` package provides the headers and the import library of MS-MPI. The programs
also need the Microsoft MPI runtime, `msmpi.dll`, which comes from Microsoft. One way to
install it is with `winget`.

```powershell
winget install Microsoft.msmpi
```

The runtime installs `msmpi.dll` into `System32` or into `C:\Program Files\Microsoft MPI\Bin`.
The CI lane looks for it in these two directories and adds the one it finds to `PATH` before
it runs the tests.

Build from PowerShell with the UCRT64 tools first on `PATH`, then run the unit tests.

```powershell
$env:Path = "C:\msys64\ucrt64\bin;" + $env:Path
cmake --preset release
cmake --build --preset release --target fall_n_unit_tests
ctest --test-dir build-release -L unit --output-on-failure
```

MSYS2 names the PETSc module of `pkg-config` `petsc-dmo` (double precision, MPI,
optimized), and the build finds it under that name. With MinGW-w64 GCC the target
`fall_n::fall_n` links `stdc++exp`, compiles with `-Wa,-mbig-obj` and predefines two VTK
template guards, because the MinGW VTK libraries do not export some inline template
members. A project that links the target gets these settings with it.

## Linux

Any distribution with GCC 14 and PETSc 3.22 or newer works. Debian 13 ships both, and the
Linux CI lanes run in a Debian 13 container.

```bash
sudo apt-get install g++-14 cmake ninja-build pkg-config libopenmpi-dev openmpi-bin \
  libeigen3-dev libvtk9-dev petsc-dev
export PETSC_DIR=/usr/lib/petsc
cmake --preset release -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14
cmake --build --preset release --target fall_n_unit_tests
ctest --test-dir build-release -L unit --output-on-failure
```

`PETSC_DIR` and, for a PETSc built in place, `PETSC_ARCH` point `pkg-config` at
`$PETSC_DIR/$PETSC_ARCH/lib/pkgconfig`. Without them `pkg-config` searches its default
paths for a module named `PETSc`, `petsc`, `petsc-dmo` or `petsc-dso`.

## Presets

`CMakePresets.json` defines these configure presets. All use Ninja and write
`compile_commands.json`.

| Preset | Build directory | Settings |
|---|---|---|
| `dev` | `build-dev` | Release, `FALL_N_ASSERTS=ON`, `FALL_N_WERROR=ON`, precompiled headers |
| `release` | `build-release` | Release |
| `debug` | `build` | Debug, `FALL_N_WERROR=ON` |
| `relwithdebinfo` | `build-rwdi` | RelWithDebInfo |
| `tooling` | `build-tooling` | as `release`, without precompiled headers, `FALL_N_WERROR=ON` |
| `ci-linux` | `build-ci` | Release, `gcc-14` and `g++-14`, `FALL_N_ASSERTS=OFF`, `FALL_N_WERROR=OFF`, `CMAKE_VERIFY_INTERFACE_HEADER_SETS=ON` |

Every configure preset except `relwithdebinfo` has a build preset of the same name. The test
presets `unit`, `fast` (unit and integration) and `all` run in the build directory of
`debug`, and `ci-linux` runs the unit and integration tests of `build-ci`.

```bash
cmake --preset debug
cmake --build build --target fall_n_unit_tests
ctest --preset unit
```

Release builds define `NDEBUG`, which silences `assert()`. `FALL_N_ASSERTS=ON` removes
`-DNDEBUG` from the Release and RelWithDebInfo flags so that every assertion stays live. The
other options, their defaults and the targets are listed in {doc}`../reference/cmake`.

## Tests

`ctest` selects tests by label. The cost labels are `unit` (under 3 s), `integration` (3 to
60 s) and `slow` (over 60 s), which no test of 0.1.0 carries. The aggregate targets
`fall_n_unit_tests`, `fall_n_integration_tests`, `fall_n_slow_tests` and `fall_n_all_tests`
build exactly the executables that each label runs.

```bash
ctest --test-dir build-release -L unit --output-on-failure
ctest --test-dir build-release -L "unit|integration" --output-on-failure
```

Other labels select the tests on several MPI ranks (`mpi`), the installation of the package
with a project that uses it (`consumer`), and the compile checks of the combinations that the
library rejects (`compile`). Each test also carries the label of its namespace, so
`ctest -L mat` runs the tests of `fall_n::mat`. A test writes its files under
`test_output/<test name>/` of the build directory. The inventory is in
{doc}`../reference/tests`.

On Linux the CI lanes set `OMP_NUM_THREADS=1`. The OpenMP loops of the library use the
default team size of the OpenMP runtime, which this variable sets, and so does
`fall_n::fe2::OpenMPExecutor` built without a team size.

## Examples

`FALL_N_BUILD_EXAMPLES` builds the programs of `examples/`. It is on by default when fall_n is
the top-level project. Each program is the target `fall_n_example_<name>` and the test
`example.<name>` with the label `example`.

```bash
cmake --build build-release --target fall_n_example_cube_linear
ctest --test-dir build-release -L example --output-on-failure
```

## This documentation

The site builds with Sphinx from `docs/`, and its API pages come from the Doxygen XML of
`include/`. The Python packages are pinned in `docs/requirements.txt`. Doxygen is a native
program, from `apt install doxygen` on Debian and Ubuntu or from the package
`mingw-w64-ucrt-x86_64-doxygen` on MSYS2 UCRT64. The paths of `docs/Doxyfile` are relative to
`docs/`, so Doxygen runs from there.

```bash
python -m pip install -r docs/requirements.txt
cd docs && doxygen Doxyfile && cd ..
sphinx-build -W --keep-going -b html docs docs/_build/html
```

`-W` turns every warning into an error. When the XML is missing, `docs/conf.py` runs Doxygen
itself before it reads the pages. A CMake build configured with `-DFALL_N_BUILD_DOCS=ON` has
the target `docs`, which runs both steps and writes the site to `<build>/docs/html`:

```bash
cmake --preset release -DFALL_N_BUILD_DOCS=ON
cmake --build --preset release --target docs
```

```{note}
The degree-of-freedom section of a `fall_n::Model` spans the whole DMPlex chart, cells
included, and not only the vertices. This works around a defect of
`PetscSectionSetConstraintIndices` in PETSc up to 3.24, which indexes its per-point storage
with the point instead of its offset from the start of the chart. The cells keep zero
degrees of freedom. {doc}`../explanation/limitations` lists this with the other known
limitations.
```
