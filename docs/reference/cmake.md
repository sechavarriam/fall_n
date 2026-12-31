# CMake options and targets

fall_n needs CMake 3.25 or newer and a C++23 compiler. The project configures the
header-only library, its tests, examples and performance probes. {doc}`../guides/install`
gives the commands, and {doc}`../guides/cmake` the use of the installed package.

## Options

`cmake/FallNOptions.cmake` declares the options of the project.

| Option | Default | Effect |
|---|---|---|
| `BUILD_TESTING` | `ON` | the CTest suite under `tests/` (the standard option of CTest) |
| `FALL_N_BUILD_EXAMPLES` | `ON` when fall_n is the top-level project | the programs of `examples/` and their tests `example.<name>` |
| `FALL_N_BUILD_PERF` | `ON` when fall_n is the top-level project | the performance probes of `perf/` |
| `FALL_N_BUILD_BENCH` | `ON` when fall_n is the top-level project | the reference benchmarks of `bench/` and their tests `bench.<name>` ({doc}`benchmarks`) |
| `FALL_N_BUILD_DOCS` | `OFF` | adds the target `docs`, which runs Doxygen and `sphinx-build -W` and writes the site to `<build>/docs/html`, when both programs are found; otherwise the configure step warns (see {doc}`../guides/install`) |
| `FALL_N_USE_SLEPC` | `ON` | uses SLEPc when `pkg-config` finds it with the release of PETSc; `fall_n::fall_n` then links it and defines `FALL_N_WITH_SLEPC`, which `fall_n::ModalAnalysis` and `fall_n::BucklingAnalysis` need ({doc}`../guides/install`) |
| `FALL_N_WERROR` | `OFF` | compiler warnings become errors (`-Werror`, `/WX` with MSVC) |
| `FALL_N_ASSERTS` | `OFF` | removes `-DNDEBUG` from the Release and RelWithDebInfo flags, so that `assert()` stays live |
| `FALL_N_SANITIZE` | empty | a list passed to `-fsanitize=`, for example `address,undefined` |
| `FALL_N_COVERAGE` | `OFF` | instruments the build for gcov (`--coverage`), with atomic counters because some tests run several threads |
| `FALL_N_INSTALL_CMAKEDIR` | `<libdir>/cmake/fall_n` | directory of the package files under the install prefix |
| `CMAKE_DISABLE_PRECOMPILE_HEADERS` | `OFF` | `ON` turns off the precompiled header of the tests |

With GCC and Clang the project compiles with `-Wall -Wextra -Wpedantic` and always with
`-Werror=return-type`. With `FALL_N_WERROR` on, some diagnostics stay warnings:
`deprecated-declarations`, which marks each use of the experimental `kin::Corotational`
({doc}`../explanation/limitations`), and with GCC 15 or newer `array-bounds` and
`maybe-uninitialized`, which that compiler reports in false positives at `-O3`.

## Presets

`CMakePresets.json` holds the configure presets. Each has a build preset of the same name,
except `relwithdebinfo`.

| Preset | Build directory | Settings |
|---|---|---|
| `dev` | `build-dev` | Release, `FALL_N_ASSERTS`, `FALL_N_WERROR`, precompiled headers |
| `release` | `build-release` | Release |
| `debug` | `build` | Debug, `FALL_N_WERROR` |
| `relwithdebinfo` | `build-rwdi` | RelWithDebInfo |
| `tooling` | `build-tooling` | Release without precompiled headers, `FALL_N_WERROR` |
| `ci-linux` | `build-ci` | Release with GCC 14, `NDEBUG`, `CMAKE_VERIFY_INTERFACE_HEADER_SETS` |

The test presets `unit`, `fast` (unit and integration) and `all` run on the `debug`
configuration, and `ci-linux` runs the unit and integration tests of the Linux lane.

## Targets

| Target | What it is |
|---|---|
| `fall_n::fall_n` | the library: an interface target with the header set of `include/fall_n/` and the generated `fall_n/version.hh`, C++23, and the usage requirements `MPI::MPI_CXX`, `PkgConfig::PETSC`, `Eigen3::Eigen`, the VTK libraries and OpenMP when found. On Windows with GCC it adds `stdc++exp`, `-Wa,-mbig-obj` and two VTK definitions |
| `fall_n_example_<name>` | the program `examples/<name>/main.cpp`, with the test `example.<name>` |
| `fall_n_bench_patch`, `fall_n_bench_mms`, `fall_n_bench_plate` | the reference benchmarks `bench/<name>/main.cpp`, with the tests `bench.<name>` |
| `test_<ns>_<topic>` | the test `tests/<ns>/<topic>.cpp`, with the test `<ns>.<topic>` |
| `test_<ns>_rejects_<case>` | the compile check `tests/<ns>/rejects/<case>.cpp`, an object library outside `all`; its test `<ns>.rejects_<case>` builds it |
| `fall_n_unit_tests`, `fall_n_integration_tests`, `fall_n_slow_tests`, `fall_n_all_tests` | build exactly the test executables that `ctest -L <label>` runs |
| `fall_n_perf_hotpath`, `fall_n_perf_alloc`, `fall_n_perf_kernel` | the performance probes of `perf/`, which print timings and are not tests |
| `all_verify_interface_header_sets` | with `CMAKE_VERIFY_INTERFACE_HEADER_SETS=ON` (the `ci-linux` preset), compiles every published header on its own |

`cmake --install` installs the headers and the package files `fall_nConfig.cmake` and
`fall_nConfigVersion.cmake`. The version file declares `SameMinorVersion` compatibility, so
`find_package(fall_n 0.3)` accepts any 0.3.z and no other minor version.

## Tests

`cmake/FallNTesting.cmake` registers the tests.

- `fall_n_test(<ns> <topic> [LIBS FULL|CORE|EIGEN|VTK|NONE] [LABEL unit|integration|slow] [HEAVY])`
  builds `tests/<ns>/<topic>.cpp` as `test_<ns>_<topic>` and registers the CTest name
  `<ns>.<topic>` with two labels, its level and its namespace. The library tier selects the
  dependencies it links (FULL is MPI, PETSc, Eigen and VTK). `HEAVY` marks a test that compiles
  a continuum local model of `fe2`: with `FALL_N_SANITIZE` one compiler process takes up to
  10 GB there, and Ninja compiles those tests one at a time.
- `fall_n_compile_fail(<ns> <case> MATCH <regex>)` registers a source that the library must
  reject at compile time. The test passes only when the build fails with output that matches
  the expected diagnostic. `fall_n_compile_pass(<ns> <case>)` registers the positive control
  of a family. Both carry the labels `compile`, `<ns>` and `api`.
- `fall_n_example(<name>)` registers an example with the label `example`.
- `fall_n_bench(<name>)` builds `bench/<name>/main.cpp` as `fall_n_bench_<name>` and registers
  the test `bench.<name>` with the label `bench`, which runs the program with the path of
  `bench/<name>/reference.csv` as its argument.

The levels follow the time a test takes on its own in a Release build: `unit` under 3 s,
`integration` from 3 to 60 s, `slow` over 60 s. Other labels: `mpi` for the tests on several
MPI ranks, `consumer` for the install and the build of `tests/consumer` against it, and
`data` for a test that reads data the repository does not ship; such a test exits with code
77, which CTest reports as skipped, when the data are missing. Tests write their output under
`test_output/<test name>/` in the build directory. {doc}`tests` lists every test.
