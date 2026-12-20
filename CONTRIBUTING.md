# Contributing to fall_n

Thank you for considering a contribution. This file is the short version;
the developer guide in [docs/contributing.md](docs/contributing.md) and the
architecture decision records in [docs/adr](docs/adr/index.md) carry the
reasoning behind each rule.

## Building

The reference toolchain is GCC 14 or later with CMake 3.25 or later and
Ninja. Dependencies are MPI, PETSc (with TAO), Eigen3 and VTK; OpenMP is
used when available.

On Windows the build runs from PowerShell against the MSYS2 UCRT64
toolchain:

```powershell
$env:Path = "C:\msys64\ucrt64\bin;" + $env:Path
cmake --preset release            # Ninja, Release, build-release/
cmake --build build-release --target fall_n_unit_tests
ctest --test-dir build-release -L unit --output-on-failure
```

On Linux the same presets apply from any shell:

```bash
cmake --preset debug              # Ninja, Debug with -Werror, build/
cmake --build build --target fall_n_unit_tests
ctest --preset unit
```

`CMakePresets.json` lists the configure presets (`debug`, `win-debug`,
`release`, `relwithdebinfo`) and the test presets (`unit`, `fast`, `all`).
The aggregate targets `fall_n_unit_tests`, `fall_n_integration_tests`,
`fall_n_slow_tests` and `fall_n_all_tests` build exactly the executables
that `ctest -L <label>` runs.

## Tests

Every test is registered through `fall_n_add_test` in `CMakeLists.txt`
with a cost label (`unit`, `integration`, `slow`). A change to a solver,
an element or a material must keep `ctest -L unit` green and should add
a test that pins the property it introduces. A PASS line must be backed
by a live assertion; do not write `check(true, ...)`.

Warnings are errors in the development toolchain (`FALL_N_WERROR=ON`).

## Style

- Express contracts as C++20/23 concepts and resolve polymorphism at
  compile time. Reach for runtime type erasure only where a heterogeneous
  container genuinely needs it. Do not introduce CRTP; the tree contains
  none.
- Put compile-time knowledge in the type system (kinematic formulation,
  work-conjugate pairing, the interface an element calls) rather than in
  runtime flags.
- Constitutive and model state advance through explicit commit, rollback
  and checkpoint chains.
- Headers are self-contained and header-first; PETSc handles live in the
  RAII wrappers of `src/petsc`.

A design change that touches one of these rules needs a new record in
`docs/adr` following the existing numbering.

C++ files follow `.clang-format`, and CI checks them with clang-format 21.1.8, the
version pinned in `tools/requirements.txt`; other versions lay out some constructs
differently. Install it with `py -3.12 -m pip install -r tools/requirements.txt`, run
`clang-format -i` on the files you change, and check the whole tree as CI does with
`git ls-files '*.hh' '*.h' '*.cpp' | xargs clang-format --dry-run --Werror`.

## Submitting changes

Open a pull request against `master` with a focused diff, the tests that
cover it and a short description of the property it protects. Commit
messages state what changed and why, in the imperative mood.

## Licence

Contributions are accepted under the Mozilla Public License, version 2.0, as
stated in [LICENSE](LICENSE). The validation evidence under
`doc/figures/validation_reboot/` is CC-BY-4.0, and everything else MPL-2.0.
Each file says so in two SPDX lines at its top, or through `REUSE.toml` when
it cannot hold a comment, and CI runs `reuse lint`.

## Assertions in optimized builds

CMake's Release and RelWithDebInfo flags define `NDEBUG`, which silences
`assert()`. The CI unit lane and any audit of the tests configure with
`cmake --preset release -DFALL_N_ASSERTS_IN_RELEASE=ON`, which strips
`-DNDEBUG` so that every assertion stays live.
