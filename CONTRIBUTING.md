# Contributing to fall_n

Thank you for considering a contribution. This file is the short version;
the documentation site under [docs/](docs/index.md), in particular the guides
to add a material or an element and the explanation of the architecture, and the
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

`CMakePresets.json` lists the configure presets (`dev`, `release`, `debug`,
`relwithdebinfo`, `tooling`, `ci-linux`) and the test presets (`unit`, `fast`,
`all`).
The aggregate targets `fall_n_unit_tests`, `fall_n_integration_tests`,
`fall_n_slow_tests` and `fall_n_all_tests` build exactly the executables
that `ctest -L <label>` runs.

## Tests

Every test lives in `tests/<ns>/<topic>.cpp` and is registered with
`fall_n_test(<ns> <topic>)` in `tests/CMakeLists.txt`, which gives it the
CTest name `<ns>.<topic>`, a cost label (`unit`, `integration`, `slow`) and
the label of its namespace. No test of 0.1.0 takes over 60 s, so `slow` is
empty. A change to a solver,
an element or a material must keep `ctest -L unit` green and should add
a test that pins the property it introduces. A PASSED line must be backed
by a live assertion; do not write `check(true, ...)`.

Warnings are errors in the development toolchain (`FALL_N_WERROR=ON`).

## Style

- Express contracts as C++20/23 concepts and resolve polymorphism at
  compile time. Reach for runtime type erasure only where a heterogeneous
  container genuinely needs it. CRTP is reserved for static mixins that
  inject operations into strong types (ADR 0015); a contract is a concept.
- Put compile-time knowledge in the type system (kinematic formulation,
  work-conjugate pairing, the interface an element calls) rather than in
  runtime flags.
- Constitutive and model state advance through explicit commit, rollback
  and checkpoint chains.
- Headers are self-contained and header-first; PETSc handles live in the
  RAII wrappers of `include/fall_n/petsc`.
- Names and comments follow [docs/dev/style.md](docs/dev/style.md), which
  `tools/naming/check.py` and `tools/lint/comments.py` check.

A design change that touches one of these rules needs a new record in
`docs/adr` following the existing numbering.

C++ files follow `.clang-format`, and CI checks them with clang-format 21.1.8, the
version pinned in `tools/requirements.txt`; other versions lay out some constructs
differently. Install it with `py -3.12 -m pip install -r tools/requirements.txt`, run
`clang-format -i` on the files you change, and check the whole tree as CI does with
`git ls-files '*.hh' '*.h' '*.cpp' | xargs clang-format --dry-run --Werror`.

## Submitting changes

Open a pull request against `main` with a focused diff, the tests that
cover it, an entry in [CHANGELOG.md](CHANGELOG.md) and a short description of
the property it protects. The branch `master` is frozen and takes no
changes. Commit messages follow Conventional Commits in English and state
what changed and why, in the imperative mood. Older commit messages of the
history are in Spanish and stay as they are.

## License

Contributions are accepted under the Mozilla Public License, version 2.0, as
stated in [LICENSE](LICENSE). The validation evidence under
`doc/figures/validation_reboot/` and the code of conduct are CC-BY-4.0, the
vendored `tests/support/doctest.h` is MIT, and everything else is MPL-2.0.
Each file says so in two SPDX lines at its top, or through `REUSE.toml` when
it cannot hold a comment, and CI runs `reuse lint`.

## Assertions in optimized builds

CMake's Release and RelWithDebInfo flags define `NDEBUG`, which silences
`assert()`. `-DFALL_N_ASSERTS=ON` strips `-DNDEBUG` so that every assertion
stays live; the `dev` preset and the Windows CI lane set it. The Linux CI lane
builds with `NDEBUG` on purpose, so that no test depends on `assert()`.
