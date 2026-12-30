# Versions and support

This page says how fall_n numbers its releases, where the changes of each release are listed,
how the files that it writes are versioned, which toolchains it supports and where to report a
problem.

## Version numbers

The version numbers follow [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html).
In the 0.y series any minor release may change the public interface, and a program written
against 0.3 may need changes to build against 0.4. Under Semantic Versioning a patch release
(0.3.x) fixes defects and keeps the interface.

The build writes the version into `fall_n/version.hh`: the macros `FALL_N_VERSION_MAJOR`,
`FALL_N_VERSION_MINOR`, `FALL_N_VERSION_PATCH` and `FALL_N_VERSION`, and the function
`fall_n::version()`. The installed CMake package accepts a request for the same minor version
only, so `find_package(fall_n 0.3)` finds any 0.3.x and no other.

## The changelog

`CHANGELOG.md` at the root of the repository lists the notable changes of each release in the
format of [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/). The site shows it as
{doc}`../reference/changelog`. Each release has the sections Added, Changed, Changed (output),
Removed, Fixed and Known limitations.

- **Changed (output)** lists the changes of the strings and values that the library writes to
  files and to the log.
- An entry marked **Changes results** can change the numbers that a program computes or
  writes. A user who compares results across releases reads those entries first.
- **Known limitations** lists what the release does not support or supports in part, with the
  experimental parts. After 0.1.0 it lists the ones that came or went with the release.
  {doc}`limitations` has all those of this version.

0.3.0 is the first version made for release. The changelog keeps the sections of the two before
it, which were development versions: 0.1.0 had the release candidates `v0.1.0-rc.1` to
`v0.1.0-rc.3`, and 0.2.0 is the internal tag `v0.2.0`. The section of 0.1.0 compares that
version with the snapshot that precedes it, described below.

## Output schemas

The strings that fall_n writes, VTK array names, CSV headers, manifest keys and the labels of
enumerations, form a schema apart from the C++ names ({doc}`../dev/style`, "Strings written to
files"). Labels are `snake_case`, a unit suffix in SI spelling ends a quantity
(`base_shear_MN`), and the one fallback label is `unknown`. Each enumeration has one table of
labels that feeds `to_string`, `from_string` and the documentation, and no output string
carries a C++ type name or a file name.

Each output family carries its schema identifier, `"schema": "fall_n.<family>/1"`. The
families are `fall_n.vtk.model/1`, `fall_n.vtk.frame/1`, `fall_n.vtk.local/1`,
`fall_n.vtk.curve/1`, `fall_n.csv.recorder/1`, `fall_n.csv.fiber/1`, `fall_n.csv.curve/1`,
`fall_n.csv.xfem_cells/1` and `fall_n.csv.xfem_planes/1`.
{doc}`../reference/formats` describes them.

The test `io.schema` prints every label table, VTK legend, CSV column list, option prefix and
schema identifier and compares the list line by line with `tests/data/schema.txt`, so a change
of an output string fails the test until that file records it. After 0.1.0, a change of a
string raises the version of its schema (`/1` becomes `/2`) and has an entry under
"Changed (output)".

## Supported toolchain

fall_n is header-only, and a program that uses it needs the toolchain and the libraries below
({doc}`../guides/install` has the commands).

| Component | Requirement |
|---|---|
| C++ compiler | GCC 14 or later, in ISO C++23 without GNU extensions |
| CMake | 3.25 or later, and Ninja |
| MPI | an MPI implementation; the continuous integration uses Microsoft MPI on Windows and Open MPI on Linux |
| PETSc | 3.22 or later |
| Eigen | 3.4 |
| VTK | 9 |
| OpenMP | optional, used when CMake finds it |

The continuous integration runs these lanes on every pull request and every push to `main`:

| Lane | What it does | Blocks a change |
|---|---|---|
| lint | format, licensing, metadata, include layers, umbrella headers, no direct print, naming and comment rules | yes |
| API reference | Doxygen over `include/`, failing on any undocumented public entity | yes |
| Linux, GCC 14, PETSc 3.22 | Debian 13, unit and integration tests, tests on several MPI ranks, examples, the reference benchmarks, the build of the performance probes, the installed package, compile checks, every header compiled on its own | yes |
| Windows, MSYS2 UCRT64 | the packages of MSYS2 with the `dev` preset (assertions live, warnings as errors), unit and integration tests, tests on several MPI ranks, the installed package | yes |
| Linux, Clang, Debug | Clang with the assertions of libstdc++, unit tests | yes |

No lane compares the outputs of a change with those of the commit before it. The maintainers
make that comparison before a change lands ({doc}`verification`). No test takes longer than 60 s, so
no lane runs the label `slow`.

The Linux lane builds against PETSc 3.22, the oldest version that fall_n supports, and the
Windows lane takes the version that MSYS2 ships. A separate scheduled workflow runs the unit and integration tests
under the address and undefined-behavior sanitizers every night and a coverage report every
week.

### Warnings

The CMake option `FALL_N_WERROR` turns compiler warnings into errors and is off by default
({doc}`../adr/0015-conventions-of-v0-1-0`). A compiler that warns differently from the
reference toolchain therefore does not break the build of a user. The presets `dev`, `debug`
and `tooling` and the Windows lane turn it on, so the reference toolchain stays free of
warnings. {doc}`../reference/cmake` lists the options.

## The snapshot that precedes 0.1.0

The branch `master` is frozen. It keeps the code as it was before version 0.1, and so does
the tag `campaigns-2026-09`. Development happens on `main`. Results computed with that snapshot
are reproduced by building the tag, not this release, whose numbers differ where the
changelog marks **Changes results**. This release has no compatibility aliases for the names
of the snapshot, so a program written against it is ported by hand
({doc}`../guides/migrate`). It receives no fixes, and the maintainers give no support for
building it. The versions before 0.1 remain under the GNU General Public License,
version 3 or later. This version is under the Mozilla Public License 2.0.

The public history of the repository was rewritten before the first release.
{doc}`../history` says what changed, what did not, and how each commit identifier from before
the rewrite maps to the one after it.

## Reporting problems

`SUPPORT.md` and `SECURITY.md` at the root of the repository say where to ask. The maintainers
give help through GitHub as time allows.

- Before asking, read the README and the examples, the documentation of this site, the known
  limitations of the changelog, and the open and closed
  [issues](https://github.com/sechavarriam/fall_n/issues).
- A question on how to use fall_n goes in an issue whose short title states the question. A
  wrong result, a crash or a build failure goes in an issue with the bug report form. A feature
  or a change of the interface goes in an issue with the feature request form.
- A good report names the version or commit of fall_n, the operating system, the compiler and
  the PETSc version, and includes the smallest program or input that shows the problem, with
  its output.
- Help with the model of a particular structure, the choice of material parameters or the
  interpretation of results is outside what the maintainers offer.

A vulnerability is reported privately through GitHub, never in a public issue. The
**Security** tab of the repository has a **Report a vulnerability** form, and only the
reporter and the maintainers see the report. The report names the versions of fall_n, the operating
system, the compiler, MPI and PETSc, the input or the smallest program that shows the problem,
and what an attacker can achieve with it. The maintainers acknowledge it there, agree on a date
for disclosure, and publish an advisory with the fix. Security fixes go to the latest release
of the 0.y series and to `main`. An input file that makes a program read or write out of bounds,
or run code, is a vulnerability. A wrong result or an exception on a malformed input is an
ordinary bug for an issue. Conduct is reported privately as the code of conduct of the
repository says.
