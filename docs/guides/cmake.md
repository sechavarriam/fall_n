# Use fall_n from CMake

A project outside the fall_n tree uses an installed copy through `find_package`. The
package provides one header-only target, `fall_n::fall_n`, which carries the include
directories, the C++23 requirement and the dependencies.

## Install

Build fall_n once ({doc}`install`), then install it under a prefix of your choice.

```bash
cmake --install build-release --prefix <dir>
```

The installation holds the headers under `<dir>/include/fall_n/`, the generated
`fall_n/version.hh` among them, and the package files `fall_nConfig.cmake`,
`fall_nConfigVersion.cmake` and `fall_nTargets.cmake` under `lib/cmake/fall_n` of the prefix.
The library directory follows `CMAKE_INSTALL_LIBDIR`, and the cache variable
`FALL_N_INSTALL_CMAKEDIR` moves the package files elsewhere.

## Find the package

Put the prefix in `CMAKE_PREFIX_PATH` when you configure the project.

```bash
cmake -S . -B build -G Ninja -DCMAKE_PREFIX_PATH=<dir>
```

The project asks for the package with its version, links the target and registers the VTK
object factories. This is the project of the test `consumer.build`:

```{literalinclude} ../../tests/consumer/CMakeLists.txt
:language: cmake
:start-at: cmake_minimum_required
```

`find_package(fall_n 0.3)` accepts any 0.3.z release and no other. Within the 0.y series a
minor release may change the public interface, so the version file of the package declares
compatibility within one minor version only.

`vtk_module_autoinit` registers the VTK object factories that the writers of
`fall_n::io::vtk` need. CMake does not propagate it through `target_link_libraries`, so the
project calls it for each executable that links `fall_n::fall_n`.

## What the target carries

`fall_n::fall_n` is an `INTERFACE` target. A target that links it gets these requirements.

- The feature `cxx_std_23` and the include root of the installed headers, so a program writes
  `#include <fall_n/...>`.
- `MPI::MPI_CXX`, `PkgConfig::PETSC`, `Eigen3::Eigen` and the VTK modules of the writers, and
  `OpenMP::OpenMP_CXX` when the fall_n build found OpenMP.
- With MinGW-w64 GCC on Windows, the library `stdc++exp`, the option `-Wa,-mbig-obj` and the
  definitions `VTK_AOS_DATA_ARRAY_TEMPLATE_EXTERN` and `VTK_GDA_TEMPLATE_EXTERN`.
- The definitions `PETSC_FUNCTION_NAME_CXX` and `PETSC_CXX_RESTRICT` when the PETSc that fall_n
  was built against lacks them, as a PETSc configured for C does.

`find_package(fall_n)` finds the dependencies before it defines the target, the same way the
fall_n build found them. It looks for MPI, for PETSc through `pkg-config` under the module
names `PETSc`, `petsc`, `petsc-dmo` and `petsc-dso`, for Eigen3, for the VTK components
`CommonCore`, `CommonDataModel`, `CommonExecutionModel`, `IOCore`, `IOXML`, `IOXMLParser`,
`IOLegacy`, `FiltersCore` and `FiltersGeneral`, and for OpenMP when the build used it. When
the environment variable `PETSC_DIR` is set, it points `pkg-config` at
`$PETSC_DIR/$PETSC_ARCH/lib/pkgconfig`, so the project should see the PETSc that fall_n was
built against.

## Headers

`<fall_n/fall_n.hh>` includes the root types (`fall_n::Domain`, `fall_n::Model`, the
analyses, the error type and the version) and the umbrellas of `util`, `petsc`, `math`,
`gauss`, `geom`, `mesh`, `bc`, `kin`, `mat`, `elem`, `solve` and `io`. The namespaces `rc`,
`xfem`, `fe2` and `optim` have their own umbrellas, such as `<fall_n/fe2.hh>`, which a program
includes apart. Each header also compiles on its own, so a program may include only the
headers it uses. The program of the consumer test checks the version and three small problems
against their closed form. The first is a material point under Hooke's law. The second is a
problem written in the program, with one unknown and no mesh, that `fall_n::NonlinearAnalysis`
solves. The third puts two models on one domain, and one of them carries a spring written in
the program as a term:

```{literalinclude} ../../tests/consumer/main.cpp
:language: cpp
:start-at: "#include <fall_n/Domain.hh>"
```

A program that builds a `fall_n::Domain`, a `fall_n::Model` or a PETSc object of its own starts
PETSc with a `fall_n::petsc::Session` declared first in `main` and keeps every object that owns
a PETSc handle in a scope that ends before the session does ({doc}`../tutorials/first-model`).
A program that only evaluates material points needs no session.

## The consumer test

The test pair `consumer.install` and `consumer.build`, with the label `consumer`, checks this
page on the Linux GCC and the Windows lanes of the CI. The first installs the build tree into
`consumer-prefix/` of the build directory. The second configures `tests/consumer` with that
prefix in `CMAKE_PREFIX_PATH` and the compilers of the fall_n build, builds it and runs the
program.

```bash
ctest --test-dir build-release -L consumer --output-on-failure
```

The options and targets of the fall_n build itself are listed in {doc}`../reference/cmake`.
