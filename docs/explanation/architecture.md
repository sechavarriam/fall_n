# Architecture and layers

fall_n is a header-only C++23 library. Its contracts are C++ concepts, so the compiler checks
which element accepts which kinematic formulation and constitutive space. Run-time
polymorphism appears only where one container holds objects of different types. PETSc objects
are owned by RAII wrappers, solvers take their settings as values, diagnostics go through one
message log, and every exception of the library has one base type. This page describes these
choices. The decision records in {doc}`../adr/index` give the reasons and the alternatives
that were weighed.

## Namespaces and layers

All public code lives in namespace `fall_n`. Each entity outside the root lives in one
namespace of a closed list, and each namespace is a layer with a rank. A header includes only
headers of its own layer or of a lower one.

| Rank | Namespace | Content |
|---|---|---|
| 0 | `util` | utilities, the message log, timers, the error type and the version |
| 1 | `petsc` | RAII wrappers over PETSc objects and the PETSc session |
| 2 | `optim` | metaheuristics (cultural algorithm, CMA-ES) |
| 3 | `math` | tensors, interpolation bases, static condensation |
| 4 | `gauss` | quadrature rules |
| 5 | `geom` | reference cells, integration points, section shapes |
| 6 | `mesh` | nodes, cells, the DMPlex mesh and the MSH reader (`Domain`, `Node`) |
| 7 | `bc` | loads, constraints, selectors and accelerograms |
| 8 | `kin` | kinematic formulations (`kin::beam`, `kin::shell`) |
| 9 | `mat` | constitutive laws, material instances and sections (`Material`) |
| 10 | `rc` | reinforced-concrete sections and moduli |
| 11 | `elem` | elements and the frame builder (`Element`, `FiniteElement`) |
| 12 | `xfem` | the cracked continuum and its cohesive laws |
| 13 | model | `Model` and the other headers at the root of `include/fall_n/` |
| 14 | `solve` | solver controls, profiles, continuation and the analyses |
| 15 | `io` | VTK (`io::vtk`), CSV and recorders |
| 16 | `fe2` | two-scale analysis (`fe2::history`) |

The subnamespaces are `beam`, `shell`, `msh`, `vtk`, `bordered`, `history` and `detail`.
`detail` holds what is not public, and the API reference leaves it out.

```{mermaid}
flowchart TB
    subgraph two["two scales"]
        fe2["16 fe2"]
    end
    subgraph analyses["model, analyses and output"]
        direction LR
        model["13 model"]
        solve["14 solve"]
        io["15 io"]
    end
    subgraph elements["elements"]
        direction LR
        elem["11 elem"]
        xfem["12 xfem"]
    end
    subgraph laws["constitutive laws"]
        direction LR
        mat["9 mat"]
        rc["10 rc"]
    end
    subgraph discrete["discretization"]
        direction LR
        mesh["6 mesh"]
        bc["7 bc"]
        kin["8 kin"]
    end
    subgraph numerics["numerics"]
        direction LR
        math["3 math"]
        gauss["4 gauss"]
        geom["5 geom"]
    end
    subgraph base["base"]
        direction LR
        util["0 util"]
        petsc["1 petsc"]
        optim["2 optim"]
    end
    two -- includes --> analyses -- includes --> elements -- includes --> laws
    laws -- includes --> discrete -- includes --> numerics -- includes --> base
```

The headers at the root of `include/fall_n/` belong to the layer of their noun. `Domain.hh`
and `Node.hh` are in `mesh`, `Material.hh` in `mat`, `Element.hh` and `FiniteElement.hh` in
`elem`, `Model.hh` in the model layer, the analyses in `solve`, and `Error.hh` and
`version.hh` in `util`, so every layer may include them. `tools/naming/check_layers.py`
reads the layer of each header from its directory and reports every include that points to a
higher layer and every cycle between namespaces. The continuous integration runs it with
`--strict`, which fails on either. The naming rules that go with the layers are in
{doc}`../dev/style`.

## Root nouns and umbrella headers

The root of the namespace holds the most used nouns: `fall_n::Domain`, `fall_n::Node`,
`fall_n::Material`, `fall_n::Element`, the concept `fall_n::FiniteElement`, `fall_n::DofMap`,
`fall_n::Model` with its alias `fall_n::FrameModel<dim>`, and the six analyses `fall_n::LinearAnalysis`,
`fall_n::NonlinearAnalysis`, `fall_n::DynamicAnalysis`, `fall_n::ExplicitAnalysis`,
`fall_n::ModalAnalysis` and `fall_n::BucklingAnalysis`. The function `fall_n::transfer_state`
lives there too, because it joins two models.

Every header includes what it uses and compiles on its own
({doc}`../adr/0004-header-first-self-contained`). The Linux lane of the continuous
integration compiles every published header alone. Each namespace also has an umbrella
header, `<fall_n/mat.hh>` for `mat` and so on, that declares nothing and includes the public
headers of the namespace. `<fall_n/fall_n.hh>` includes the root headers and the umbrellas of
`util`, `petsc`, `math`, `gauss`, `geom`, `mesh`, `bc`, `kin`, `mat`, `elem`, `solve` and `io`.
The namespaces `rc`, `xfem`, `fe2` and `optim` have their own umbrellas and are included
apart. The tool `tools/umbrellas.py --check` fails when an umbrella misses a public header.

## Header-only packaging

The CMake target `fall_n::fall_n` is an interface library. It carries the include
directories, the C++23 requirement and the MPI, PETSc, Eigen and VTK dependencies, plus
OpenMP when CMake finds it. A program links it and compiles the headers it includes. The
build generates `fall_n/version.hh` with the macros `FALL_N_VERSION*` and
`fall_n::version()`. An installed fall_n is found with `find_package(fall_n 0.3)`, as the
consumer project of the test suite does:

```{literalinclude} ../../tests/consumer/CMakeLists.txt
:language: cmake
:start-at: find_package(fall_n 0.3 REQUIRED)
```

{doc}`../guides/cmake` explains the use from CMake, and {doc}`../reference/cmake` lists the
options and targets.

## Concepts for contracts

Contracts are concepts, resolved at compile time
({doc}`../adr/0001-concepts-over-inheritance`). `fall_n::FiniteElement` states what `Model`
and the analyses require of an element type: topology queries, the declaration of the
degrees of freedom, the assembly of K, f_int and K_T into PETSc objects, and `commit` and
`revert` of the material state. `mat::ConstitutiveLaw` states what a law provides, the
response `respond(in, out)` on its constitutive space, and `mat::LinearizableLaw` adds the
tangent of a solved trial. `mat::PointCriterion`, `solve::Control`, `solve::Steppable`,
`solve::Checkpointable` and `fe2::LocalModel` are other contracts of this kind. Optional
capabilities of elements, such as a local assembly kernel or a mass matrix, are separate
concepts in `elem/capabilities.hh` that the analyses test where they use them.

Each element family accepts a kinematic formulation through a concept that checks the members
the element calls ({doc}`../adr/0014-admissibility-as-interface-concepts`).
`elem::Continuum` requires `kin::Formulation`, `elem::Beam` requires `kin::beam::Formulation`
and `elem::Shell` requires `kin::shell::Formulation`. A formulation of another family lacks
those members, so the pairing does not compile. Two formulations have the interface and stay
outside what the release supports.

- `kin::shell::Corotational` is rejected by a `static_assert` of `elem::Shell` that names
  the limitation.
- The continuum `kin::Corotational` compiles with a warning at every use of the name, and
  `Model::setup` logs one warning for a model that holds such an element.

Other combinations are rejected in the same way: `mat::Plasticity` outside the compositions
its closed forms cover, a `mat::SectionLayout` whose fiber maps are not of its space, and an
`fe2::OpenMPExecutor` with a local model that is not declared thread safe. The compile
checks of the test suite (`ctest -L compile`) build one source per rejected combination and
match the diagnostic of GCC, and one source per family with the accepted combinations. The
list is in {doc}`../reference/tests`, and {doc}`limitations` gives the reasons.

### Static mixins

Inheritance is not used for dispatch. Decision record 0015 amends 0001 for one purpose: a
static mixin class, written with the curiously recurring template pattern (CRTP), may inject
operations into a strong type, which carries the data and the identity while the mixin
supplies the operations ({doc}`../adr/0015-conventions-of-v0-1-0`). Contracts, static
dispatch and interfaces stay concepts. The Voigt carriers `mat::Strain<N>` and
`mat::Stress<N>` derive from `mat::VoigtVector<N>`, a base parameterized by the number of
components and not by the derived type, so they are plain inheritance.

## Type-erased boundaries

A few containers must hold objects whose types differ at run time: a model that mixes element
types, a model of frames and shells, the material of an element whatever its law, and the
local model of a two-scale site. Only these boundaries erase the type
({doc}`../adr/0005-type-erasure-boundaries`). Behind each one the code stays statically
typed.

The open sets follow the external polymorphism pattern
{cite:p}`Cleeland1997_ExternalPolymorphism` as value-semantic type erasure
{cite:p}`Iglberger2023_DesignPrinciplesCpp`. The concrete type inherits nothing. A nested
virtual base class `Interface` declares the protocol, a class template `Holder<T>` adapts one
concrete type to it and owns the object, and the handle holds one `Holder` and gives it value
semantics. `Interface` is a virtual base class, not a C++ concept.

| Handle | Holds | Used by |
|---|---|---|
| `fall_n::Element<dim>` | any `FiniteElement` of that dimension, with its fields, its section snapshots and a downcast to the held type | a `Model` that mixes element types, such as a continuum with embedded bars or a wall with coupling beams, and `FrameModel<dim>`, which `elem::FrameBuilder` fills |
| `fall_n::Material<Space>` | one law, and through `mat::Block<Space>` the points that it makes | the material of an element, a fiber or a local model |
| `fe2::LocalVariant` | `fe2::XfemLocal` or `fe2::ContinuumLocal` with one of four cell kinematics | a two-scale site whose local model is chosen at run time |

`Element` copies the element deeply, material state included, and pays one virtual call per
member call ({doc}`../adr/0027-one-handle-for-any-element`). A model whose elements all have one type stores that type
directly and pays nothing. `Material` shares its holder, so a copy costs a pointer, and an
element pays one virtual call per point and per verb through `mat::Block`, or none when its
points are typed by the law. `mat::AnyRef`, which carries internal variables between points,
is the smallest form of erasure: an address and a `std::type_info`, read back with a checked
`as<T>()`.

Two sets are closed. A `Model<E1, E2>` lists its element types: `elem::ElementBlocks` holds one
contiguous block per type in a `std::tuple`, and `elem::ElementRef` stands for one element of any
of them, a `std::variant` of addresses with the members that the readers of a model use
({doc}`../adr/0028-a-closed-list-of-element-types`). `fe2::LocalVariant` is a closed
`std::variant` too, which the naming norm marks with the suffix `Variant`. The observers of the analyses (`solve::Observer`) are a virtual base class as well,
in the observer pattern {cite:p}`Gamma1995_GoFDesignPatterns`.

## PETSc objects and the session

Every PETSc handle that the library creates is owned by `petsc::OwnedHandle<T, Destroy>`, a
move-only template that calls the destroy function of its handle type
({doc}`../adr/0006-petsc-raii`). The aliases `petsc::OwnedVec`, `petsc::OwnedMat`,
`petsc::OwnedKSP`, `petsc::OwnedSNES`, `petsc::OwnedTS` and `petsc::OwnedSection` bind each
type to its destroy function. A destroy call drops one reference, so an object that other
code still references survives its owner.

`petsc::Session` initializes PETSc on construction and finalizes it on destruction. A
program declares it first in `main` and keeps every object that owns a PETSc handle in a
scope that ends before it, as every example does:

```{literalinclude} ../../examples/cube_linear/main.cpp
:language: cpp
:start-at: int main()
```

A session constructed while PETSc is already running owns nothing and finalizes nothing.
`FALL_N_PETSC_CHECK` turns a nonzero PETSc error code into a `petsc::Error`. Every PETSc call
of the library and of the examples passes its code to the macro, returns it to PETSc from a
callback, or, in a destructor, discards it explicitly. `tools/lint/petsc_checks.py` checks this
in the continuous integration. PETSc calls the library back from C frames (residuals,
Jacobians, monitors), and an exception must not cross them. Each callback therefore runs its
body inside `petsc::guard`, which keeps the exception and raises it again at the next check on
the same thread. A `fall_n::DomainError` thrown by a material inside a residual reaches SNES as
a domain error, so the line search shortens the step or the solve stops.

## Solver settings as values

PETSc solvers read their settings from a process-wide options database. fall_n runs many
solvers in one process, the macro solver and one local solver per two-scale site among them,
so it carries the settings in values instead ({doc}`../adr/0007-local-solver-configuration`).
A `solve::Profile` holds the SNES method and line search, the tolerances, the KSP and PC
and their tuning, and the analysis writes it into its own SNES before each attempt. The
library writes the global options database only for the ASM subdomain settings of a profile
with PETSc 3.24 or later, during the setup that creates the subdomain solvers, and restores it
afterwards. The options of the user (command line,
`PETSC_OPTIONS`, `.petscrc`) apply on top of the first profile of a list, and the solvers
that the library creates for its own use read only the options with their prefix.
{doc}`../guides/solver-options` lists the prefixes and the rules, and {doc}`solvers`
describes the profiles.

## Messages

The library writes nothing to the standard streams by itself. It reports diagnostics through
the message log of `util`: `fall_n::util::log` and the functions `util::debug`, `util::info`,
`util::warning` and `util::error`, each with a source and a formatted text. A program chooses
the lowest level that passes with `util::set_level` and the destination with
`util::set_sink`. By default warnings and errors go to `std::cerr` as
`fall_n <level> [<source>]: <text>` and the rest is dropped, so the step traces of the
analyses appear only with `util::set_level(util::Level::info)`. The log serializes the calls
to the sink, also when messages come from several threads.

`tools/lint/no_direct_print.py` enforces the rule in the continuous integration. It rejects
any use of `std::cout`, `std::cerr`, `printf`, the PETSc print functions or `std::print` to
standard output under `include/`. The exceptions are the default sink and the functions whose
purpose is to print, such as the `print_parameters` members of the laws. These take a
`std::ostream&` with `std::cout` as default argument and are listed in
`tools/lint/print_api.txt`.

## Errors

Every exception that fall_n throws is a `fall_n::Error`, derived from `std::runtime_error`.
`kind()` returns a `fall_n::ErrorKind`.

| Kind | Meaning |
|---|---|
| `input` | a value that the user gave is invalid, such as E ≤ 0 for `mat::Plasticity` |
| `usage` | a precondition or the call order is broken, such as `Model::set_prescribed` before `Model::setup()` |
| `unsupported` | a combination that the library does not implement, such as a binary MSH file |
| `io` | a file cannot be opened, read or written |
| `petsc` | a PETSc call failed, and the exception is a `petsc::Error` |
| `domain` | a trial state outside a material's domain, and the exception is a `fall_n::DomainError` |

`what()` starts with the qualified name of the function or class that throws. Exceptions of
the standard library and of Eigen pass through unchanged. A solve that does not converge is
not an error. The analyses return it in their reports (`solve::StepReport`,
`solve::ArcReport`, `fe2::CouplingReport`) and never throw it. A material throws
`DomainError` when it has no response for a trial strain, and the solvers catch that type to
shorten the step, as {doc}`state` describes. The test `util.error` checks the hierarchy.

No header ends the process or reads its environment. `tools/lint/no_process_calls.py` rejects
`std::exit`, `std::abort` and their relatives under `include/` in the continuous integration,
and also `getenv`, `setenv` and `_putenv`.

An example holds for a program outside the tree. `tools/lint/public_names.py` rejects, under
`examples/` and `tests/consumer/`, the internal headers, the names of a `detail` namespace and
an opened `namespace fall_n`. The interior penalty and the element-free Galerkin examples add a
discretization of their own under that rule.

## Decision records

The records in {doc}`../adr/index` state each decision with its context. Record 0015 adopts
the conventions of this release, amends 0001 and supersedes records 0010 to 0013. Some records
name entities by the names of their context, and {doc}`../reference/name-map` maps those names
to the ones of this release.
