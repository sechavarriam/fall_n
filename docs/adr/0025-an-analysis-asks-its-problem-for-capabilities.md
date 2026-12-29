# ADR 0025 — An analysis asks its problem for capabilities

**Status:** accepted

## Context

The three analyses were templates of the type of their model with no written constraint. Each
one reached into `Model` for what it needed: the DM for its PETSc solver, the field of
prescribed values to form a right-hand side, the nodes of the domain to set initial conditions
and to read a displacement, the densities of the elements. A problem that was not a `Model`
could not enter an analysis, and a model that lacked an operation failed deep inside the body
of the analysis, with a message about a missing member.

The library is to admit discretizations that have no mesh of finite elements, and three
extensions are planned on top of it: its use from an interpreter, a graphical interface, and a
design module. A problem written in an interpreter has no C++ type for a template to take.

The cost of instantiating the analyses was measured. In a translation unit whose headers take
32 s, `LinearAnalysis` costs 0.5 s, `NonlinearAnalysis` 4.4 s, `DynamicAnalysis` 6.5 s, and a
second model type 7.3 s. Erasing the type of the problem is therefore not justified by the time
of compilation.

## Decision

An analysis takes its problem through a contract, in two forms that live together.

- **Capabilities.** A discrete problem offers operations, one concept each, in
  `<fall_n/solve/capabilities.hh>`: `solve::ResidualAssembling`, `solve::TangentAssembling`,
  `solve::StiffnessAssembling`, `solve::MassAssembling`, `solve::MassLumping`,
  `solve::DampingAssembling` and `solve::OperatorDamped`, `solve::GeometricAssembling`,
  `solve::HistoryCommitting`, `solve::StateCheckpointing`, `solve::LoadScalable`,
  `solve::TimeDependent` and `solve::StateInitializing`. Each analysis is constrained by the
  conjunction of the ones it uses, so a problem that lacks one does not compile with it, and
  the message names the capability.
- **The state in two slots is one capability.** `solve::HistoryCommitting` asks for its four
  operations: `set_trial(u)`, `commit(u)`, `revert()` and `unknowns(u)`, which writes the
  accepted unknowns.
- **Nothing else.** An analysis names no element, cell, node or pattern. What it took from
  `Model` outside the capabilities is optional or has left it. A problem with a `setup()` is
  set up, and one without is ready as it is. A problem with a `dm()` lends it to the PETSc
  solver, and one without is solved with the vectors and the matrices that it makes.
  `LinearAnalysis` forms its right-hand side as minus the residual at zero unknowns.
  `NonlinearAnalysis` reads the accepted state through `unknowns(u)`. `DynamicAnalysis` takes
  its initial state from `initial_state(u, v)` of the problem, and loses
  `set_initial_conditions`, `nodal_displacement` and `set_density`, which named a pattern, a
  node and the elements.
- **A handle for the problem whose type is not known.** `solve::Problem`, in
  `<fall_n/solve/Problem.hh>`, erases the type of a problem with one virtual call per
  operation, which is one per iteration of a solver and none per element. It has the
  operations of every capability. The optional ones forward when the problem behind the handle
  offers them, and `offers(solve::Capability)` tells which. An analysis over the handle asks in
  its setup for the ones it needs and fails there, with a usage error that names the missing
  capability, before it solves anything.
- **The handle borrows.** It keeps the address of the problem, as an analysis keeps the address
  of its model. A handle of a temporary does not compile.

The templates stay the default path: `NonlinearAnalysis analysis{model}` instantiates on the
type of the model, with no indirection and with the rejection at compile time. The handle is
for a program that chooses its problem at run time and for the boundary of an interpreter.

## Consequences

- **Easier:** a problem written outside the library, without a domain or a DM, enters any
  analysis whose capabilities it offers. The tests solve a chain of springs with the three
  analyses.
- **Easier:** a binding to an interpreter exposes one type, `solve::Problem`, for a problem
  defined in the interpreter, and a graphical interface asks a problem which analyses it
  admits.
- **Easier:** a discretization that is not a finite element mesh needs to offer the
  operations, and no analysis changes.
- **Easier:** a new analysis states its row of capabilities and is done. `ModalAnalysis` asks for
  a stiffness and a mass, and `BucklingAnalysis` for a geometric stiffness. `ExplicitAnalysis`,
  the central difference method, asks for the residual, the state in two slots, the lumped
  mass and the time, and is solved over a model, over a handle or over a chain of springs
  with the same code.
- **Harder:** a new operation of an analysis on its problem has to be a capability, with its
  concept, its entry in `solve::Problem` and its enumerator when it is optional.
- **Changes behaviour:** `LinearAnalysis` solves with the actions in time of its problem at the
  time that the problem holds, as `NonlinearAnalysis` does, because both take the finished
  residual. It read the loads of the model alone.
- **Changes behaviour:** a dynamic analysis of a model starts from the initial conditions of the
  pattern that the model holds, without a call. A program that sets its initial displacement
  or velocity replaces them.
- With the erased type the rejection of a missing capability moves from compile time to the
  setup of the analysis. A problem written in an interpreter reaches C++ through an adapter
  whose missing methods are known at run time only, so the rejection could not be earlier
  there.
- `LinearAnalysis` skipped the evaluation of the internal force for a model without prescribed
  values. The residual of a problem also carries its actions in time, so the contract cannot
  tell that case by the prescribed values alone. A problem says it itself: `load_driven()` is
  true when its load cases are its only action, and the analysis then takes
  `external_force(f)` and does not evaluate the elements. A problem without that query has
  its residual evaluated.

## Alternatives considered

- **Templates constrained by capabilities, and the erased handle as a witness in the tests
  only.** The library would not publish a handle before an interpreter needed it. Rejected by
  the author: the handle is published in 0.3.
- **Only the erased handle.** One compiled analysis for every problem. Rejected: the optional
  capabilities would all become queries at run time, against the rejection at compile time
  that the typed path gives, and the measured saving in compilation is small.
- **Handles by set of capabilities**, a template with one tag per capability, so that the
  rejection stays at compile time with the erased type too. Rejected by the author: one handle
  type per combination, and the interpreter would have to choose the combination when it
  binds.
- **One handle per family of analyses**, static, dynamic and eigenvalue. Rejected by the
  author: a new family would need a new handle in the library, and the options inside a
  family would still be queries at run time.
- **A handle that owns its problem, or that shares it.** Rejected by the author: a model is
  heavy and is not copied, and a shared pointer would force a C++ program to create its model
  on the heap for this one piece of the library.
- **Keeping `set_initial_conditions`, `nodal_displacement` and `set_density` in
  `DynamicAnalysis` as constrained members.** No program would change. Rejected by the author:
  the analysis would keep naming nodes and a pattern, and those members would not exist over
  the handle.
