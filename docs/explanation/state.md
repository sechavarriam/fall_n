# State and lifecycle

A nonlinear analysis takes steps that fail. A load increment diverges, a softening material
reaches a limit point, a local model of a two-scale site stops without a solution. The
recovery retries the step, shorter or with another solver, and it is safe only when the last
accepted state is intact. fall_n therefore separates the trial state of a step from the
committed state at every level: the material instance, the element, the model, the analysis
and the local models of {doc}`two-scales`. Decision record
{doc}`../adr/0003-state-discipline` states the decision.

## Trial and committed state of a material

The state of a material point is the pair of its strain and its committed internal variables
α. The law keeps none of it: `fall_n::Material` is the law, and the points that it makes keep
the state. The evaluations of a point are `const`. `stress(k)` and `tangent(k)` compute σ and
D at the trial strain k from the committed α and leave the point as it was, as the
return-mapping discipline of {cite:t}`SimoHughes1998_ComputationalInelasticity` requires. A
rejected trial leaves no trace.

Two members change the state.

- `commit(k)` accepts a converged strain. The point takes the variables that the law gives at
  k from the committed α. When an element already evaluated that strain, the commit promotes
  the trial that the evaluation left and the law is not evaluated again.
- `revert()` discards a trial that was not committed.

`revert()` does not undo a commit. A committed step is rolled back with a copy of the
points, which is what the checkpoints below hold. The accepted state alone, without the law
and the trial, is a `mat::History`, which `history()` gives and `take_history` puts back, in
the same points or in others with a law of their own. One meaning of commit and revert holds
across points, elements and models. `initial_tangent()` returns the tangent D₀ of the
virgin point, which no commit changes. The elements build their initial stiffness K_0 from
it.

The test `mat.state` drives every inelastic law of the library through the type-erased
`Material` after a committed history: Menegotto–Pinto steel, Kent–Park concrete, J2
plasticity with radial and Newton returns and in uniaxial stress, the cyclic and fixed crack
bands, the Ko–Bathe laws, finite-strain damage and a fiber section. It evaluates the response
at a trial strain A, then at an unrelated strain B, then at A again, and checks that stress and
tangent are bitwise the same. It also checks that `revert()` and the restore of a copy return
the response at A bitwise. The test `mat.commit_chain` follows the commit through J2
plasticity, the type-erased material and incremental SNES solves.

An element models `fall_n::FiniteElement`, whose `commit(u)` commits every material point at
the strain of the local field u and whose `revert()` reverts every material point. The test
`elem.state_revert` checks the chain through the element handles and after a converged SNES
solve.

## The model

`fall_n::Model` is to its displacement and its history what a material point is to its strain
and its variables. It keeps the displacement in two slots.

- `Model::displacement()` is the accepted displacement, with the prescribed values included.
  Only a commit and a restore write it, so a recorder or an exporter that reads it never sees
  a step that was not accepted.
- `Model::trial_displacement()` is the trial one: the field of the last evaluation, or the
  field that `Model::set_trial(u)` left without evaluating anything. Without a trial state it
  is the accepted displacement.

A vector of the library says which of two spaces it lives in ({doc}`../adr/0023-two-types-for-the-two-vector-spaces`).
A `petsc::Unknowns` has one entry per unknown, the layout of the vector of a solver: the
unknowns u, a residual and an external force live in it. A `petsc::DofField` has one entry per
degree of freedom, the constrained ones included, and is what an element reads. Neither is
built from a vector of the other space, and `petsc::to_dof_field` and `petsc::to_unknowns`
pass from one to the other.

An analysis works on the unknowns.

- `Model::add_internal_force(u, f)`, `Model::add_K_T(u, K)` and `Model::assemble_K_T(u, K)`
  evaluate the model at the unknowns u. They lift u into the trial slot, with the prescribed
  values, and the elements and the terms write their trial state there.
- `Model::commit(u)` accepts u, whatever state was evaluated last. The history of every
  element and of every term and the displacement are accepted together. The trial slot
  becomes the accepted one by an exchange of the arrays of the two vectors, which copies
  nothing and keeps every handle taken from `displacement()` valid.
- `Model::revert()` discards the trial displacement and the trial history. It does not undo a
  commit.

The load factor λ of the model is in the same two slots. `Model::set_load_factor` writes the
trial one, which the control law of a static path calls, `Model::load_factor()` is the
accepted one and `Model::trial_load_factor()` the trial one. A commit accepts it with the
displacement and the history, a revert returns to the accepted factor, and a checkpoint keeps
it. A model starts unloaded, with both at 0, and an analysis that follows another one on the
same model finds the load that the first one left accepted. A model with load cases
(`Model::load_case`) has one load factor per case, each in the two slots, and the forms of
the three members that take the name of a case write and read it.

The time of the actions of the model follows the same rule. `Model::set_time` writes the trial
time and evaluates the prescribed values at it, `Model::time()` is the accepted one and
`Model::trial_time()` the trial one. A commit accepts it, and a revert returns to the accepted
time and evaluates the prescribed values there. The state of a model is therefore the
displacement, the history, the load factor and the time, accepted and trial.

The prescribed values and the nodal loads are data of the problem and have one slot. A value
given with `Model::set_prescribed` stays through any number of commits and reverts. The values
that a control law or a pattern writes are functions of p or of t, and it is p, λ and t that
an analysis takes back: after a rejected step `NonlinearAnalysis` applies its control at the
accepted p, and `DynamicAnalysis` returns to the accepted time, so `Model::prescribed()` holds
again the values of the last accepted step. The test `solve.state_contract` checks it bit by
bit.

The forms of `add_internal_force`, `add_K_T` and `commit` on a `petsc::DofField` are those of a
residual term (`elem::ResidualTerm`): they act on a field that the caller built and are what
makes a model the sum of its terms ({doc}`../adr/0022-a-model-is-the-sum-of-its-residual-terms`).
Decision record {doc}`../adr/0024-the-state-of-a-model-in-two-slots` states the two slots.

`Model::checkpoint()` returns a `Model::checkpoint_type` with owned copies of the accepted
displacement, the prescribed values, the loads, the load factors, the time and the state of the
elements and the terms. That state is the one that each element lists in a member
`each_variable` (`elem::StateListing`): the internal variables of its material points, and what
else it keeps between steps, such as the frame of a corotational beam. The cell, the law and the
data of the element are not copied. An element of a program that has no list is copied whole.
`Model::restore(checkpoint)` puts the state back and leaves no trial state. The
material points keep no strain, so nothing is recomputed: a reader asks for the points at the
restored displacement. A vector that did not exist when the copy was taken
(before `setup()`) stays empty, and then `valid()` of the copy is false. `Model::snapshot()`
gives another kind of copy, a `ModelState` with the nodal displacements and the stress and
strain of every integration point and no PETSc handle. No member of `Model` reads it back.

### Setup and the order of calls

A `Model` is built on a domain that `Domain::build()` has completed, and it throws an
`Error` of kind `usage` otherwise. The constructor makes the elements, has them declare the
degrees of freedom of their nodes and lays out the PETSc section on the DMPlex. The caller
then fixes and prescribes degrees of freedom.

`Model::setup()` adds the constraints to the section, creates the vectors and writes the
prescribed values. It runs once, and a later call does nothing. `LinearAnalysis`,
`NonlinearAnalysis`, `DynamicAnalysis` and `solve::ArcLength` call it before they first use
the model, so a model that its caller did not set up is set up there. After it the
constrained degrees of freedom are final. `fix` and `prescribe` change values only, and a
call that would constrain another degree of freedom throws an `Error` of kind `usage`.
`set_prescribed` and `queue_prescribed` throw before `setup()` and on a degree of freedom
without a constraint.

A load added with `add_load`, a traction applied with `apply_surface_traction`, a body force
of `add_body_force` or a self weight of `add_self_weight` before `setup()` waits in a queue,
and `setup()` adds the queued loads in the order of the calls. A queued self weight takes the
densities that the elements have at `setup()`.
`loads()` then holds the same sum as the same calls made after `setup()`. `snapshot()` throws an
`Error` of kind `usage` before `setup()`. When an element uses the experimental corotational
continuum formulation, the first call of `setup()` logs one warning.

## The commit rule of the analyses

`solve::CommitRule` says who commits an accepted step in the model.

| Rule | An accepted step |
|---|---|
| `automatic` (the default) | is committed in the model (`Model::commit`), its displacement and its history together |
| `manual` | stays as the trial state of the model: its solution is `Model::trial_displacement()` and the history is a trial one; the caller commits with `commit()` |

`set_commit_rule` of `LinearAnalysis`, `NonlinearAnalysis` and `DynamicAnalysis` chooses it.
`LinearAnalysis` commits its solution by default, which does nothing to a law without memory,
and the manual rule saves that commit for a solution that the program only reads. Under
`manual`, every attempt of the incremental path of `NonlinearAnalysis` starts by reverting
the trial state, so the sub-increments of a requested step are not committed between one
another and the material update spans the whole requested step from the last committed
state.

The rule decides who commits and nothing else. Whether an accepted step calls the step
callback and the `on_step` of the observer is the switch `set_notifications` of
`NonlinearAnalysis` and of `DynamicAnalysis`, on by default. The two-scale analysis uses the
manual rule for the macro solver and the local models while a coupled step is still a
trial, and switches the notifications of the macro solver off for that time.

## What a failed step does

The incremental path of `NonlinearAnalysis` (`begin_incremental`, then `step`, `step_until`,
`step_n`, or `solve_incremental`) recovers from a failed step in nested levels.

1. Before a requested step the analysis takes its own `checkpoint()`.
2. For every solver profile of its list, in order, it reverts the trial state of the
   materials, applies the control law at the target, predicts the start, writes the profile
   and runs SNES. The first accepted attempt is committed in the model (or left as its trial
   state, with the manual rule) and ends the sub-increment.
3. When every profile fails, the failure callback reads the failed iterate in
   `Model::trial_displacement()`. Then the unknowns, the trial state and the control law
   return to the start of the sub-increment. With
   bisection levels left (`solve::Steps::max_bisections`), the interval is split at its
   midpoint and each half is advanced with one level less.
4. With a `solve::StepSizing`, a sub-increment that still fails is retried with its size
   times `cut_factor`, at most `max_cuts` times per requested step and never below the
   smallest increment.
5. A requested step that still fails is undone as a whole by `restore()` of the checkpoint
   of step 1, its report says `converged = false`, and `solve_incremental` stops.

Halves that a bisection accepted stay committed until step 5 undoes them. A material that has
no response for a trial strain, for instance a local Newton iteration that reaches its
iteration cap with a large correction, throws `fall_n::DomainError`. Inside a residual of SNES
it becomes a domain error of SNES, so the line search shortens the step or the attempt fails,
and steps 2 to 5 take over. Nothing has been committed at that point.

```{mermaid}
sequenceDiagram
    participant A as NonlinearAnalysis
    participant M as Model
    participant S as SNES
    participant E as elements and materials
    A->>A: checkpoint()
    loop each profile, each bisection half
        A->>M: revert()
        A->>M: apply the control law at the target
        A->>S: SNESSolve
        S->>E: residual and K_T at trial states
        E-->>S: σ and D from the committed state
        alt attempt accepted
            A->>M: commit(u)
            M->>E: commit
        else every profile failed
            A->>M: revert()
            A->>A: back to the start of the interval, bisect
        end
    end
    opt requested step still failed
        A->>A: restore(checkpoint)
    end
```

`NonlinearAnalysis::solve()` takes the whole load in one step and tries the profiles one after
the other without reverting in between. When every profile fails it reverts the trial state,
and `Model::displacement()` still shows the last accepted state.

`DynamicAnalysis` follows the same protocol over its time step: the profiles in order, the
failure callback, and halves of Δt up to `set_max_bisections` levels, with the first half
committed before the second one is tried. A step that still fails is undone as a whole, with u,
u̇, ü, the history of the materials, the time and Δt back at its start, and `step()` and
`solve()` return false. `solve::ArcLength` does the same over the arc length of its step. The
continuation engines `solve::RegularizedNewton` and `solve::EnergyMinimizer` commit converged
steps only and roll the others back, and the bordered Newton kernel leaves the commit to its
caller ({doc}`solvers`).

The second case of the test `mat.state` shows that a failed attempt leaves no trace. Two
bilinear J2 bars in parallel take one load step with a profile limited to two Newton
iterations. The full step needs three, so it fails, and the step is run again with bisection
and with the requested-step cutback. Displacements, residuals at four probe displacements and
the tangent must equal bitwise those of the run in two half steps:

```{literalinclude} ../../tests/mat/state.cpp
:language: cpp
:start-at: // The full step does fail within the iteration limit, so the runs below retry it.
:end-before: // Requested-step cutback after the failed step
:dedent: 4
```

The test `solve.state_contract` checks the same contract on a model, with a block of J2
plasticity under a traction past yield. After a step that the analysis rejects, the accepted
displacement and the internal force at it equal bitwise those before the step. The same
increment taken twice from a checkpoint gives bitwise the same state, and a restore brings
back the displacement and the history across several accepted steps.

## Checkpoints of the analyses

The analyses that advance one step at a time model `solve::Checkpointable`: a nested
`checkpoint_type`, `checkpoint()` and `restore(checkpoint)`. `solve::adapt_steps` and
`fe2::Analysis` require it to undo a step.

- `NonlinearAnalysis::Checkpoint` holds the model checkpoint, the unknowns, the external
  force, the secant history of the predictor, the control parameter p reached, the step count,
  the increment Δp, the bisection levels and the report of the previous step. It leaves out
  the configuration (profiles, predictor, step options, commit rule, callbacks, director), the control law and its reference force, which `restore()` keeps as they are.
  `restore()` sets the analysis up if needed, reverts the trial state, copies the vectors and
  counters back and restores the model.
- `DynamicAnalysis::Checkpoint` holds the model checkpoint, u, u̇, ü, the time, the step number
  and Δt. `restore()` reverts the trial state, restores the model, hands u and u̇ to the TS and
  sets its time, step and Δt. The integrator takes ü with the next step, so the run follows the
  path that it followed after the checkpoint, bit by bit. A checkpoint made before the first
  step has no ü, and the integrator estimates it again as it did then.

- `ExplicitAnalysis::Checkpoint` holds the model checkpoint, u, u̇, ü, the time, the step number and
  Δt, and `solve::ArcLength::Checkpoint` the model checkpoint and what the next step takes from the
  one before: its increment, its direction and the length of the arc.

`NonlinearAnalysis` takes one checkpoint per requested step, and a program takes others where it
wants to come back. These copies live in memory.

## The restart file

`set_restart(options)` of an analysis writes its checkpoint to a file every few accepted steps, and
`resume(path)` puts another run of the program at the state of that file. It serves to go on after a
cut, and no step reads it. The guide is {doc}`../guides/resume`.

A state goes to a file when it has a form as bytes. The internal variables of a law have one when
they are plain numbers or list their fields (`mat::Archivable`), and an element or a term when it
lists its state (`elem::StateListing`). `solve::ArchivableCheckpoint` is the concept of a checkpoint
with that form, and its member `unwritable_type()` names the first type without it. The test
`solve.restart` compares the end of a run that was stopped with that of one that was not, bit by
bit, for each analysis. {doc}`../adr/0031-a-restart-file-next-to-the-checkpoints` gives the
reasons.

## State injection between points

Two points of the same law can share history. `mat::AnyRef::from(α)` refers to an object of
internal variables without owning or copying it, and remembers its type. `variables()` of a
point gives such a reference to its committed α. `set_variables(ref)` replaces the internal
variables of a point with that object, and `takes_variables()` tells whether the point keeps
any. A reference to another type throws an `Error` of kind `usage`, and a point of a law
without internal variables throws one of kind `unsupported`. `elem::Continuum::set_variables` injects into one or every integration
point. The test `mat.state_injection` round-trips the states of Menegotto–Pinto steel and
Ko–Bathe 3D concrete, also through the type-erased `Material`.

Across the scales of a two-scale analysis the state travels serialized. `fe2::history::pack`
writes the internal variables of a law with a type tag (`mat::serialize`), and
`fe2::history::restore` reads them back into a state of the same tag. The test
`fe2.history_transfer` restores the committed state of a macro steel fiber into a local bar
and checks that the seeded bar continues the hysteretic branch of the macro fiber, while a
virgin bar does not.

## Transfer between two models

A model is set up once. When the discretization changes along an analysis, a second model takes
the place of the first and starts where it stands. `fall_n::transfer_state(from, to)` passes the
accepted state: the fields of the common nodes, paired by name and tag, the load factors by name,
the time, and α of the elements on common cells. A field, a node or an element that only the
second model has starts at zero. The loads, the prescribed values and the terms are data of each
model and do not pass.

An element of the second model keeps its own material parameters and takes the internal
variables of its counterpart, point by point. A fiber section passes whole, and only between
sections with the same initial tangent, and so do the points whose failure criterion has a
demand, because the variables of a criterion travel with the point alone. What a criterion keeps
while its demand is zero does not pass. A history passes between two cells with the same nodes at
the same places, where the band length of a softening law is the same. The report counts the
common elements that stay virgin, and a warning gives their number. The test
`mesh.transfer_state` moves a plastic bar to another model in the middle of its load path and
compares the end of the path bit by bit with the bar that stayed.

## Local models of a two-scale analysis

The local models of {doc}`two-scales` follow the same discipline through the concept
`fe2::Transactional`, part of `fe2::LocalModel`.

- `commit()` makes the current trial state the committed one, and `revert()` drops the trial
  state and the applied driving data.
- `finish_step(time)` closes the step after the commit.
- `set_commit_rule(rule)` chooses whether `solve_step` commits its own trial state
  (`automatic`) or leaves it to the coupling (`manual`).
- `checkpoint()` and `restore(checkpoint)` copy and put back the whole state.

A two-way step stores a checkpoint of the macro solver and of every local model and sets the
manual rule. Every staggered iteration restores each local model to that checkpoint before it
solves it, so the iterates never accumulate history. An accepted step lets the macro solver
commit and the local models close their step, and a rejected one restores both scales. A
`fe2::ContinuumLocal` checkpoint holds the face kinematics, the state of its sub-step path
and, once the local model exists, its material state and copies of its solution and imposed
vectors.

`fe2::Analysis::checkpoint()` copies both scales: the macro checkpoint, every local
checkpoint, the responses of the last local solve and the responses held as accepted
feedback. It leaves out the report, the counters of the fallback regime, the relaxation
history and the tangent scales of the sites, and the state of the local runtime. The restart file
of the analysis holds the counters, the tangent scales and the runtime too, because a run that goes
on does not have them in memory. The runtime
(`fe2::RuntimeOptions`) keeps its own checkpoint of the last accepted state of each site, a
seed that a single local pass restores before it solves the site, so that Newton starts from
the last accepted state.
