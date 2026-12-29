# fall_n::petsc

`fall_n::petsc` gathers what the rest of the library needs to work with PETSc safely: the
session that starts and stops PETSc, move-only owners of PETSc handles, the error check of
PETSc calls and the guard of callbacks, and small helpers for element matrices and
degree-of-freedom indices of a DMPlex {cite:p}`PETScUsersManual2026`. It is layer 1 of the
layer table of {doc}`../../dev/style`, so its headers include only `petsc` and `util`
headers and the root `Error.hh`. The umbrella header is `<fall_n/petsc.hh>`.

## Session

A program declares one `Session` at the start of `main` and keeps every object that owns a
PETSc handle in a scope that ends before it. A session constructed while PETSc is already
running owns nothing and does not finalize.

```{doxygenclass} fall_n::petsc::Session
:members:
```

## Owned handles

`OwnedHandle` owns one PETSc handle and releases it with the matching destroy function. It
converts implicitly to the handle for calls to the PETSc C API, and `ptr()` gives the address
that creation functions fill. The aliases bind each handle type to its destroy function.
`DMLocalVector` borrows a local work vector from a DM and returns it when its scope ends.

```{doxygenclass} fall_n::petsc::OwnedHandle
:members:
```

```{doxygentypedef} fall_n::petsc::OwnedVec
```

```{doxygentypedef} fall_n::petsc::OwnedMat
```

```{doxygentypedef} fall_n::petsc::OwnedKSP
```

```{doxygentypedef} fall_n::petsc::OwnedSNES
```

```{doxygentypedef} fall_n::petsc::OwnedTS
```

```{doxygentypedef} fall_n::petsc::OwnedSection
```

```{doxygenclass} fall_n::petsc::DMLocalVector
:members:
```

## The two vector spaces

A model works with vectors of two layouts, and `<fall_n/petsc/vec.hh>` gives each its type.
`Unknowns` is a vector with one entry per unknown, the space of a solver: the unknowns, a
residual, an external force. `DofField` is a vector with one entry per degree of freedom that a
rank sees, the constrained and the ghost ones included: the field that an element or a term
reads, and the internal force before its assembly. PETSc calls them the global and the local
vector of a DM and gives both the type `Vec`.

Each type is a handle that owns nothing. It is built from a raw `Vec` only explicitly, converts
to `Vec` implicitly for the PETSc C API, and cannot be built from a vector of the other space.
`OwnedUnknowns` and `OwnedDofField` are the move-only owners, which convert to their handle,
and a `DMLocalVector` converts to a `DofField`.

```{doxygenclass} fall_n::petsc::Unknowns
:members:
```

```{doxygenclass} fall_n::petsc::DofField
:members:
```

```{doxygenclass} fall_n::petsc::OwnedUnknowns
:members:
```

```{doxygenclass} fall_n::petsc::OwnedDofField
:members:
```

`make_unknowns` and `make_dof_field` create a zero vector of a DM, and `duplicate` one with
the layout and the space of another. `to_dof_field` and `to_unknowns` pass a vector from one
space to the other, each in one direction.

```{doxygenfunction} fall_n::petsc::make_unknowns
```

```{doxygenfunction} fall_n::petsc::make_dof_field
```

```{doxygenfunction} fall_n::petsc::duplicate(Unknowns)
```

```{doxygenfunction} fall_n::petsc::duplicate(DofField)
```

```{doxygenfunction} fall_n::petsc::to_dof_field
```

```{doxygenfunction} fall_n::petsc::to_unknowns
```

## Errors and callbacks

`FALL_N_PETSC_CHECK` checks the error code of a PETSc call. A nonzero code throws
`petsc::Error`, a `fall_n::Error` of kind `petsc`, in every build type. PETSc calls fall_n back
from C frames (residuals, Jacobians, monitors, objectives), and an exception must not unwind
through them. Each callback therefore runs its body inside `guard`, which keeps the exception
for the calling thread until the next check raises it again with `rethrow_pending`. The two SNES
overloads of `guard` report a `fall_n::DomainError` to SNES as a domain error instead. SNES then
shortens the step in its line search or stops with a domain-error reason, and the global solver
can shorten the step and retry, because nothing has been committed. The macro is used as
`FALL_N_PETSC_CHECK(VecCreate(PETSC_COMM_WORLD, &v));`, and its full comment is in
`<fall_n/petsc/check.hh>`.

```{doxygenclass} fall_n::petsc::Error
:members:
```

```{doxygenfunction} fall_n::petsc::guard(Body &&body)
```

```{doxygenfunction} fall_n::petsc::guard(SNES snes, Body &&body)
```

```{doxygenfunction} fall_n::petsc::guard(SNES snes, Mat jacobian, Mat preconditioner, Body &&body)
```

```{doxygenfunction} fall_n::petsc::rethrow_pending
```

## Element matrices and indices

`add_matrix` adds a dense element matrix to a PETSc matrix in row order. PETSc reads the
values of `MatSetValues` row by row, while Eigen stores a matrix column by column unless it is
declared row-major, so passing the data of a column-major matrix would add its transpose.
`local_dof` and `global_dof` give the local and global index of one component of the degrees
of freedom of a DMPlex point. `ignore_dm` keeps a DM attached to a KSP and stops the KSP from
building its operator, right-hand side and initial guess from it. `set_factorization` gives a
preconditioner a direct solver that works on its number of ranks.

```{doxygenfunction} fall_n::petsc::add_matrix
```

```{doxygenfunction} fall_n::petsc::local_dof
```

```{doxygenfunction} fall_n::petsc::global_dof
```

```{doxygenfunction} fall_n::petsc::ignore_dm
```

```{doxygenfunction} fall_n::petsc::set_factorization
```

`Sparsity`, in `<fall_n/petsc/Sparsity.hh>`, is the nonzero pattern of a matrix. `Model::make_matrix`
fills it with the unknowns that the elements and the terms list.

```{doxygenclass} fall_n::petsc::Sparsity
:members:
```
