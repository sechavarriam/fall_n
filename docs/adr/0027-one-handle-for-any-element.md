# ADR 0027 — One handle for any element

**Status:** accepted

## Context

A model of one element type stores that type and pays no virtual call. A model that mixes types
stores a type-erased handle, and 0.2 had two of them.

- **`fall_n::Element`** held any `FiniteElement` and gave the records of its integration points
  and the demand of its criterion.
- **`elem::StructuralElement`** held a frame or a shell element and gave the snapshots of its
  sections and the held type back.

They had the same layout and the same protocol, written twice. A solid wall with coupling beams
had to choose one and lost what the other gave: the forces of the beam sections, or the stresses
of the wall.

Neither handle said its dimension. A model reads the space and the number of unknowns per node
from its element type, so a model of handles had to name both, `Model<Element, mat::Solid3D, 3>`.
Those two parameters stated one space and one number of unknowns for elements that have several,
and {doc}`0026-the-unknowns-belong-to-the-model` leaves the unknowns to the map.

## Decision

- `fall_n::Element<dim>` is the one type-erased element. It holds any `FiniteElement` of its
  dimension and has every member that the two handles had. A member that the held element does not
  offer gives a default: an empty vector, a zero density.
- Its constructor is explicit. An element is copied into a handle only where the program says so.
- An element of another dimension does not compile. An element that names no dimension, such as
  one with its own unknowns and no cell, is accepted in any.
- `Model<ElementType>` has one parameter. `Model::dim` and `Model::space_type` are read from the
  element type, and the second is `void` for a handle. `Model::ndof` is removed.
- `fall_n::FrameModel<dim>` stays as the name of `Model<Element<dim>>` in a program of frames.
- `elem::StructuralElement` is removed, without an alias.
- `solve::FailureCriterion`, the interface of the criteria that a program chooses at run time,
  reads `Element<3>`. A model of one element type takes a class that models
  `solve::ElementCriterion` for that type.
- `Model::prescribe` takes several values of a node in two forms. By position it takes from one
  value to as many as the node has unknowns, and more is a usage error. By field it takes exactly
  the components of the field, which the compiler checks.

## Consequences

- **Easier:** one model holds solids, bars, beams and shells, and every reader finds in it the
  fields of the solids and the sections of the beams.
- **Easier:** an interpreter or a graphical interface has one model type for whatever is put
  together at run time.
- **Easier:** the type of a model is short in a signature and in a message of the compiler.
- **Harder:** a program written for 0.2 names the dimension of its handles, and changes
  `push_back(element)` to `emplace_back(element)`.
- **Harder:** a handle of a solid carries the members of the sections, which give nothing.
- **Harder:** a criterion chosen at run time serves a model of handles in three dimensions. A model
  of one element type, or a plane frame, takes a criterion class of its element type. In 0.2 the
  implicit constructor let the interface pass, with a copy of each element at every step.
- **Changes behaviour:** `solve::PointDemand` reads the fibers and the points of every element, so
  a bar next to a beam can govern, and a beam held by its own type gives its governing fiber.
- **Changes behaviour:** a list of more values than the node has unknowns, which was cut in
  silence, is an error.

## Alternatives considered

- **Two handles, each with its dimension.** The smallest change. Rejected by the author: a program
  would change the name of the same thing twice, now for the dimension and later for the fusion.
- **A closed list of element types, `Model<Beam, Solid>`.** It has no virtual call. Rejected as
  the replacement: a program that learns its element types at run time could not name the model.
  {doc}`0028-a-closed-list-of-element-types` adds it next to the handle.
- **An implicit constructor.** Shorter to write. Rejected: a function that takes a handle would
  copy an element, with its material state, at every call that passes a concrete one.
- **`prescribe` by field alone.** The strictest. Rejected by the author: every list of a program
  of 0.2 would be written again, and an interpreter passes lists.
