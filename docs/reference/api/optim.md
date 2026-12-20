# fall_n::optim

`fall_n::optim` holds two metaheuristics that maximize an objective over a box of real
traits: the cultural algorithm of {cite:t}`Reynolds1994_CulturalAlgorithms` and CMA-ES. The
namespace depends on the standard library only and knows no finite-element type, so the
coupling to an analysis lives in the objective that the caller supplies. It is layer 2 of the
layer table of {doc}`../../dev/style`. The umbrella header is `<fall_n/optim.hh>`, which
`<fall_n/fall_n.hh>` does not include.

## Search spaces and objectives

An objective maps a trait vector, viewed through `std::span<const double>`, to a fitness that
the optimizers maximize. A minimization problem negates its cost inside the objective. A
search space samples traits and projects a candidate back into its bounds. `BoxSpace` is the
axis-aligned box that models `SearchSpace`, and `Individual` pairs traits with their fitness.

```{doxygenconcept} fall_n::optim::Objective
```

```{doxygenconcept} fall_n::optim::SearchSpace
```

```{doxygenclass} fall_n::optim::BoxSpace
:members:
```

```{doxygenstruct} fall_n::optim::Individual
:members:
```

## Cultural algorithm

`CulturalAlgorithm` runs the dual-inheritance loop: a population space proposes and varies
children, and a belief space distils the accepted elite into knowledge that biases them. The
knowledge sources of the belief space are template arguments of the algorithm and the
population model is an argument of `maximize`. A run is deterministic for a given seed and a
deterministic objective.

```{doxygenclass} fall_n::optim::CulturalAlgorithm
:members:
```

```{doxygenstruct} fall_n::optim::CulturalOptions
:members:
```

```{doxygenstruct} fall_n::optim::Result
:members:
```

## Belief space and knowledge sources

`BeliefSpace` holds a compile-time pack of knowledge sources and the acceptance policy
`TopFraction`, which admits the best fraction of the ranked population to the elite. The five
sources follow {cite:t}`ReynoldsPeng2004_KnowledgeSources`: `NormativeKnowledge` (the interval
that the elite spans on each trait), `SituationalKnowledge` (the fittest individual so far),
`DomainKnowledge` (the fitness-weighted centroid of the elite), `HistoryKnowledge` (the trend
of the generation-best traits) and `TopographicKnowledge` (a rank-weighted histogram of the
elite).

```{doxygenclass} fall_n::optim::BeliefSpace
:members:
```

```{doxygenconcept} fall_n::optim::KnowledgeSource
```

```{doxygenstruct} fall_n::optim::TopFraction
:members:
```

## Population models

A population model is the source of the traits of each child. `EvolutionaryProgramming` (the
default) applies a binary tournament and a Gaussian step {cite:p}`ChungReynolds1998_CAEP`,
`GeneticRecombination` a BLX-α blend of two tournament winners, and `RandomSearch` redraws
every trait uniformly as a baseline.

```{doxygenconcept} fall_n::optim::PopulationModel
```

```{doxygenstruct} fall_n::optim::EvolutionaryProgramming
:members:
```

```{doxygenstruct} fall_n::optim::GeneticRecombination
:members:
```

```{doxygenstruct} fall_n::optim::RandomSearch
:members:
```

## CMA-ES

`cma_es` maximizes an objective with the (μ/μ_w, λ) CMA-ES and cumulative step-size control.
It shares with `CulturalAlgorithm` the objective, the box, the seeded initial sample and, by
default, the evaluation budget, so the two compare on equal terms. There is no surviving
population or belief space, only a multivariate Gaussian adapted to each ranked batch.

```{doxygenfunction} fall_n::optim::cma_es
```

```{doxygenstruct} fall_n::optim::CmaEsOptions
:members:
```

```{doxygenstruct} fall_n::optim::CmaEsResult
:members:
```
