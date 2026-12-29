# Cite fall_n

A work that uses fall_n cites the software and the methods it relies on. The software
citation comes from the metadata files of the repository. The methods come from the works
that the comments of each header cite.

## The software

`CITATION.cff`, at the root of the repository, holds the citation metadata in the Citation
File Format 1.2.0: the title, the authors with their affiliations, the abstract, the
version, the license (MPL-2.0) and the repository URL. GitHub reads this file and offers the
citation in APA and BibTeX under "Cite this repository" on the page of the repository.

Two more files carry the same metadata for other services. `codemeta.json` describes the
software in the CodeMeta 2.0 vocabulary, with its requirements and operating systems, and
`.zenodo.json` holds the record that Zenodo reads when it archives a release.
`tools/check_metadata.py` checks that the version, the authors and the license agree across
these files, `CMakeLists.txt`, `docs/conf.py`, `LICENSE` and the version header, and the CI
lint job runs it on every change.

None of the three files holds a DOI. Cite the repository URL together with the version you
used. Before a release is tagged the metadata files may carry its version with the suffix of
a release candidate, `-rc.1` for the first. In a program the version comes from
`fall_n::version()` or from the macros `FALL_N_VERSION_MAJOR`, `FALL_N_VERSION_MINOR` and
`FALL_N_VERSION_PATCH` of `<fall_n/version.hh>`, which CMake generates from the version of the
project.

## The methods

fall_n implements published methods, and a result computed with one of them depends on its
source. Each header names the works it implements in its `\file` paragraph, and its
documentation comments cite equations and sections as `[Key, Eq. n]` or `[Key, Sec. s]`. The
API reference shows these comments, and {doc}`../reference/bibliography` lists every work
cited by a key. The table gives the main works by topic.

| Topic | Headers | Works |
|---|---|---|
| Ko–Bathe concrete | `mat/KoBathe3D.hh` | {cite:p}`Ko-Bathe2026_NewConcreteMaterialModel` |
| Kent–Park concrete | `mat/KentPark.hh` | {cite:p}`KentPark1971_FlexuralMembersConfinedConcrete` |
| Menegotto–Pinto steel | `mat/MenegottoPinto.hh` | {cite:p}`MenegottoPinto1973_SteelHysteresis`, {cite:p}`hystereticDeteriorarionRC_filippou1983` |
| crack band | `mat/CyclicCrackBand3D.hh`, `mat/FixedCrackBand3D.hh` | {cite:p}`BazantOh1983_CrackBandConcrete` |
| plasticity and return mapping | `mat/AssociatedFlow.hh`, `mat/ConsistencyProblem.hh` | {cite:p}`SimoHughes1998_ComputationalInelasticity` |
| finite-strain kinematics | `kin/TotalLagrangian.hh`, `kin/UpdatedLagrangian.hh` | {cite:p}`BonetWood2008` |
| fiber sections | `mat/SectionPoints.hh` | {cite:p}`Spacone1996_FibreBeamColumnModel` |
| corotational beam | `kin/beam/Corotational.hh` | {cite:p}`Crisfield1991_NLFEA_Vol1` |
| MITC shells | `kin/shell/MITC4Shear.hh`, `kin/shell/MITC16Shear.hh` | {cite:p}`bathe2014_FiniteElementProcedures` |
| bond–slip of bars | `rc/BondSlip.hh` | {cite:p}`Eligehausen1983_LocalBondStressSlip` |
| XFEM and cohesive cracks | `xfem/Continuum.hh`, `xfem/cohesive_law.hh` | {cite:p}`XFEM_Moes2000`, {cite:p}`HillerborgModeerPetersson1976_FictitiousCrack` |
| arc-length continuation | `solve/ArcLength.hh` | {cite:p}`Crisfield1991_NLFEA_Vol1`, {cite:p}`Riks1979_IncrementalSnappingBuckling` |
| two-scale (FE²) analysis | `fe2/Analysis.hh` | {cite:p}`FeyelChaboche2000_FE2`, {cite:p}`KuttlerWall2008_FixedPointFSI` |
| cultural algorithm | `optim/CulturalAlgorithm.hh` | {cite:p}`Reynolds1994_CulturalAlgorithms` |
| PETSc solvers and DMPlex meshes | `LinearAnalysis.hh`, `mesh/Plex.hh` | {cite:p}`PETScUsersManual2026`, {cite:p}`KnepleyKarpeev2009_DMPlex` |

A header may cite more works than the table shows, and some headers name a work in words
where the bibliography has no key for it. The header is the authority for what a type
implements and for where it deviates from its source, which its comment states as
`Deviation from [Key]`.
