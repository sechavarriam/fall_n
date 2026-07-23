# Bibliography

Models and algorithms implemented in `fall_n` follow the literature below.
Citations across this site resolve to these entries; the `.bib` file is shared
with the thesis so the manuscript and the software documentation cite the same
sources.

## Constitutive models

- Concrete, 3D triaxial with cracking: {cite}`KoBathe2026`
- Crack-band regularization: {cite}`BazantOh1983`
- Fixed multi-directional cracking and stress locking:
  {cite}`deBorstNauta1985`, {cite}`RotsBlaauwendraad1989`
- Cyclic reinforcing steel: {cite}`MenegottoPinto1973`
- Confined concrete: {cite}`KentPark1971`

## Elements and formulations

- General nonlinear FE procedures: {cite}`Bathe2014`
- MITC shell interpolation: {cite}`DvorkinBathe1984`
- Corotational shells: {cite}`BattiniPacoste2006`

## Solvers and coupling

- Arc-length continuation: {cite}`Crisfield1991`
- Aitken dynamic relaxation for staggered fixed-point coupling:
  {cite}`KuttlerWall2008`
- Linear/nonlinear algebra backend: {cite}`PETSc`

## References

```{bibliography}
:all:
```
