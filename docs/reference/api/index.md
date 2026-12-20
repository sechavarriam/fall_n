# API by namespace

The root namespace `fall_n` comes first, then one page per namespace of `include/fall_n/`, in
the order of the layers: a header includes only headers of its own layer or of a lower one
({doc}`../../explanation/architecture`). Each page introduces the main types of its namespace
and renders their declarations and comments from the headers.

```{toctree}
:maxdepth: 1

fall_n
util
petsc
optim
math
gauss
geom
mesh
bc
kin
mat
rc
elem
xfem
solve
io
fe2
```
