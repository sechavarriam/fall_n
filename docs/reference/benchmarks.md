# Reference benchmarks

The programs of `bench/` solve three verification problems whose references come from the
literature or from closed forms. Each program prints a table, writes it to a CSV file in its
working directory, compares it with the `reference.csv` of its directory under stated
tolerances and returns a nonzero code when a comparison fails. The `README.md` next to each
program gives the problem, the provenance of every reference value, the tolerances and the
reasons for them. The three checks also exist as tests, which {doc}`../explanation/verification`
describes; the benchmarks present them as tables that a reader can run and compare.

| Benchmark | What it checks | Reference | Tolerance |
|---|---|---|---|
| `bench/patch` | Nodal displacement and integration-point strain and stress of Hex8, Hex20, Hex27, Tet4 and Tet10 on the distorted seven-cell mesh of the unit cube, under the linear field of the solid patch test | The field, and the exact strain 1e-3 and stress 2000 (normal) and 400 (shear) {cite:p}`MacNealHarder1985_StandardProblems` | $10^{-10}$ of the displacement scale at the nodes, $10^{-9}$ of the strain and stress scales at the integration points |
| `bench/mms` | L2 and H1 seminorm errors of Hex8 (n = 2 to 16) and of Hex20 and Hex27 (n = 2 to 8) for the manufactured field $u = (x^3 - 3xy^2, y^3 - 3x^2y, 0)$ on graded meshes, and their observed orders {cite:p}`Roache2002_ManufacturedSolutions` | Orders 2 and 1 for Hex8, 3 and 2 for Hex20 and Hex27 {cite:p}`Ciarlet1978_EllipticFEM`; closed-form interpolation errors for Hex20 and Hex27; errors recorded by the program for Hex8 | orders $\pm 0.15$ on the finest pair; relative $10^{-10}$ against the closed forms and $10^{-6}$ against the recorded errors |
| `bench/plate` | Center deflection of a simply supported square plate under uniform pressure, a/t = 100, MITC4 and MITC9 on 4 × 4, 8 × 8 and 16 × 16 meshes | Navier series of Kirchhoff theory {cite:p}`TimoshenkoWoinowsky1959_PlatesShells` and of first-order shear theory {cite:p}`Reddy2007_PlatesShells`, partial sums in `reference.csv` | 5 % on the coarse meshes and 1 % on the finest against the Kirchhoff value; the error against the shear-deformable value falls at every refinement; partial sums relative $10^{-10}$ |

Only the Hex8 errors of `bench/mms` are output that the program recorded; every other value
of the three `reference.csv` files is published or follows from a closed form.

## Building and running

The option `FALL_N_BUILD_BENCH`, on by default when fall_n is the top-level project, adds the
targets `fall_n_bench_<name>` ({doc}`cmake`). With `BUILD_TESTING` on, each program is also
the test `bench.<name>` with the label `bench`, which passes the path of its
`reference.csv` as the only argument and runs in `<build>/bench`, where the CSV files go.

```bash
cmake --build build --target fall_n_bench_patch fall_n_bench_mms fall_n_bench_plate
ctest --test-dir build -L "^bench$" --output-on-failure
```

Run by hand, a program takes the path of its `reference.csv` as its argument:

```bash
cd build
./fall_n_bench_plate ../bench/plate/reference.csv
```

The three runs take about 10 s together on one core in a Release build, most of it in the
Hex8 mesh of `bench/mms` with 16 cells per side.
