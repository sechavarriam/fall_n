# Figura VERSION TESIS del torneo monolitico de protocolo completo.
# Barras agrupadas de pasos sin converger por bloque de amplitud para las
# tres politicas de solucion afinadas por CA sobre el modelo monolitico
# (baseline LM con linea de busqueda, switch estatico ca4, automata ca5)
# y el acople FE2 con el optimo v3 (convergencia total). Sobre el grupo
# del bloque de 200 mm se anota el |V|max de cada corrida.
# Salida: PhD_Thesis/Figuras/validacion/ca_torneo_monolitico.pdf
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"c:\MyLibs\fall_n\data\output"
OUT = r"c:\MyLibs\fall_n\PhD_Thesis\Figuras\validacion\ca_torneo_monolitico.pdf"

# Todas las corridas provienen del modelo con el tau_o de Eq. 2b.
RUNS = [
    ("LM base (p1)", "#9a988f",
     r"postfix_p1\cyc\lmnewton_hysteresis.csv", True),
    ("switch estático (ca4)", "#b3701c",
     r"postfix_ca4\cyc\lmnewton_hysteresis.csv", True),
    ("autómata (ca5)", "#4a3aa7",
     r"postfix_asw\cyc\lmnewton_hysteresis.csv", True),
    ("FE² óptimo v3 (RVE 2×2×4)", "#2a6db0",
     r"postfix_fe2_224\fe2_column_hysteresis.csv", False),
]
BLOCKS = [("50", 0, 52), ("100", 53, 104), ("150", 105, 156),
          ("200", 157, 400)]
BLOCKS_FE2 = [("50", 0, 47), ("100", 48, 95), ("150", 96, 143),
              ("200", 144, 400)]


def load(rel, mono):
    rows = []
    with open(os.path.join(ROOT, rel), newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            try:
                conv = int(row[8]) if mono else int(row[5])
                rows.append((int(row[0]), float(row[3]) * 1e3, conv))
            except (ValueError, IndexError):
                continue
    return rows


plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 7.8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
})

fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=300)
ax.grid(True, axis="y", color="#e1e0d9", linewidth=0.5, zorder=0)
for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)

width = 0.19
for k, (label, color, rel, mono) in enumerate(RUNS):
    rows = load(rel, mono)
    blocks = BLOCKS if mono else BLOCKS_FE2
    xs, ys = [], []
    for j, (tag, a, b) in enumerate(blocks):
        blk = [r for r in rows if a <= r[0] <= b]
        n = len(blk)
        ncv = sum(1 for r in blk if r[2] == 0)
        xs.append(j + (k - 1.5) * width)
        ys.append(100.0 * ncv / max(n, 1))
    vmax_global = max(abs(r[1]) for r in rows)
    ax.bar(xs, ys, width=width * 0.92, color=color, label=label, zorder=3)
    ax.annotate(f"{vmax_global:.0f} kN",
                xy=(xs[3], ys[3] + 1.5), fontsize=6.8, color=color,
                ha="center", rotation=90, va="bottom")

ax.set_xticks(range(4))
ax.set_xticklabels([f"bloque {t} mm" for t, _, _ in BLOCKS])
ax.set_ylabel("pasos sin converger [%]")
ax.set_ylim(0, 92)
ax.legend(frameon=False, loc="upper left", ncol=2)

fig.tight_layout()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, bbox_inches="tight")
print("figura tesis:", OUT)
