# SPDX-License-Identifier: GPL-3.0-or-later
"""Enlace con el motor multiescala fall_n: factores eta de laboratorio por energía.

Deriva, con corridas del ejecutable ``fall_n_reduced_rc_column_reference_benchmark``
del motor fall_n, una tabla de factores de reducción eta para columna dúctil con
el esquema de ``eta.csv``. Sigue la definición de la guía japonesa JBDPA (Maeda,
Nakano y Lee 2004, Ec. 2 y Fig. 2): eta = Er/Et, con Ed la energía disipada, Er
la energía absorbible residual y Et = Ed + Er la energía absorbible total hasta
el desplazamiento último; es decir, eta = 1 - Ed/Et.

Fuentes: el código y la documentación públicos de fall_n en la revisión dd07d5f,
las corridas que este módulo hace con el binario compilado desde esa revisión y
literatura publicada. No se usan datos de los ensayos (curvas, desplazamientos
límite ni resultados) y las corridas no se contrastan con ellos; las propiedades
de cada espécimen son las del preset público del motor (``FUENTE_ESPECIMENES``).

Flujo de ``calibrar``:

1. Corrida monotónica hasta el alcance del espécimen (envolvente): el límite
   declarado de la columna de referencia interna del motor (200 mm) o
   ``ALCANCE_ENSAYOS_MM`` para los especímenes de ensayos publicados.
2. Idealización de la envolvente (``idealizar``): Vmax; δy por la secante a
   0,75 Vmax (Park 1988); δu, primer δ posterior al pico con V <= 0,8 Vmax en la
   propia corrida. Si la envolvente no baja a 0,8 Vmax, δu es el límite
   declarado en la columna de referencia (``FUENTE_LIMITE_REFERENCIA``); un
   espécimen de ensayo no tiene δu admisible (``SinDeltaUAdmisible``) y no se
   calibra (``RETIRADOS``).
3. Un ciclo 0 -> +δmax -> 0 (historia prescrita, pasos de 1 mm o menores) por
   cada clase de daño, con δmax en la ductilidad representativa de la clase, y
   ciclos complementarios en los límites de clase.
4. eta de cada ciclo (``eta_desde_ciclo``) y su variante con descarga lineal
   (``eta_lineal``); tabla por clase y comparación con la tabla JBDPA.
5. Verificación de la tabla contra los umbrales de coherencia de las tablas
   v0-lab (``r_fuera_de_rango``) y sensibilidad de eta a δu; las dos quedan en
   las notas y en la trazabilidad.

La clase V de la tabla se fija en 0, como en la JBDPA (colapso: sin capacidad
residual), para que R = 0 lleve a la banda «colapso» y a la categoría D; el eta
del ciclo hasta δu queda en la trazabilidad solo como dato de comparación. En la
columna de referencia la envolvente no baja a 0,8 Vmax antes de 200 mm: δu es el
límite declarado y no una capacidad de la columna, así que ni la clase V ni el
umbral entre IV y V representan su colapso. En un espécimen de ensayo, δu es la
capacidad de desplazamiento del modelo (no del ensayo).

Supuestos de laboratorio (no son de la JBDPA ni están calibrados para Colombia):
la correspondencia entre clase de daño y ductilidad μ = δmax/δy
(``LIMITES_DUCTILIDAD``) y el valor representativo de cada clase en el punto
medio de su intervalo de ductilidad. Todo producto lleva
``precare.AVISO_LABORATORIO``.

Unidades: desplazamientos en m, fuerzas en kN y energías en kN·m (kJ).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

from . import AVISO_LABORATORIO, VERSION_PROTOCOLO, __version__
from .modelo import CLASES
from .tablas import cargar_tablas

# ---------------------------------------------------------------------------
# Rutas y parámetros fijos
# ---------------------------------------------------------------------------

RAIZ_CARE = Path(__file__).resolve().parents[1]
RAIZ_REPO = RAIZ_CARE.parent
EJECUTABLE_POR_DEFECTO = RAIZ_REPO / "build-precare" / "fall_n_reduced_rc_column_reference_benchmark.exe"
"""Binario compilado desde la rama pre-CaRe; ``FALL_N_EJECUTABLE`` lo reemplaza."""
DIRECTORIO_CALIBRACION = RAIZ_CARE / "calibracion" / "fall_n"
DIRECTORIO_DERIVADAS = RAIZ_CARE / "tablas" / "derivadas"
RUTAS_BIBLIOTECAS: tuple[Path, ...] = (Path("C:/msys64/ucrt64/bin"), Path("C:/msys64/usr/bin"))
"""Bibliotecas de MSYS2 que el ejecutable necesita en el PATH (Windows)."""

ARCHIVOS_CONSERVADOS: tuple[str, ...] = (
    "comparison_hysteresis.csv",
    "comparison_protocol.csv",
    "runtime_manifest.json",
)
"""Lo único que se guarda de cada corrida (no las historias de fibras)."""
NOMBRE_MONOTONICA = "monotonica"
PREFIJO_CICLO = "ciclo_"
REVISION_MOTOR = "dd07d5f"
"""Revisión pública de fall_n de la que salen el binario, el código y la documentación que se citan."""

OPCIONES_ELEMENTO: tuple[str, ...] = ("--beam-nodes", "4", "--beam-integration", "lobatto")
OPCIONES_CICLO: tuple[str, ...] = ("--continuation-segment-substep-factor", "1")
FUENTE_OPCIONES = (
    "Elección declarada del prototipo, no resultado de un estudio de convergencia. Elemento: un elemento de "
    "Timoshenko de 4 nodos (--beam-nodes 4, el valor por defecto del ejecutable) con cuadratura de Gauss-Lobatto "
    "(--beam-integration lobatto; por defecto el ejecutable usa Gauss-Legendre). Motivo: la regla de Gauss-Lobatto "
    "incluye los dos extremos del elemento (src/numerics/numerical_integration/BeamAxisQuadrature.hh, "
    "includes_left_endpoint e includes_right_endpoint; nodos ±1 en GaussLobattoNodes.hh), así que hay un punto de "
    "integración en la sección de la base, donde el momento del voladizo es máximo. Ciclos: "
    "--continuation-segment-substep-factor 1 (por defecto 2, que divide cada tramo del protocolo en dos subpasos: "
    "effective_runtime_lateral_steps en main_reduced_rc_column_reference_benchmark.cpp), para que cada objetivo del "
    "protocolo prescrito, con pasos de 1 mm o menores, sea un paso de la corrida. Monotónica: control de "
    "desplazamiento incremental monolítico, el de la opción --analysis monotonic del ejecutable, con pasos de 0,5 mm "
    "o menores. Código citado: fall_n, revisión dd07d5f. Lo único comprobado con estas opciones son las pruebas de "
    "care/tests/test_calibracion.py: el binario completa (status «completed») cada corrida guardada en "
    "care/calibracion/fall_n, reproduce byte a byte comparison_hysteresis.csv y comparison_protocol.csv de un "
    "ciclo guardado, repite con el mismo texto drift_m y "
    "base_shear_MN del primer paso de cada envolvente guardada (la columna p no se compara: es la fracción de la "
    "historia, paso/número de pasos, y cambia con el número de pasos) y en tana90u7 la corrida monotónica con pasos "
    "de 1 mm da un δu a menos de 0,25 mm del de la corrida con pasos de 0,5 mm. No se compararon otras opciones del "
    "elemento."
)
FACTOR_SENSIBILIDAD_DELTA_U = 1.5
"""δu alterno de la sensibilidad: 1,5 veces el δu usado."""

PASO_MAXIMO_MM = 1.0
"""Paso máximo de los ciclos prescritos (mm)."""
PASO_MAXIMO_MONOTONICA_MM = 0.5
"""Paso máximo de la corrida monotónica (mm): la rama de carga de los ciclos se compara con ella."""
PASOS_MINIMOS_MONOTONICA = 200
PASOS_MINIMOS_RAMA = 20
FRACCION_SECANTE = 0.75
"""δy por la secante a 0,75 Vmax (Park 1988): δy = δ(0,75 Vmax) / 0,75."""
FRACCION_ULTIMA = 0.80
"""δu: primer δ posterior al pico con V <= 0,8 Vmax."""
ALCANCE_ENSAYOS_MM = 300.0
"""Alcance de la corrida monotónica de los especímenes de ensayos publicados (no tienen límite declarado)."""
ALCANCE_COMPROBACION_RETIRO_MM = 600.0
"""Alcance de la corrida prolongada con que se comprueba el retiro de un espécimen sin δu admisible."""

LIMITES_DUCTILIDAD: tuple[tuple[str, float], ...] = (("I", 1.0), ("II", 2.0), ("III", 4.0))
"""Supuesto de laboratorio (no es de la JBDPA): límite superior de μ = δmax/δy por clase.

I hasta μ = 1 (antes de la fluencia idealizada), II hasta μ = 2, III hasta μ = 4,
IV desde μ = 4 hasta antes de δu y V desde δu (pérdida del 20 % de la resistencia
o límite declarado). Los intervalos se truncan en μu = δu/δy; una clase cuyo
intervalo queda vacío toma el valor de la clase siguiente (lado seguro).
"""

REFERENCIA_ETA = (
    "Maeda, M., Nakano, Y. y Lee, K. S. (2004). Post-earthquake damage evaluation for R/C "
    "buildings based on residual seismic capacity. 13th WCEE, artículo 1179 (Ec. 2 y Fig. 2)."
)
REFERENCIA_FLUENCIA = (
    "Park, R. (1988). Ductility evaluation from laboratory and analytical testing. "
    "9th WCEE, vol. VIII, 605-616 (rigidez secante a 0,75 Vmax)."
)
REFERENCIA_TANAKA_PARK = (
    "Tanaka, H. y Park, R. (1990). Effect of lateral confining reinforcement on the ductile behaviour of "
    "reinforced concrete columns. Research Report 90-2, Department of Civil Engineering, University of "
    "Canterbury, Christchurch."
)
REFERENCIA_SAATCIOGLU_OZCEBE = (
    "Saatcioglu, M. y Ozcebe, G. (1989). Response of reinforced concrete columns to simulated seismic "
    "loading. ACI Structural Journal, 86(1), 3-12."
)


class ErrorCalibracion(RuntimeError):
    """Fallo al correr fall_n o datos de calibración incompletos o incoherentes."""


class SinDeltaUAdmisible(ErrorCalibracion):
    """La envolvente no baja a 0,8 Vmax y el espécimen no tiene límite declarado: no se calibra."""


# ---------------------------------------------------------------------------
# Especímenes (datos tomados del código del motor, no inventados)
# ---------------------------------------------------------------------------

FUENTE_ESPECIMENES = (
    "src/validation/ReducedRCColumnSpecimenPresets.hh (make_reduced_rc_column_reference_spec, "
    "default_axial_compression_mn) y valores por defecto de "
    "src/validation/ReducedRCColumnReferenceSpec.hh (fall_n, revisión dd07d5f)"
)

FUENTE_LIMITE_REFERENCIA = (
    "200 mm es la amplitud máxima del protocolo cíclico declarado (50, 100, 150 y 200 mm) con que la documentación "
    "pública del motor prueba la columna de referencia en el ejecutable reducido: "
    "doc/ch88_validation_reboot_master_plan.tex de fall_n, revisión dd07d5f, l. 2813-2818 (sobre el benchmark "
    "estructural reducido y scripts/run_reduced_rc_internal_hysteresis_200mm.py: «the declared internal slice "
    "reaches the full 50,100,150,200 mm cyclic protocol») y pie de la figura "
    "fig:validation-reboot-internal-hysteresis-200mm, l. 2892-2894 («Internal fall_n hysteresis bundle frozen up "
    "to 200 mm»); en la misma revisión, doc/figures/validation_reboot/internal_hysteresis_200mm_summary.json "
    "registra esa corrida: fall_n_reduced_rc_column_reference_benchmark sin --specimen (el valor por defecto, "
    "thesis, es la columna de referencia: main_reduced_rc_column_reference_benchmark.cpp), con su carga axial "
    "(0,02 MN), amplitudes de 50 a 200 mm y opciones distintas de las del prototipo (cuadratura de Gauss-Legendre); "
    "el prototipo adopta 200 mm como límite declarado, que no es un límite de deriva ni de capacidad de la columna"
)

MODELO_MOTOR: dict[str, str] = {
    "elemento": (
        "Un elemento de viga de Timoshenko (TimoshenkoBeamN) de 4 nodos con secciones de fibras, "
        "cuadratura de Gauss-Lobatto y cinemática de pequeñas deformaciones (sin P-Delta)."
    ),
    "apoyos_y_carga": (
        "Voladizo: base empotrada; desplazamiento lateral impuesto en la cabeza con giro libre; "
        "carga axial constante en la cabeza, precargada en 4 pasos equilibrados."
    ),
    "seccion": (
        "Cuatro parches de recubrimiento no confinado, núcleo confinado y barras longitudinales "
        "(malla de fibras 'canonical')."
    ),
    "concreto": (
        "Kent-Park: ε0 = -0,002 (no confinado) o -0,002 K (confinado), K = 1 + ρs fyh/f'c; rama "
        "descendente con ε50u = (3 + 0,29 f'c)/(145 f'c - 1000) y ε50h = 0,75 ρs (h'/s)^0,5, "
        "h' = b - 2 c; residual 0,2 K f'c; tracción ft = 0,02 f'c con ablandamiento "
        "(multiplicador 0,5)."
    ),
    "acero": "Menegotto-Pinto: Es = 200 GPa, fy del espécimen y endurecimiento b = 0,01.",
    "corte_de_seccion": "G = Ec/(2(1 + ν)) con Ec = 1000 f'c y ν = 0,2; κ = 5/6.",
    "fuentes": (
        "src/materials/RCSectionBuilder.hh (make_rc_column_section), "
        "src/materials/FiberSectionFactory.hh, "
        "src/materials/constitutive_models/non_lineal/KentParkConcrete.hh, "
        "src/utils/SectionProperties.hh, src/validation/ReducedRCColumnReferenceSpec.hh, "
        "src/validation/ReducedRCColumnStructuralBaseline.cpp (fall_n, revisión dd07d5f)"
    ),
}


@dataclass(frozen=True)
class Especimen:
    """Columna en voladizo del motor fall_n (opción ``--specimen``)."""

    clave: str
    preset: str
    descripcion: str
    altura_m: float
    b_m: float
    h_m: float
    recubrimiento_m: float
    barras_longitudinales: int
    diametro_barra_m: float
    separacion_estribos_m: float
    fpc_mpa: float
    fy_mpa: float
    fyh_mpa: float
    rho_s: float
    carga_axial_mn: float
    alcance_mm: float
    """Desplazamiento de la cabeza al que llega la corrida monotónica (envolvente)."""
    delta_limite_mm: float | None = None
    """Límite declarado, solo de la columna de referencia interna del motor: δu si la envolvente no baja a 0,8 Vmax.

    Sin límite declarado, δu tiene que salir del criterio de 0,8 Vmax en la corrida.
    """
    fuente_limite: str = ""
    referencia: str = ""
    """Publicación del ensayo al que el código del motor atribuye el preset (solo lo identifica)."""
    es_mpa: float = 200000.0
    b_endurecimiento: float = 0.01

    @property
    def relacion_carga_axial(self) -> float:
        """P / (f'c Ag)."""
        return self.carga_axial_mn / (self.fpc_mpa * self.b_m * self.h_m)

    @property
    def deriva_alcance(self) -> float:
        return self.alcance_mm / 1000.0 / self.altura_m

    @property
    def deriva_limite(self) -> float | None:
        return None if self.delta_limite_mm is None else self.delta_limite_mm / 1000.0 / self.altura_m


ESPECIMENES: dict[str, Especimen] = {
    "thesis": Especimen(
        clave="thesis",
        preset="thesis_reference",
        descripcion="Columna de referencia interna del motor",
        altura_m=3.2,
        b_m=0.25,
        h_m=0.25,
        recubrimiento_m=0.03,
        barras_longitudinales=8,
        diametro_barra_m=0.016,
        separacion_estribos_m=0.08,
        fpc_mpa=30.0,
        fy_mpa=420.0,
        fyh_mpa=420.0,
        rho_s=0.015,
        carga_axial_mn=0.02,
        alcance_mm=200.0,
        delta_limite_mm=200.0,
        fuente_limite=FUENTE_LIMITE_REFERENCIA,
    ),
    "tana90u6": Especimen(
        clave="tana90u6",
        preset="tanaka90_unit6",
        descripcion="Tanaka y Park (1990), unidad 6",
        altura_m=1.65,
        b_m=0.55,
        h_m=0.55,
        recubrimiento_m=0.04,
        barras_longitudinales=12,
        diametro_barra_m=0.020,
        separacion_estribos_m=0.110,
        fpc_mpa=32.0,
        fy_mpa=511.0,
        fyh_mpa=325.0,
        rho_s=0.017,
        carga_axial_mn=0.968,
        alcance_mm=ALCANCE_ENSAYOS_MM,
        referencia=REFERENCIA_TANAKA_PARK,
    ),
    "tana90u7": Especimen(
        clave="tana90u7",
        preset="tanaka90_unit7",
        descripcion="Tanaka y Park (1990), unidad 7",
        altura_m=1.65,
        b_m=0.55,
        h_m=0.55,
        recubrimiento_m=0.04,
        barras_longitudinales=12,
        diametro_barra_m=0.020,
        separacion_estribos_m=0.090,
        fpc_mpa=32.1,
        fy_mpa=511.0,
        fyh_mpa=325.0,
        rho_s=0.021,
        carga_axial_mn=2.913,
        alcance_mm=ALCANCE_ENSAYOS_MM,
        referencia=REFERENCIA_TANAKA_PARK,
    ),
    "saatu6": Especimen(
        clave="saatu6",
        preset="saatcioglu89_u6",
        descripcion="Saatcioglu y Ozcebe (1989), U6",
        altura_m=1.00,
        b_m=0.35,
        h_m=0.35,
        recubrimiento_m=0.026,
        barras_longitudinales=8,
        diametro_barra_m=0.025,
        separacion_estribos_m=0.065,
        fpc_mpa=37.3,
        fy_mpa=437.0,
        fyh_mpa=425.0,
        rho_s=0.020,
        carga_axial_mn=0.600,
        alcance_mm=ALCANCE_ENSAYOS_MM,
        referencia=REFERENCIA_SAATCIOGLU_OZCEBE,
    ),
}

RETIRADOS: dict[str, list[dict[str, float]]] = {
    "tana90u6": [
        {"alcance_mm": 300.0, "v_max_kn": 460.637, "delta_v_max_mm": 300.0,
         "menor_fraccion_maximo_previo": 0.9376, "delta_menor_fraccion_mm": 67.5, "delta_maximo_previo_mm": 65.0},
        {"alcance_mm": 600.0, "v_max_kn": 539.555, "delta_v_max_mm": 600.0,
         "menor_fraccion_maximo_previo": 0.8744, "delta_menor_fraccion_mm": 386.5, "delta_maximo_previo_mm": 332.0},
    ],
    "saatu6": [
        {"alcance_mm": 300.0, "v_max_kn": 477.613, "delta_v_max_mm": 300.0,
         "menor_fraccion_maximo_previo": 0.9296, "delta_menor_fraccion_mm": 110.0, "delta_maximo_previo_mm": 70.5},
        {"alcance_mm": 600.0, "v_max_kn": 663.082, "delta_v_max_mm": 600.0,
         "menor_fraccion_maximo_previo": 0.9296, "delta_menor_fraccion_mm": 110.0, "delta_maximo_previo_mm": 70.5},
    ],
}
"""Especímenes de ensayo sin δu admisible, con lo que mostró su corrida monotónica (binario dd07d5f).

Con las opciones de la calibración y pasos de 0,5 mm, la envolvente no baja a
0,8 Vmax después del pico ni en el alcance de la calibración (300 mm) ni
prolongada a 600 mm: el máximo está en el último punto y ninguna caída respecto
de un máximo previo llega al 20 %. No tienen un límite declarado admisible (no
se usan límites de ensayo): no se calibran ni tienen tabla derivada. La prueba
con el binario de ``tests/test_calibracion.py`` repite la corrida de 600 mm y
comprueba estos valores; ``python -m precare calibrar --comprobar`` la repite
sin escribir nada.
"""

CALIBRADOS: tuple[str, ...] = tuple(clave for clave in ESPECIMENES if clave not in RETIRADOS)
"""Especímenes con tabla derivada (los que se calibran por defecto)."""

CLASES_DANO: tuple[str, ...] = tuple(c for c in CLASES if c != "0")
"""Clases de daño de la tabla (I a V)."""


def _es(x: float, formato: str = "g") -> str:
    """Número con coma decimal para los textos en español."""
    return format(x, formato).replace(".", ",")


def especimen(clave: str) -> Especimen:
    try:
        return ESPECIMENES[clave]
    except KeyError as exc:
        raise ValueError(f"Espécimen desconocido {clave!r}; opciones: {', '.join(ESPECIMENES)}") from exc


def motivo_retiro(clave: str) -> str:
    """Texto que explica por qué un espécimen de ``RETIRADOS`` no se calibra."""
    partes = []
    for c in RETIRADOS[clave]:
        ultimo = " (último punto)" if abs(c["delta_v_max_mm"] - c["alcance_mm"]) < 1e-9 else ""
        partes.append(
            f"hasta {_es(c['alcance_mm'])} mm, Vmax = {_es(c['v_max_kn'], '.1f')} kN en {_es(c['delta_v_max_mm'])} mm"
            f"{ultimo} y la caída más honda respecto del máximo previo deja V en "
            f"{_es(c['menor_fraccion_maximo_previo'], '.3f')} de ese máximo ({_es(c['delta_menor_fraccion_mm'])} mm; "
            f"máximo previo en {_es(c['delta_maximo_previo_mm'])} mm)"
        )
    return (
        f"Sin δu admisible: en la corrida monotónica de fall_n (binario {REVISION_MOTOR}, opciones de la calibración, "
        f"pasos de {_es(PASO_MAXIMO_MONOTONICA_MM)} mm) la envolvente no baja a 0,8 Vmax después del pico: "
        + "; ".join(partes)
        + ". El espécimen no tiene un límite declarado admisible (no se usan límites del ensayo): no se calibra y "
        "no tiene tabla derivada."
    )


# ---------------------------------------------------------------------------
# Curvas e integración
# ---------------------------------------------------------------------------


def leer_curva(ruta_csv: Path | str) -> tuple[list[float], list[float]]:
    """Lee ``comparison_hysteresis.csv``: devuelve (δ en m, V en kN) con la carga positiva.

    El motor escribe el cortante con el signo de la reacción en la base, opuesto
    al desplazamiento impuesto; aquí se invierte.
    """
    ruta = Path(ruta_csv)
    with ruta.open(encoding="utf-8", newline="") as fh:
        lector = csv.DictReader(fh)
        faltan = {"drift_m", "base_shear_MN"} - set(lector.fieldnames or ())
        if faltan:
            raise ErrorCalibracion(f"{ruta} no tiene las columnas {sorted(faltan)}")
        delta: list[float] = []
        fuerza: list[float] = []
        for fila in lector:
            delta.append(float(fila["drift_m"]))
            fuerza.append(-1000.0 * float(fila["base_shear_MN"]))
    if len(delta) < 2:
        raise ErrorCalibracion(f"{ruta} tiene menos de dos puntos")
    return delta, fuerza


def integrar_trapecio(x: Sequence[float], y: Sequence[float]) -> float:
    """Integral de y dx por la regla del trapecio sobre los puntos dados, con signo.

    Recorre los puntos en orden: un tramo con x decreciente aporta área negativa,
    de modo que sobre un lazo cerrado da el área encerrada (positiva si se recorre
    en sentido horario, como un lazo de histéresis carga-descarga).
    """
    if len(x) != len(y):
        raise ValueError("x e y deben tener la misma longitud")
    return sum(0.5 * (x[i + 1] - x[i]) * (y[i] + y[i + 1]) for i in range(len(x) - 1))


def _verificar_creciente(delta: Sequence[float], fuerza: Sequence[float]) -> None:
    if len(delta) != len(fuerza):
        raise ValueError("delta y fuerza deben tener la misma longitud")
    if len(delta) < 3:
        raise ErrorCalibracion("La envolvente necesita al menos tres puntos")
    if abs(delta[0]) > 1e-12:
        raise ErrorCalibracion("La envolvente debe empezar en δ = 0")
    if any(b <= a for a, b in zip(delta, delta[1:])):
        raise ErrorCalibracion("La envolvente debe tener δ estrictamente creciente")


def _valor_en(delta: Sequence[float], fuerza: Sequence[float], dq: float) -> float:
    """Interpolación lineal de una curva con δ creciente (sin extrapolar)."""
    if dq < delta[0] - 1e-15 or dq > delta[-1] * (1.0 + 1e-9) + 1e-15:
        raise ErrorCalibracion(f"δ = {dq} fuera del rango de la envolvente [{delta[0]}, {delta[-1]}]")
    for i in range(1, len(delta)):
        if dq <= delta[i]:
            t = (dq - delta[i - 1]) / (delta[i] - delta[i - 1])
            return fuerza[i - 1] + t * (fuerza[i] - fuerza[i - 1])
    return fuerza[-1]


def _tramo_hasta(delta: Sequence[float], fuerza: Sequence[float], d_fin: float) -> tuple[list[float], list[float]]:
    """Curva con δ creciente truncada en ``d_fin`` (punto final interpolado)."""
    v_fin = _valor_en(delta, fuerza, d_fin)
    d = [x for x in delta if x < d_fin]
    v = list(fuerza[: len(d)])
    d.append(d_fin)
    v.append(v_fin)
    return d, v


def _integral_hasta(delta: Sequence[float], fuerza: Sequence[float], d_fin: float) -> float:
    return integrar_trapecio(*_tramo_hasta(delta, fuerza, d_fin))


def _caida_mas_honda(delta: Sequence[float], fuerza: Sequence[float]) -> tuple[float, float | None, float | None]:
    """Menor V / (máximo de V hasta ese punto): (fracción, δ en que ocurre, δ del máximo previo).

    Vale 1 (con δ ``None``) si la curva nunca baja de su máximo previo.
    """
    maximo, d_maximo = 0.0, None
    menor, d_menor, d_previo = 1.0, None, None
    for x, y in zip(delta, fuerza):
        if y > maximo:
            maximo, d_maximo = y, x
        elif maximo > 0.0 and y / maximo < menor:
            menor, d_menor, d_previo = y / maximo, x, d_maximo
    return menor, d_menor, d_previo


# ---------------------------------------------------------------------------
# Idealización, clases y factores eta
# ---------------------------------------------------------------------------


def idealizar(
    delta: Sequence[float],
    fuerza: Sequence[float],
    *,
    delta_limite: float | None = None,
    altura_m: float | None = None,
) -> dict[str, Any]:
    """Idealiza una envolvente monotónica (δ en m, V en kN).

    - Vmax y su δ (primer máximo).
    - δy por la secante a 0,75 Vmax (Park 1988): K = 0,75 Vmax / δ(0,75 Vmax) y
      δy = Vmax / K. Se eligió en lugar de la bilineal de igual energía porque es la
      definición habitual para columnas de concreto reforzado y solo depende de
      Vmax y de la rama de carga hasta 0,75 Vmax, no de la forma de la curva cerca
      del pico (que en columnas con carga axial alta es aguda).
    - δu: primer δ posterior al pico en que la curva (lineal entre muestras) llega
      a 0,8 Vmax (criterio «0,8 Vmax»); si no llega, el límite declarado
      ``delta_limite`` («limite declarado») o, si no se declara, el último punto
      de la curva («fin de la curva», que ``calibrar`` no admite como δu). La
      curva se trunca en ``delta_limite``.
    - La caída más honda de V respecto de su máximo previo (registro).
    - ``altura_m`` (del código del motor) solo sirve para expresar derivas.
    """
    _verificar_creciente(delta, fuerza)
    d, v = list(delta), list(fuerza)
    if delta_limite is not None:
        if delta_limite > d[-1] * (1.0 + 1e-9):
            raise ErrorCalibracion(
                f"La envolvente termina en {d[-1]:.6g} m, antes del límite declarado {delta_limite:.6g} m"
            )
        d, v = _tramo_hasta(d, v, delta_limite)
    v_max = max(v)
    if v_max <= 0.0:
        raise ErrorCalibracion("La envolvente no tiene fuerza positiva")
    i_pico = v.index(v_max)

    v_sec = FRACCION_SECANTE * v_max
    k = next(i for i in range(1, len(v)) if v[i] >= v_sec)
    d_sec = d[k - 1] + (v_sec - v[k - 1]) * (d[k] - d[k - 1]) / (v[k] - v[k - 1])
    k_sec = v_sec / d_sec
    d_y = v_max / k_sec

    v_ult = FRACCION_ULTIMA * v_max
    d_u: float | None = None
    for i in range(i_pico + 1, len(v)):
        if v[i] <= v_ult:
            d_u = d[i - 1] + (v_ult - v[i - 1]) * (d[i] - d[i - 1]) / (v[i] - v[i - 1])
            break
    if d_u is not None:
        criterio = "0,8 Vmax"
    else:
        d_u = d[-1]
        criterio = "limite declarado" if delta_limite is not None else "fin de la curva"
    menor, d_menor, d_previo = _caida_mas_honda(d, v)

    resultado: dict[str, Any] = {
        "v_max_kn": v_max,
        "delta_v_max_m": d[i_pico],
        "v_secante_kn": v_sec,
        "delta_secante_m": d_sec,
        "k_secante_kn_m": k_sec,
        "delta_y_m": d_y,
        "delta_u_m": d_u,
        "v_en_delta_u_kn": _valor_en(d, v, d_u),
        "criterio_delta_u": criterio,
        "fraccion_v_final": v[-1] / v_max,
        "delta_final_m": d[-1],
        "menor_fraccion_maximo_previo": menor,
        "delta_menor_fraccion_m": d_menor,
        "delta_maximo_previo_m": d_previo,
        "mu_u": d_u / d_y,
        "et_kj": _integral_hasta(d, v, d_u),
        "delta_limite_m": delta_limite,
        "metodo_fluencia": "secante a 0,75 Vmax: δy = δ(0,75 Vmax)/0,75",
        "referencia_fluencia": REFERENCIA_FLUENCIA,
    }
    if altura_m is not None:
        resultado.update(
            altura_m=altura_m,
            deriva_y=d_y / altura_m,
            deriva_v_max=d[i_pico] / altura_m,
            deriva_u=d_u / altura_m,
        )
    return resultado


def idealizar_especimen(esp: Especimen, envolvente: tuple[Sequence[float], Sequence[float]]) -> dict[str, Any]:
    """``idealizar`` con el límite declarado del espécimen; exige un δu admisible.

    La envolvente debe llegar al alcance del espécimen. δu es admisible si sale
    del criterio de 0,8 Vmax o, solo con límite declarado, si es ese límite; si
    no, lanza ``SinDeltaUAdmisible``.
    """
    d, _ = envolvente
    if abs(d[-1] * 1000.0 - esp.alcance_mm) > 1e-6:
        raise ErrorCalibracion(
            f"La envolvente de {esp.clave} termina en {_es(d[-1] * 1000.0, '.6g')} mm y no en su alcance de "
            f"{_es(esp.alcance_mm)} mm"
        )
    limite = None if esp.delta_limite_mm is None else esp.delta_limite_mm / 1000.0
    ideal = idealizar(*envolvente, delta_limite=limite, altura_m=esp.altura_m)
    if ideal["criterio_delta_u"] not in ("0,8 Vmax", "limite declarado"):
        raise SinDeltaUAdmisible(
            f"{esp.clave}: sin δu admisible: la envolvente de la corrida monotónica (hasta {_es(esp.alcance_mm)} mm) "
            f"no baja a 0,8 Vmax después del pico (Vmax = {_es(ideal['v_max_kn'], '.1f')} kN en "
            f"{_es(ideal['delta_v_max_m'] * 1000.0, '.1f')} mm; V final/Vmax = {_es(ideal['fraccion_v_final'], '.3f')}; "
            f"caída más honda respecto del máximo previo: {_es(ideal['menor_fraccion_maximo_previo'], '.3f')}) y el "
            "espécimen no tiene límite "
            "declarado: no se calibra y no tiene tabla derivada"
        )
    return ideal


def clase_por_ductilidad(delta_max: float, idealizacion: dict[str, Any]) -> str:
    """Clase de daño provisional por ductilidad μ = δmax/δy (supuesto de laboratorio).

    "0" sin desplazamiento; "V" si δmax >= δu; si no, la primera clase de
    ``LIMITES_DUCTILIDAD`` cuyo límite no supera μ, o "IV" por encima del último.
    """
    if delta_max <= 0.0:
        return "0"
    if delta_max >= idealizacion["delta_u_m"] * (1.0 - 1e-6):
        return "V"
    mu = delta_max / idealizacion["delta_y_m"]
    for clase, limite in LIMITES_DUCTILIDAD:
        if mu <= limite:
            return clase
    return "IV"


def ductilidades_representativas(idealizacion: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Intervalo de μ de cada clase (truncado en μu) y su valor representativo.

    Para I a IV el representativo es el punto medio del intervalo; para V, μu.
    ``None`` indica una clase vacía antes de δu.
    """
    mu_u = idealizacion["mu_u"]
    limites: list[tuple[str, float, float]] = []
    inf = 0.0
    for clase, sup in LIMITES_DUCTILIDAD:
        limites.append((clase, inf, sup))
        inf = sup
    limites.append(("IV", inf, math.inf))
    salida: dict[str, dict[str, Any]] = {}
    for clase, inf, sup in limites:
        sup_t = min(sup, mu_u)
        vacia = inf >= mu_u
        salida[clase] = {
            "mu_inf": inf,
            "mu_sup": None if math.isinf(sup) else sup,
            "mu_sup_truncado": None if vacia else sup_t,
            "mu_representativa": None if vacia else 0.5 * (inf + sup_t),
            "vacia": vacia,
        }
    salida["V"] = {"mu_inf": mu_u, "mu_sup": None, "mu_sup_truncado": None, "mu_representativa": mu_u, "vacia": False}
    return salida


def eta_desde_ciclo(
    envolvente: tuple[Sequence[float], Sequence[float]],
    ciclo: tuple[Sequence[float], Sequence[float]],
    delta_u: float,
) -> dict[str, Any]:
    """eta = 1 - Ed/Et de un ciclo 0 -> +δmax -> descarga.

    Ed es el área del lazo carga-descarga: la integral de V dδ a lo largo del
    ciclo desde el origen hasta el corte de la descarga con fuerza nula (punto
    interpolado). Et es la integral de la envolvente de 0 a δu.
    """
    d_env, v_env = envolvente
    d, v = list(ciclo[0]), list(ciclo[1])
    if len(d) != len(v) or len(d) < 3:
        raise ValueError("El ciclo necesita al menos tres puntos con δ y V")
    i_max = max(range(len(d)), key=d.__getitem__)
    if v[i_max] <= 0.0:
        raise ErrorCalibracion("La fuerza en la inversión del ciclo no es positiva")
    camino_d, camino_v = d[: i_max + 1], v[: i_max + 1]
    corte = False
    for j in range(i_max + 1, len(d)):
        if v[j] <= 0.0:
            # v[j-1] > 0 >= v[j]: corte lineal con V = 0 entre las dos muestras.
            t = v[j - 1] / (v[j - 1] - v[j])
            camino_d.append(d[j - 1] + t * (d[j] - d[j - 1]))
            camino_v.append(0.0)
            corte = True
            break
        camino_d.append(d[j])
        camino_v.append(v[j])
    ed = integrar_trapecio(camino_d, camino_v)
    et = _integral_hasta(d_env, v_env, delta_u)
    if et <= 0.0:
        raise ErrorCalibracion("La energía total Et de la envolvente no es positiva")
    eta_bruto = 1.0 - ed / et
    d_max, v_rev = d[i_max], v[i_max]
    d_fin, v_fin = camino_d[-1], camino_v[-1]
    return {
        "delta_max_m": d_max,
        "v_en_delta_max_kn": v_rev,
        "corte_fuerza_nula": corte,
        "delta_residual_m": d_fin if corte else None,
        "k_descarga_kn_m": (v_rev - v_fin) / (d_max - d_fin) if d_max > d_fin else None,
        "ed_kj": ed,
        "et_kj": et,
        "er_kj": et - ed,
        "eta": min(1.0, max(0.0, eta_bruto)),
        "eta_sin_recortar": eta_bruto,
        "puntos_ciclo": len(d),
    }


def eta_lineal(
    envolvente: tuple[Sequence[float], Sequence[float]],
    delta_max: float,
    delta_u: float,
    k_descarga: float,
) -> float:
    """Variante con descarga lineal: Ed = ∫₀^δmax V dδ - V(δmax)²/(2 k_descarga).

    La carga sigue la envolvente y la descarga es una recta de rigidez
    ``k_descarga`` hasta fuerza nula; η = 1 - Ed/Et con Et = ∫₀^δu de la envolvente.
    """
    if k_descarga is None or k_descarga <= 0.0:
        raise ValueError("k_descarga debe ser positiva")
    d_env, v_env = envolvente
    v_dmax = _valor_en(d_env, v_env, delta_max)
    ed = _integral_hasta(d_env, v_env, delta_max) - v_dmax * v_dmax / (2.0 * k_descarga)
    et = _integral_hasta(d_env, v_env, delta_u)
    return min(1.0, max(0.0, 1.0 - ed / et))


# ---------------------------------------------------------------------------
# Corridas del motor
# ---------------------------------------------------------------------------


def protocolo_ciclo(delta_max_mm: float, paso_max_mm: float = PASO_MAXIMO_MM, pasos_min: int = PASOS_MINIMOS_RAMA) -> list[float]:
    """Historia 0 -> +δmax -> 0 en mm con pasos iguales <= ``paso_max_mm``."""
    if delta_max_mm <= 0.0:
        raise ValueError("δmax debe ser positivo")
    n = max(pasos_min, math.ceil(delta_max_mm / paso_max_mm - 1e-9))
    subida = [delta_max_mm * i / n for i in range(n)] + [delta_max_mm]
    bajada = [delta_max_mm * (n - i) / n for i in range(1, n)] + [0.0]
    return subida + bajada


def _argumentos_motor(
    especimen_clave: str,
    analisis: str,
    salida: str,
    *,
    tip_mm: float | None = None,
    pasos: int | None = None,
    protocolo: str | None = None,
    opciones: Sequence[str] | None = None,
) -> list[str]:
    args = ["--output-dir", salida, "--analysis", analisis, "--specimen", especimen_clave]
    if opciones is None:
        opciones = OPCIONES_ELEMENTO + (OPCIONES_CICLO if analisis == "cyclic" else ())
    args += list(opciones)
    if analisis == "monotonic":
        if tip_mm is None or pasos is None:
            raise ValueError("La corrida monotónica necesita tip_mm y pasos")
        args += ["--monotonic-tip-mm", repr(float(tip_mm)), "--monotonic-steps", str(int(pasos))]
    else:
        if protocolo is None:
            raise ValueError("La corrida cíclica necesita un protocolo prescrito")
        args += ["--protocol-csv", protocolo, "--protocol-units", "mm"]
    return args


def _entorno_motor() -> dict[str, str]:
    entorno = dict(os.environ)
    extra = [str(p) for p in RUTAS_BIBLIOTECAS if p.is_dir()]
    if extra:
        entorno["PATH"] = os.pathsep.join(extra + [entorno.get("PATH", "")])
    return entorno


def ejecutable_por_defecto() -> Path:
    return Path(os.environ.get("FALL_N_EJECUTABLE") or EJECUTABLE_POR_DEFECTO)


def ejecutable_disponible(exe: Path | str | None = None, tiempo_max_s: float = 60.0) -> bool:
    """True si el ejecutable existe y responde a ``--help`` (bibliotecas presentes)."""
    ruta = Path(exe) if exe is not None else ejecutable_por_defecto()
    if not ruta.is_file():
        return False
    try:
        proc = subprocess.run(
            [str(ruta), "--help"], capture_output=True, timeout=tiempo_max_s, env=_entorno_motor()
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0


def correr_fall_n(
    exe: Path | str,
    especimen: str,
    salida: Path | str,
    analisis: str,
    *,
    tip_mm: float | None = None,
    pasos: int | None = None,
    protocolo_mm: Sequence[float] | None = None,
    opciones: Sequence[str] | None = None,
    tiempo_max_s: float = 300.0,
) -> Path:
    """Corre fall_n en un directorio temporal y copia a ``salida`` solo ``ARCHIVOS_CONSERVADOS``.

    ``analisis`` es "monotonic" (con ``tip_mm`` y ``pasos``) o "cyclic" (con la
    historia prescrita ``protocolo_mm``, en mm). Devuelve ``salida``. Lanza
    ``ErrorCalibracion`` si el motor no termina la historia declarada.
    """
    ruta_exe = Path(exe)
    if not ruta_exe.is_file():
        raise ErrorCalibracion(f"No existe el ejecutable de fall_n: {ruta_exe}")
    if especimen not in ESPECIMENES:
        raise ValueError(f"Espécimen desconocido {especimen!r}")
    analisis = analisis.lower()
    if analisis not in ("monotonic", "cyclic"):
        raise ValueError("analisis debe ser 'monotonic' o 'cyclic'")
    destino = Path(salida)
    with tempfile.TemporaryDirectory(prefix="precare_falln_") as tmp:
        dir_tmp = Path(tmp)
        dir_corrida = dir_tmp / "salida"
        protocolo = None
        if analisis == "cyclic":
            if not protocolo_mm or len(protocolo_mm) < 2:
                raise ValueError("protocolo_mm necesita al menos dos desplazamientos")
            ruta_prot = dir_tmp / "protocolo_mm.txt"
            ruta_prot.write_text("".join(f"{x:.9f} 0\n" for x in protocolo_mm), encoding="utf-8")
            protocolo = str(ruta_prot)
        args = [str(ruta_exe)] + _argumentos_motor(
            especimen, analisis, str(dir_corrida), tip_mm=tip_mm, pasos=pasos, protocolo=protocolo, opciones=opciones
        )
        try:
            proc = subprocess.run(
                args,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=tiempo_max_s,
                env=_entorno_motor(),
                cwd=dir_tmp,
            )
        except subprocess.TimeoutExpired as exc:
            raise ErrorCalibracion(f"fall_n superó {tiempo_max_s} s ({especimen}, {analisis})") from exc
        manifiesto = dir_corrida / "runtime_manifest.json"
        estado = None
        if manifiesto.is_file():
            estado = json.loads(manifiesto.read_text(encoding="utf-8")).get("status")
        if proc.returncode != 0 or estado != "completed":
            cola = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-5:])
            raise ErrorCalibracion(
                f"fall_n no completó la historia ({especimen}, {analisis}, código {proc.returncode}, "
                f"estado {estado!r}):\n{cola}"
            )
        destino.mkdir(parents=True, exist_ok=True)
        for nombre in ARCHIVOS_CONSERVADOS:
            shutil.copyfile(dir_corrida / nombre, destino / nombre)
    return destino


def pasos_monotonica_hasta(alcance_mm: float) -> int:
    """Pasos de la corrida monotónica hasta ``alcance_mm`` con pasos <= ``PASO_MAXIMO_MONOTONICA_MM``."""
    return max(PASOS_MINIMOS_MONOTONICA, math.ceil(alcance_mm / PASO_MAXIMO_MONOTONICA_MM - 1e-9))


def pasos_monotonica(esp: Especimen) -> int:
    return pasos_monotonica_hasta(esp.alcance_mm)


def comprobar_degradacion(
    especimen_clave: str,
    alcance_mm: float = ALCANCE_COMPROBACION_RETIRO_MM,
    exe: Path | str | None = None,
    *,
    tiempo_max_s: float = 900.0,
) -> dict[str, Any]:
    """Corre la monotónica hasta ``alcance_mm`` en un directorio temporal (no guarda nada) y la idealiza.

    Sirve para comprobar si la envolvente baja a 0,8 Vmax (``criterio_delta_u``
    «0,8 Vmax») o no («fin de la curva»), por ejemplo en los ``RETIRADOS``.
    """
    esp = especimen(especimen_clave)
    ruta_exe = Path(exe) if exe is not None else ejecutable_por_defecto()
    pasos = pasos_monotonica_hasta(alcance_mm)
    with tempfile.TemporaryDirectory(prefix="precare_comprobar_") as tmp:
        salida = correr_fall_n(
            ruta_exe, esp.clave, Path(tmp) / NOMBRE_MONOTONICA, "monotonic",
            tip_mm=alcance_mm, pasos=pasos, tiempo_max_s=tiempo_max_s,
        )
        envolvente = leer_curva(salida / "comparison_hysteresis.csv")
        build = _leer_manifiesto(salida).get("build", "")
    return {
        "especimen": esp.clave,
        "alcance_mm": alcance_mm,
        "pasos": pasos,
        "build": build,
        "envolvente": envolvente,
        "idealizacion": idealizar(*envolvente, altura_m=esp.altura_m),
    }


# ---------------------------------------------------------------------------
# Calibración
# ---------------------------------------------------------------------------


def _sha256(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def huella_ejecutable(exe: Path | str | None = None) -> str | None:
    """SHA-256 del ejecutable de fall_n (``None`` si no existe)."""
    ruta = Path(exe) if exe is not None else ejecutable_por_defecto()
    return _sha256(ruta) if ruta.is_file() else None


def verificar_coherencia(eta: dict[str, float], parametros: dict[str, Any]) -> dict[str, Any]:
    """Contrasta una tabla eta con los umbrales del control ``r_fuera_de_rango`` de las tablas.

    El control avisa si en un piso y dirección la fracción ``f`` de Q con clase
    III o más es de ``fraccion_q_clase_III_o_mas`` o más y R es de
    ``r_maximo_con_esa_fraccion`` o más, o si hay elementos de clase IV o V y R es
    de ``r_leve_con_clase_IV_o_V`` o más. Con la tabla, el caso frontera (la
    fracción f en clase III y el resto sin daño) da R = (1 - f) + f·η_III, y un
    piso con todos sus elementos en clase IV o V da R = η_IV o η_V: si esos R
    alcanzan los umbrales, la tabla y el control no son coherentes entre sí.
    """
    cfg = parametros.get("coherencia", {})
    f = float(cfg.get("fraccion_q_clase_III_o_mas", 0.5))
    r_max = float(cfg.get("r_maximo_con_esa_fraccion", 0.80))
    r_leve = float(cfg.get("r_leve_con_clase_IV_o_V", 0.95))
    r_frontera = (1.0 - f) + f * eta["III"]
    comprobaciones = [
        {
            "regla": f"{_es(f)} de Q en clase III y el resto sin daño: R < {_es(r_max)}",
            "r": r_frontera,
            "cumple": r_frontera < r_max,
        },
        {"regla": f"todo en clase III: R < {_es(r_max)}", "r": eta["III"], "cumple": eta["III"] < r_max},
        {"regla": f"todo en clase IV: R < {_es(r_leve)}", "r": eta["IV"], "cumple": eta["IV"] < r_leve},
        {"regla": f"todo en clase V: R < {_es(r_leve)}", "r": eta["V"], "cumple": eta["V"] < r_leve},
    ]
    return {
        "umbrales": {"fraccion_q_clase_III_o_mas": f, "r_maximo_con_esa_fraccion": r_max, "r_leve_con_clase_IV_o_V": r_leve},
        "comprobaciones": comprobaciones,
        "cumple": all(c["cumple"] for c in comprobaciones),
    }


def sensibilidad_delta_u(
    ideal: dict[str, Any],
    ciclos: dict[str, dict[str, Any]],
    factor: float = FACTOR_SENSIBILIDAD_DELTA_U,
    envolvente: tuple[Sequence[float], Sequence[float]] | None = None,
) -> dict[str, Any]:
    """eta de los ciclos representativos con δu y con ``factor``·δu.

    Et alterna = ∫₀^(factor·δu) V dδ con la envolvente de la corrida hasta donde
    llega y, más allá (o desde δu si no se da la envolvente), V constante e igual
    a su último valor (meseta). La meseta subestima Et si la columna sigue
    endureciendo y la sobrestima si se degrada: es una estimación del orden de la
    sensibilidad, no un resultado del motor.
    """
    d_u = ideal["delta_u_m"]
    d_alt = factor * d_u
    if envolvente is not None:
        d_env, v_env = envolvente
        d_fin = min(d_alt, d_env[-1])
        et_alterno = _integral_hasta(d_env, v_env, d_fin) + max(0.0, d_alt - d_fin) * _valor_en(d_env, v_env, d_fin)
        meseta_desde = d_fin if d_alt > d_fin * (1.0 + 1e-12) else None
    else:
        et_alterno = ideal["et_kj"] + (factor - 1.0) * d_u * ideal["v_en_delta_u_kn"]
        meseta_desde = d_u
    filas = []
    for clase, r in sorted(ciclos.items(), key=lambda kv: CLASES.index(kv[0])):
        eta_alt = max(0.0, 1.0 - r["ed_kj"] / et_alterno)
        filas.append({"clase": clase, "ciclo": r["nombre"], "ed_kj": r["ed_kj"], "eta": r["eta"], "eta_alterno": eta_alt,
                      "diferencia": eta_alt - r["eta"]})
    if meseta_desde is None:
        metodo = f"Et con δu y con {_es(factor)}·δu, con la envolvente de la corrida (llega más allá de {_es(factor)}·δu)"
    else:
        metodo = (
            f"Et con δu y con {_es(factor)}·δu: envolvente de la corrida hasta {_es(meseta_desde * 1000.0, '.3f')} mm y, "
            "más allá, "
            "en meseta al último valor (estimación)"
        )
    return {
        "metodo": metodo,
        "factor": factor,
        "delta_u_m": d_u,
        "delta_alterno_m": d_alt,
        "meseta_desde_m": meseta_desde,
        "et_kj": ideal["et_kj"],
        "et_alterno_kj": et_alterno,
        "ciclos": filas,
    }


def clase_del_ciclo(clase: str, con_ciclo: Iterable[str]) -> str:
    """Clase cuyo ciclo representativo da el valor de ``clase`` (I a V) en la tabla.

    La propia clase si tiene ciclo; si está vacía antes de δu, la siguiente que lo
    tenga (lado seguro), aunque sea la V.
    """
    disponibles = set(con_ciclo)
    for c in CLASES_DANO[CLASES_DANO.index(clase):]:
        if c in disponibles:
            return c
    raise ErrorCalibracion(f"Ninguna clase desde la {clase} tiene ciclo representativo")


def cambios_clases_tabla(sensibilidad: dict[str, Any]) -> list[dict[str, Any]]:
    """Cambio de eta con el δu alterno del ciclo del que sale cada clase I a IV de la tabla.

    Una clase vacía antes de δu cuenta con el ciclo de la clase de la que toma su
    valor (``clase_del_ciclo``), aunque sea el de la clase V; la clase V de la
    tabla vale 0 y no depende de δu.
    """
    filas = {f["clase"]: f for f in sensibilidad["ciclos"]}
    cambios = []
    for clase in CLASES_DANO[:-1]:
        fuente = clase_del_ciclo(clase, filas)
        cambios.append({
            "clase": clase,
            "clase_del_ciclo": fuente,
            "ciclo": filas[fuente]["ciclo"],
            "diferencia": filas[fuente]["diferencia"],
        })
    return cambios


def _ruta_relativa(ruta: Path, raiz: Path = RAIZ_CARE) -> str:
    try:
        return ruta.resolve().relative_to(raiz).as_posix()
    except ValueError:
        return ruta.as_posix()


def _leer_manifiesto(dir_corrida: Path) -> dict[str, Any]:
    return json.loads((dir_corrida / "runtime_manifest.json").read_text(encoding="utf-8"))


def revision_de_build(build: str) -> str:
    """Revisión git del binario a partir del campo ``build`` del manifiesto."""
    return build.split()[0] if build else "desconocida"


def plan_de_ciclos(
    idealizacion: dict[str, Any], delta_limite_mm: float | None = None, complementarios: bool = True
) -> list[dict[str, Any]]:
    """Ciclos a correr, ordenados por δmax.

    Uno por clase no vacía en su ductilidad representativa (el de la clase V en
    δu: el límite declarado si δu es ese límite o, si δu sale de 0,8 Vmax, el
    micrómetro siguiente) y, si ``complementarios``, uno en cada límite de
    ``LIMITES_DUCTILIDAD`` anterior a δu.
    """
    d_y_mm = idealizacion["delta_y_m"] * 1000.0
    d_u_mm = idealizacion["delta_u_m"] * 1000.0
    plan: list[dict[str, Any]] = []
    for clase, info in ductilidades_representativas(idealizacion).items():
        if info["vacia"]:
            continue
        if clase == "V":
            if idealizacion["criterio_delta_u"] == "limite declarado" and delta_limite_mm is not None:
                d_mm = float(delta_limite_mm)
            else:
                d_mm = math.ceil(d_u_mm * 1000.0 - 1e-6) / 1000.0
        else:
            d_mm = round(info["mu_representativa"] * d_y_mm, 3)
        plan.append({"delta_max_mm": d_mm, "papel": "representativa", "clase_objetivo": clase})
    if complementarios:
        for clase, limite in LIMITES_DUCTILIDAD:
            # Al micrómetro por debajo del límite: el ciclo queda dentro de la clase.
            d_mm = math.floor(limite * d_y_mm * 1000.0 - 1e-3) / 1000.0
            if d_mm < d_u_mm * (1.0 - 1e-6):
                plan.append({"delta_max_mm": d_mm, "papel": "limite_de_clase", "clase_objetivo": clase})
    plan.sort(key=lambda c: c["delta_max_mm"])
    for c in plan:
        c["nombre"] = f"{PREFIJO_CICLO}{c['delta_max_mm']:08.3f}mm"
    return plan


def _limpiar_corridas(dir_esp: Path) -> None:
    if not dir_esp.is_dir():
        return
    for hijo in dir_esp.iterdir():
        if hijo.is_dir() and (hijo.name == NOMBRE_MONOTONICA or hijo.name.startswith(PREFIJO_CICLO)):
            shutil.rmtree(hijo)


def evaluar_corridas(especimen_clave: str, dir_calibracion: Path | None = None) -> dict[str, Any]:
    """Idealización y eta de todos los ciclos guardados de un espécimen (ordenados por δmax)."""
    esp = especimen(especimen_clave)
    dir_esp = (dir_calibracion or DIRECTORIO_CALIBRACION) / esp.clave
    dir_mono = dir_esp / NOMBRE_MONOTONICA
    if not (dir_mono / "comparison_hysteresis.csv").is_file():
        raise ErrorCalibracion(f"No hay corrida monotónica guardada en {dir_mono}")
    envolvente = leer_curva(dir_mono / "comparison_hysteresis.csv")
    ideal = idealizar_especimen(esp, envolvente)
    d_u = ideal["delta_u_m"]
    ciclos = []
    for dir_ciclo in sorted(p for p in dir_esp.iterdir() if p.is_dir() and p.name.startswith(PREFIJO_CICLO)):
        curva = leer_curva(dir_ciclo / "comparison_hysteresis.csv")
        r = eta_desde_ciclo(envolvente, curva, d_u)
        r["nombre"] = dir_ciclo.name
        r["mu"] = r["delta_max_m"] / ideal["delta_y_m"]
        r["clase"] = clase_por_ductilidad(r["delta_max_m"], ideal)
        r["eta_lineal_k_ciclo"] = eta_lineal(envolvente, r["delta_max_m"], d_u, r["k_descarga_kn_m"])
        r["eta_lineal_k_secante"] = eta_lineal(envolvente, r["delta_max_m"], d_u, ideal["k_secante_kn_m"])
        ciclos.append(r)
    ciclos.sort(key=lambda r: r["delta_max_m"])
    return {"especimen": esp, "directorio": dir_esp, "envolvente": envolvente, "idealizacion": ideal, "ciclos": ciclos}


def _piso_milesimas(x: float) -> float:
    """Redondeo hacia abajo a tres decimales (lado seguro)."""
    return math.floor(x * 1000.0 + 1e-9) / 1000.0


def _regla_clases() -> str:
    """Texto de la correspondencia clase-ductilidad de ``LIMITES_DUCTILIDAD``."""
    partes = []
    inf = 0.0
    for clase, sup in LIMITES_DUCTILIDAD:
        partes.append(f"{clase}: {inf:g} < μ <= {sup:g}")
        inf = sup
    partes.append(f"IV: μ > {inf:g} con δmax < δu")
    partes.append("V: δmax >= δu")
    return (
        "; ".join(partes)
        + ". Valor representativo: punto medio del intervalo de μ truncado en μu (V: μu)."
    )


def _criterio_delta_u(esp: Especimen, ideal: dict[str, Any]) -> dict[str, Any]:
    """Regla de δu, la que se aplicó al espécimen y su fuente (trazabilidad)."""
    return {
        "regla": (
            "δu = primer δ posterior al pico con V <= 0,8 Vmax en la corrida monotónica de fall_n (lineal entre "
            "muestras). Si la envolvente no baja a 0,8 Vmax: el límite declarado, que solo tiene la columna de "
            "referencia interna del motor; un espécimen de ensayo sin degradación no tiene δu admisible y no se "
            "calibra. No se usan límites, curvas ni resultados de los ensayos."
        ),
        "aplicado": ideal["criterio_delta_u"],
        "delta_u_m": ideal["delta_u_m"],
        "alcance_corrida_mm": esp.alcance_mm,
        "limite_declarado_mm": esp.delta_limite_mm,
        "fuente_limite": esp.fuente_limite or None,
        "retirados": {clave: motivo_retiro(clave) for clave in RETIRADOS},
    }


def calibrar(
    especimen_clave: str,
    exe: Path | str | None = None,
    *,
    dir_calibracion: Path | None = None,
    dir_derivadas: Path | None = None,
    correr: bool = True,
    complementarios: bool = True,
    tiempo_max_s: float = 300.0,
) -> dict[str, Any]:
    """Calibra eta de columna dúctil con fall_n para un espécimen.

    Con ``correr`` corre el motor (monotónica y ciclos del plan) y guarda en
    ``<dir_calibracion>/<especimen>/<corrida>/`` solo ``ARCHIVOS_CONSERVADOS``;
    sin ``correr`` recalcula desde las corridas guardadas. Escribe
    ``eta_falln_<especimen>.csv`` (esquema de ``eta.csv``, un solo tipo
    ``columna_ductil``, ``tabla_propia`` = no) y ``eta_falln_<especimen>.json``
    (trazabilidad) en ``dir_derivadas`` y devuelve el contenido del JSON. Si la
    envolvente no da un δu admisible lanza ``SinDeltaUAdmisible`` sin tocar las
    corridas guardadas ni las tablas derivadas.
    """
    esp = especimen(especimen_clave)
    base = dir_calibracion or DIRECTORIO_CALIBRACION
    dir_esp = base / esp.clave
    ruta_exe = Path(exe) if exe is not None else ejecutable_por_defecto()
    if correr:
        # Se corre en un directorio provisional: si una corrida falla, las guardadas no se tocan.
        provisional = base / f".{esp.clave}_en_curso"
        if provisional.exists():
            shutil.rmtree(provisional)
        try:
            correr_fall_n(
                ruta_exe, esp.clave, provisional / NOMBRE_MONOTONICA, "monotonic",
                tip_mm=esp.alcance_mm, pasos=pasos_monotonica(esp), tiempo_max_s=tiempo_max_s,
            )
            envolvente = leer_curva(provisional / NOMBRE_MONOTONICA / "comparison_hysteresis.csv")
            ideal = idealizar_especimen(esp, envolvente)
            for c in plan_de_ciclos(ideal, esp.delta_limite_mm, complementarios):
                correr_fall_n(
                    ruta_exe, esp.clave, provisional / c["nombre"], "cyclic",
                    protocolo_mm=protocolo_ciclo(c["delta_max_mm"]), tiempo_max_s=tiempo_max_s,
                )
        except BaseException:
            shutil.rmtree(provisional, ignore_errors=True)
            raise
        _limpiar_corridas(dir_esp)
        dir_esp.mkdir(parents=True, exist_ok=True)
        for hijo in sorted(provisional.iterdir()):
            shutil.move(str(hijo), str(dir_esp / hijo.name))
        provisional.rmdir()
    envolvente = leer_curva(dir_esp / NOMBRE_MONOTONICA / "comparison_hysteresis.csv")
    ideal = idealizar_especimen(esp, envolvente)
    plan = plan_de_ciclos(ideal, esp.delta_limite_mm, complementarios)
    faltan = [c["nombre"] for c in plan if not (dir_esp / c["nombre"] / "comparison_hysteresis.csv").is_file()]
    if faltan:
        raise ErrorCalibracion(f"Faltan corridas guardadas de {esp.clave}: {', '.join(faltan)} (use correr=True)")

    evaluacion = evaluar_corridas(esp.clave, base)
    por_nombre = {r["nombre"]: r for r in evaluacion["ciclos"]}
    manifiesto_mono = _leer_manifiesto(dir_esp / NOMBRE_MONOTONICA)
    build = manifiesto_mono.get("build", "")
    corridas: list[dict[str, Any]] = []
    for nombre, papel, extra in [(NOMBRE_MONOTONICA, "envolvente", None)] + [
        (c["nombre"], c["papel"], c) for c in plan
    ]:
        dir_c = dir_esp / nombre
        man = _leer_manifiesto(dir_c)
        if man.get("build", "") != build:
            raise ErrorCalibracion(f"La corrida {nombre} es de otro binario ({man.get('build')!r} != {build!r})")
        if abs(float(man.get("axial_compression_mn", math.nan)) - esp.carga_axial_mn) > 1e-12:
            raise ErrorCalibracion(f"La corrida {nombre} no tiene la carga axial del espécimen {esp.clave}")
        fila: dict[str, Any] = {
            "nombre": nombre,
            "papel": papel,
            "directorio": _ruta_relativa(dir_c),
            "analisis": man.get("analysis"),
            "puntos": man.get("comparison_hysteresis_point_count"),
            "tiempo_s": man.get("timing", {}).get("total_wall_seconds"),
            "sha256": {a: _sha256(dir_c / a) for a in ARCHIVOS_CONSERVADOS},
        }
        if extra is None:
            fila["argumentos"] = _argumentos_motor(
                esp.clave, "monotonic", "<salida>", tip_mm=esp.alcance_mm, pasos=pasos_monotonica(esp)
            )
            fila["paso_mm"] = esp.alcance_mm / pasos_monotonica(esp)
        else:
            r = por_nombre[nombre]
            if abs(r["delta_max_m"] - extra["delta_max_mm"] / 1000.0) > 1e-9:
                raise ErrorCalibracion(f"La corrida {nombre} no llega al δmax del plan")
            if papel == "representativa" and r["clase"] != extra["clase_objetivo"]:
                raise ErrorCalibracion(f"La corrida {nombre} cae en la clase {r['clase']}, no en {extra['clase_objetivo']}")
            n_rama = (len(protocolo_ciclo(extra["delta_max_mm"])) - 1) // 2
            fila["argumentos"] = _argumentos_motor(esp.clave, "cyclic", "<salida>", protocolo="<protocolo_mm.txt>")
            fila["protocolo"] = {
                "forma": "0 -> +δmax -> 0 (desplazamiento prescrito, mm)",
                "delta_max_mm": extra["delta_max_mm"],
                "pasos_por_rama": n_rama,
                "paso_mm": extra["delta_max_mm"] / n_rama,
            }
            fila["clase_objetivo"] = extra["clase_objetivo"]
            fila.update({k: r[k] for k in (
                "delta_max_m", "mu", "clase", "v_en_delta_max_kn", "corte_fuerza_nula", "delta_residual_m",
                "k_descarga_kn_m", "ed_kj", "et_kj", "er_kj", "eta", "eta_sin_recortar",
                "eta_lineal_k_ciclo", "eta_lineal_k_secante",
            )})
        corridas.append(fila)

    tablas_ref = cargar_tablas()
    ref = tablas_ref.eta["columna_ductil"]
    intervalos = ductilidades_representativas(ideal)
    representativas = {c["clase_objetivo"]: por_nombre[c["nombre"]] for c in plan if c["papel"] == "representativa"}
    notas: list[str] = []
    detalle: list[dict[str, Any]] = []
    eta_tabla: dict[str, float] = {"0": 1.0}
    previo = 1.0
    clases_dano = [c for c in CLASES if c != "0"]
    for clase in clases_dano:
        if clase in representativas:
            r = representativas[clase]
            origen = f"ciclo {r['nombre']}"
        else:
            siguiente = clase_del_ciclo(clase, representativas)
            r = representativas[siguiente]
            origen = f"clase vacía antes de δu: se toma el valor del ciclo de la clase {siguiente} (lado seguro)"
            notas.append(
                f"La clase {clase} no existe antes de δu (μu = {_es(ideal['mu_u'], '.2f')}); "
                f"toma el factor del ciclo de la clase {siguiente} (lado seguro)."
            )
        valor = min(previo, _piso_milesimas(r["eta"]))
        if clase == "V":
            valor = 0.0
            origen = (
                f"convención de la JBDPA: clase V = 0 (colapso, sin capacidad residual); el ciclo {r['nombre']} "
                f"hasta δu da eta = {_es(r['eta'], '.3f')}, que queda solo como dato de comparación"
            )
        elif valor < _piso_milesimas(r["eta"]):
            notas.append(f"La clase {clase} se recortó a {_es(valor, '.3f')} para que eta no crezca con la clase.")
        eta_tabla[clase] = valor
        previo = valor
        detalle.append({
            "clase": clase,
            "mu_intervalo": [intervalos[clase]["mu_inf"], intervalos[clase]["mu_sup_truncado"]],
            "mu_representativa": intervalos[clase]["mu_representativa"],
            "origen": origen,
            "delta_max_m": r["delta_max_m"],
            "mu_corrida": r["mu"],
            "eta_ciclo": r["eta"],
            "eta_lineal_k_ciclo": r["eta_lineal_k_ciclo"],
            "eta_lineal_k_secante": r["eta_lineal_k_secante"],
            "eta_tabla": valor,
            "eta_jbdpa": ref[clase],
            "diferencia_con_jbdpa": valor - ref[clase],
        })
    if ideal["criterio_delta_u"] == "limite declarado":
        notas.append(
            f"La envolvente no baja a 0,8 Vmax antes del límite declarado: V(δlim)/Vmax = "
            f"{_es(ideal['fraccion_v_final'], '.3f')}; δu = límite declarado = {_es(esp.delta_limite_mm)} mm "
            f"({esp.fuente_limite}). δu no sale de un criterio de capacidad (0,8 Vmax, deformación límite del acero "
            "o aplastamiento del núcleo): Et, la clase V y el umbral entre las clases IV y V dependen de ese límite "
            "y no representan el colapso ni el desplazamiento último de la columna."
        )
    else:
        notas.append(
            f"δu = {_es(ideal['delta_u_m'] * 1000.0, '.3f')} mm: primer desplazamiento posterior al pico (Vmax = "
            f"{_es(ideal['v_max_kn'], '.1f')} kN en {_es(ideal['delta_v_max_m'] * 1000.0, '.1f')} mm) con V <= 0,8 Vmax "
            f"en la corrida monotónica de fall_n (alcance {_es(esp.alcance_mm)} mm, pasos de "
            f"{_es(esp.alcance_mm / pasos_monotonica(esp))} mm, lineal entre muestras). Es la capacidad de "
            "desplazamiento del modelo (pequeñas deformaciones, sin P-Delta), no un dato del ensayo."
        )
    if esp.referencia:
        notas.append(
            f"Preset {esp.preset} del motor ({FUENTE_ESPECIMENES}); el código lo atribuye a {esp.descripcion} "
            f"({esp.referencia}). El prototipo no usa datos del ensayo (curvas, límites ni resultados), no comparó "
            "el preset con la publicación ni contrasta la corrida con el ensayo: no afirma que el motor reproduzca "
            "este espécimen."
        )
    else:
        notas.append(
            f"{esp.descripcion} (preset {esp.preset}, {FUENTE_ESPECIMENES}): no corresponde a un ensayo de laboratorio."
        )
    notas.append(
        "La clase V se fija en 0, como en la JBDPA (colapso, sin capacidad residual), para que un piso con todas "
        "sus columnas en clase V dé R = 0, la banda «colapso» y la categoría D; el eta del ciclo hasta δu "
        f"({_es(representativas['V']['eta'], '.3f')}, energía elástica recuperable en la descarga) queda en "
        "detalle_por_clase solo como dato de comparación."
        if "V" in representativas
        else "La clase V se fija en 0, como en la JBDPA (colapso, sin capacidad residual)."
    )
    sensibilidad = sensibilidad_delta_u(ideal, representativas, envolvente=envolvente)
    sensibilidad["clases_I_a_IV"] = cambios_clases_tabla(sensibilidad)
    mayor = max(sensibilidad["clases_I_a_IV"], key=lambda c: abs(c["diferencia"]))
    if mayor["clase_del_ciclo"] == mayor["clase"]:
        de_donde = f"clase {mayor['clase']}, con su ciclo {mayor['ciclo']}"
    else:
        de_donde = (
            f"clase {mayor['clase']}, vacía antes de δu, con el ciclo {mayor['ciclo']} de la clase "
            f"{mayor['clase_del_ciclo']}"
        )
    notas.append(
        f"Sensibilidad a δu: con {_es(sensibilidad['factor'])}·δu, el eta de los ciclos de los que salen las clases "
        f"I a IV de la tabla cambia hasta {_es(abs(mayor['diferencia']), '.3f')} ({de_donde}; "
        f"{sensibilidad['metodo']}; ver sensibilidad_delta_u). La tabla depende de la elección de δu."
    )
    coherencia_tabla = verificar_coherencia(eta_tabla, tablas_ref.parametros)
    incumplidas = [c for c in coherencia_tabla["comprobaciones"] if not c["cumple"]]
    if incumplidas:
        notas.append(
            "La tabla no es coherente con los umbrales del control r_fuera_de_rango de las tablas "
            f"{tablas_ref.version}: "
            + "; ".join(f"{c['regla']} no se cumple (R = {_es(c['r'], '.3f')})" for c in incumplidas)
            + ". Una ficha calculada con ella saldría con esa advertencia: los umbrales de coherencia y la tabla "
            "deben calibrarse juntos."
        )
    else:
        notas.append(f"La tabla cumple los umbrales del control r_fuera_de_rango de las tablas {tablas_ref.version}.")
    notas.append(
        "La correspondencia clase-ductilidad y el valor en el punto medio de cada intervalo son supuestos "
        "de laboratorio; la tabla no reemplaza a la JBDPA ni está calibrada para Colombia."
    )

    dir_der = dir_derivadas or DIRECTORIO_DERIVADAS
    dir_der.mkdir(parents=True, exist_ok=True)
    ruta_csv = dir_der / f"eta_falln_{esp.clave}.csv"
    ruta_json = dir_der / f"eta_falln_{esp.clave}.json"
    revision = revision_de_build(build)
    if ideal["criterio_delta_u"] == "limite declarado":
        texto_delta_u = f"límite declarado de {_es(esp.delta_limite_mm)} mm sin degradación"
    else:
        texto_delta_u = "0,8 Vmax en la corrida monotónica"
    fuente_csv = (
        f"Laboratorio pre-CaRe: fall_n {revision}, espécimen {esp.preset} (H = {esp.altura_m} m); "
        f"eta = 1 - Ed/Et (Maeda et al. 2004) con clases por ductilidad (supuesto de laboratorio); "
        f"delta_u = {texto_delta_u}; clase V = 0 (JBDPA); "
        + ("cumple" if coherencia_tabla["cumple"] else "no cumple")
        + f" los umbrales de coherencia de {tablas_ref.version}; "
        f"no calibrada para Colombia; trazabilidad en {ruta_json.name}"
    )
    with ruta_csv.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.writer(fh, lineterminator="\n")
        escritor.writerow(["tipo"] + [f"clase_{c}" for c in CLASES] + ["peso_q", "tabla_propia", "fuente"])
        escritor.writerow(
            ["columna_ductil", "1.00"] + [f"{eta_tabla[c]:.3f}" for c in clases_dano]
            + [f"{tablas_ref.peso('columna_ductil'):g}", "no", fuente_csv]
        )

    traza: dict[str, Any] = {
        "descripcion": "Factores eta de laboratorio para columna dúctil derivados con el motor multiescala fall_n",
        "aviso": AVISO_LABORATORIO,
        "version_protocolo": VERSION_PROTOCOLO,
        "version_precare": __version__,
        "generado_en": datetime.now().isoformat(timespec="seconds"),
        "tabla_csv": _ruta_relativa(ruta_csv),
        "especimen": {
            **asdict(esp),
            "relacion_carga_axial": esp.relacion_carga_axial,
            "deriva_alcance": esp.deriva_alcance,
            "deriva_limite": esp.deriva_limite,
            "fuente": FUENTE_ESPECIMENES,
        },
        "modelo_motor": MODELO_MOTOR,
        "motor": {
            "ejecutable": _ruta_relativa(ruta_exe, RAIZ_REPO),
            "build": build,
            "revision": revision,
            "sha256_ejecutable": huella_ejecutable(ruta_exe),
            "nota_ejecutable": (
                "Huella del ejecutable presente al escribir esta trazabilidad; las corridas declaran su build en "
                "runtime_manifest.json. Reconfigurar build-precare con cambios sin confirmar cambia la marca de un "
                "binario recompilado (FALL_N_BUILD_ID con «-dirty»)."
            ),
            "opciones_elemento": list(OPCIONES_ELEMENTO),
            "opciones_ciclo": list(OPCIONES_CICLO),
            "fuente_opciones": FUENTE_OPCIONES,
        },
        "definicion_eta": {
            "formula": "eta = Er/Et = 1 - Ed/Et",
            "ed": "área del lazo carga-descarga del ciclo 0 -> +δmax hasta el corte con fuerza nula",
            "et": "integral de la envolvente monotónica de 0 a δu",
            "variante_lineal": "Ed = ∫₀^δmax V dδ - V(δmax)²/(2k); k del ciclo (secante de descarga) o k secante a 0,75 Vmax",
            "referencia": REFERENCIA_ETA,
        },
        "criterio_delta_u": _criterio_delta_u(esp, ideal),
        "idealizacion": ideal,
        "supuesto_clases": {
            "limites_ductilidad": dict(LIMITES_DUCTILIDAD),
            "regla": _regla_clases(),
            "intervalos": intervalos,
        },
        "corridas": corridas,
        "eta_por_clase": eta_tabla,
        "detalle_por_clase": detalle,
        "verificacion_coherencia": coherencia_tabla,
        "sensibilidad_delta_u": sensibilidad,
        "comparacion_jbdpa": {
            "version_tablas": tablas_ref.version,
            "fuente": tablas_ref.fuentes.get("eta", ""),
            "eta_jbdpa": dict(ref),
            "eta_falln": eta_tabla,
            "diferencia": {c: eta_tabla[c] - ref[c] for c in CLASES},
            "diferencia_media_absoluta_I_a_V": sum(abs(eta_tabla[c] - ref[c]) for c in clases_dano) / len(clases_dano),
        },
        "notas": notas,
    }
    ruta_json.write_text(json.dumps(traza, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return traza


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m precare calibrar [especímenes] [--sin-correr | --comprobar] [--exe RUTA]``.

    Devuelve 1 si algún espécimen pedido no tiene δu admisible (no escribe su tabla).
    """
    parser = argparse.ArgumentParser(
        prog="python -m precare calibrar",
        description="Calibración de laboratorio de eta con fall_n (pre-CaRe v0-lab)",
    )
    parser.add_argument(
        "especimenes", nargs="*",
        help=f"por defecto los calibrados: {', '.join(CALIBRADOS)}; sin δu admisible: {', '.join(RETIRADOS)}",
    )
    parser.add_argument("--exe", type=Path, default=None, help="ejecutable de fall_n")
    grupo = parser.add_mutually_exclusive_group()
    grupo.add_argument("--sin-correr", action="store_true", help="recalcula desde las corridas guardadas")
    grupo.add_argument(
        "--comprobar", action="store_true",
        help=(
            f"solo corre la monotónica hasta {ALCANCE_COMPROBACION_RETIRO_MM:g} mm e informa si baja a 0,8 Vmax "
            f"(por defecto en {', '.join(RETIRADOS)}); no escribe nada"
        ),
    )
    args = parser.parse_args(argv)
    claves = args.especimenes or list(RETIRADOS if args.comprobar else CALIBRADOS)
    desconocidos = [c for c in claves if c not in ESPECIMENES]
    if desconocidos:
        parser.error(f"especímenes desconocidos: {', '.join(desconocidos)}")
    print(AVISO_LABORATORIO)
    codigo = 0
    for clave in claves:
        if args.comprobar:
            r = comprobar_degradacion(clave, exe=args.exe)
            i = r["idealizacion"]
            if i["criterio_delta_u"] == "0,8 Vmax":
                lectura = f"baja a 0,8 Vmax en δu = {_es(i['delta_u_m'] * 1000.0, '.3f')} mm"
            else:
                lectura = "no baja a 0,8 Vmax después del pico"
            print(
                f"{clave}: hasta {_es(r['alcance_mm'])} mm ({r['pasos']} pasos, {revision_de_build(r['build'])}): "
                f"Vmax = {_es(i['v_max_kn'], '.3f')} kN en {_es(i['delta_v_max_m'] * 1000.0, '.1f')} mm; caída más honda "
                f"respecto del máximo previo: {_es(i['menor_fraccion_maximo_previo'], '.4f')}; {lectura}"
            )
            continue
        try:
            traza = calibrar(clave, args.exe, correr=not args.sin_correr)
        except SinDeltaUAdmisible as exc:
            print(f"{exc}.")
            codigo = 1
            continue
        filas = ", ".join(f"{c}: {traza['eta_por_clase'][c]:.3f}" for c in CLASES)
        print(f"{clave}: {filas} -> {traza['tabla_csv']}")
    return codigo


if __name__ == "__main__":
    raise SystemExit(main())
