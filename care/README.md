# pre-CaRe v0-lab: prototipo de laboratorio de la herramienta CaRe

> PROTOTIPO DE LABORATORIO (pre-CaRe v0-lab): resultado de una prueba en entorno
> controlado con tablas no calibradas para Colombia. No usar para decisiones de ocupación.

## Qué es

pre-CaRe v0-lab es la unidad de software de laboratorio que integra los
componentes básicos de la herramienta CaRe (propuesta de la Universidad Nacional
de Colombia, Sede Medellín) y los prueba juntos con casos controlados, en el
sentido del nivel de madurez tecnológica TRL 4: componentes integrados que
funcionan en conjunto en un ambiente de laboratorio. No es la herramienta de
campo, sus tablas no están calibradas para Colombia y nada de lo que produce
sirve para decidir la ocupación de una edificación. Todo lo que genera lleva el
aviso de laboratorio (`precare.AVISO_LABORATORIO`): los PDF en cada página, el
tablero, el GeoJSON, los reportes, el `LEEME.txt` de la exportación y cada CSV
en su última columna (`aviso_laboratorio`). Toda ficha e informe se marcan como
resultado provisional: el protocolo v0-lab no está validado.

Lo que hace, de punta a punta, con cada envío del formulario de inspección:

```
envío ODK (JSON OData)
  → captura y validación ................ precare.captura (+ formulario)
  → nivel de réplicas de la zona ........ precare.replicas
  → R por piso y dirección .............. precare.capacidad
  → regla de decisión A a D, prioridad .. precare.decision
  → controles de coherencia ............. precare.coherencia
  → revisión de segundo nivel ........... precare.revision
  → plataforma SQLite (Figura 6 del DT) . precare.plataforma
  → ficha, informe y aviso en PDF ....... precare.documentos + plantillas/
  → CSV, GeoJSON y tablero territorial .. precare.plataforma + precare.tablero
```

`precare.pipeline` encadena todo y corre la campaña de laboratorio;
`precare.calibracion` es el enlace con el motor multiescala fall_n.

## Componentes

| Módulo | Qué hace | Referencia |
|---|---|---|
| `precare/modelo.py`, `precare/tablas.py` | Contrato compartido: entidades (edificación, inspección, elemento, ficha) y tablas versionadas | DT v1.3, §14.2 |
| `precare/formulario.py` | Especificación única del formulario; genera el XLSForm (`formulario/care_v0lab.xlsx`, openpyxl) y el XForm (`care_v0lab.xml`, pyxform) | ODK Collect / KoboCollect |
| `precare/captura.py` | Lee el JSON de un envío con la estructura de la API OData de ODK Central (`$expand=*`) y lo valida con errores legibles | `casos/README.md` |
| `precare/replicas.py` | Nivel de réplicas por zona (alto, medio, bajo) con Reasenberg y Jones (1989); el enjambre del Chocó con nivel manual | `tablas/v0-lab/zonas_replicas.csv` |
| `precare/capacidad.py` | Índice R = Σ η·Q / Σ Q por piso y dirección; verificación con la Ec. 3 de Nakano et al. (2004) | JBDPA |
| `precare/decision.py` | Regla de decisión: matriz banda × nivel, uso esencial, margen de tipologías, condiciones que prevalecen, daño no estructural, causa, medida inmediata y prioridad | DT §14.2.2 |
| `precare/coherencia.py` | Controles automáticos de coherencia (13 códigos de alerta; `decision` agrega otros 3) | Control de calidad 3 |
| `precare/revision.py` | Revisión de segundo nivel (C, D o con alertas; 24 h; prevalece la más restrictiva; concepto escrito, resolución de cada alerta y firma del revisor si quien inspeccionó no es ingeniero con matrícula) | Control de calidad 4 |
| `precare/privacidad.py` | Depuración de datos personales en los textos libres (plataforma y documentos) | DT §14.2.4 |
| `precare/plataforma.py` | Base SQLite con las 12 entidades de la Figura 6 del DT, más revisión y documento; procedencia y huella SHA-256 en cada registro; CSV y GeoJSON | DT, Figura 6 |
| `precare/documentos.py`, `plantillas/*.tex` | Ficha técnica, informe para los ocupantes (1 o 2 páginas) y aviso provisional, compilados con XeLaTeX | DT §14.2.3 y §14.2.4 |
| `precare/tablero.py` | Tablero territorial HTML autocontenido: resumen, cola de revisión, tabla priorizada y mapa SVG | DT §14.2.4 |
| `precare/calibracion.py` | Factores eta de columna dúctil por energía con corridas de fall_n | Maeda, Nakano y Lee (2004) |
| `precare/pipeline.py` | `procesar_envio`, `aplicar_revision` y `campana_laboratorio` (con su reporte) | — |
| `precare/cli.py`, `precare/__main__.py` | Línea de órdenes `python -m precare` | — |

## Requisitos

- Núcleo: Python 3.11 o posterior, solo con la biblioteca estándar.
- Opcionales (las pruebas que los usan se saltan si faltan): openpyxl (XLSForm),
  pyxform (XForm), con las versiones de `requirements-opcionales.txt`
  (openpyxl 3.1.5 y pyxform 4.5.0, con las que se generó el XForm publicado),
  XeLaTeX de TeX Live (PDF; Fira Sans o, si falta, Latin Modern), pdftotext
  (lectura de los PDF) y el ejecutable
  `build-precare/fall_n_reduced_rc_column_reference_benchmark.exe` de fall_n
  (calibración; en Windows necesita `C:/msys64/ucrt64/bin` en el PATH, que el
  módulo agrega solo). Las pruebas que corren el ejecutable comprueban que sea
  el build de las corridas guardadas, reproducen byte a byte la curva y el
  protocolo de una de ellas, repiten el primer paso de cada envolvente, la
  monotónica de tana90u7 con pasos de 1 mm y la corrida de 600 mm de los
  especímenes retirados; si es otro binario, se saltan con el motivo.

Todo se corre desde `care/`.

## Pruebas

```
cd care
python -m unittest discover -s tests -t .          # todas
python -m unittest -v tests.test_integracion        # extremo a extremo
```

Con CTest (una prueba por archivo `tests/test_*.py`, llamada `care_<modulo>`,
con la etiqueta `care`; el bloque está al final de `CMakeLists.txt`). Cada
prueba corre `python -m tests.correr tests.test_<modulo>`, que imprime una línea
`RESUMEN ... saltadas=N` con el motivo de cada salto (visible con `ctest -V`);
si se saltan todas, CTest la marca «Not Run», y con `PRECARE_SIN_SALTOS=1`
cualquier salto es una falla:

```
cmake -S .. -B ../build-precare -DPython3_EXECUTABLE=<python>
ctest --test-dir ../build-precare -L care --output-on-failure
PRECARE_SIN_SALTOS=1 ctest --test-dir ../build-precare -L care -V
```

Reconfigurar `build-precare` con cambios sin confirmar en el árbol cambia la
marca `FALL_N_BUILD_ID` («-dirty») de un ejecutable que se recompile después; el
ejecutable ya compilado no cambia.

`tests/test_integracion.py` corre cada caso de laboratorio contra los valores
calculados a mano de `casos/laboratorio/esperados.json`, la campaña completa en
un directorio temporal (base, documentos, CSV, GeoJSON, tablero y reporte), la
línea de órdenes con subprocess, una corrida con la tabla eta derivada de fall_n
y la compilación real de los PDF de un caso (si hay XeLaTeX), incluida una ruta
de más de 260 caracteres.

## Campaña de laboratorio

```
python -m precare laboratorio                       # escribe en evidencia/campana_v0lab/
python -m precare laboratorio --salida DIR --sin-pdf
```

La campaña registra el evento y la versión de las tablas, procesa los envíos de
`casos/laboratorio/` (23 envíos: 22 aceptados y uno que la captura debe
rechazar), aplica las 12 revisiones de segundo nivel definidas en
`esperados.json`, exporta CSV y GeoJSON, genera el tablero, mide los tiempos de
cada fase, compara cada caso con los valores calculados a mano (todas sus claves
de resultado; una clave desconocida es una diferencia) y escribe
`reporte_laboratorio.md` y `reporte_laboratorio.json`. El código de salida es 1
si algún caso no coincide con lo esperado. La campaña solo borra las salidas de
una campaña anterior: si `--salida` tiene, por ejemplo, una carpeta
`documentos` ajena (sin el marcador `.campana_precare` ni
`reporte_laboratorio.json`), se detiene sin tocar nada. Usa la tabla de zonas de
réplicas de la versión de las tablas.

Reloj de la campaña: para que sea reproducible, cada ficha se calcula con el
instante en que ODK Central recibió el envío (`__system.submissionDate`, en hora
de Colombia), cada revisión lleva su instante y la cola de revisión y el tablero
se evalúan en el instante de corte de `esperados.json` (2026-10-21 18:00,
UTC−5). Los tiempos de operación del reporte son de reloj real.

Salidas (en `evidencia/campana_v0lab/`):

| Archivo | Contenido |
|---|---|
| `reporte_laboratorio.md`, `.json` | Casos, categorías, alertas, revisiones, cola, verificación, tiempos, almacenamiento, comparación con fall_n, proyección y cuestiones operativas |
| `plataforma_laboratorio.sqlite` | Base de la plataforma con todo lo registrado |
| `exportacion_csv/` | Una tabla por archivo (UTF-8) y `LEEME.txt` |
| `edificaciones.geojson` | FeatureCollection RFC 7946, una entidad por edificación con su última ficha |
| `tablero.html` | Tablero territorial autocontenido |
| `documentos/<caso>/` | Ficha, informe y aviso (PDF y .tex); tras la revisión, en `<caso>/revisada/` |
| `ctest_care.txt` | Salida de `ctest -L care -V` con la línea `RESUMEN` de cada módulo (pruebas, saltadas con su motivo y fallas) |
| `.campana_precare` | Marcador: el directorio es salida de una campaña y la siguiente puede reescribir sus salidas |

## Línea de órdenes

```
python -m precare formulario  [--directorio DIR]
python -m precare replicas    [--fecha AAAA-MM-DD] [--json]
python -m precare procesar    ENVIO.json [...] --base BASE.sqlite [--docs DIR] [--sin-pdf]
                              [--eta-alterna tablas/derivadas/eta_falln_thesis.csv]
                              [--nivel ZONA=NIVEL] [--ahora ISO] [--reloj-envio] [--json]
python -m precare revisar     ENVIO.json --base BASE.sqlite --revisor-id ID --revisor-nombre NOMBRE
                              [--rol revisor|ingeniero] --matricula M --categoria {A,B,C,D}
                              --concepto TEXTO [--fecha ISO] [--docs DIR] [--sin-pdf]
python -m precare tablero     --base BASE.sqlite --salida TABLERO.html [--ahora ISO]
python -m precare calibrar    [thesis tana90u7] [--sin-correr | --comprobar] [--exe RUTA]
python -m precare laboratorio [--casos DIR] [--salida DIR] [--sin-pdf] [--ahora ISO]
```

`procesar` calcula el nivel de réplicas de la zona para la fecha de cada
inspección con la tabla de zonas de la versión de las tablas (o usa el que fija
`--nivel`, que prevalece y queda como actividad con fuente «equipo»), registra la
ficha tal como la calculó el motor y escribe sus documentos. Divide una
respuesta OData con varios envíos en uno por envío. Un envío ya registrado no se
recalcula ni regenera documentos: la salida informa el estado vigente de la
ficha (por ejemplo, emitida tras la revisión). `revisar` toma el envío que
produjo la ficha (su huella debe coincidir), reconstruye las tablas con que se
calculó desde su versión de calibración registrada (también si la tabla eta
alterna ya no está en su archivo), aplica el concepto del revisor, actualiza la
ficha y escribe la ficha y el informe emitidos, con el concepto del revisor y la
resolución de cada alerta. Una `--fecha` sin hora cuenta hasta el final de ese
día para el plazo, como en la plataforma. Atención: `calibrar` reescribe
`tablas/derivadas/` y, sin `--sin-correr`, además vuelve a correr fall_n y
reemplaza `calibracion/fall_n/`.

## Formato de entrada

Cada envío es el JSON de la API OData de ODK Central con `$expand=*`: grupos
como objetos anidados, repeticiones como listas, `geopoint` como GeoJSON
`[lon, lat, alt]`, `select_multiple` como códigos separados por espacios y
`__id` con el instanceID. La tabla completa de campos, las reglas de validación
y dos ejemplos están en `casos/README.md` y `casos/ejemplos/`.

## Casos de laboratorio

`casos/laboratorio/caso_*.json` son casos ficticios (edificaciones inventadas,
cerca de las cabeceras municipales del DANE en Chocó y Nariño, y una en
Medellín) y `esperados.json` trae, para cada uno, el resultado calculado a mano:
R por piso y dirección con su aritmética y la lectura de la matriz en el campo
`calculo`, el nivel de réplicas de su fecha (con el cálculo de Reasenberg y
Jones), la categoría, la causa, la prioridad, las alertas y el estado; además,
las revisiones de segundo nivel que aplica la campaña y su resultado esperado.

| Caso | Cubre |
|---|---|
| 01 a 04 | A, B, C y D por R (pórtico, muros con columnas de borde con Q = 6, columnas frágiles) |
| 05 | Escalamiento por uso esencial (centro de salud con nivel alto: B → C) |
| 06, 07 | Riesgo de caída aislable (B) y no aislable (C), con medida inmediata |
| 08 | Fuga de gas (C, corte del servicio) |
| 09 | Inclinación con R alto (C por la condición que prevalece) |
| 10 | Mecanismo fuera del plano en mampostería confinada (D) |
| 11 | Pórtico con relleno sin la fotografía muro-columna (advertencia; el revisor sube a B y la causa final es su concepto) |
| 12 | Fotografías faltantes; empate de R entre X e Y; queda vencido en la cola |
| 13 | Dirección crítica Y (piso 2) |
| 14 | Bahareque con margen de tipologías (R = 0,975 < 0,98 → B) |
| 15 | Zona sin nivel (Medellín: nivel alto por defecto con alerta; aviso de uso restringido) |
| 16 | Envío inválido que la captura rechaza (coordenadas invertidas, clase «VI», piso 4 de 3) |
| 17a, 17b | Reinspección de la misma edificación (agosto, nivel alto: B; octubre, nivel medio: A) |
| 18 | Zona del enjambre del Chocó (nivel manual alto); revisión fuera de plazo |
| 19 | Firma sin matrícula (alerta bloqueante); madera con nivel bajo; tras la revisión firma la ingeniera revisora |
| 20 | Colapso parcial y R = 0 (D; en el empate la causa es la condición que prevalece) |
| 21 | Una columna de clase V en el piso crítico con R = 0,95 justo en el umbral de «leve»: clase incompatible (bloqueante), R fuera de rango, dirección incompleta, nudo dañado y tipo ajeno al sistema; el revisor sube a C |
| 22 | Envío sin elementos estructurales: sin R, alerta `sin_elementos` y C como mínimo; queda pendiente en la cola |

## Tablas y versiones

- `tablas/v0-lab/`: `manifest.json` (versión, estado «laboratorio», sin
  aprobación para campo), `eta.csv` (factores de la JBDPA, Nakano et al. 2004),
  `decision.csv` (banda × nivel), `parametros.json` (uso esencial, margen de
  tipologías, reglas no estructurales, prioridad, coherencia, revisión) y
  `zonas_replicas.csv` (parámetros genéricos de California de Reasenberg y
  Jones 1989).
- `tablas/derivadas/eta_falln_<especimen>.csv`: tablas eta de columna dúctil
  derivadas con fall_n; con `cargar_tablas(eta_alterna=...)` o
  `procesar --eta-alterna` la versión pasa a `v0-lab+eta_falln_<especimen>`. Una
  ficha calculada con ellas lleva la advertencia `tabla_eta_derivada` (no están
  aprobadas ni son necesariamente conservadoras) y va a revisión de segundo
  nivel. La clase V se fija en 0, como en la JBDPA; las notas de cada tabla
  registran si cumple los umbrales del control `r_fuera_de_rango` (la de la
  columna de referencia interna del motor los cumple; la de tana90u7 no:
  η_III = 0,941) y su sensibilidad a δu. Solo hay tablas de los especímenes
  con δu admisible (`calibracion.CALIBRADOS`).
- Cada ficha guarda la versión del protocolo (`v0-lab`) y la de las tablas, y la
  plataforma registra cada versión de calibración con la huella SHA-256 de su
  contenido: si las tablas cambian sin cambiar de versión, el registro se rechaza.

## Relación con el motor fall_n

`precare/calibracion.py` corre el ejecutable de referencia de columnas de
concreto reforzado del motor multiescala fall_n (compilado en `build-precare/`
desde esta rama, revisión dd07d5f) con una corrida monotónica y ciclos de carga
y descarga por clase de daño, calcula η = 1 − Ed/Et (energía disipada sobre
energía absorbible total, Maeda, Nakano y Lee 2004) y escribe
`tablas/derivadas/eta_falln_*.csv` con su trazabilidad en JSON (revisión y huella
del binario, curvas, δy, δu y su criterio, comparación con la JBDPA,
verificación contra los umbrales de coherencia y sensibilidad a δu). Solo usa el
código y la documentación públicos de fall_n en la revisión dd07d5f, sus propias
corridas del binario y literatura publicada; no usa curvas, desplazamientos
límite ni resultados de los ensayos, ni contrasta las corridas con ellos. Las
propiedades de cada espécimen (geometría, armadura, materiales y carga axial)
son las del preset público del motor
(`src/validation/ReducedRCColumnSpecimenPresets.hh`, con los valores por defecto
de `src/validation/ReducedRCColumnReferenceSpec.hh`; revisión dd07d5f).

Criterio del desplazamiento último δu:

- Columna de referencia interna del motor (`thesis`): límite declarado de
  200 mm. Es la amplitud máxima del protocolo cíclico declarado (50, 100, 150 y
  200 mm) con que la documentación pública del motor prueba la columna de
  referencia en el ejecutable reducido
  (`doc/ch88_validation_reboot_master_plan.tex` de fall_n, revisión dd07d5f,
  l. 2813-2818 y figura `fig:validation-reboot-internal-hysteresis-200mm`;
  `doc/figures/validation_reboot/internal_hysteresis_200mm_summary.json`). El
  prototipo lo adopta como límite declarado; no es un límite de deriva ni de
  capacidad de la columna (`calibracion.FUENTE_LIMITE_REFERENCIA`). Su
  envolvente no baja a 0,8 Vmax antes de 200 mm (V(200 mm)/Vmax = 0,993): δu es
  ese límite, así que la clase V y el umbral entre las clases IV y V no
  representan su colapso.
- Especímenes de ensayos publicados (Tanaka y Park 1990; Saatcioglu y Ozcebe
  1989): δu es el primer desplazamiento posterior al pico con V ≤ 0,8 Vmax en
  la propia corrida monotónica de fall_n, de 300 mm. En `tana90u7` (unidad 7 de
  Tanaka y Park) es δu = 162,303 mm (Vmax = 531,5 kN en 9,0 mm): la capacidad
  de desplazamiento del modelo, no un dato del ensayo. `tana90u6` y `saatu6` no
  bajan a 0,8 Vmax ni a 300 mm ni prolongados a 600 mm (el máximo del cortante
  está en el último punto y ninguna caída llega al 20 %): no tienen δu
  admisible, se retiraron de la calibración y no tienen tabla derivada ni
  corridas guardadas (`calibracion.RETIRADOS` guarda los valores de esa
  comprobación, y `python -m precare calibrar --comprobar` la repite sin
  escribir nada).

Tablas resultantes (η de las clases 0, I, II, III, IV y V): `thesis` 1,000;
0,998; 0,826; 0,422; 0,191 y 0 (cumple los umbrales del control
`r_fuera_de_rango`); `tana90u7` 1,000; 0,999; 0,990; 0,941; 0,451 y 0 (no los
cumple). Las opciones del elemento (Timoshenko de 4 nodos con Gauss-Lobatto) y
de los ciclos son una elección declarada del prototipo, explicada en
`calibracion.FUENTE_OPCIONES`; lo único comprobado con ellas son las pruebas de
`tests/test_calibracion.py`: cada corrida guardada se completó, la curva y el
protocolo de un ciclo guardado se reproducen byte a byte (el manifiesto no: lleva
tiempos de reloj), el primer paso de cada envolvente da el mismo texto en
`drift_m` y `base_shear_MN` (la columna `p`, fracción de la historia, cambia con
el número de pasos) y el δu de tana90u7 cambia menos de 0,25 mm con pasos de
1 mm en lugar de 0,5 mm.
Solo se guardan en `calibracion/fall_n/` los tres archivos de cada corrida que
se usan.
La correspondencia entre clase de daño y ductilidad es un supuesto de
laboratorio. El reporte de la campaña recalcula R y la categoría de los casos
con columnas dúctiles con esas tablas para mostrar cuánto pesan en la decisión
y lista los especímenes retirados; las fichas de la campaña usan v0-lab. Este
directorio vive en el worktree de la rama pre-CaRe; el árbol principal del
motor no se modifica.

## Límites

- Prototipo de laboratorio (TRL 4): casos ficticios en un entorno controlado;
  no hay validación ni uso en campo.
- Tablas no calibradas para Colombia: factores de la JBDPA, matriz de decisión
  provisional y parámetros genéricos de réplicas de California. La calibración
  colombiana y su aprobación corresponden al proyecto.
- No sirve para decisiones reales de ocupación; la decisión final la toma la
  autoridad competente.
- Sin servidor ODK real: los envíos son archivos JSON con la estructura de ODK
  Central y las fotografías no se descargan (la plataforma registra la evidencia
  sin huella del archivo). El formulario solo se ha convertido con pyxform.
- Sin módulo de inteligencia artificial y sin modelo de movimiento del terreno:
  el nivel de réplicas por zona es una tabla y una fórmula cerrada.
- Plataforma de un solo archivo SQLite y un solo proceso (la del proyecto sería
  PostgreSQL y PostGIS); la entrega del informe a los ocupantes no se simula.
- En Windows, XeLaTeX y pdftotext no manejan rutas de más de 260 caracteres:
  `documentos.compilar_pdf` y `documentos.extraer_texto_pdf` usan una copia en un
  directorio temporal corto (si el entorno no ofrece ninguno, no compilan y las
  pruebas de PDF se saltan con el motivo). Los PDF son reproducibles byte a
  byte: se compilan con `SOURCE_DATE_EPOCH` en el instante del documento.
- Regla con réplicas simplificada: la fragilidad de la edificación dañada entra
  por la banda de R (sin curvas de fragilidad); la amenaza de réplicas, por el
  nivel de la zona; y la amenaza sísmica de fondo de la NSR-10, que no desaparece
  cuando cesan las réplicas, solo como la columna «bajo» de la matriz, que es el
  piso de la regla. No hay un cálculo explícito de la amenaza de fondo.
- Desviación declarada frente al DT: los nudos se registran pero no entran en R
  (peso 0, como en la JBDPA, que suma solo elementos verticales), aunque el DT
  los cuenta entre los elementos que cargan en los pórticos; solo generan la
  alerta `nudo_danado` con clase IV o V. La regla para los nudos queda para la
  calibración del proyecto.
- Bordes de las bandas: un R igual a un umbral va a la banda superior (R ≥ 0,95
  es «leve», como fija el brief); la JBDPA usa desigualdades estrictas y pide
  examinar con cuidado los casos cercanos a los límites, y la ficha lo avisa. La
  nota de `parametros.json` dice «leve R > 95 %»: es contrato compartido y queda
  reportada para corregirla.
- Convención de laboratorio pendiente de decisión del equipo: las alertas
  informativas no llevan la ficha a revisión de segundo nivel (el DT dice «toda
  ficha con alertas»); la ficha deja escrita su justificación.
- El formulario no tiene un campo para las zonas o los elementos restringidos de
  una ficha B (el modelo de datos tampoco): el informe y el aviso no remiten a
  indicaciones que no existen. El formulario cambió en esta versión (Q no aplica
  al nudo, foto muro-columna obligatoria, nivel no estructural global no menor
  que el de los elementos) sin cambiar `VERSION_FORMULARIO` (2026102101), que
  fija el brief: antes de publicarlo en un servidor ODK Central hay que subirla.
- La zona de réplicas declarada que baja el nivel frente a la del municipio
  lleva la ficha a revisión (`zona_distinta_del_municipio`); el sistema mixto,
  también (`sistema_mixto`), y aplica el margen de las tipologías sin fragilidad
  propia si alguno de sus elementos es de acero, madera, bahareque o tierra.
