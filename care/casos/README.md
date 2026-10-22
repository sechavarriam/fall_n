# Envíos del formulario pre-CaRe v0-lab (formato JSON)

> PROTOTIPO DE LABORATORIO (pre-CaRe v0-lab): resultado de una prueba en entorno
> controlado con tablas no calibradas para Colombia. No usar para decisiones de ocupación.

Este directorio guarda envíos del formulario de inspección `care_v0lab`
(versión `2026102101`) en JSON. `precare.captura.leer_envio` convierte un envío
en una `modelo.Inspeccion` y `precare.captura.validar_envio` devuelve la lista
de errores legibles (vacía si el envío es válido).

- `ejemplos/`: dos envíos de ejemplo del formato, uno de pórtico de concreto
  reforzado (`envio_portico_cr.json`, sede educativa en Quibdó) y uno de
  mampostería confinada (`envio_mamposteria_confinada.json`, vivienda en San
  Andrés de Tumaco). Son casos ficticios de laboratorio: no corresponden a
  edificaciones reales ni a inspecciones hechas en campo.
- `laboratorio/`: casos de la campaña de laboratorio, en el mismo formato.

El formulario sale de `precare/formulario.py` (especificación única). Para
regenerar el XLSForm y el XForm de `care/formulario/`:

```
cd care
python -m precare.formulario        # care_v0lab.xlsx (openpyxl) y care_v0lab.xml (pyxform)
```

## De dónde sale el formato

Es el JSON de la API OData de ODK Central con `$expand=*`, que expande todas las
repeticiones dentro del envío:

```
GET /v1/projects/{proyecto}/forms/care_v0lab.svc/Submissions?$expand=*
GET /v1/projects/{proyecto}/forms/care_v0lab.svc/Submissions('uuid:...')?$expand=*
```

Reglas de la representación:

| Elemento del formulario | Valor en el JSON |
|---|---|
| documento | `{"@odata.context": "...", "value": [envío, ...]}`; también se acepta el objeto de un envío suelto |
| identificador del envío | `__id`, con el instanceID (`"uuid:..."`); se repite en `meta.instanceID` |
| metadatos del servidor | `__system` (`submissionDate`, `submitterId`, `formVersion`, ...) |
| grupo (`begin_group`) | objeto anidado: `"edificacion": {...}` |
| repetición (`begin_repeat`) | lista de objetos dentro de su grupo: `"elementos": [...]`, `"no_estructural": {"ne_elementos": [...]}`; cada entrada trae su propio `__id` (no se usa) |
| `geopoint` | GeoJSON: `{"type": "Point", "coordinates": [lon, lat, alt], "properties": {"accuracy": 4.8}}` (primero la longitud) |
| `select_one` | texto con el código de la opción: `"portico_cr"`, `"II"`, `"27001"` |
| `select_multiple` | texto con los códigos separados por espacios: `"agua energia"` |
| `integer`, `decimal` | número JSON: `3`, `1.5` |
| `date` | texto `"AAAA-MM-DD"` |
| `start`, `end` | fecha y hora ISO 8601 con zona: `"2026-10-21T08:40:12.118-05:00"` |
| `image` | nombre del archivo adjunto: `"1792590206540.jpg"` |
| sin respuesta o no relevante | `null` (o el campo no aparece); una repetición sin entradas es `[]` |

Las notas del formulario (`aviso_laboratorio`, `nota_prevalentes`) no llevan
valor; si aparecen, se ignoran, igual que cualquier otro campo desconocido.

## Estructura de un envío

```
{
  "@odata.context": "https://central.example.org/v1/projects/1/forms/care_v0lab.svc/$metadata#Submissions",
  "value": [{
    "__id": "uuid:...",
    "inicio": "...", "fin": "...",
    "evaluador":      {evaluador_id, evaluador_nombre, rol, matricula, entidad},
    "edificacion":    {edificacion_id, edificacion_nombre, departamento, municipio, uso, sistema,
                       taxonomia_gem, pisos, epoca, ubicacion, foto_fachada, foto_relacion_muro_columna},
    "evento":         {evento_id, fecha_inspeccion, zona_replicas},
    "condiciones":    {hay_prevalentes,
                       prevalentes: [{prevalente_codigo, prevalente_categoria, prevalente_descripcion, prevalente_foto}]},
    "elementos":      [{piso, direccion, etiqueta, tipo, clase, q, foto, foto_detalle, observaciones_elemento}],
    "no_estructural": {ne_elementos: [{ne_tipo, ne_nivel_elemento, ne_riesgo_caida_elemento, ne_foto_elemento}],
                       ne_riesgo_caida, ne_area_aislable, ne_gas_electrico, ne_nivel, ne_servicios,
                       ne_medida_inmediata, ne_foto},
    "observaciones": "...",
    "meta": {"instanceID": "uuid:...", "instanceName": "..."},
    "__system": {"formVersion": "2026102101", ...}
  }]
}
```

## Campos

«Obligatorio» se refiere a la captura (`validar_envio`). El formulario exige
además las fotografías indicadas; si faltan, el motor las señala como alertas.

| Ruta en el JSON | Tipo XLSForm | Valor | Obligatorio | Pasa a |
|---|---|---|---|---|
| `__id` | (ODK Central) | texto `uuid:...` | sí (o `meta.instanceID`) | `Inspeccion.id` |
| `__system.formVersion` | (ODK Central) | texto | no | `Inspeccion.version_formulario` |
| `__system.submissionDate` | (ODK Central) | fecha y hora UTC | no | límite de `evento.fecha_inspeccion` (en hora de Colombia) |
| `inicio`, `fin` | `start`, `end` | fecha y hora | no | no se usan |
| `evaluador.evaluador_id` | `text` | texto | sí | `Evaluador.id` |
| `evaluador.evaluador_nombre` | `text` | texto | sí | `Evaluador.nombre` |
| `evaluador.rol` | `select_one roles` | `evaluador`, `ingeniero` | sí | `Evaluador.rol` |
| `evaluador.matricula` | `text` | texto | no (el formulario la exige al ingeniero) | `Evaluador.matricula` (`null` → `None`) |
| `evaluador.entidad` | `text` | texto | no | `Evaluador.entidad` |
| `edificacion.edificacion_id` | `text` | identificador persistente | sí | `Edificacion.id` |
| `edificacion.edificacion_nombre` | `text` | texto | sí | `Edificacion.nombre` |
| `edificacion.departamento` | `select_one departamentos` | `05`, `27`, `52` | no (si viene, debe ser el del municipio) | se comprueba |
| `edificacion.municipio` | `select_one municipios` | código DIVIPOLA (texto de cinco cifras) | sí | `Edificacion.municipio_divipola`, `.municipio`, `.departamento` |
| `edificacion.uso` | `select_one usos` | claves de `modelo.USOS` | sí | `Edificacion.uso` |
| `edificacion.sistema` | `select_one sistemas` | claves de `modelo.SISTEMAS` | sí | `Edificacion.sistema` |
| `edificacion.taxonomia_gem` | `text` | cadena GEM, p. ej. `CR+CIP/LFM/HEX:3` | sí | `Edificacion.taxonomia_gem` |
| `edificacion.pisos` | `integer` | 1 a 60 | sí | `Edificacion.pisos` |
| `edificacion.epoca` | `select_one epocas` | claves de `modelo.EPOCAS` | sí | `Edificacion.epoca` |
| `edificacion.ubicacion` | `geopoint` | punto GeoJSON dentro de Colombia | sí | `Edificacion.lat`, `Edificacion.lon` |
| `edificacion.foto_fachada` | `image` | archivo | no | `fotos_generales["fachada"]` |
| `edificacion.foto_relacion_muro_columna` | `image` | archivo (obligatoria en el formulario en `portico_cr_relleno`, `mamposteria_confinada` y `mixto` con muros de relleno o de mampostería) | no (si falta, alerta `foto_relacion_muro_columna`) | `fotos_generales["relacion_muro_columna"]` |
| `evento.evento_id` | `text` | p. ej. `SGC-20260810` (valor por defecto) | sí | `Inspeccion.evento_id` |
| `evento.fecha_inspeccion` | `date` | `AAAA-MM-DD`, no posterior a la recepción del envío | sí | `Inspeccion.fecha` |
| `evento.zona_replicas` | `select_one zonas` | `pacifico_centro`, `narino_costa`, `enjambre_choco` | no (si falta, la del municipio) | `Inspeccion.zona_replicas` |
| `condiciones.hay_prevalentes` | `select_one si_no` | `si`, `no` | sí | debe concordar con la lista |
| `condiciones.prevalentes` | `begin_repeat` | lista | sí si `hay_prevalentes` es `si` | `Inspeccion.prevalentes` |
| `….prevalente_codigo` | `select_one condiciones_prevalentes` | claves de `modelo.CONDICIONES_PREVALENTES` | sí | `CondicionPrevalente.codigo` |
| `….prevalente_categoria` | `select_one categorias_prevalentes` | `C`, `D` (`colapso_parcial` siempre `D` en el formulario) | sí | `CondicionPrevalente.categoria` |
| `….prevalente_descripcion` | `text` | texto | no | `CondicionPrevalente.descripcion` |
| `….prevalente_foto` | `image` | archivo (obligatoria en el formulario) | no | `CondicionPrevalente.fotos` |
| `elementos` | `begin_repeat` | lista (si está vacía, el motor emite `sin_elementos`) | no | `Inspeccion.elementos` |
| `….piso` | `integer` | 1 a `edificacion.pisos` | sí | `Elemento.piso` |
| `….direccion` | `select_one direcciones` | `X`, `Y` | sí | `Elemento.direccion` |
| `….etiqueta` | `text` | eje o rótulo, p. ej. `C-A1` | no | parte de `Elemento.id` |
| `….tipo` | `select_one tipos_elemento` | claves de `modelo.TIPOS_ELEMENTO` (el formulario las filtra por sistema) | sí | `Elemento.tipo` |
| `….clase` | `select_one clases` | `0`, `I`, `II`, `III`, `IV`, `V` (siempre texto) | sí | `Elemento.clase` |
| `….q` | `decimal` | número ≥ 0; no aplica al nudo (debe ir en `null`) | no (`null` usa el peso por tipo) | `Elemento.q` |
| `….foto` | `image` | archivo (obligatoria en el formulario desde la clase II) | no | `Elemento.fotos[0]` |
| `….foto_detalle` | `image` | archivo | no | `Elemento.fotos` |
| `….observaciones_elemento` | `text` | texto | no | `Elemento.observaciones` |
| `no_estructural.ne_elementos` | `begin_repeat` | lista | no | `NoEstructural.elementos` |
| `….ne_tipo` | `select_one tipos_no_estructural` | ver abajo | sí | `ElementoNoEstructural.tipo` |
| `….ne_nivel_elemento` | `select_one niveles_no_estructural` | claves de `modelo.NIVELES_NO_ESTRUCTURAL` | sí | `ElementoNoEstructural.nivel` |
| `….ne_riesgo_caida_elemento` | `select_one si_no` | `si`, `no` | sí | `ElementoNoEstructural.riesgo_caida` |
| `….ne_foto_elemento` | `image` | archivo (obligatoria en el formulario si puede caer) | no | `ElementoNoEstructural.fotos` |
| `no_estructural.ne_riesgo_caida` | `select_one si_no` | `si`, `no` (`si` si algún elemento puede caer) | sí | `NoEstructural.riesgo_caida` |
| `no_estructural.ne_area_aislable` | `select_one si_no` | `si`, `no` | sí si hay riesgo de caída | `NoEstructural.area_aislable` |
| `no_estructural.ne_gas_electrico` | `select_one si_no` | `si`, `no` | sí | `NoEstructural.gas_o_electrico` |
| `no_estructural.ne_nivel` | `select_one niveles_no_estructural` | claves de `modelo.NIVELES_NO_ESTRUCTURAL`; el formulario no deja un nivel menor que el del elemento más dañado (el motor toma el mayor) | sí | `NoEstructural.nivel` |
| `no_estructural.ne_servicios` | `select_multiple servicios` | códigos separados por espacios; `ninguno` va solo | sí | `NoEstructural.perdida_servicios` |
| `no_estructural.ne_medida_inmediata` | `text` | texto (se pide si hay algún hallazgo no estructural, también un elemento con daño severo); sin datos personales: la plataforma y los documentos los depuran | no | `NoEstructural.medida_inmediata` |
| `no_estructural.ne_foto` | `image` | archivo (obligatoria en el formulario si hay riesgo de caída) | no | `NoEstructural.fotos` |
| `observaciones` | `text` | texto | no | `Inspeccion.observaciones` |

### Códigos de las listas propias del formulario

Municipios (DIVIPOLA del DANE) y zona de réplicas de las tablas v0-lab:

| DIVIPOLA | Municipio | Departamento | Zona de réplicas |
|---|---|---|---|
| `05001` | Medellín | `05` Antioquia | (ninguna) |
| `27001` | Quibdó | `27` Chocó | `pacifico_centro` |
| `27250` | El Litoral del San Juan | `27` Chocó | `pacifico_centro` |
| `27361` | Istmina | `27` Chocó | `pacifico_centro` |
| `27660` | San José del Palmar | `27` Chocó | `pacifico_centro` |
| `52079` | Barbacoas | `52` Nariño | `narino_costa` |
| `52250` | El Charco | `52` Nariño | `narino_costa` |
| `52835` | San Andrés de Tumaco | `52` Nariño | `narino_costa` |

La zona `enjambre_choco` no tiene municipios: la asigna el equipo cuando el
enjambre del Chocó se modela aparte.

- `roles`: `evaluador`, `ingeniero` (la ficha la firma un ingeniero con matrícula).
- `si_no`: `si`, `no`.
- `direcciones`: `X`, `Y`.
- `categorias_prevalentes`: `C`, `D`.
- `tipos_no_estructural`: `muro_divisorio`, `antepecho_parapeto`, `cielo_raso`,
  `revestimiento_fachada`, `ventaneria`, `cubierta`, `tanque_equipo`,
  `instalaciones`, `otro`.
- `servicios`: `ninguno`, `agua`, `energia`, `gas`, `alcantarillado`.

Las demás listas (`usos`, `sistemas`, `epocas`, `tipos_elemento`,
`condiciones_prevalentes`, `clases`, `niveles_no_estructural`) son las claves de
los vocabularios de `precare/modelo.py`.

## Valores que deriva la captura

- `Edificacion.municipio` y `Edificacion.departamento` son los nombres que
  corresponden al código DIVIPOLA del municipio.
- Si `evento.zona_replicas` viene vacía, se usa la zona del municipio (cadena
  vacía en Medellín). El nivel de réplicas de la zona no viene en el envío: lo
  fija el equipo y lo aplica el motor.
- `Elemento.id` es `P<piso>-<dirección>-<etiqueta>`; sin etiqueta, el número de
  orden de la entrada en la repetición, con dos cifras (`P2-X-10` es la décima
  entrada de `elementos`). Dos elementos con el mismo identificador son un error.
- `si`/`no` pasan a `True`/`False`; `ne_area_aislable` vale `False` si no hay
  riesgo de caída.
- `NoEstructural.perdida_servicios` es `True` si `ne_servicios` trae algún
  servicio distinto de `ninguno`.
- `Elemento.fotos` es `[foto, foto_detalle]` sin los vacíos; `fotos_generales`
  solo trae las claves con fotografía.
- `Inspeccion.origen` es `"odk"`.

## Qué rechaza `validar_envio`

Cada error es una línea `ubicación: mensaje`; las entradas de una repetición se
numeran desde 1, como en ODK (`elementos #3.clase`). Se rechaza:

- un grupo que falta (`evaluador`, `edificacion`, `evento`, `condiciones`,
  `no_estructural`) o un campo obligatorio vacío;
- un código que no está en su lista (clase `"VI"`, dirección `"Z"`, municipio
  sin DIVIPOLA conocido...) o un valor del tipo equivocado (clase como número
  `0` en vez de texto `"0"`, `pisos` como texto);
- una fecha que no es `AAAA-MM-DD`, no existe o es posterior a la recepción del
  envío en ODK Central (`__system.submissionDate`, en hora de Colombia; sin ese
  dato, posterior a hoy): el formulario la limita con `. <= today()`, pero eso
  depende del reloj del teléfono y la API de Central no lo comprueba;
- un geopunto ausente, que no es un punto GeoJSON, sin coordenadas numéricas o
  fuera de Colombia (aviso típico de latitud y longitud invertidas);
- un piso fuera de 1…`pisos`, un `q` negativo o no finito (también un entero
  demasiado grande), un `q` en un nudo (el nudo no entra en R) o un elemento
  repetido;
- `hay_prevalentes` en desacuerdo con la lista `prevalentes`;
- `ne_riesgo_caida` en `no` con algún elemento no estructural que puede caer;
- `ne_servicios` con códigos desconocidos o con `ninguno` junto a otros;
- un departamento que no es el del municipio;
- un archivo que no está en UTF-8 o no se puede leer (error legible, no una
  excepción).

No son errores de captura, porque los revisa el motor (`coherencia.revisar`) y
los deja como alertas en la ficha: las fotografías faltantes, la matrícula
ausente de quien firma, un tipo de elemento que no corresponde al sistema y la
falta de elementos.

## Uso

```python
from precare.captura import ErrorEnvio, leer_envio, validar_envio

inspeccion = leer_envio("casos/ejemplos/envio_portico_cr.json")   # Path, str o dict
errores = validar_envio(datos)        # datos: dict del JSON; [] si es válido
try:
    leer_envio(datos)
except ErrorEnvio as exc:
    print(exc.errores)
```

`leer_envios` lee todos los envíos de una respuesta OData con varios envíos y
`separar_envios` la divide en respuestas de un envío; `python -m precare
procesar` la divide sola y procesa cada envío por separado. Volver a procesar un
envío ya registrado (por ejemplo, al resincronizar con ODK Central) no recalcula
la ficha ni regenera sus documentos: informa el estado vigente, que puede ser el
de después de la revisión de segundo nivel.

Para escribir un caso a mano, copie un ejemplo, cambie `__id` (debe ser único)
y deje en `null` lo que no se responde. El `__id` de las entradas de las
repeticiones puede omitirse.
