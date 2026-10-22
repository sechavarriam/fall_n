# Campaña de laboratorio pre-CaRe v0-lab

> PROTOTIPO DE LABORATORIO (pre-CaRe v0-lab): resultado de una prueba en entorno controlado con tablas no calibradas para Colombia. No usar para decisiones de ocupación.

Reporte generado automáticamente por `precare.pipeline.campana_laboratorio` (precare 0.1.0-lab, protocolo v0-lab, tablas v0-lab en estado «laboratorio»).
Es una prueba de integración de los componentes en un entorno controlado, con casos ficticios diseñados en el laboratorio: no hay datos de campo ni edificaciones reales, y ninguna categoría de este reporte sirve para decidir la ocupación de una edificación.

## 1. Qué se probó

Cada envío del formulario `care_v0lab` (JSON con la estructura de la API OData de ODK Central) recorrió la cadena completa: captura y validación → nivel de réplicas de la zona en la fecha de la inspección (Reasenberg y Jones o nivel manual) → índice R por piso y dirección, regla de decisión y controles de coherencia → registro en la plataforma SQLite (evento, actividad de réplicas, versión de tablas, inspección, elementos, evidencias y ficha) → ficha técnica, informe para los ocupantes y aviso provisional en PDF → revisión de segundo nivel → exportación CSV y GeoJSON → tablero territorial.

## 2. Entorno y reloj

| Elemento | Valor |
|---|---|
| Ejecución (UTC) | 2026-10-22T07:59:02+00:00 |
| Python | 3.12.10 |
| Sistema | Windows 11 |
| Revisión del árbol (git) | dd07d5f6eb42 (care/ con cambios sin confirmar) |
| XeLaTeX | C:\texlive\2024\bin\windows\xelatex.EXE |
| pdftotext | C:\Program Files\Git\mingw64\bin\pdftotext.EXE |
| Casos | C:/MyLibs/fall_n-precare/care/casos/laboratorio |
| Reloj | simulado; corte 2026-10-21T18:00:00-05:00 |

Cada ficha se calcula con el instante de recepción del envío en ODK Central (__system.submissionDate, hora de Colombia) y cada revisión con su propio instante; la cola de revisión y el tablero se evalúan en el instante de corte. Los tiempos de operación son de reloj real.

## 3. Resultados por caso

| Caso | Municipio | Fecha | Zona: nivel | R mín. (piso-dir.) | Banda | Categoría | Causa | Prioridad | Alertas b/a/i | Tiempo (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| caso_01_a_por_r | Quibdó (27001) | 2026-10-21 | pacifico_centro: medio | 0,9125 (P1-X) | ligero | A | R | baja | 0/0/1 | 5,406 |
| caso_02_b_por_r | San Andrés de Tumaco (52835) | 2026-10-21 | narino_costa: bajo | 0,7111 (P1-X) | moderado | B | R | baja | 0/0/1 | 5,293 |
| caso_03_c_por_r | El Charco (52250) | 2026-10-21 | narino_costa: bajo | 0,4125 (P1-X) | severo | C → C | R | media | 0/0/0 | 7,851 |
| caso_04_d_por_r | Istmina (27361) | 2026-10-21 | pacifico_centro: medio | 0,3900 (P1-X) | severo | D → D | R | alta | 0/0/1 | 7,881 |
| caso_05_esencial_escalado | San José del Palmar (27660) | 2026-08-20 | pacifico_centro: alto | 0,9125 (P1-X) | ligero | C → C | R | alta | 0/0/1 | 7,848 |
| caso_06_caida_aislable | Barbacoas (52079) | 2026-10-21 | narino_costa: bajo | 0,9750 (P1-X) | leve | B | no_estructural | baja | 0/0/1 | 5,472 |
| caso_07_caida_no_aislable | Quibdó (27001) | 2026-10-21 | pacifico_centro: medio | 0,9750 (P1-X) | leve | C → C | no_estructural | alta | 0/0/1 | 7,993 |
| caso_08_gas | El Charco (52250) | 2026-10-21 | narino_costa: bajo | 0,9875 (P1-X) | leve | C → C | no_estructural | media | 0/0/1 | 7,762 |
| caso_09_inclinacion_r_alto | Istmina (27361) | 2026-10-21 | pacifico_centro: medio | 0,9750 (P1-X) | leve | C → D | prevalente | alta | 0/0/1 | 7,781 |
| caso_10_fuera_plano_confinada | San Andrés de Tumaco (52835) | 2026-10-21 | narino_costa: bajo | 0,7000 (P1-Y) | moderado | D → D | prevalente | alta | 0/0/2 | 7,951 |
| caso_11_relleno_sin_foto | Quibdó (27001) | 2026-10-21 | pacifico_centro: medio | 0,8750 (P1-X) | ligero | A → B | R | baja | 0/1/2 | 5,458 |
| caso_12_fotos_faltantes | Quibdó (27001) | 2026-10-20 | pacifico_centro: medio | 0,8625 (P1-X) | ligero | A | R | baja | 0/3/1 | 5,285 |
| caso_13_direccion_critica_y | San José del Palmar (27660) | 2026-10-21 | pacifico_centro: medio | 0,6125 (P2-Y) | moderado | B | R | baja | 0/0/1 | 5,256 |
| caso_14_bahareque_margen | Quibdó (27001) | 2026-10-21 | pacifico_centro: medio | 0,9750 (P1-X) | leve | B | margen_tipologia | baja | 0/0/2 | 5,257 |
| caso_15_zona_sin_nivel | Medellín (05001) | 2026-10-21 | sin zona: alto | 0,9125 (P1-X) | ligero | B | R | baja | 0/1/1 | 7,908 |
| caso_16_envio_invalido | rechazado | — | — | — | — | — | — | — | 3 errores | 0,000 |
| caso_17a_reinspeccion_agosto | Quibdó (27001) | 2026-08-20 | pacifico_centro: alto | 0,8625 (P1-X) | ligero | B | R | baja | 0/0/1 | 5,183 |
| caso_17b_reinspeccion_octubre | Quibdó (27001) | 2026-10-21 | pacifico_centro: medio | 0,8625 (P1-X) | ligero | A | R | baja | 0/0/1 | 5,388 |
| caso_18_enjambre | El Litoral del San Juan (27250) | 2026-10-20 | enjambre_choco: alto | 0,7375 (P1-X) | moderado | C → C | R | media | 0/0/1 | 8,146 |
| caso_19_sin_matricula | Barbacoas (52079) | 2026-10-21 | narino_costa: bajo | 0,9750 (P1-X) | leve | A → A | R | baja | 1/0/2 | 5,175 |
| caso_20_colapso_parcial | Istmina (27361) | 2026-10-21 | pacifico_centro: medio | 0,0000 (P1-X) | colapso | D → D | prevalente | alta | 0/0/1 | 7,920 |
| caso_21_clase_v_aislada | San Andrés de Tumaco (52835) | 2026-10-21 | narino_costa: bajo | 0,9500 (P2-X) | leve | A → C | R | media | 1/4/2 | 5,347 |
| caso_22_sin_elementos | Barbacoas (52079) | 2026-10-21 | narino_costa: bajo | sin R | sin_r | C | R | media | 1/0/0 | 7,793 |

Categoría «X → Y»: X la del evaluador (motor) e Y la final tras la revisión de segundo nivel. Alertas: bloqueantes/advertencias/informativas.

Envío rechazado `caso_16_envio_invalido.json`:

- edificacion.ubicacion: el punto (latitud -76.639044, longitud 5.683066) queda fuera de Colombia; en GeoJSON va primero la longitud
- elementos #2.clase: 'VI' no es una opción válida (opciones: 0, I, II, III, IV, V)
- elementos #3.piso: el piso 4 supera el número de pisos de la edificación (3)

## 4. Distribución de categorías

| Categoría | Nombre | Evaluador (motor) | Final (tras revisión) |
|---|---|---|---|
| A | Ocupación normal | 6 | 4 |
| B | Ocupación restringida | 6 | 7 |
| C | Evacuación temporal y apuntalamiento | 7 | 7 |
| D | No ocupar | 3 | 4 |

Envíos: 23 (22 aceptados, 1 rechazado); edificaciones: 21. Causas: R 15, margen_tipologia 1, no_estructural 3, prevalente 3. Bandas: colapso 1, leve 7, ligero 7, moderado 4, severo 2, sin_r 1. Niveles de réplicas: alto 4, bajo 8, medio 10. Requieren revisión de segundo nivel: 15; con aviso provisional: 11.

## 5. Alertas de coherencia

| Código | Severidad | Alertas | Fichas |
|---|---|---|---|
| clase_incompatible_categoria | bloqueante | 1 | 1 |
| direccion_incompleta | advertencia | 1 | 1 |
| foto_faltante | advertencia | 3 | 1 |
| foto_relacion_muro_columna | advertencia | 1 | 1 |
| ingeniero_sin_matricula | bloqueante | 1 | 1 |
| nudo_danado | advertencia | 1 | 1 |
| q_por_defecto | informativa | 20 | 20 |
| r_fuera_de_rango | advertencia | 1 | 1 |
| sin_elementos | bloqueante | 1 | 1 |
| tipo_no_corresponde_al_sistema | advertencia | 1 | 1 |
| tipologia_sin_tabla_propia | informativa | 5 | 5 |
| zona_sin_nivel | advertencia | 1 | 1 |

«Alertas» cuenta cada alerta (una ficha puede tener varias del mismo código); «Fichas», las fichas que la tienen.

Total por severidad: bloqueantes 3, advertencias 9, informativas 25.

## 6. Revisión de segundo nivel

| Caso | Revisor | Fecha | Horas | Cat. evaluador | Cat. revisor | Cat. final | Causa final | Discrepancia | En plazo | Prioridad final | Alertas resueltas | Firma el revisor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| caso_05_esencial_escalado | REV-LAB-02 | 2026-08-20T16:00:00-05:00 | 5,5 | C | C | C | R | no | sí | alta | 1 | no |
| caso_07_caida_no_aislable | REV-LAB-02 | 2026-10-21T13:20:00-05:00 | 3,0 | C | C | C | no_estructural | no | sí | alta | 1 | no |
| caso_04_d_por_r | REV-LAB-01 | 2026-10-21T13:30:00-05:00 | 4,0 | D | D | D | R | no | sí | alta | 1 | no |
| caso_08_gas | REV-LAB-01 | 2026-10-21T14:40:00-05:00 | 4,0 | C | B | C | no_estructural | sí | sí | media | 1 | no |
| caso_20_colapso_parcial | REV-LAB-01 | 2026-10-21T14:40:00-05:00 | 1,0 | D | D | D | prevalente | no | sí | alta | 1 | no |
| caso_09_inclinacion_r_alto | REV-LAB-02 | 2026-10-21T15:00:00-05:00 | 4,0 | C | D | D | revision_segundo_nivel | sí | sí | alta | 1 | no |
| caso_03_c_por_r | REV-LAB-01 | 2026-10-21T15:05:00-05:00 | 6,0 | C | C | C | R | no | sí | media | 0 | no |
| caso_19_sin_matricula | REV-LAB-03 | 2026-10-21T15:20:00-05:00 | 2,0 | A | A | A | R | no | sí | baja | 3 | sí |
| caso_18_enjambre | REV-LAB-01 | 2026-10-21T15:30:00-05:00 | 30,5 | C | C | C | R | no | no | media | 1 | no |
| caso_11_relleno_sin_foto | REV-LAB-02 | 2026-10-21T15:40:00-05:00 | 4,0 | A | B | B | revision_segundo_nivel | sí | sí | baja | 3 | no |
| caso_10_fuera_plano_confinada | REV-LAB-01 | 2026-10-21T16:20:00-05:00 | 5,0 | D | D | D | prevalente | no | sí | alta | 2 | no |
| caso_21_clase_v_aislada | REV-LAB-02 | 2026-10-21T17:00:00-05:00 | 2,7 | A | C | C | revision_segundo_nivel | sí | sí | media | 7 | no |

Cola de revisión al corte (2026-10-21T18:00:00-05:00):

| Orden | Caso | Municipio | Categoría | Prioridad | Motivos | Aviso provisional | Vence | Horas restantes | Vencida |
|---|---|---|---|---|---|---|---|---|---|
| 1 | caso_22_sin_elementos | Barbacoas | C | media | categoría C; 1 alerta de advertencia o bloqueante (1 bloqueante) | sí | 2026-10-22T16:30:00-05:00 | 22,5 | no |
| 2 | caso_15_zona_sin_nivel | Medellín | B | baja | 1 alerta de advertencia o bloqueante (0 bloqueantes) | sí | 2026-10-22T14:00:00-05:00 | 20,0 | no |
| 3 | caso_12_fotos_faltantes | Quibdó | A | baja | 3 alertas de advertencia o bloqueantes (0 bloqueantes) | no | 2026-10-21T11:10:00-05:00 | -6,8 | sí |

## 7. Verificación contra los valores calculados a mano

Casos: 23 de 23 coinciden con `esperados.json` (todas sus claves de resultado: identificadores, fecha y reloj del cálculo, R por piso y dirección con sus elementos y su ΣQ, banda, nivel de réplicas, categorías, causa, prioridad, alertas, estado, aviso, medida y firma; una clave desconocida cuenta como diferencia). Revisiones: 12 de 12 (categoría y causa finales, discrepancia, plazo, prioridad, estado y firma).


## 8. Tiempos de operación (reloj real)

| Fase | Casos | Total (s) | Media (s) | Mínimo (s) | Máximo (s) |
|---|---|---|---|---|---|
| captura | 23 | 0,0128 | 0,0006 | 0,0003 | 0,0009 |
| replicas | 22 | 0,0014 | 0,0001 | 0,0000 | 0,0001 |
| motor | 22 | 0,0080 | 0,0004 | 0,0002 | 0,0006 |
| plataforma | 22 | 0,4308 | 0,0196 | 0,0146 | 0,0391 |
| ficha | 22 | 59,1164 | 2,6871 | 2,5738 | 2,8475 |
| informe | 22 | 57,5532 | 2,6161 | 2,5337 | 2,8530 |
| aviso | 22 | 28,2296 | 1,2832 | 0,0000 | 2,6612 |

Por caso (de la captura a los documentos): media 6,320 s, mínimo 0,000 s, máximo 8,146 s, total 145,35 s. Revisiones (12): total 64,49 s (documentos 64,33 s). Registro inicial 0,0220 s; exportación CSV y GeoJSON 0,0273 s; tablero 0,0177 s. Campaña completa: 212,53 s.

Compilación: 2,65 s por PDF en promedio (XeLaTeX, una pasada).

## 9. Almacenamiento

| Salida | Tamaño |
|---|---|
| Base SQLite | 620,0 KiB |
| PDF | 79 archivos, 1646,4 KiB |
| Fuentes .tex | 79 archivos, 764,8 KiB |
| Exportación CSV | 427,2 KiB |
| GeoJSON | 31,4 KiB |
| Tablero HTML | 48,2 KiB |

Documentos por tipo:

| Tipo | PDF | KiB | Páginas |
|---|---|---|---|
| ficha | 34 | 921,0 | 111 |
| informe | 34 | 587,9 | 68 |
| aviso | 11 | 137,5 | 11 |

Registros por tabla de la plataforma:

| Tabla | Registros |
|---|---|
| evento_sismico | 1 |
| actividad_replicas | 5 |
| version_calibracion | 1 |
| evaluador | 8 |
| edificacion | 21 |
| inspeccion | 22 |
| elemento_evaluado | 343 |
| evidencia | 84 |
| ficha_decision | 22 |
| revision_segundo_nivel | 12 |
| documento | 79 |
| decision_autoridad | 0 |
| seguimiento | 0 |
| medicion_ensayo | 0 |

## 10. Integridad y trazabilidad

Huellas SHA-256 de los registros que no coinciden: 0. Claves foráneas rotas: 0. `PRAGMA integrity_check`: ok. Cada ficha registra la versión del protocolo, la de las tablas, la huella de la inspección de entrada, la actividad de réplicas vigente en su zona y la versión de calibración.

## 11. Enlace con el motor fall_n: R con las tablas eta derivadas

Las tablas eta de columna dúctil derivadas de corridas del motor multiescala fall_n (`care/tablas/derivadas`) reemplazan la fila de columna dúctil de la JBDPA; aquí se recalcula, en memoria, R y la categoría de los casos con columnas dúctiles. Son supuestos de laboratorio (clases por ductilidad) y no se usan en las fichas de la campaña.

| Tabla | η 0 | η I | η II | η III | η IV | η V |
|---|---|---|---|---|---|---|
| eta_falln_thesis | 1,000 | 0,998 | 0,826 | 0,422 | 0,191 | 0,000 |
| eta_falln_tana90u7 | 1,000 | 0,999 | 0,990 | 0,941 | 0,451 | 0,000 |

| Caso | v0-lab (R, cat.) | eta_falln_thesis (R, cat.) | eta_falln_tana90u7 (R, cat.) |
|---|---|---|---|
| caso_01_a_por_r | 0,9125, A | 0,9555, A | 0,9970, A |
| caso_02_b_por_r | 0,7111, B | 0,7296, B | 0,9757, A |
| caso_03_c_por_r | 0,4125, C | 0,4315, C | 0,4725, C |
| caso_04_d_por_r | 0,3900, D | 0,4052, D | 0,4380, D |
| caso_05_esencial_escalado | 0,9125, C | 0,9555, B | 0,9970, B |
| caso_06_caida_aislable | 0,9750, B | 0,9990, B | 0,9995, B |
| caso_07_caida_no_aislable | 0,9750, C | 0,9990, C | 0,9995, C |
| caso_08_gas | 0,9875, C | 0,9995, C | 0,9998, C |
| caso_09_inclinacion_r_alto | 0,9750, C | 0,9990, C | 0,9995, C |
| caso_11_relleno_sin_foto | 0,8750, A | 0,8990, A | 0,8995, A |
| caso_12_fotos_faltantes | 0,8625, A | 0,8550, A | 0,9850, A |
| caso_13_direccion_critica_y | 0,6125, B | 0,6125, B | 0,6125, B |
| caso_15_zona_sin_nivel | 0,9125, B | 0,9555, A | 0,9970, A |
| caso_17a_reinspeccion_agosto | 0,8625, B | 0,9125, B | 0,9948, A |
| caso_17b_reinspeccion_octubre | 0,8625, A | 0,9125, A | 0,9948, A |
| caso_18_enjambre | 0,7375, C | 0,7680, C | 0,9800, A |
| caso_21_clase_v_aislada | 0,9500, A | 0,9500, A | 0,9500, A |

- Con `eta_falln_thesis` cambia la categoría de 2 de 17 casos (caso_05_esencial_escalado, caso_15_zona_sin_nivel): la tabla eta de columna dúctil pesa en la decisión y debe calibrarse en el proyecto antes de usarse.
- Con `eta_falln_tana90u7` cambia la categoría de 5 de 17 casos (caso_02_b_por_r, caso_05_esencial_escalado, caso_15_zona_sin_nivel, caso_17a_reinspeccion_agosto, caso_18_enjambre): la tabla eta de columna dúctil pesa en la decisión y debe calibrarse en el proyecto antes de usarse.

Edificaciones sintéticas (vivienda de un piso con 4 columnas dúctiles por dirección, todas en la misma clase): R, banda y categoría con nivel de réplicas bajo/medio/alto; «rfr» marca la advertencia r_fuera_de_rango y «inc» la bloqueante clase_incompatible_categoria (con nivel medio).

| Edificación | v0-lab | eta_falln_thesis | eta_falln_tana90u7 |
|---|---|---|---|
| todas en clase I | 0,950 leve A/A/A | 0,998 leve A/A/A | 0,999 leve A/A/A |
| todas en clase II | 0,750 moderado B/B/C | 0,826 ligero A/A/B | 0,990 leve A/A/A |
| todas en clase III | 0,500 severo C/D/D | 0,422 severo C/D/D | 0,941 ligero A/A/B +rfr |
| todas en clase IV | 0,100 severo C/D/D | 0,191 severo C/D/D | 0,451 severo C/D/D |
| todas en clase V | 0,000 colapso D/D/D | 0,000 colapso D/D/D | 0,000 colapso D/D/D |

Las tablas derivadas fijan η_V = 0, como la JBDPA: con todas las columnas en clase V, R = 0 y la categoría es D. Un R de 0,80 o más con la mitad de Q en clase III o más dispara r_fuera_de_rango: una tabla derivada con η_III alto no es coherente con los umbrales de coherencia de v0-lab, y tabla y umbrales deben calibrarse juntos (las notas de cada tabla derivada registran si los cumple).

Especímenes sin tabla derivada (sin δu admisible; `calibracion.RETIRADOS`):

- `tana90u6`: Sin δu admisible: en la corrida monotónica de fall_n (binario dd07d5f, opciones de la calibración, pasos de 0,5 mm) la envolvente no baja a 0,8 Vmax después del pico: hasta 300 mm, Vmax = 460,6 kN en 300 mm (último punto) y la caída más honda respecto del máximo previo deja V en 0,938 de ese máximo (67,5 mm; máximo previo en 65 mm); hasta 600 mm, Vmax = 539,6 kN en 600 mm (último punto) y la caída más honda respecto del máximo previo deja V en 0,874 de ese máximo (386,5 mm; máximo previo en 332 mm). El espécimen no tiene un límite declarado admisible (no se usan límites del ensayo): no se calibra y no tiene tabla derivada.
- `saatu6`: Sin δu admisible: en la corrida monotónica de fall_n (binario dd07d5f, opciones de la calibración, pasos de 0,5 mm) la envolvente no baja a 0,8 Vmax después del pico: hasta 300 mm, Vmax = 477,6 kN en 300 mm (último punto) y la caída más honda respecto del máximo previo deja V en 0,930 de ese máximo (110 mm; máximo previo en 70,5 mm); hasta 600 mm, Vmax = 663,1 kN en 600 mm (último punto) y la caída más honda respecto del máximo previo deja V en 0,930 de ese máximo (110 mm; máximo previo en 70,5 mm). El espécimen no tiene un límite declarado admisible (no se usan límites del ensayo): no se calibra y no tiene tabla derivada.

## 12. Potencial de ampliación (extrapolación de laboratorio)

Extrapolación lineal de los tiempos y tamaños medidos en esta campaña (por caso aceptado, con su revisión de segundo nivel cuando la hubo), en un solo proceso; no es una estimación de operación en campo.

| Inspecciones | Horas de proceso en serie | Minutos sin documentos | Base (MiB) | Documentos (MiB) |
|---|---|---|---|---|
| 100 | 0,27 | 0,03 | 2,75 | 10,7 |
| 1000 | 2,65 | 0,34 | 27,52 | 107,0 |
| 10000 | 26,50 | 3,43 | 275,21 | 1070,3 |

## 13. Cuestiones operativas observadas

- La generación y compilación de documentos tomó 209,2 s, el 99,8 % del tiempo de proceso de los casos; captura, réplicas, motor y plataforma sumaron 453 ms para 22 casos. Se compilaron 79 PDF (media 2,65 s por documento): la compilación con XeLaTeX es el cuello de botella y es la primera candidata a paralelizar o a hacerse en segundo plano.
- El envío caso_16_envio_invalido.json se rechazó en la captura con 3 errores legibles («edificacion.ubicacion: el punto (latitud -76.639044, longitud 5.683066) queda fuera de Colombia; en GeoJSON va primero la longitud»); no llegó al motor ni a la plataforma.
- 1 inspección sin zona de réplicas (caso_15_zona_sin_nivel) usó el nivel por defecto «alto» con alerta: el equipo debe asignar la zona antes de la revisión.
- Las 84 evidencias fotográficas se registraron sin huella del archivo: en el laboratorio no hay servidor ODK Central y los envíos traen solo el nombre de cada foto. En el proyecto, la descarga de adjuntos debe ir antes del registro para sellar cada foto con su SHA-256.
- Firma del revisor: en caso_19_sin_matricula quien hizo la inspección no es ingeniero con matrícula; la ficha emitida tras la revisión la firma el (la) revisor(a), que resolvió la alerta bloqueante.
- Revisiones fuera del plazo de 24 h: caso_18_enjambre (quedan marcadas en la plataforma y en la ficha).
- Discrepancias entre evaluador y revisor: caso_08_gas (C → revisor B → final C); caso_09_inclinacion_r_alto (C → revisor D → final D); caso_11_relleno_sin_foto (A → revisor B → final B); caso_21_clase_v_aislada (A → revisor C → final C); en todas prevaleció la más restrictiva.
- Al corte (2026-10-21T18:00:00-05:00) quedan 3 fichas en la cola de revisión, 1 con el plazo vencido (caso_12_fotos_faltantes): la cola del tablero las ordena por prioridad, categoría y vencimiento.
- La edificación EDI-LAB-27001-0017 tiene 2 inspecciones (2026-08-20: B (nivel alto) → 2026-10-21: A (nivel medio)); el GeoJSON y el tablero muestran la última y el historial conserva todas.
- Ningún informe se marcó como entregado: en el laboratorio no hay ocupantes, así que el indicador de entrega de informes de la plataforma queda en 0 %.
- La base SQLite ocupa 620,0 KiB para 22 fichas (unos 28,2 KiB por ficha con sus elementos, evidencias, revisiones y documentos registrados).

## 14. Salidas

- Base de la plataforma: `plataforma_laboratorio.sqlite`
- Exportación CSV (una tabla por archivo): `exportacion_csv/` (14 archivos y `LEEME.txt`)
- GeoJSON (RFC 7946, una entidad por edificación con su última ficha): `edificaciones.geojson`
- Tablero territorial autocontenido: `tablero.html`
- Fichas, informes y avisos (PDF y .tex): `documentos/<caso>/`; tras la revisión, en `<caso>/revisada/`
- Este reporte: `reporte_laboratorio.md` y `reporte_laboratorio.json`

## 15. Límites

- Prototipo de laboratorio (TRL 4): casos ficticios en un entorno controlado; no hay validación en campo.
- Tablas v0-lab de la literatura (JBDPA) y parámetros genéricos de réplicas de California (Reasenberg y Jones 1989): no están calibrados para Colombia.
- Sin servidor ODK Central real: los envíos son archivos JSON con su estructura y las fotos no se descargan.
- Sin módulo de inteligencia artificial y sin modelo de movimiento del terreno.
- Regla con réplicas simplificada: la fragilidad entra por la banda de R (sin curvas de fragilidad), la amenaza de réplicas por el nivel de la zona y la amenaza sísmica de fondo de la NSR-10 solo como la columna «bajo» de la matriz, que es el piso de la regla; no hay un cálculo explícito de la amenaza de fondo.
- Los nudos se registran pero no entran en R (peso 0, como en la JBDPA, que suma solo elementos verticales); el DT cuenta los nudos entre los elementos que cargan en los pórticos: es una desviación declarada de v0-lab, que solo alerta con nudos de clase IV o V.
- Bordes de las bandas: un R igual a un umbral va a la banda superior (R ≥ 0,95 es «leve»); la JBDPA usa desigualdades estrictas. La ficha avisa cuando R cae justo en un umbral.
- Las alertas informativas no llevan la ficha a revisión de segundo nivel (convención de laboratorio pendiente de decisión del equipo; el DT dice «toda ficha con alertas»); la ficha deja escrita su justificación.
- El formulario no tiene un campo para las zonas o elementos restringidos de una ficha B: el informe no remite a indicaciones que no existen.
- La decisión final sobre la ocupación la toma la autoridad competente.
