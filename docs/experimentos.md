# Protocolo de campo y evaluación

## Adquisición local

Objetivo exploratorio: 12 partidos de adultos en cuatro canchas A–D, tres por sede. Buscar dos perfiles de cámara y al menos dos condiciones de luz. Repetir la misma cámara en canchas distintas y, si es posible, filmar simultáneamente un partido con dos equipos. Registrar confusiones si iluminación, sede y dispositivo cambian juntos. Presupuesto de anotación inicial: seis ventanas de 30 s por partido, 36 min en total. A 25 fps son 54.000 cuadros. El costo humano debe medirse con la primera ventana antes de escalar.

Solicitar a clubes o proveedores un fragmento original de 3–5 minutos para admisibilidad y luego los dos tiempos completos. Pedir dimensiones verificadas, configuración de lente, altura, distancia a banda, planilla seudónima, cambios y expulsiones. Separar autorización para análisis del encuentro, entrenamiento, demostración y redistribución. Acordar plazo, acceso, borrado y tratamiento de terceros. Empezar por adultos y revisar requisitos antes de incluir menores. No asumir permiso a partir de un enlace público. No hay acuerdos firmados en M0.

Probar 4K a 25–30 fps desde media cancha, elevada y fija, con las cuatro esquinas y margen lateral. Altura de 8–15 m como hipótesis. Admitir 1080p si supera el mismo control. Muestrear inicio, medio y fin. Registrar píxeles de altura del jugador lejano, diámetro visible del balón, desenfoque, reflejos, compresión, costuras, cortes y deriva. Si faltan esquinas o referencias, limitar el informe a zonas válidas o solicitar otra captura. Grabar prueba de escala con puntos medidos fuera de los utilizados para calibrar.

## Separación de datos

| Conjunto | Desarrollo | Validación | Test ciego |
|---|---|---|---|
| SoccerTrack v1.2, split publicado | 117092, 118575, 118576, 118577, 118578, 128058 | 117093, 132877 | 128057, 132831 |
| Piloto local propuesto | A y B (6) | C (3) | D (3) |

Agrupar ambos tiempos, recortes, reexportaciones, repeticiones y cámaras del mismo partido bajo una sola clave. Revisar hashes y videos casi duplicados antes de dividir. Documentar equipos y dispositivos compartidos. Una sede nueva no demuestra cámara ni equipo nuevos. Programar prueba separada dejando fuera un dispositivo completo y otra con equipos inéditos cuando haya material suficiente. Si el preentrenamiento es opaco, declarar esa limitación y priorizar partidos filmados después de congelar pesos.

Congelar código, pesos, umbrales y política de clics antes de abrir test. Nunca usar los dorsales anotados, mapas de referencia o eventos verdaderos como entradas invisibles. Reportar por separado automático, asistido al inicio y revisado. Calibración manual permitida solo si se declara y cronometra. Si se ajusta con el test, reclasificarlo como desarrollo y reservar material nuevo.

## Referencia independiente

Elegir tres ventanas aleatorias reproducibles por encuentro y tres difíciles (área llena, pelota aérea, banda lejana). Reportar los estratos por separado. En CVAT marcar caja, apoyo de pies, rol, equipo, identidad si es verificable, visibilidad y centro de pelota visible. Marcar incertidumbre y contactos. No inventar un dorsal oculto. Verificar manualmente la interpolación de cajas. Doble etiquetado del 10 % y adjudicación de discrepancias. Una segunda vista de referencia debe quedar fuera de la inferencia. Sin medición independiente reportar concordancia con anotadores o proveedor, nunca exactitud física certificada.

Para identidad larga, añadir al menos un tiempo continuo anotado por sede de evaluación y auditar cada cruce, reinicio y sustitución. Si solo se revisan ventanas, limitar las conclusiones a esas ventanas. Para distancia y velocidad comparar trayectorias con referencia sincronizada y declarar filtro y frecuencia. Omitir distancia acumulada a través de huecos.

## Experimentos y entregables

| Etapa | Comparación controlada | Decisión |
|---|---|---|
| M1a | En 117092 MOT, validar orientación, frames y cajas. Misma versión Small con cuadro entero y mosaico. Repetir con Medium. | Elegir en validación por recall lejano, precisión, VRAM y segundos por minuto. Conservar errores y video superpuesto. |
| M1b | En video completo, calibración manual frente a automática. Separar ensayo con intrínsecos provistos. | Publicar residuales sobre puntos reservados por zona. Evitar medir geometría del partido completo sobre recortes sin transformación comprobada. |
| M2 | Reproducir mismas detecciones con dos trackers. Agregar unión offline y clics en ensayos independientes. | HOTA, IDF1, GS-HOTA, cambios de ID por jugador-hora y minutos de revisión. |
| M3 | Pelota con y sin contexto temporal. Evaluar por tamaño, oclusión y vuelo. | Precisión y recall de centro visible con tolerancia predefinida de un diámetro anotado, error en píxeles, falsos positivos/minuto y XY en suelo. Z queda experimental. |
| M4 | Partido entero y reinicio forzado durante el proceso. | Verificar PTS, ausencia de duplicados, visor sincronizado, Parquet y CSV. Comparar salida reiniciada con corrida continua. |
| M5 | Pesos congelados sobre test y piloto local. | Entregar informe por partido, fallos, costo y decisión de alcance. |

Criterios provisorios de piloto asistido: recall y precisión de jugadores visibles ≥95 % a IoU ≥0,5, IDF1 ≥90 %, error XY mediano ≤1 m y p95 ≤2,5 m, cobertura de posiciones válidas ≥95 % de jugadores visibles, recall y precisión de pelota visible ≥80 %, intervención total ≤20 minutos por partido. Registrar clics y minutos, incluida calibración. Calcular error solo en correspondencias válidas y publicar siempre el denominador. Separar árbitros, goleros y zonas. Informar cada partido, media entre encuentros y peor caso. Tres partidos de test local solo permiten una decisión preliminar.

Si falla identidad pero se conserva equipo, limitar el piloto a forma colectiva. Si falla pelota, omitir posesión y pases. Si falla escala, omitir métricas en metros. No presentar ningún objetivo como resultado. Referencias: [GS-HOTA](https://github.com/SoccerNet/sn-gamestate), [TrackEval](https://github.com/JonathonLuiten/TrackEval), [pruebas EPTS](https://inside.fifa.com/es/innovation/standards/epts/epts-testing-process).
