# M2.1 · Protocolo reproducible para 117092

26/12/2026 · [Resultados y decisión](M21.md) · [Plan de M2](M2.md) · [Entrada M1](M1-M2.md)

## Condiciones comunes

Se conservan el clip MOT de SoccerTrack 117092 (train), RF-DETR Medium, los nueve recortes de M1, NMS 0,40 y confianza fuerte desde 0,30. No se entrenaron pesos ni se usaron nombres o dorsales. La anotación solo interviene en la selección del bloque difícil de desarrollo y en la puntuación posterior. El detector y los trackers no cargan las etiquetas. Las personas en revisión siguen disponibles. Los árbitros no están etiquetados en el TXT, lo que puede penalizar detecciones correctas de personas.

[Fuente y atribución](SoccerTrack.md) · SoccerTrack v2, AtomScott y colaboradores, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). En el visor y el video se recortó la vista, se ajustó el brillo y se agregaron indicadores de trayectoria. Los datos por persona, cachés, videos y pesos se mantienen fuera de Git.

## Prueba densa

Cada ventana reinicia el estado. Hay 60 imágenes a 25 fps por bloque. Desarrollo aleatorio en 2220–2279, 1920–1979 y 1440–1499. Estrés en 5940–5999. La selección maximiza el promedio simple del IDF1 de las tres ventanas aleatorias. Se desempata por HOTA y luego por orden declarado. El bloque difícil no participa en ese promedio. Las ventanas y el clip largo no son independientes entre sí.

- iou y motion reproducen los controles de [M2.0](M2.md).
- kalman_short predice centro y tamaño en píxeles con velocidad en dos ejes, sin sobrevivir a una detección perdida. kalman permite hasta cinco cuadros ausentes. El cambio frente a motion conserva la compuerta de distancia y tamaño y el costo geométrico en imagen. La actualización considera más ruido en cajas débiles. La covarianza se actualiza en forma de Joseph.
- El sufijo xy aporta un 20 % de peso a la proximidad entre pie estimado y observado en el plano nominal de M1, con velocidad suavizada. Si falta geometría se usa solo la imagen. Nunca se utiliza la escala nominal para imponer velocidades físicas.
- El sufijo low activa una segunda asociación inspirada en ByteTrack. Tras vincular las cajas fuertes se consideran las de confianza [0,10, 0,30) de la misma caché, dentro del campo y tras NMS. Solo participan trayectorias sin pareja con dos observaciones previas como mínimo y última observación a lo sumo tres cuadros atrás. Se exige IoU ≥ 0,25, distancia entre centros ≤ 22 % de la altura prevista y proporción de alturas entre 0,60 y 1,67. Una caja débil nunca abre una trayectoria. Las recuperaciones se marcan recovered y review, sin asignar rol.
- Todas las cajas fuertes se conservan exactamente. El evaluador rechaza cambios de observación y exige que cada recuperación pertenezca a la caché. Una recuperación emparejada puede desplazar un emparejamiento fuerte. El balance real se mide por cambio neto en TP y FP, no solo con recovered_matches.

## Prueba continua de cuatro minutos

Es un experimento diferente diseñado para CPU. Se decodifican las 6000 imágenes en orden. El detector observa 240 cuadros, desde 0 hasta 5975 cada 25. No se pasa un flujo espaciado por el lector denso. La evidencia intermedia se calcula sobre imágenes reales con Lucas–Kanade piramidal a media resolución. Nueve puntos sobre el torso votan el desplazamiento mediano. Se rechazan errores de ida y vuelta ≥ 1 px a media resolución, desplazamientos ≥ 22 px o menos de tres votos. Se conserva la dimensión de caja desde el ancla en las propagaciones de un sentido.

1. forward asigna las detecciones fuertes siguientes según la caja transportada, su distancia y tamaño. Si se pierde el apoyo visual de una caja sin enlace bidireccional se omite su salida hasta la próxima detección.
2. bidirectional calcula el movimiento en ambos sentidos. Compara inicio, medio y fin con pesos 0,4 / 0,2 / 0,4. Si logra un enlace, interpola las dos estimaciones según la fracción de segundo. Un paso local sin apoyo mantiene el último desplazamiento acumulado en esa dirección. Por eso la salida sigue siendo estimada, incluso cuando existe acuerdo entre extremos.
3. bidirectional_low agrega una segunda pasada sobre cajas débiles en el extremo siguiente, con similitud mínima de 0,45 y sin nuevos IDs por baja confianza.
4. kalman_flow actualiza el filtro Kalman con posiciones propagadas de mayor incertidumbre entre observaciones y hace la asociación doble en el cuadro observado. Cuando falla el apoyo óptico termina esa propagación. Este experimento no usa el plano nominal.

El último segundo solo tiene referencia visual hacia adelante. Las estimaciones no tienen confianza de detector. No hay identidad de plantel ni unión de tramos a largo plazo. Las huellas de todas las anclas se comprueban contra la caché completa antes de puntuar. Esta pasada no equivale a ejecutar RF-DETR 6000 veces.

## Lectura de resultados

IDF1 usa una asignación de identidades **global por secuencia** con IoU ≥ 0,50. Se contrasta el conteo de IDTP, IDFP e IDFN con TrackEval 1.3.0. HOTA y AssA son promedios de los umbrales de TrackEval. IDSW y Frag son los de CLEAR, no los cambios locales del emparejamiento diagnóstico. No promediar el IDF1 de segundos sueltos para representar los cuatro minutos. En el JSON largo, strata separa la detección en anclas e imágenes intermedias. No es una separación de identidad.

La cota con cajas fijas es 2 × TP / (referencias + predicciones). Indica un techo geométrico. No garantiza que se pueda alcanzar con una asignación coherente. Cada método que modifica cajas tiene una cota propia. Para comparar calidad de asociación, controlar también AssA, el número de tramos creados y la evidencia observada.

## Reproducción desde la raíz

Entorno Python de [M1](M1.md) con pesos, video y etiquetas verificados. En Bash, con carpetas de salida nuevas, ejecutar lo siguiente. Si ya se dispone de la caché de estrés de M2.0, reutilizarla y omitir su iteración. No hace falta crear una cuenta adicional.

```sh
python -m pip install --no-deps trackeval==1.3.0 pycocotools tabulate
python -m unittest discover -s tests -v
for start in 2220 1920 1440 5940; do
  name=r$start
  if [ "$start" = 5940 ]; then name=hard; fi
  python -m scripts.panorama profiles/117092.json data/117092.mp4 data/rf-detr-medium.pth runs/$name --start "$start" --step 1 --stop "$((start+60))" --seek117092
  python -m scripts.handoff data/117092.mp4 runs/$name runs/m2-$name
done
python -m scripts.m21_eval runs data/117092.txt > runs/dense.json
policy=$(python -m scripts.m21_release runs runs/dense.json runs/selected data/117092.txt)
python -m scripts.m21_preview data/117092.mp4 runs/selected "$policy" runs/preview.mp4
```

Para una corrida automática de una sola política sobre otra ventana **del mismo clip**, sin pasar anotaciones, usar por ejemplo:

```sh
python -m scripts.m21_track runs/m2-r2220 runs/r2220 runs/example kalman
```

Para la evaluación larga y el visor autocontenido se requiere también FFmpeg con libx264 y ffprobe.

```sh
python -m scripts.panorama profiles/117092.json data/117092.mp4 data/rf-detr-medium.pth runs/keys --step 25 --stop 6000
python -m scripts.m21_flow data/117092.mp4 runs/keys runs/flow.jsonl
for mode in forward bidirectional bidirectional_low kalman_flow; do
  python -m scripts.m21_long runs/keys runs/flow.jsonl runs/$mode $mode
done
python -m scripts.m21_score_long runs data/117092.txt > runs/long.json
python -m scripts.m21_continuity runs data/117092.txt runs/long.json > runs/continuity.json
python -m scripts.m21_viewer runs runs/long.json runs/overview.mp4 runs/visor.html --source data/117092.mp4
```

La prueba larga exporta una fila por cuadro con cajas originales o estimadas y fuente explícita. El visor utiliza 1200 imágenes, una cada cinco cuadros, e incluye las cuatro corridas. El ID local solo tiene sentido dentro del mismo método. El visor no escribe correcciones. Las salidas densas conservan el contrato M1, añaden track_id, entity_id nulo y recovered. Estas son las entradas recomendadas para experimentar con apariencia en M2.2.
