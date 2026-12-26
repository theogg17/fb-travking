# M1 · Configuración de trabajo para 117092

**Decisión para continuar** · RF-DETR Medium con nueve recortes adaptativos, imagen original, umbral 0,30 y NMS global 0,40. Sin fusión ni cambios de ancho. Usar todas las personas del campo para el seguimiento posterior. La salida de jugadores separa en review las camisetas oscuras y neutras (máximo de medianas por canal ≤ 60 y diferencia entre canales ≤ 6). No borrar estas cajas ni asignarles automáticamente rol de árbitro.

[Perfil seleccionado](../profiles/117092.json) · [Otro video](../profiles/README.md) · [Primer ensayo](SoccerTrack.md)

## Control interno · otros 24 cuadros del mismo clip

| Variante | TP | FP | FN | Precisión | Cobertura | F1 | < 50 px |
|---|---:|---:|---:|---:|---:|---:|---:|
| M1 anterior | 402 | 95 | 126 | 80,89 % | 76,14 % | 78,44 % | 266/385 |
| Nueve recortes con campo original | 504 | 73 | 24 | 87,35 % | 95,45 % | 91,22 % | 364/385 |
| Nueve recortes con banda ajustada | 504 | 65 | 24 | 88,58 % | 95,45 % | 91,89 % | 364/385 |
| Solo candidatos a jugadores | 495 | 37 | 33 | 93,05 % | 93,75 % | 93,40 % | 356/385 |

La comparación principal de detección es entre M1 anterior y nueve recortes con banda ajustada. Para recuperar todas las personas del campo al usar la exportación con filtro, concatenar boxes y review. La opción sin separación también se obtiene con python -m scripts.benchmark profiles/117092.json runs/selected.

En este control el tiempo mediano de inferencia pasó de 1,52 a 3,29 segundos por cuadro. No se demostró procesamiento en tiempo real.

El ajuste de banda quitó ocho FP sin reducir aciertos en este control. Separar camisetas oscuras recortó otros 28 FP pero apartó nueve aciertos. Para la lista provisional de jugadores usar boxes. Para asociar trayectorias conservar también review. Ninguna salida supera simultáneamente el objetivo de 95 % en precisión y cobertura.

Se verificó una exportación adicional con la política elegida en 12 cuadros consecutivos (1–12, cada 40 ms), con 270 cajas en boxes y nueve en review. Es una prueba de continuidad del archivo, sin evaluar identidad. Se decodificaron los 24 cuadros de la auditoría local. Verde indica acierto, rojo omisión, ámbar detección sin referencia y azul revisión. La ampliación visual recorta el cielo y el borde inferior, sin afectar la evaluación numérica.

## Desarrollo · mejor configuración por familia

| Variante | TP | FP | FN | Precisión | Cobertura | F1 | < 50 px |
|---|---:|---:|---:|---:|---:|---:|---:|
| M1 anterior | 413 | 106 | 115 | 79,58 % | 78,22 % | 78,89 % | 269/378 |
| baseline | 429 | 98 | 99 | 81,40 % | 81,25 % | 81,33 % | 285/378 |
| band | 479 | 61 | 49 | 88,70 % | 90,72 % | 89,70 % | 331/378 |
| band_gamma | 479 | 59 | 49 | 89,03 % | 90,72 % | 89,87 % | 333/378 |
| adaptive | 509 | 57 | 19 | 89,93 % | 96,40 % | 93,05 % | 362/378 |
| adaptive_gamma | 510 | 59 | 18 | 89,63 % | 96,59 % | 92,98 % | 363/378 |
| band + adaptive | 492 | 45 | 36 | 91,62 % | 93,18 % | 92,39 % | 345/378 |
| adaptive + adaptive_gamma | 512 | 61 | 16 | 89,35 % | 96,97 % | 93,01 % | 365/378 |
| band + band_gamma | 477 | 54 | 51 | 89,83 % | 90,34 % | 90,08 % | 329/378 |
| band_gamma + adaptive_gamma | 499 | 55 | 29 | 90,07 % | 94,51 % | 92,24 % | 351/378 |
| band + adaptive_gamma | 505 | 61 | 23 | 89,22 % | 95,64 % | 92,32 % | 357/378 |
| Adaptativa con regla de uniforme | 494 | 35 | 34 | 93,38 % | 93,56 % | 93,47 % | 349/378 |

La variante ganadora supera por muy poco en F1 a combinar dos vistas adaptativas y usa la mitad de recortes. El filtro de uniforme mejora F1 en desarrollo a costa de retirar 15 coincidencias correctas. Por eso se conserva como clasificación provisional y reversible.

[Búsqueda](tune.json) · [Uniformes en desarrollo](kit-tune.json) · [Control](check.json) · [Uniformes en control](kit-check.json)

## Protocolo y límites

Se usó únicamente el par MOT 117092 de [SoccerTrack v2](SoccerTrack.md), en train. RF-DETR Medium con los pesos COCO originales, sin entrenar sobre el partido. Las etiquetas de desarrollo sí influyen en la selección de parámetros. La configuración se fijó antes de puntuar el control. El control es interno y comparte cámara, ropa y jugadas con el desarrollo.

- Desarrollo en los 24 fotogramas originales de 0 a 5750 cada 250. Control en 24 intercalados de 125 a 5875. Cada conjunto tiene 528 cajas de jugadores. El criterio es asignación uno a uno con IoU ≥ 0,50. Se comprueba el tiempo de presentación. No se fuerza un total de 22 predicciones.
- La referencia es el mosaico 2 × 2 con el polígono original. Band usa cuatro recortes de 1152 × 1230 centrados sobre el campo. Adaptive usa seis de 800 × 740 arriba y tres de 1440 × 740 abajo. Gamma aplica una potencia 0,60 sobre los canales normalizados. La caché conserva detecciones de persona desde 0,10 tras NMS por recorte a 0,50. Cada combinación vuelve a filtrar por el centro inferior de la caja y resuelve duplicados entre recortes.
- Se examinaron cinco vistas individuales y cinco pares, ocho umbrales de confianza de 0,15 a 0,50, NMS global 0,40/0,50/0,60, anchos al 90 o 100 % y fusión activada o desactivada. La fusión promedia coordenadas por confianza sin contar una misma caja dos veces. Se maximiza F1 agregado. Los empates favorecen cobertura y luego menor tiempo mediano de inferencia. Tiempos en CPU con procesos concurrentes, sin decodificación ni posprocesamiento final.
- La regla de uniforme se selecciona después, entre 16 combinaciones y la opción de omitirla. Usa las medianas RGB del 50 % central del ancho entre 20 % y 58 % de la altura. Las cajas oscuras de baja saturación se conservan en review. Pueden incluir jugadores y no demuestran que la persona sea árbitro. El experimento solo vale para este uniforme.
- [Línea cercana](sideline.json). A partir del contorno manual se buscan trazos claros en nueve cuadros del inicio, se toma la mediana temporal y se ajusta una curva robusta de grado cuatro. La discrepancia vertical mediana sobre diez marcas visuales aproximadas del cuadro inicial pasó de 10,50 a 1,59 px y el máximo de 26,08 a 6,76 px. Se ajustó el intervalo para cubrir las marcas. Este diagnóstico comparte imágenes con el ajuste. El resto del contorno sigue siendo manual. La curva compensa la forma de la banda para filtrar detecciones, sin rectificar la lente ni validar metros.
- En los JSON, errors contiene [cuadro, FP, FN] y below50 contiene [aciertos, total] para cajas menores a 50 px. El formato de errores del primer informe histórico era [cuadro, FN, FP]. No mezclar ambas columnas. El material de origen y atribución se detallan en [SoccerTrack](SoccerTrack.md).

## Cómo ejecutar la opción elegida

Desde la raíz con [el entorno M1](M1.md), el video y las etiquetas verificados en data. Usar carpetas de salida nuevas. El primer comando descarga los pesos si faltan. La inferencia y la exportación no requieren anotaciones.

```sh
curl -fL https://repo.roboflow.com/rfdetr/medium_coco/checkpoint_best_regular.pth -o data/rf-detr-medium.pth
python -m scripts.panorama profiles/117092.json data/117092.mp4 data/rf-detr-medium.pth runs/selected --start 125 --step 250
python -m scripts.kit profiles/117092.json runs/selected data/117092.mp4 > runs/players.jsonl
python -m scripts.audit_players data/117092.mp4 data/117092.txt runs/players.jsonl runs/audit.mp4
```

Cada fila de players.jsonl incluye índice, PTS, base de tiempo, milisegundos, boxes y review. Cada caja tiene x1, y1, x2, y2 y confianza del detector. No son identidades. Para una secuencia continua usar --step 1 y fijar inicio y fin con --start y --stop. La auditoría visual anterior solo acepta los 24 cuadros de control.

## Reproducción del experimento

```sh
python -m unittest discover -s tests -v
python -m scripts.sideline profiles/117092.json data/117092.mp4
python -m scripts.panorama profiles/117092.json data/117092.mp4 data/rf-detr-medium.pth runs/tune --modes baseline band band_gamma adaptive adaptive_gamma
python -m scripts.benchmark profiles/117092.json runs/tune --labels data/117092.txt --tune
python -m scripts.kit profiles/117092.json runs/tune data/117092.mp4 --labels data/117092.txt --tune
python -m scripts.panorama profiles/117092.json data/117092.mp4 data/rf-detr-medium.pth runs/check --start 125 --modes baseline band band_gamma adaptive adaptive_gamma
python -m scripts.benchmark profiles/117092.json runs/check --labels data/117092.txt
python -m scripts.kit profiles/117092.json runs/check data/117092.mp4 --labels data/117092.txt
```

Los comandos de búsqueda imprimen resultados y no sobrescriben el perfil. El contorno guardado conserva los diez primeros vértices originales y añade la curva refinada en sentido inverso. Los datos de control no intervienen en la selección. Ante cualquier cambio posterior, reservar un control nuevo.

