# M2.2 · Recuperación de identidad tras una oclusión breve

26/12/2026 · [Plan](M2.md) · [Referencia M2.1](M21.md) · [Resultados de la verificación](m22-cross.json)

## Incidente verificado

En el tercer bloque del montaje a 0,4×, el ID 9 (azul) alcanza al 15 (negro). En los cuadros 2265–2269 de SoccerTrack 117092 el detector entrega una sola caja para la pareja. El 15 queda oculto durante 0,20 s reales. Al reaparecer en 2270, segundo 90,80 del original y 17,0 del montaje, Kalman con XY sigue la continuación incorrecta. El 9 queda en la persona de negro al final. Los números son etiquetas locales del sistema, independientes del dorsal.

**Decisión.** Aplicar una revisión automática offline después de kalman_xy en estos bloques. La predicción corregida conserva el 9 en azul y recupera el 15 en negro. Sin anotaciones durante la inferencia, sin entrenamiento y sin alterar las observaciones, los cinco cuadros ausentes ni las etiquetas previas al reencuentro. El comparador enfoca los IDs informados. El algoritmo desconoce sus números, colores concretos e instante.

## Regla y límites

1. Buscar una reaparición tras uno a cinco cuadros ausentes. Exigir exactamente un vecino continuo cercano en los dos extremos del hueco, a menos de 0,55 alturas de caja.
2. Estimar el color mediano del torso en el video original. Excluir píxeles dentro de otras cajas. Descartar recortes pequeños o con menos de 60 % del parche libre. Conservar hasta ocho pares separados antes y seis después en ventanas de 25 y 12 cuadros, respectivamente. Exigir al menos cuatro pares previos y tres posteriores.
3. Comparar mantener e intercambiar las dos continuaciones. Extrapolar la velocidad de los centros por mínimos cuadrados. Exigir contraste RGB ≥ 18, costo de color alternativo inferior al 55 % del inicial y reducción del error de movimiento superior a 0,15 alturas, con error final inferior a 0,45. En el caso inspeccionado el costo de color baja de 61,35 a 4,08 y el de movimiento de 0,554 a 0,119.
4. Con acuerdo de ambas señales, intercambiar las etiquetas desde la reaparición hasta el fin del tramo procesado, bloqueando una segunda revisión de esa pareja durante la ventana de evidencia. Ante ambigüedad se respeta la salida inicial. Los umbrales son de desarrollo. La decisión requiere imágenes futuras.

## Verificación

| Prueba | M2.1 | Con corrección |
|---|---:|---:|
| IDF1 del bloque 2220–2279 | 87,06 % | 87,72 % |
| Cambios de ID en todo ese bloque, CLEAR | 7 | 6 |
| Fragmentaciones en ese bloque | 18 | 18 |
| Cuadros donde la caja de mayor IoU con el azul lleva el 9 | 51/60 | 59/60 |
| Últimos ocho cuadros con el 9 sobre el azul según IoU | 0/8 | 8/8 |

El azul corresponde a la anotación MOT 18. En el cuadro 2271 la caja del 15 tiene IoU 0,57 con esa referencia y la del 9 tiene 0,53. La inspección ampliada sitúa la cabeza azul bajo el marcador 9. Se conserva la discrepancia en el informe. La persona de negro carece de referencia individual en este cruce, por lo que su seguimiento se revisó visualmente. No se asignó rol.

De cinco candidatos con evidencia suficiente se corrigió uno. Solo cambiaron los cuadros 2270–2279. Las salidas de 1440, 1920 y 5940 son idénticas byte por byte a la referencia. Una repetición reprodujo el informe exacto. Este caso motivó el desarrollo y sirve de regresión. No permite estimar la tasa de éxito en otros partidos. El visor largo de M2.1 usa una estrategia diferente y permanece sin cambios. Quedan pendientes camisetas similares, grupos, huecos largos, nuevos IDs tras una pérdida y evaluación continua de M2.2.

## Reproducción

Desde la raíz, con las cuatro ventanas y runs/selected del [protocolo denso](M21-protocolo.md), en rutas de destino nuevas. El primer comando solo consume el video y predicciones. La evaluación usa las etiquetas después de cerrar la corrida.

```sh
python -m scripts.m22_cross data/117092.mp4 runs/selected runs/cross
python -m scripts.m22_eval runs runs/cross data/117092.txt > runs/report-cross.json
python -m scripts.m21_preview data/117092.mp4 runs/cross kalman_xy_cross runs/M22_117092.mp4
python -m scripts.m22_demo data/117092.mp4 runs/selected runs/cross runs/Cruce_09_15.mp4
python -m unittest discover -s tests
```

Los videos derivan de [SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2), AtomScott y colaboradores, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cambios de encuadre, brillo, reproducción y superposición de trayectorias.
