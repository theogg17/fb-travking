# M1a · Panorámica nocturna 117092

25/12/2026 · Desarrollo en **train** con pesos congelados. [Resultados completos](117092.json) · [Protocolo](experimentos.md) · [Entorno y pesos](M1.md).

**Decisión.** Conservar RF-DETR Medium en mosaico como candidato de cobertura y Small en mosaico como alternativa de menor costo. La imagen entera pierde más de dos tercios de las apariciones en ambos modelos. Antes de elegir, repetir con otras cámaras, medir el tiempo en hardware dedicado y comparar máscaras de campo asistidas y automáticas. Nada de esto mide continuidad de identidad.

## Material y controles

[SoccerTrack v2, AtomScott y colaboradores](https://atomscott.github.io/SoccerTrack-v2/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Hugging Face](https://huggingface.co/datasets/atomscott/soccertrack-v2). Acceso concedido. Ante tiempos de espera en la descarga directa se usó la [copia de los organizadores](https://drive.google.com/drive/folders/1_o78gcL4j0xHxbRjSR1Evs4VLXCr2ncD) enlazada desde [MOT](https://huggingface.co/datasets/atomscott/soccertrack-v2/blob/main/mot/README.md). Identidad comprobada contra el [árbol v1.2](https://huggingface.co/api/datasets/atomscott/soccertrack-v2/tree/325bd4c57ee8e135ab652f3921d274526ada496b?recursive=true) mediante el identificador Git del TXT (bbd69e91ee6121416f374fb65f7447ede608015a) y del puntero LFS reconstruido con SHA-256 y tamaño del MP4 (821f5dbd21943e5ca0bb9e1888984aada12c4197). El evaluador exige los SHA-256 de ambos archivos.

- Video de 587.873.512 bytes, 3840 × 1906, 25 fps, 240 segundos. Inspección visual de cajas en cuadros 0, 3000 y 5999. Las líneas curvas exigen corregir distorsión antes de intentar una homografía global.
- 132.000 filas, 6.000 cuadros desde cero, IDs 1–22 por cuadro. Transformación de esquina superior izquierda y ancho/alto a dos esquinas en píxeles. Las cuatro últimas columnas valen −1. El lector específico comprueba duplicados, cardinalidad, límites y sentinelas. No generalizar a otros archivos MOT.
- Solo jugadores, incluidos arqueros. No hay referencia de árbitros ni pelota en este TXT. Un asistente correctamente detectado como persona puede sumar un FP. No se asignó rol ni se usaron IDs para inferencia.
- Muestreo sistemático cada 250 cuadros desde cero hasta 5750, 24 instantes separados por 10 s. Las 528 cajas son observaciones repetidas de jugadores de un solo partido. Las etiquetas intervienen únicamente en la evaluación.

## Comparación sin filtro

RF-DETR COCO persona, confianza ≥ 0,30, NMS 0,50. Mosaico de cuatro recortes solapados del 56 % por eje. Asociación uno a uno con IoU ≥ 0,50. Tiempos medianos de inferencia con ambos procesos concurrentes en CPU. Excluyen carga y decodificación.

| Modelo | Vista | TP | FP | FN | Precisión | Recall | Recall si altura < 50 px | Recall si ≥ 50 px | s/cuadro |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Small | Entera | 151 | 142 | 377 | 51,54 % | 28,60 % | 53/378 | 98/150 | 0,298 |
| Small | Mosaico | 393 | 590 | 135 | 39,98 % | 74,43 % | 250/378 | 143/150 | 1,110 |
| Medium | Entera | 170 | 143 | 358 | 54,31 % | 32,20 % | 61/378 | 109/150 | 0,373 |
| Medium | Mosaico | 413 | 638 | 115 | 39,30 % | 78,22 % | 269/378 | 144/150 | 1,437 |

La altura es un indicador de tamaño aparente. No determina la distancia física. En Medium mosaico, 109 de las 115 omisiones corresponden a cajas menores de 50 px. Revisar el cuadro 1750 con diez omisiones. Para Small mosaico revisar el 3000 con doce.

## Experimento posterior al primer resultado

Se trazó un polígono fijo aproximado sobre el cuadro inicial. El filtro conserva detecciones cuyo centro inferior está dentro del campo o hasta 8 px afuera. Se repitió la asociación con todas las referencias originales. Es una intervención manual específica de esta cámara y el margen es exploratorio.

| Modelo | Vista | TP | FP | FN | Precisión | Recall |
|---|---|---:|---:|---:|---:|---:|
| Small | Entera | 151 | 102 | 377 | 59,68 % | 28,60 % |
| Small | Mosaico | 393 | 124 | 135 | 76,02 % | 74,43 % |
| Medium | Entera | 170 | 90 | 358 | 65,38 % | 32,20 % |
| Medium | Mosaico | 413 | 106 | 115 | 79,58 % | 78,22 % |

Medir el costo de dibujar el contorno y sus fallos en laterales antes de usarlo en producción. Mantener las detecciones externas para un futuro análisis de asistentes. No reutilizar las coordenadas con otro encuadre.

## Reproducción

Con las dependencias de M1 y sesión local de lectura habilitada, desde la raíz y con carpetas de salida nuevas, ejecutar en Bash.

```sh
python scripts/soccertrack.py --sample
mot=data/soccertrack-v1.2/mot
python -m scripts.detect "$mot/clips/117092.mp4" runs/st-small --size small --step 250 --grids 1 2
python -m scripts.detect "$mot/clips/117092.mp4" runs/st-medium --size medium --step 250 --grids 1 2
python -m scripts.check117092 "$mot/117092.txt" runs/st-small runs/st-medium --video "$mot/clips/117092.mp4" > runs/report.json
python -m unittest discover -s tests -v
```

También se puede usar el par verificado de la copia oficial ajustando las rutas. El argumento opcional --video genera un audit.mp4 local por modelo, un segundo por muestra de mosaico sin filtro. Verde indica referencia emparejada, rojo omisión y ámbar predicción sin pareja. Se verificaron 24 imágenes decodificables por video. En el JSON, 1 y 2 son imagen entera y mosaico. errors registra cuadro, FN y FP. below50 y atLeast50 guardan aciertos y total por grupo. manual_field contiene el segundo ensayo. Los tiempos varían entre ejecuciones.
