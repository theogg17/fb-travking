# M0 · ¿De dónde sale cada dato?

Corte documental y técnico del 25/12/2026. Separar cuatro necesidades: píxeles para detectar, identidades temporales para asociar, geometría para medir y datos independientes para verificar. Una tabla XY sin video asociado sirve para probar el producto analítico, pero no mide la precisión de un detector.

## Comparación y prioridad

| Fuente primaria | Qué permite probar | Acceso, límites y decisión |
|---|---|---|
| [SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2) | 10 encuentros universitarios, 934 min de panorámica fija 4K. Dos tiempos por partido, IDs, roles, dorsales, XY, calibración y eventos. Subconjunto MOT con cajas y clips de 4 minutos. | Principal para M1–M2. Registro HF. [Datos CC BY 4.0](https://github.com/AtomScott/SoccerTrack-v2/blob/main/LICENSE-DATA), código MIT. La captura homogénea limita la evidencia sobre cámaras nuevas. |
| Grabaciones locales autorizadas | Estadios, cámaras, uniformes, sombras y compresión del cliente. Etiquetas manuales independientes. | Primera prioridad en paralelo. Mayor costo de coordinación y anotación. Única fuente propuesta para aceptación comercial local. [Protocolo](experimentos.md). |
| [SoccerNet Tracking](https://www.soccer-net.org/tasks/tracking) | 12 partidos de cámara principal disponibles y benchmark de clips de 30 s en 1080p. Incluye pelota, asistentes y personal. | Alternativa para oclusiones y falsos positivos. No asumir que cada minuto de los 12 partidos está etiquetado. [Acceso por conjunto](https://www.soccer-net.org/data), revisar NDA. |
| [SoccerNet Calibration](https://www.soccer-net.org/tasks/camera-calibration) | 20.028 imágenes procedentes de 500 partidos, líneas y parámetros. | Comparar calibración automática en TV si se habilita ese dominio. No sustituye una validación con distorsión panorámica. |
| [SoccerNet GSR 2027](https://github.com/SoccerNet/sn-gsr-2027) | Identidad, rol y XY en transmisión durante un tiempo completo. [GSR original](https://arxiv.org/abs/2404.11335) usa 200 clips de 30 s. | Benchmark de larga duración. [Acceso con NDA](https://huggingface.co/datasets/SoccerNet/SN-GSR-2027), challenge.zip 49,4 GB. No asumir etiquetas de evaluación disponibles ni autorización para producción. |
| [Metrica Sports](https://github.com/metrica-sports/sample-data) | Tracking y eventos en formato de proveedor, XY normalizado. | CSV públicos. Prueba real del contrato y calidad. No se verificó permiso para redistribución comercial. |
| [SkillCorner Open Data](https://github.com/SkillCorner/opendata) | Diez partidos A-League, JSONL a 10 Hz, eventos y flag is_detected por jugador. | Repositorio MIT. Segundo adaptador previsto para separar medición y extrapolación. Las predicciones del proveedor no son referencia independiente de video. |
| [SoccerNet-v3D](https://arxiv.org/abs/2504.10106) | Correspondencias entre vistas, calibración y triangulación. | Investigación de profundidad. Verificar permisos de cada activo antes de uso. Las repeticiones seleccionan jugadas particulares. |
| [Ekstraklasa / ball3d](https://github.com/lukaszgrad/ball3d/blob/main/DATA.md) | Trayectorias 3D trianguladas y vistas estáticas o televisivas. | Acceso por solicitud académica, CC BY-NC-SA para anotaciones y restricciones adicionales de video. Excluir del flujo comercial. |
| [ProShot Uruguay](https://www.proshot.com.uy/) y clubes que ya filman | Posible canal local para originales de cámara y partidos recurrentes. | Prospectos sin acuerdo. Confirmar exportación panorámica sin seguimiento digital, permisos, formatos, precio y exclusividad antes de presupuestar. |

## SoccerTrack v2 · adquisición mínima

Usar la publicación **v1.2**, revisión HF `325bd4c57ee8e135ab652f3921d274526ada496b`. Corrige la sincronización de 132877 respecto de v1.1. En v1.2 el frame k de GSR corresponde al k del video del tiempo y el reloj BAS arranca en el primer frame decodificado. No trasladar esa equivalencia al recorte MOT sin verificar el desplazamiento. En los [formatos de GSR](https://github.com/AtomScott/SoccerTrack-v2/blob/main/docs/format-gsr.md) hay advertencias de divergencias. Inspeccionar una muestra antes de fijar un parser. Leer por streaming con ijson, un solo JSON de 117092 ocupa 2,7 GB.

Se consultaron la [API de revisión](https://huggingface.co/api/datasets/atomscott/soccertrack-v2/revision/v1.2) y el árbol recursivo. Se comprobaron 197 archivos, 144.847.069.949 bytes en total. El [inventario](assets.csv) selecciona diez por encuentro. Otros archivos de raw incluyen mapas de distorsión e intrínsecos. El par MOT de 117092 pesa 594.119.279 bytes. Es la primera descarga recomendada. El primer tiempo completo con GSR suma 9.393.319.793 bytes antes de los derivados.

La descarga anónima de las muestras devolvió HTTP 401. Posteriormente se habilitó el acceso con autorización y se [verificó el par MOT](SoccerTrack.md). Con acceso aprobado en la ficha de Hugging Face y un token personal de lectura en la máquina local:

```sh
python -m pip install -U huggingface_hub
hf auth login
python scripts/soccertrack.py --sample
ffprobe -v error -select_streams v:0 -show_streams data/soccertrack-v1.2/mot/clips/117092.mp4
```

El script usa la revisión fija y valida tamaño. El comando ffprobe requiere FFmpeg. Verificar además decodificación, cuadro inicial/final, base de índices, dimensiones y correspondencia entre cajas y clip. Para la etapa de geometría, traer solo el primer tiempo y la calibración.

```sh
hf download atomscott/soccertrack-v2 --repo-type dataset --revision 325bd4c57ee8e135ab652f3921d274526ada496b --include "videos/117092/*1st*" "gsr/117092/*1st*" "raw/117092/*keypoints*" "raw/117092/*intrinsics*" "raw/117092/*map*.npy" --local-dir data/soccertrack-v1.2
```

**Pelota.** Las 21.428 acciones BAS tienen 12 clases. El directorio ball contiene interpolación lineal entre eventos, con recorte espacial en 132831 y 132877. Prohibir su uso como verdad de posición, velocidad, vuelo o altura y como entrada para predecir los eventos que la originaron. Anotar centros visibles en píxeles y reservar triangulación independiente para Z.

**Atribución prevista** · SoccerTrack v2, AtomScott y colaboradores, [fuente](https://atomscott.github.io/SoccerTrack-v2/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Inventario derivado con selección de rutas y particiones. Al publicar resultados añadir referencia actual del artículo, versión y cambios. Revisar por separado derechos de imagen y condiciones de acceso.

## Control ejecutado con Metrica

[Resultado](metrica.json) para Game 1, Home y Away. 145.006 instantes emparejados por período, frame y segundo. Sin saltos de índice. Faltan ambas mediciones de pelota en 56.755 instantes (39,14 %). No atribuir la ausencia a fallos de visión sin conocer el estado de juego. De 3.190.138 pares XY finitos de jugadores, 30.437 quedan fuera del rectángulo nominal. Conservarlos con bandera para revisar salidas y márgenes. No truncar al borde. La coincidencia de ambas copias de pelota solo acredita consistencia del archivo.
