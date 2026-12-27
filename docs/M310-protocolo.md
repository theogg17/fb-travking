# M3.10 · Protocolo de validación por partido

Congelar M3.9 en 6533571848828b5057dc5e1b9c3157185a6d83c7. Añadir únicamente entradas y geometría. Mantener entrenamiento en 118575 y 118576 según la etapa. Excluir del nuevo ensayo los cinco clips ya estudiados. Nunca usar estas referencias como entrada del estimador. Cualquier cambio posterior que se elija por estos resultados convierte estos clips en desarrollo.

## Datos y geometría

[SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2/tree/78198e40df076d97194a50ff2c228ca94cab337f/mot/clips), Atom Scott et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Identificadores de partido nuevos para este proyecto. La independencia de sede, cámara física y equipos no está garantizada. Los primeros dos muestran la misma inscripción en el campo. Informar por separado.

|Partido|Partición de origen|Imagen original|Cuadros|PTS inicial original|
|---|---|---|---:|---:|
|118578|train|4096 × 1080, noche|6000|0|
|128058|train|4096 × 1080, día|5981|69120|
|132831|test|3840 × 1504, día|5976|88290|

En 132831 conservar el original con sufijo -native. SHA-256 8bd781e69f39161418dc0c4de1ce13bdc6c1fc94685905755a74745707b16c4c. Reducir a 2756 × 1080 con redondeo a tamaño par, añadir 670 píxeles negros por lado, recodificar con FFmpeg. Controlar hash de la copia según profiles/m35.json. PTS de la copia desde 90000. Alinear por índice desde cero, 3600 ticks por cuadro, base 1/90000. Invertir por centros de píxel para volver al original. No recortar posiciones en las bandas al borde del campo.

## Referencias visuales exploratorias

- Grilla determinista previa a la inferencia de cada partido, 20 centros desde 150 hasta 5850 cada 300 cuadros. Once cuadros consecutivos por centro. Archivos m310-NNNNNN.csv. Coordenadas en imagen de trabajo.
- Inspección visual por el asistente con ayuda de máximos de contraste y diferencias entre imágenes a ±5 cuadros, sin salidas del seguimiento. Estimar centro y diámetro en recortes, interpolar linealmente entre tres marcas y revisar la secuencia con correcciones puntuales. La ayuda visual favorece pelotas contrastadas y móviles. Una sola revisión, sin doble anotación humana. Las situaciones son interpretaciones aproximadas. Travel incluye desplazamientos sin destinatario confirmado, restart incluye pelota casi estática.
- Conservar uncertain sin puntuar cuando la identificación no es fiable. Exigir evidencia de salida completa del video para absent. Una oclusión probable queda separada. No interpretar una ventana sin identificación como ausencia.
- Ampliación dirigida, documentada aparte en m310-events.csv durante la extracción inicial antes de evaluar trayectorias. Completar el vuelo de 128058 en 4918–4959 y el duelo de 132831 en 5845–5890 con los cuadros de grilla correspondientes. Ocultación probable en 5857–5861. Estos eventos reutilizan cuadros de grilla y se informan aparte. No sumarlos al total principal.
- Registrar hashes antes de puntuar. Evaluar visuales a distancia euclídea de hasta un diámetro, con sensibilidad a medio diámetro. Separar errores de posición, abstenciones e inferencias. Contar retiradas correctas perdidas desde M3.8, disponibilidad de candidatos, rachas erróneas consecutivas y recuperación hasta el primer acierto posterior visible. Censurar al terminar una ventana sin recuperación. El ritmo es de 40 ms por cuadro.
- Comparar las versiones sobre las mismas marcas. Informar tanto por jugada como por cuadro. Ninguna ventana constituye una muestra independiente por cada cuadro. No extrapolar a 90 minutos ni a cámaras móviles. Si predominan omisiones con candidatos cercanos, investigar selección temporal. Si faltan candidatos, priorizar detección. Exigir validación humana en otros partidos antes de habilitar métricas automáticas de posesión.
