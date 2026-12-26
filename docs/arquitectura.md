# Arquitectura y decisiones M0

El [contrato operativo M1](M1-M2.md) implementa detección y geometría estimada para 117092. La arquitectura restante es una propuesta. Alcance inicial: análisis offline de fútbol 11 con una toma panorámica fija por tiempo. Aceptar cámaras diferentes mediante perfiles y calibración por grabación. Posponer transmisiones con cortes y zoom. El procesamiento offline permite resolver identidades usando fotogramas anteriores y posteriores.

```mermaid
flowchart TD
 A[Video original y ficha de captura] --> B[Ingesta, reloj y calidad]
 B --> C[Calibración por segmento]
 B --> D[Personas y roles]
 B --> E[Pelota en píxeles]
 D --> F[Asociación local y equipo]
 C --> G[Proyección al campo]
 F --> G
 G --> H[Unión de trayectorias e identidad]
 H --> I[Revisión y correcciones versionadas]
 E --> J[Suelo, vuelo u ocultación]
 C --> J
 I --> K[Estado del partido en Parquet]
 J --> K
 K --> L[Video sincronizado, mapa y exportación]
 K --> M[Evaluador aislado]
 N[Etiquetas de referencia] --> M
```

## Ejecución y recuperación

Empezar con CLI Python, FFmpeg/PyAV, OpenCV, PyTorch y Parquet consultado con DuckDB. Un proceso GPU por trabajo. Evitar colas y servidores permanentes hasta medir concurrencia. En piloto multiusuario añadir API FastAPI, PostgreSQL para trabajos y permisos, almacenamiento de objetos privado y visor React. Separar clubes por permisos y rutas. Registrar acceso, vencimiento y borrado de originales y derivados.

- **Ingesta**. Guardar hash SHA-256, resolución, códec, time base, PTS, rotación, fps efectivo, discontinuidades, versión y permisos. Conservar original y usar proxy liviano para UI. El reloj canónico es el tiempo de presentación relativo al primer frame de cada parte. Mantener aparte reloj deportivo y descuentos. No asumir fps constante.
- **Geometría**. Empezar con clics sobre 8–12 intersecciones distribuidas y dimensiones confirmadas. Corregir distorsión antes de estimar la homografía robusta. Reservar puntos para evaluar. Si hay costura de varias lentes, comparar proyección por regiones con una global. Validar continuidad en bordes. Invalidar al detectar desplazamientos de cámara. Proyectar apoyo de pies, conservar caja original. Si falta escala fiable, devolver vista normalizada sin métricas físicas.
- **Visión**. Comparar [RF-DETR Small y Medium](https://roboflow.com/model-licenses/rf-detr) con pesos Apache 2.0 en cuadro completo y recortes solapados. Fusionar duplicados de bordes. Medir calidad en la banda lejana por separado. Revisar [licencia de Ultralytics](https://www.ultralytics.com/license) antes de integrar YOLO en un producto cerrado. Registrar versión y licencia del código, pesos y datos por separado.
- **Identidad**. [ByteTrack](https://github.com/ifzhang/ByteTrack) como referencia y [BoT-SORT](https://github.com/NirAharon/BoT-SORT) con apariencia como alternativa. Comparar con las mismas detecciones guardadas. Clasificar camisetas por muestras de torso confirmadas, separar goleros, árbitro, asistentes y banco. Mantener margen fuera de líneas. Unir fragmentos por tiempo, posición métrica, apariencia y dorsal legible. Permitir desconocido. Los números se repiten entre equipos. En cambios, cerrar el intervalo del saliente y abrir otro. No forzar 22 jugadores tras expulsiones.
- **Interfaz**. El clic asigna un jugador a un tramo. Proponer conflictos por superposición de identidades, saltos o cruces. Permitir separar, unir e intercambiar segmentos, deshacer y recalcular solo derivados. Guardar autor, instante y valores anterior y nuevo. Mantener salida automática congelada.
- **Pelota**. Detector separado a resolución alta, con búsqueda local temporal y barrido global de recuperación. Guardar candidatos en píxeles. Proyectar al piso solo con evidencia de contacto. Durante vuelo dejar XY y Z nulos si no hay modelo validado. Estimar después por segmentos entre contactos con cámara calibrada y ajuste de reproyección. Comparar con dos vistas sincronizadas. Un buen ajuste 2D no garantiza altura correcta.
- **Persistencia**. Procesar bloques iniciales de 60 s con 2 s de solape, resolver duplicados por PTS y conciliar identidades antes de emitir. Clave de caché por hash de entrada, versión de modelo, configuración y calibración relevante. Escritura temporal y renombrado al completar. Reiniciar desde último bloque válido. Conservar detecciones si solo cambia la calibración. Medir errores en fronteras.

## Contrato mínimo v0

| Entidad | Claves y contenido |
|---|---|
| match | match_id seudónimo, venue_id, camera_id, longitud y ancho en m, procedencia y referencia de autorización |
| frame | match_id, period, frame_idx desde cero, pts original, time_base, t_ms relativo, segment_id |
| calibration | segment_id, versión, modelo de lente, transformación y sentido, puntos usados y reservados, error y vigencia |
| detection | frame, detection_id, rol, caja xywh en píxeles desde arriba a izquierda, apoyo o centro uv, score y modelo |
| track | frame, track_id local, entity_id persistente nullable, team_id, role, x_m, y_m, z_m nullable, estado, source, run_id |
| roster | equipo, entity_id, dorsal, intervalo de participación y causa de salida |
| edit | revisión, segmento, intervalo, operación, antes, después, autor seudónimo |
| run | hashes de entradas, versión de código, pesos, configuración, hardware, tiempos, costo y reporte |

Origen métrico en el centro, X positivo a derecha y Y hacia la banda cercana según la vista canónica inicial. Z vertical desde el césped. Mantener ejes al cambiar de lado y derivar por separado una vista orientada al ataque. Metrica usa (x−0,5)·L e (y−0,5)·W. SoccerTrack ya usa metros centrados. Preservar IDs de origen con prefijo de fuente y partido. Nunca equiparar track_id con dorsal.

Separar visibilidad (visible, parcial, oculto, fuera, desconocido), origen (observado, interpolado, extrapolado, faltante) y revisión (automática, corregida). Guardar scores de detección, asociación y geometría separados. El score del detector no mide error en metros. Mantener resolución temporal nativa y generar 10 Hz como vista derivada con máscara de cobertura.

## Límites de operación

90 min a 25 fps aportan 135.000 frames. A 5 fps efectivos de procesamiento se requieren 7,5 h y a 25 fps, 1,5 h. Son escenarios, no mediciones. A 20 Mbit/s se transfieren unos 13,5 GB. Medir decodificación, GPU, disco, subida, reintentos y revisión por separado. Costo por partido = horas GPU × tarifa + GB-mes × tarifa + transferencia + minutos humanos × costo horario / 60. Dividir gasto total de la cohorte por partidos aceptados para incluir rechazos. Ningún precio comercial está validado.
