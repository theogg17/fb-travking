# fb-travking

Reconstrucción de partidos de fútbol 11 en coordenadas métricas a partir de una panorámica fija. Objetivo del piloto: video sincronizado, trayectorias exportables, identidad asistida por clic y una medida explícita de cobertura.

## Trayectorias de jugadores y pelota

[Principio de diseño y casos permanentes de regresión](docs/Trayectorias.md). La evolución del proyecto combina vuelo, continuidad, portador probable y movimiento colectivo. La detección visual y la inferencia se registran por separado.

**M3.16 · Vuelos y pelota lenta** · [Informe y ejecución](docs/M316.md). En desarrollo se recuperaron 22 de 33 cuadros que habían quedado vacíos. En el control ampliado se siguió un vuelo y se perdieron dos preparaciones de córner. Perfil experimental.

**M3.15 · Seguimiento entre cámaras** · [Resultados, límites y ejecución](docs/M315.md). Dron reservado con 1677 aciertos sobre 2249. En tres jugadas panorámicas de control quedaron 33 cuadros sin marca. M4 sigue en pausa.

**M3.14 · Transferencia entre cámaras** · [Informe y reproducción](docs/M314.md). En la grilla panorámica hay candidatos cercanos en 47 de 48 cuadros evaluables, pero se aceptan cuatro aciertos. La generalización sigue abierta.

**M3.13.9 · Pelota detenida y reinicios** · [Evaluación y reproducción](docs/M3139.md). La formación ayuda a priorizar candidatos en una preparación de córner. Se distinguen observaciones e interpolaciones. Tiros libres y saques de arco pendientes de validación por evento.

**M3.13.8 · Verificación, pelota lenta y fusión** · [Informe y comandos](docs/M3138.md). En dos intervalos adicionales de la misma cámara, sin M3.11, la cobertura correcta sube de 54,47 % a 72,73 %. La pelota casi inmóvil sigue pendiente.

**M3.13 · Pelota pequeña a resolución nativa** · [Uso e informe](docs/M313.md) · [Control temporal](docs/m313-control.json). En los tres intervalos reservados la cobertura correcta pasa de 8,89 % a 40,67 % y la precisión entre marcas baja de 83,33 % a 79,91 %. Perfil experimental de revisión asistida.

**M3.12 · Prueba externa** · [Informe](docs/M312.md) · [Protocolo](docs/M312-protocolo.md). M3.9 y M3.11 coinciden en 173 de 4.500 cuadros con la referencia de SoccerTrack. La cobertura de esta cámara es insuficiente. Prioridad de M3.13, pelota pequeña y confusiones con camisetas.

**M3.11 · Enlace de trayectorias y vuelos** · [Informe y reproducción](docs/M311.md) · [Resultados](docs/m311-results.json). En desarrollo se pasa de 108 a 186 aciertos sobre 208 visibles. En cinco clips anteriores se pasa de 490 a 491 sobre 803.

**M3.10 · Validación en tres partidos nuevos** · [Informe y reproducción](docs/M310.md) · [Protocolo](docs/M310-protocolo.md) · [Resultados](docs/m310-results.json). M3.9 conserva 108 aciertos en 208 cuadros visibles y reduce los desvíos de 25 a 14.

**M3.9 · Revisión retrospectiva** · [Implementación y límites](docs/M39.md) · [Resultados](docs/m39-results.json) · [Tramos](docs/m39-intervals.csv) · [Saltos pendientes](docs/m39-jumps.csv). En dos jugadas de 117092 se corrigen 18 posiciones. Se retiran 607 marcas fuera de la referencia visible. Validación externa pendiente.

**M3.8 · Inferencia multiagente** · [Implementación y evaluación](docs/M38.md) · [Resultados](docs/m38-results.json) · [Auditoría](docs/m38-audit.csv). Versión de revisión. Recupera 34 aciertos en 803 cuadros visibles de cinco clips conocidos. Se mantiene la separación entre vuelos y coordenadas sobre el césped.

**M3.7 · Pelota en vuelo y contexto de jugadores** · [Método, casos y reproducción](docs/M37.md) · [Resultados](docs/m37-results.json). Variante experimental para revisión. En 128057 pasa de 16 a 25 aciertos y de 6 a 1 error. Pierde seis aciertos en 132877 y empata en las tres ventanas evaluables del nuevo clip 118577.

**M3.6 · Inicio de trayectorias de pelota** · [Método y reproducción](docs/M36.md) · [Resultados](docs/m36-results.json) · [Diagnóstico](docs/m36-windows.csv). Variante experimental. En 128057 se pasa de 11 a 16 aciertos de 75 visibles, con seis errores nuevos junto a un jugador. M3.5 sigue como base de revisión.

**M3.5 · Recuperación de pelota** · [Método y reproducción](docs/M35.md) · [Resultados](docs/m35-results.json) · [Diagnóstico por ventana](docs/m35-windows.csv). En desarrollo se recuperaron 28 y 34 cuadros adicionales. En 132877 se acertaron 11 de 99 visibles en una única jugada. Uso experimental para revisión.

**M3.4 · Clasificador visual y trayectorias alternativas** · [Protocolo y reproducción](docs/M34.md) · [Resultados](docs/m34-results.json). Entrenamiento visual en 118575. En 117092 los errores bajaron de 100 a 21 sobre 488 cuadros visibles. En la validación de 117093 se localizaron 24 de 108. Uso experimental.

**M3.2 y M3.3 · Seguimiento de pelota** · [Evaluación, decisión y reproducción](docs/M33.md). En 100 cuadros visibles de la última muestra del mismo partido, la variante conservadora acierta 20 frente a 17 de M3.1. Solo para revisión.

**M3 en desarrollo · Pelota** · [Métodos, resultados y reproducción](docs/M3.md) · [Mediciones](docs/m3-results.json). Piloto en píxeles para 117092, con 17 aciertos en 31 referencias exploratorias. Pendiente validar visibilidad, falsos positivos y generalización.

**M2 en pausa para la etapa de calidad** · [Plan de identidad](docs/M2.md) · [M2.1 y resultados](docs/M21.md) · [Cómo reproducir el visor](docs/M21-protocolo.md). Siete políticas en cuatro ventanas densas y cuatro métodos en una pasada experimental de cuatro minutos. [M2.2 · Identidad visual, roles y cruces](docs/M22.md) · [Mediciones](docs/m22-results.json). En cuatro minutos el IDF1 sube de 27,27 a 34,07. La identidad persistente sigue pendiente.

[M2.3 · Reconstrucción de trayectorias](docs/M23.md) · 28 configuraciones evaluadas. Perfil elegido para 117092 con dos detecciones por segundo y unión balanced. IDF1 de 38,78 y 351 cambios de identidad. [Protocolo](docs/M23-protocolo.md) · [Auditoría](docs/m23-audit.csv)

[M2.4 · Editor de identidades](docs/M24.md) · Selección por clic, mapa sincronizado, revisión por cuadro, plantel y exportación reproducible. Pendiente medir intervención humana en partidos completos.

[M2.5 · Diagnóstico y revisión guiada](docs/M25.md) · Desarrollo en 117092. Simulación reproducible y reloj para M3. Aceptación humana y externa pendiente.

**M0 · 25 de diciembre de 2026.** Investigación, arquitectura y pruebas de datos. La captura local sigue pendiente. Ver M1 para los resultados de inferencia.

1. [Fuentes y adquisición](docs/fuentes.md) · decisión, comparación, licencias y descargas.
2. [Arquitectura](docs/arquitectura.md) · componentes, contratos, alternativas y costos.
3. [Experimentos](docs/experimentos.md) · captura, anotación, evaluación ciega y etapas.
4. [Inventario de 100 activos seleccionados](docs/assets.csv) · tamaños en bytes, partidos y particiones.
5. [Auditoría real de Metrica](docs/metrica.json) · conteos y hashes de origen.

## Reproducir M0

Desde la raíz con Python 3.10+ (en Windows se puede usar `py`). Las pruebas unitarias son locales. Los otros dos comandos consultan fuentes externas.

```sh
python -m unittest discover -s tests -v
python scripts/soccertrack.py
python scripts/metrica.py
```

El primero de los scripts regenera `data/soccertrack-v1.2/assets.csv` desde metadatos públicos. El segundo descarga los CSV Home/Away del partido 1 de Metrica si faltan, luego imprime un resumen. Comparar los hashes con el informe antes de interpretar diferencias. Para otra versión, usar un directorio de trabajo limpio. No subir videos, tracks individuales, pesos ni credenciales. Los archivos de trabajo quedan fuera del control de versiones.

**Primer experimento de M1** · MOT de 117092, con el modelo congelado y las cajas de referencia reservadas al evaluador. Es un ensayo de integración en train. La prueba externa será en canchas uruguayas desconocidas.

## M1 · Detección y geometría

**[Entrada lista para M2](docs/M1-M2.md)** · 60 cuadros continuos verificados, corrección panorámica, mapa sincronizado y exportación con controles de integridad. Posiciones normalizadas de uso exploratorio.

**Configuración actual para SoccerTrack 117092** · [Resultados y ejecución](docs/Panorama.md) · [Perfil](profiles/117092.json) · [Laboratorio para otros videos](profiles/README.md). Detector Medium con nueve recortes y revisión separada de posibles árbitros. La comparación usa dos muestras del mismo partido. La validación externa y la calibración métrica panorámica siguen abiertas.

[Resultados, límites y comandos reproducibles](docs/M1.md). Primer ensayo realizado con un clip de cámara móvil, dos tamaños de RF-DETR y dos modos de inferencia. [Segundo ensayo sobre SoccerTrack](docs/SoccerTrack.md) con 528 cajas de referencia en panorámica nocturna. El mapa siguiente corresponde al primer clip. El mapa muestra personas proyectadas en el instante 14 s. Los números son locales a ese cuadro.

![Mapa generado con RF-DETR Small](docs/map.png)
