# Reproducir M2.5

[Resultados y decisiones](M25.md) · [Dependencias anteriores](M23-protocolo.md) · [Editor](M24.md)

Desde la raíz con los cachés de M2.3, los pesos y archivos locales asociados a 117092. Usar un destino nuevo para las predicciones. Node 24, FFmpeg, Python con las dependencias de M2.3 y TrackEval 1.3.0. Las integraciones de UI requieren Playwright y Chromium con H.264. No versionar videos, etiquetas, historiales, datos personales ni derivaciones por caja.

```bash
set -e
export OPENBLAS_NUM_THREADS=1
base=runs/m23-double/automatico.jsonl
# Generar solo si no existe
test -f "$base" || python -m scripts.m23_run runs double --policy balanced --export "$base"
python -m scripts.m25_prepare runs runs/m25
python -m scripts.m25_eval runs runs/m25 data/117092.txt docs/m25-results.json
python -m scripts.m25_ranges runs runs/m25 data/117092.txt docs/m25-ranges.json
python -m scripts.m25_clock data/117092.mp4 "$base" docs/m25-clock.json
# Si el proxy no existe añadir --original data/117092.mp4
python -m scripts.m24_build "$base" runs/editor24.mp4 runs/M25_Revision.html --guided
python - <<'PY'
import json
from pathlib import Path
r=json.load(open('docs/m25-ranges.json'))['m23_gap']
Path('runs/M25_Informe.html').write_text(Path('templates/m25_report.html').read_text().replace('__DATA__',json.dumps(r)))
PY
python -m unittest discover -s tests
node --test tests/m24.test.js
python -m tests.m25_replay "$base" data/117092.txt
python tests/m25_browser.py runs/M25_Revision.html --chromium /ruta/al/chromium
```

El primer comando de preparación genera los 32 planes sin recibir las anotaciones. Las pruebas de desarrollo informaron la elección de configuraciones y del orden del editor. El segundo proceso comprueba la huella de la base, los planes, la propuesta, la cola de consultas y la referencia. También verifica las métricas globales con TrackEval para la base, strong40, sticky40 y strong. El tercero compara dos bases por cuatro particiones. Repite TrackEval en cinco presupuestos para la política elegida. Las semillas ensayan órdenes alternativos, no constituyen 10 partidos. El ensayo de replay crea respuestas ficticias en un directorio temporal y verifica la exportación del historial completo. Las pruebas de interfaz comprueban dos anchos de ventana y archivos JSON de prueba. No son sesiones de operadores.

## Procesar más adelante una revisión aportada

En una sesión independiente y solo cuando el operador entregue el JSON, guardar una copia en runs/revision.json y elegir la condición correcta entre initial, guided o free. Se requiere el JSON de historial producido por el editor sobre la base original. No usar el archivo del candidato experimental. La clave de identidad al puntuar es la ficha asignada o el track automático si está vacía. Así se mide el aporte de asignar identidades y se conservan los IDs automáticos para zonas sin confirmar. Un corte sin asignación posterior no cambia por sí solo esta métrica. La posición se mantiene intacta.

```bash
python -m scripts.m25_session runs/m23-double/automatico.jsonl data/117092.txt runs/revision.json runs/medicion.json --kind guided
```

El informe omite nombres. Si hay una correspondencia independiente y verificada entre fichas y referencia, pasar --mapping con un JSON que asocie claves internas en formato texto con enteros únicos de 1 a 22. Sin ella la precisión nominal queda nula. Los valores de tiempo del editor son estimaciones. Registrar por separado la duración completa, incluidas pausas de búsqueda y calibración.

## Control de aceptación futuro

scripts/m25_gate.py recibe validation o blind y la ruta a un JSON con una lista de registros por partido. Cada uno incluye id de reserva como texto, match como clave independiente del partido, version del sistema congelado, full_match, independent y human como booleanos, precision, recall, idf1 y valid_xy en escala de 0 a 1, median_m, p95_m y total_seconds. Exige el conjunto completo, versiones consistentes y partidos distintos dentro de cada grupo. Reporta fallas por partido, media y peor valor. Los indicadores XY requieren referencia física y los tiempos deben incluir todo el trabajo humano. La independencia entre grupos y la autenticidad de las mediciones se comprueban fuera de la herramienta. Las pruebas unitarias usan ejemplos fabricados para comprobar rechazo y aceptación del formato.

Los permisos y la procedencia de datos se mantienen según [M0](fuentes.md). Fuente visual [SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2), AtomScott y colaboradores, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Recorte, brillo, escala y anotaciones derivados.
