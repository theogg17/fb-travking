# Laboratorio de grabaciones

Cada archivo JSON corresponde a una entrada concreta. [117092.json](117092.json) conserva la selección para el clip nocturno. La huella del video protege contra la reutilización accidental del contorno. El flujo de otra cámara arranca con un perfil nuevo. No se publican videos, credenciales ni etiquetas individuales.

## Nueva entrada

Usar las dependencias y pesos indicados en [M1](../docs/M1.md) y [el ensayo](../docs/Panorama.md). Desde la raíz, con nombres nuevos para las salidas, ejecutar en Bash.

```sh
python -m scripts.new_profile data/otro.mp4 runs/otro.json
python -m scripts.panorama runs/otro.json data/otro.mp4 data/rf-detr-medium.pth runs/otro-base --stop 100 --step 25
python -m scripts.benchmark runs/otro.json runs/otro-base > runs/otro-base.jsonl
```

El perfil inicial usa mosaico 2 × 2, sin filtro de uniforme y con todo el cuadro como campo. En capture registrar iluminación, ubicación, altura en metros, dimensiones y lente si se conocen. Son metadatos para comparar experiencias. No modifican la inferencia por sí solos. El polígono field acepta pares de píxeles [x,y] en orden alrededor de la cancha. Definirlo solo si la vista es fija. Los layouts contienen recortes [izquierda, arriba, derecha, abajo] con extremo final excluido. El sufijo _gamma aplica la potencia que fija gamma antes de inferir. Cambiar recortes o gamma exige regenerar la caché.

## Evaluación con etiquetas propias

Preparar un JSON que asocie cada índice de cuadro, desde cero, a una lista completa de cajas de jugadores en píxeles nativos. Cada caja es [izquierda, arriba, derecha, abajo]. Ejemplo de formato para dos cuadros:

```json
{"0":[[10,20,30,90]],"25":[]}
```

Una lista vacía significa que no hay jugadores visibles. Un índice sin anotar debe quedar fuera de la muestra. Para experimentar, adaptar los intervalos a los cuadros realmente etiquetados. El ejemplo siguiente supone dos segmentos disjuntos anotados cada 25 cuadros. --stop es exclusivo.

```sh
python -m scripts.new_profile data/otro.mp4 runs/ensayo.json --field data/campo.json --labels data/cajas.json
python -m scripts.panorama runs/ensayo.json data/otro.mp4 data/rf-detr-medium.pth runs/ajuste --modes baseline grid3 grid3_gamma grid4 --step 25 --stop 500
python -m scripts.benchmark runs/ensayo.json runs/ajuste --labels data/cajas.json --tune > runs/comparacion.json
python -c "import json,pathlib; p=pathlib.Path('runs/ensayo.json'); c=json.loads(p.read_text()); c['selected']=json.load(open('runs/comparacion.json'))['selected']; p.write_text(json.dumps(c,indent=2))"
python -m scripts.panorama runs/ensayo.json data/otro.mp4 data/rf-detr-medium.pth runs/control --modes baseline grid3 grid3_gamma grid4 --start 500 --step 25 --stop 1000
python -m scripts.benchmark runs/ensayo.json runs/control --labels data/cajas.json > runs/control.json
```

La comparación requiere incluir baseline. El selector prueba cada vista y combinaciones predefinidas de band y adaptive si existen. Los perfiles nuevos no heredan la corrección de línea ni la regla de vestimenta de 117092. Para un estudio entre partidos seguir [la separación de M0](../docs/experimentos.md). En entradas nuevas la separación y la cobertura de etiquetas quedan a cargo del diseño experimental. Reservar canchas enteras para la aceptación final.
