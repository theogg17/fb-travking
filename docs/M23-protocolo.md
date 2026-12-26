# M2.3 · Protocolo y reproducción

26/12/2026 · [Resultados](M23.md) · [Base M2.2](M22.md) · [Plan](M2.md)

## Preguntas separadas

1. Con las mismas cajas e instantes, ¿qué mejora al volver a unir IDs? Dentro de cada frecuencia la salida base se congela antes de proponer uniones. No se modifica, agrega ni descarta ninguna detección.
2. Si se gasta más en el detector, ¿conviene elegir los instantes por riesgo? Se comparan tres relojes fijos y dos presupuestos intermedios con un control periódico de igual costo en llamadas. La muestra es el mismo clip de desarrollo 117092, 6000 cuadros, 25 fps. Una llamada equivale a analizar los nueve recortes del cuadro con el perfil actual. El conteo de llamadas no incluye flujo, extracción de descriptores, lectura, evaluación ni revisión humana.

## Relojes

- half usa 120 anclas cada 50 cuadros. one usa 240 cada 25 cuadros. double agrega una observación 12 cuadros después de cada ancla de one y alterna pasos de 12 y 13. El perfil de M1 y los pesos quedan congelados. Se reutilizan los primeros 30 puntos medios de M2.2 y se infieren los otros 210 para el experimento completo.
- adaptive60 y adaptive120 eligen 60 y 120 segundos a reforzar con el flujo inicial de one. La puntuación suma proximidad entre pares ponderada por su desplazamiento, 0,75 por caja que pierde apoyo y 0,12 por unidad de movimiento normalizado con tope de tres alturas. Se ordena de mayor a menor y se desempata por tiempo. Es un método offline, no requiere las detecciones de los puntos medios para decidir. uniform60 y uniform120 agregan el mismo número de muestras cada cuatro y dos segundos, respectivamente. El origen fijo es el primer segundo. No se probaron todos los desfases.
- Las ramas se comparan con las mismas reglas de asociación guard y revisión de M2.2. La revisión previa mira un número de anclas, por lo que cambia su alcance temporal al cambiar la frecuencia. La comparación mide el efecto sobre el sistema completo. La salida one debe coincidir byte a byte con el archivo de predicciones congelado en M2.2. La variante half de M2.2 usaba guard sin revisión. Aquí se aplica la revisión a todas las frecuencias.

## Uniones y abstención

Cada track_id de entrada se considera indivisible, incluso si ya tiene ausencias internas. Se guarda el primer y último cuadro emitido, incluyendo flujo, y el primer y último instante realmente observado. La regla de simultaneidad usa el intervalo emitido completo. Aunque haya huecos en el medio, no se permite insertar otra identidad dentro.

En cada extremo se toman hasta siete anclas en cuatro segundos. Se da prioridad a parches limpios, se estima la mediana del color, el promedio normalizado del descriptor y la velocidad mediana en los dos segundos cercanos. El costo combina error de extrapolación en ambos sentidos, distancia normalizada por altura y tiempo, diferencia de escala, color, distancia coseno, duración sin caja e incertidumbre. Es una función de costo experimental, no una probabilidad. Ante una camiseta desconocida o sin parches fiables, se limita la separación a dos segundos. Se excluyen equipos incompatibles, saltos imposibles según los umbrales del clip y cadenas que conecten roles incompatibles a través de IDs sin clasificar.

| Variante | Hueco máximo | Costo máximo | Ventaja mínima frente a la alternativa |
|---|---:|---:|---:|
| strict | 50 cuadros | 0,49 | 0,12 |
| balanced | 125 cuadros | 0,66 | 0,075 |
| wide | 200 cuadros | 0,84 | 0,035 |

La asignación húngara incluye la opción de abstención. Solo admite un sucesor y un predecesor por tramo. Tras asignar, se comprueba la ventaja respecto a alternativas de ambos extremos y se descartan conflictos. El filtro posterior puede dejar huecos. No se afirma optimalidad global de esa segunda fase. Se conserva el primer ID como raíz y el anterior en segment_id. entity_id sigue nulo. Ningún hueco se rellena. Esta etapa no puede reparar un cambio interno dentro de un tramo sin partirlo.

## Auditoría y decisión

Cada corrida produce un archivo base y un manifiesto con la selección temporal, las revisiones y los enlaces. La referencia MOT se abre en un proceso posterior. IDF1 usa la asignación global de 22 jugadores con IoU ≥ 0,50. Se contrasta con TrackEval junto a HOTA, AssA y CLEAR. La cobertura se obtiene de TP sobre 132000. Las cifras de cajas sin pareja incluyen posibles árbitros.

Para cada enlace se examinan hasta 15 cuadros al final y al comienzo del tramo con emparejamiento local uno a uno. Se exige un mínimo de cinco correspondencias por extremo y una identidad dominante en al menos el 80 % de ellas. Se repite con 40 cuadros para detectar sensibilidad a pérdidas en el extremo. same indica coincidencia, wrong contradicción y unverified evidencia insuficiente. El CSV incluye todas las propuestas, sus tiempos de fin e inicio, IDs de referencia cuando hay consenso, costo y margen. El hueco es start menos end menos uno. El diagnóstico se refiere a los extremos, no garantiza que el interior de un tramo sea puro. El archivo JSON conserva también continuidad y cruces.

Como criterio piloto definido durante el desarrollo, se admite una política de unión si hay diez o más enlaces evaluables con contexto, se evalúa al menos el 70 % de las propuestas, coincide al menos el 90 % de las evaluables con contexto, las contradicciones inmediatas no superan el 10 % de todas las propuestas, sube IDF1 y no aumentan los cambios de ID respecto de la base de esa frecuencia. Las bases sin enlaces siempre compiten. Entre propuestas admisibles a un punto de IDF1 o menos de la mejor se elige la de menos anclas, luego mayor IDF1 y menos cambios. Se informa además el máximo experimental sin ese filtro. Estas reglas se eligieron tras inspeccionar el piloto a 1 Hz. No son una validación externa ni una promesa para partidos nuevos.

## Ejecución

Desde la raíz, usar los datos y el entorno de [M2.2](M22.md), con runs/keys, runs/extra, runs/main.npz, runs/extra.npz, runs/half.jsonl y runs/flow.jsonl. Para el visor se necesita el proxy runs/overview.mp4 del [protocolo M2.1](M21-protocolo.md). Los pesos, el video y las anotaciones se mantienen fuera de Git. Usar destinos nuevos.

```bash
set -e
export OPENBLAS_NUM_THREADS=1
python -m scripts.m23_cache runs data/117092.mp4 data/rf-detr-medium.pth
for rate in half one adaptive60 uniform60 adaptive120 uniform120 double; do
  python -m scripts.m23_run runs "$rate"
  python -m scripts.m23_score runs data/117092.txt "$rate" --verify base strict balanced wide
done
python -m scripts.m23_report runs docs
python -m unittest discover -s tests
```

Para ensayar solo adaptive60, se puede generar la lista antes de inferir y pasarla al caché. El comparador completo requiere todas las frecuencias. El caché se organiza por segundo con escritura atómica. Las carpetas ya presentes se omiten y se comprueban al leerlas. Para repartir el trabajo se puede usar --first 30 --step 2 y --first 31 --step 2 en procesos distintos, después de ejecutar --last 30.

```bash
python -m scripts.m23_frequency runs adaptive60 > runs/plan.json
python -m scripts.m23_cache runs data/117092.mp4 data/rf-detr-medium.pth --plan runs/plan.json
```

Ejemplo de revisión para double. Cambiar la frecuencia y política para otras corridas. Descargar decisiones en el visor y conservar el JSON del método activo antes de cerrar la pestaña. El archivo de decisiones contiene rechazos de enlaces, no nombres de personas. La exportación recompone las cadenas después de cada rechazo y no sobrescribe la salida automática.

```bash
python -m scripts.m23_view runs double balanced runs/visor.html
python -m scripts.m23_demo runs data/117092.mp4 double balanced runs/demo.mp4
python -m scripts.m23_run runs double --policy balanced --export runs/automatico.jsonl
python -m scripts.m23_view runs double balanced runs/revisado.jsonl --decision runs/revision-double-balanced.json
```

El visor muestrea a 5 Hz y la evaluación a 25 Hz. El video ilustrativo reproduce a 0,4×, con etiquetas de referencia solo para seleccionar y explicar ejemplos. Fuente visual [SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2), AtomScott y colaboradores, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Recorte, brillo, seguimiento, muestreo y velocidad modificados.
