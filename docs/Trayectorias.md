# Principio de diseño · Trayectorias de jugadores y pelota

La unidad de análisis es la jugada. Si dos objetos parecen pelotas, el sistema debe poder comparar de dónde vienen, cómo se mueven, qué jugadores podrían alcanzarlos y qué ocurre después. La idea de Theo de incorporar la reacción colectiva y las interacciones pasa a ser una línea permanente del proyecto. El primer experimento figura en [BallContext](https://github.com/theogg17/fb-travking/blob/main/docs/BallContext.md). La implementación de inferencia de trayectorias multiagente (*multi-agent trajectory inference*) comienza en [M3.8](M38.md).

## Responsabilidades

| Capa | Aporte | Límite |
|---|---|---|
| M1 | Referencia geométrica del campo | La homografía solo describe un plano. |
| M2 | Pies, desplazamientos y roles cuando están disponibles | El estado de la pelota no reasigna identidades. |
| M3.5–3.6 | Candidatos visuales y continuidad temporal | Las marcas pueden confundirse con zapatillas y reflejos. |
| M3.7 | Búsqueda aérea fuera del terreno visible y contexto direccional | La altura en píxeles depende también de la perspectiva. |
| M3.8 | Hipótesis de pelota libre, portador local, contacto y recuperación de huecos | Los agentes son personas estimadas. Las identidades y eventos requieren validación propia. |
| M3.9 | Revisión desde ambos extremos, cambios trazables y abstención | [Validación de desarrollo](M39.md) en cinco clips conocidos. |
| M3.10 | [Evaluación con referencias congeladas](M310.md) en tres partidos nuevos | Muestra exploratoria. Sin ausencias certificadas ni validación humana independiente. |

## Reglas de integración

1. Conservar varias trayectorias posibles hasta comparar su evidencia. La proximidad a un jugador ayuda durante una conducción y perjudica si el detector se pega al botín. Una pelota puede adelantarse al bloque, viajar contra la dirección de carrera o quedar quieta.
2. Permitir contacto, rebote o cambio de rumbo sin imponer una velocidad constante durante toda la jugada. Un giro cerca de un cuerpo permite priorizar la revisión. No alcanza para identificar autor o tipo de acción.
3. Buscar vuelos también sobre la tribuna y por encima de los jugadores. Separar la última observación, el hueco interior de una curva, la salida de imagen y una nueva aparición. Conservar el vacío si no existe evidencia suficiente para unirlas. No confundir fila alta con vuelo.
4. Distinguir siempre medición visual, estimación y ausencia. Nunca alimentar una estimación de vuelta como etiqueta visual. Un gráfico debe distinguir ambos orígenes. No convertir un punto bloqueado a metros ni usarlo para distancias o posesión. Un punto pendiente de verificación tampoco está habilitado automáticamente.
5. Cada versión debe guardar controles con y sin jugadores, jugadores desfasados, contribución del detector, errores incorporados, cobertura y casos perdidos. Una mejora en cuadros adyacentes de una jugada requiere replicación entre partidos.
6. Mantener M2 en pausa hasta la revisión de calidad. Al retomarla, revisar los cruces 09/15, la frecuencia de detección, la identidad tras oclusiones y el rol de árbitros antes de adjudicar posesión individual.

## Ejemplos permanentes para regresión

| Clip y cuadros | Riesgo que debe detectar la prueba |
|---|---|
| 117093, 55–76 | Despeje hasta 19 px del borde. No extrapolar fuera del video. |
| 117092, 1793–1856 | Luces de fondo durante un vuelo nocturno. |
| 132877, 1945–1955 | Pase rápido. Una velocidad grande y estable es compatible con una pelota. |
| 117092, 4921–4923 | El movimiento sincronizado cambia la selección de un candidato junto al jugador. |
| 128057, 5845–5855 | Cruce con botín. Separar evidencia recuperada e interpolación. |
| 118577, 15–18 | Cabezazo visible al final de un vuelo. Revisar el cambio de dirección sin asignar un dorsal. |
| 118577, 556–559 | La marca heredada sigue al jugador y salta a otra región. Revisar también la trayectoria anterior. |
| 117092, 663–671 y 1919–1934 | Mantener las sustituciones visuales sin trasladar el salto a otro cuadro. |
| 117093, 5938–5949 | Evitar la asociación prolongada con un botín blanco. |
| 132877, 2588–2597 | Preservar la conducción aunque coincida con la silueta. |
| 118578, 145–155 | Separar botín del árbitro y pelota. No premiar una retirada como recuperación. |
| 128058, 4918–4959 | Enlazar el arco incluso con velocidad aparente baja en la cima. Controlar falsos vuelos sobre luces. |
| 132831, 5845–5890 | Registrar la oclusión y medir el retorno en el formato con bandas. |

## M3.11 · Seguimiento en imagen

[El enlace de hipótesis](M311.md) recupera el vuelo de 128058 sin proyectar la pelota aérea al césped. Conservar como regresiones el córner quieto 128058 (2545–2555), la oclusión de 132831 y el posible seguimiento de un pie en 118577 (4870). Comparar con M3.9 antes de modificar el contexto colectivo.

## M3.12 · Resultado externo

[La prueba sobre SoccerTrack](M312.md) encontró 173 aciertos en 4.500 cajas. Ninguna de las 2.837 cajas menores de seis píxeles tuvo acierto. Conservar los ejemplos de camisetas y fondo del informe como regresiones.

## M3.13 · Detección a escala nativa y selección temporal

[Informe y ejecución](M313.md). El control mejora la cobertura de pelota pequeña. Persisten trayectorias de botines en 990 y 1590 s y omisiones en pelota casi inmóvil. Conservar las estimaciones separadas de la salida visual.

## M3.13.6 a M3.13.8 · Revisión conjunta

[Verificación y búsqueda local](M3138.md). Mantener como regresiones los botines en 990 y 1590 s, la pelota casi inmóvil en 1110 s y la racha final de 1290 s. El control temporal se hizo sin M3.11.

## M3.13.9 · Lectura de reinicios

[Comparación de ocho variantes](M3139.md). Mantener como regresión el córner que atraviesa los clips de 1110 y 1140 s, el falso candidato junto al arco de 1410 s y la salida de 210 s. Los patrones de juego priorizan evidencia visual. Separar siempre observación, estimación e hipótesis táctica. La aproximación del componente más cercano queda desactivada.

## M3.14 · Validación entre cámaras

Validar la revisión de marcas heredadas entre cámaras antes de ampliar el aprendizaje. Medir aciertos retirados y conservar la trazabilidad de cada sustitución. En videos nuevos, anotar ventanas completas antes de inferir, reservar instalaciones distintas, registrar ausencias, vuelos, reapariciones y contactos. Medir falsa alarma por minuto, tiempo de recuperación, error condicionado por duración del hueco y rendimiento por jugada. Evaluar por separado la contribución de cada equipo y el desfase de reacción. Un modelo aprendido de interacciones requiere suficientes partidos sincronizados, con separación por encuentro y sin usar etiquetas del partido evaluado para entrenamiento. La altura métrica queda condicionada a calibración y referencias 3D independientes.

### Resultado de M3.14

[Auditoría de transferencia](M314.md). En otra geometría, el refinamiento puede amplificar trayectorias falsas. Mantener separadas las salidas visuales, estimaciones y propuestas en revisión. Consultar el [historial de exposición](m314-history.csv) antes de reservar partidos. Para M3.15 priorizar clasificación y asociación de candidatos y probar la recuperación local con controles de deriva. No habilitar posesión automática hasta validar con partidos inéditos.

### Resultado de M3.15

[Transferencia por cámara](M315.md). Conservar como regresiones el vuelo en 118576 desde el cuadro fuente 2557, el tramo junto al jugador desde 2682 y la pelota casi quieta de 128057 desde 2432. En 118577 la ayuda contextual aparece en los cuadros 1060–1067. El dron a los 480 s incluye un distractor junto al banco. La geometría orienta una revisión, sin invalidar automáticamente vuelos o salidas. Mantener separados el candidato, la observación visual y la inferencia.

### Resultado de M3.16

[Prueba de recuperación visual](M316.md). Conservar como regresiones los vuelos de 118576, la pelota lenta de 128057 y las preparaciones de córner de ambos partidos. El cuadro 2862 de 118577 ilustra una confusión con una camiseta. Revisar la pelota unida a la línea, la ausencia de movimiento inicial y la trayectoria del torso antes de estimar posesión. No confundir una parábola en imagen con altura física.
