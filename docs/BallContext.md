# Pelota y movimiento colectivo · evaluación previa a M3.7

26 de diciembre de 2026 · [Resultados completos](ball-context.json) · [M3.6](M36.md)

**Decisión.** Ensayar la dirección de las carreras como señal secundaria al comparar candidatos. Mantener M3.5 como base. Todavía no atribuir posesión, contactos ni posiciones observadas en oclusión. Hay indicios de ayuda breve durante una conducción. El movimiento global del bloque no mejoró los recuentos frente a usar solo su centro.

## Competencia entre candidatos

Único partido disponible con M2 y geometría sincronizados en este entorno, SoccerTrack v2 117092. Se leen las cajas automáticas M2.2 congeladas y las mismas propuestas que M3.5. La base ya penaliza algunos candidatos situados en personas o botines. Las variantes miden el efecto adicional del contexto. Se verificó igualdad exacta de la salida base con M3.5 en los 6.000 cuadros. Se evalúan las 488 referencias visibles aproximadas de 36 ventanas de desarrollo. Un acierto permite un diámetro de error. Ninguna referencia interviene en la elección de candidato.

| Señal adicional | Aciertos | Errores | Sin propuesta | F1 |
|---|---:|---:|---:|---:|
| Ninguna |287|21|180|0,7211|
| Proximidad al jugador más cercano |301|43|144|0,7236|
| Concentración de jugadores |288|21|179|0,7227|
| Dirección de carreras hacia el candidato |289|20|179|0,7252|
| Dirección con jugadores desplazados 30 s |287|21|180|0,7211|
| Centro del grupo, quieto o extrapolado |288|21|179|0,7227|
| Mezcla de las cuatro señales |289|21|178|0,7243|

Los pies se aproximan por la base de la caja. Se excluyen roles desconocidos y posibles árbitros. Se proyectan pies y candidatos sobre el plano nominal M1 con la calibración fija. No hay corrección por altura ni reajuste de cámara por cuadro. En 12 cuadros (0,48 s) se estima desplazamiento de cada ID local. Se ignoran desplazamientos de más de seis unidades nominales y se neutraliza el contexto con menos de diez detecciones válidas. M2 incluye flujo bidireccional y puede duplicar o perder jugadores. No se exige un once por equipo.

El apoyo direccional pondera la proyección del desplazamiento de cada jugador hacia cada candidato con mayor peso para jugadores próximos. La señal de bloque proyecta el centro del grupo dos intervalos hacia adelante. Cada variante suma 16 veces su señal centrada entre candidatos al puntaje de trayectorias de M3.4 antes de decodificar y aplicar recuperación local. Las escalas son heurísticas y sus amplitudes efectivas difieren. El control usa un corrimiento circular de 750 cuadros. No constituye una prueba estadística. forced_hits en el JSON fuerza el máximo antes de decodificar, sin abstenciones. No es el resultado operativo.

En el cuadro 662 (26,48 s), la base marca (2182,579) y la variante direccional marca (2325,578), coincidente con la referencia. Recupera también los cuadros 3971 y 4920 y pierde el 4668. El efecto neto depende de pocas jugadas. No se midió el caso de los botines de 128057 porque falta su mapa de jugadores sincronizado.

## Ocultación simulada

Se parte de cuatro centros de referencia consecutivos y se ocultan las siguientes posiciones de la pelota hasta el objetivo. Se usa el desplazamiento en píxeles del jugador elegido al inicio, exigiendo cercanía de hasta 0,6 alturas de caja y continuidad del ID en los extremos y tres cuadros antes. La regla híbrida sigue al jugador si el cambio del vector pie-pelota en los tres cuadros iniciales es menor a 0,18 alturas. Si no, extrapola velocidad constante. El desplazamiento del jugador se observa hasta el instante objetivo. No es pronóstico del futuro ni evaluación de oclusiones reales.

| Salto | Casos | Última posición | Velocidad constante | Seguir al jugador | Regla híbrida |
|---|---:|---:|---:|---:|---:|
| 5 cuadros |125|48|105|103|108|
| 10 cuadros |65|10|35|31|31|

Los casos se solapan y cambian entre horizontes. El inicio conocido, la interpolación de referencias y el requisito de continuidad favorecen movimientos regulares. Incluso a cinco cuadros la mediana de error de la híbrida fue 0,51 diámetros frente a 0,36 de la extrapolación. No adoptar una regla rígida de 0,2 s.

## Propuesta

Usar hipótesis paralelas de pelota libre, conducción, posible toque o rebote y pérdida de visibilidad. Un toque requiere evidencia de proximidad y cambio de velocidad compatible antes y después. La conducción requiere continuidad relativa y evidencia visual que permita descartar el botín. Ante un pase al espacio, el movimiento de la pelota puede anticipar al bloque. Mantener observaciones e inferencias separadas con incertidumbre creciente. Probar por jugada y cámara con referencias independientes, anotando también falsas alarmas y ausencias. Comparar contra detector solo y detector con movimiento propio antes de aprender una fusión más compleja.

Antecedente de investigación sobre inferencia de posesión y trayectoria a partir de los jugadores, [Kim et al. (2023)](https://arxiv.org/abs/2306.08206). El ensayo local es heurístico y no reproduce su modelo.

## Reproducción

Desde la raíz con insumos de M3.5, registros M2.2 y caché de M3. El experimento solo escribe en runs/context y no sustituye trayectorias.

~~~sh
OPENBLAS_NUM_THREADS=1 python -m scripts.ball_context
python -m scripts.ball_context_eval > runs/context/results.json
cmp docs/ball-context.json runs/context/results.json
python -m unittest discover -s tests
~~~
