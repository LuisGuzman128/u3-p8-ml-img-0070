# UIII Act 8: Aprendizaje No Supervisado ML — Segmentación y Recomendación con K-Means
- **Alumno:** Axel Guzman
- **Número de Control:** 0070
- **Número de Lista:** 26 (Ejercicio No. 26: Clasificación de futbolistas por estadísticas de partido)

---

## 1. Estructura de Carpetas y Archivos
```text
u3-p8-ml-img-0070/
├── datos/
│   └── estadisticas_futbol-0070.csv
├── resultados-0070/
│   └── 01_clusters_futbolistas_0070.png
├── recomendador-0070.py
├── requirements.txt
└── leeme-0070.md
```

---

## 2. Desarrollo Numerado Paso a Paso

1. **Configuración del entorno e importación de librerías:**
   Se utilizaron `pandas` y `numpy` para la gestión del dataset, `StandardScaler` y `KMeans` de `scikit-learn` para el preprocesamiento y clustering no supervisado, y `matplotlib` / `seaborn` para visualizar los clústeres.
2. **Creación del dataset del Ejercicio #26 (18 registros):**
   Se partió de los 12 futbolistas del ejercicio #26 (`Goles_Temporada`, `Entradas_Defensivas`, `Posicion`) y se agregaron 6 jugadores adicionales cumpliendo el reto de evaluación, exportando la tabla automáticamente a `datos/estadisticas_futbol-0070.csv`.
3. **Preprocesamiento y escalado (`StandardScaler`):**
   Dado que las entradas defensivas alcanzan valores de hasta 75 mientras que los goles llegan a 25, se estandarizaron ambas variables numéricas a media $\mu = 0$ y desviación estándar $\sigma = 1$ para evitar sesgos en el cálculo de distancias euclidianas de K-Means.
4. **Entrenamiento del modelo (`KMeans` con `n_clusters=4`):**
   Se entrenó el modelo mediante `modelo_kmeans.fit_predict(X_escalado)` para descubrir automáticamente 4 perfiles tácticos sin utilizar la columna de etiqueta previa.
5. **Motor de recomendación táctica y evaluación en tiempo real:**
   Se asignó un plan de entrenamiento especializado a cada clúster descubierto y se implementó la función `recomendar_nuevo_jugador(goles, entradas)` evaluando un nuevo futbolista con **19 goles y 10 entradas defensivas**.
6. **Visualización de los clústeres:**
   Se generó el gráfico de dispersión (`01_clusters_futbolistas_0070.png`) diferenciando cada segmento por color junto con el nuevo jugador evaluado.

---

## 3. Resultados Obtenidos en Consola
```text
=== 1. DATOS ORIGINALES DE FUTBOLISTAS (PRIMEROS 6 REGISTROS) ===
  Jugador_ID  Goles_Temporada  Entradas_Defensivas         Posicion
0    JUG-001               22                    5        Delantero
1    JUG-002               25                    8          Extremo
2    JUG-003               20                    6        Delantero
3    JUG-004               24                    7         Goleador
4    JUG-005                1                   65  Defensa Central
5    JUG-006                2                   72          Lateral

=== 2. FUTBOLISTAS AGRUPADOS POR EL MODELO K-MEANS ===
   Jugador_ID  Goles_Temporada  Entradas_Defensivas         Posicion  Segmento
0     JUG-001               22                    5        Delantero         2
1     JUG-002               25                    8          Extremo         2
2     JUG-003               20                    6        Delantero         2
3     JUG-004               24                    7         Goleador         2
4     JUG-005                1                   65  Defensa Central         0
5     JUG-006                2                   72          Lateral         0
6     JUG-007                0                   68       Contencion         0
7     JUG-008                1                   75  Defensa Central         0
8     JUG-009                8                   32    Mediocampista         3
9     JUG-010               10                   35          Volante         3
10    JUG-011                7                   30         Interior         3
11    JUG-012                9                   38    Mediocampista         3
12    JUG-013               16                   28       Mediapunta         1
13    JUG-014               18                   31         Enganche         1
14    JUG-015               15                   25          Falso 9         1
15    JUG-016               17                   29       Mediapunta         1
16    JUG-017               23                    9         Goleador         2
17    JUG-018                3                   70  Defensa Central         0

=== 3. SISTEMA DE RECOMENDACION TACTICA ACTIVO ===
JUG-001 (Delantero) -> Grupo 2: Plan de Distribucion, Vision y Transicion Box-to-Box (Perfil Mediocampista)
JUG-002 (Extremo) -> Grupo 2: Plan de Distribucion, Vision y Transicion Box-to-Box (Perfil Mediocampista)
JUG-003 (Delantero) -> Grupo 2: Plan de Distribucion, Vision y Transicion Box-to-Box (Perfil Mediocampista)
JUG-004 (Goleador) -> Grupo 2: Plan de Distribucion, Vision y Transicion Box-to-Box (Perfil Mediocampista)
JUG-005 (Defensa Central) -> Grupo 0: Plan de Finalizacion y Definicion en Area (Perfil Goleador Neto)
JUG-006 (Lateral) -> Grupo 0: Plan de Finalizacion y Definicion en Area (Perfil Goleador Neto)
JUG-007 (Contencion) -> Grupo 0: Plan de Finalizacion y Definicion en Area (Perfil Goleador Neto)
JUG-008 (Defensa Central) -> Grupo 0: Plan de Finalizacion y Definicion en Area (Perfil Goleador Neto)
JUG-009 (Mediocampista) -> Grupo 3: Plan Mixto de Presion Alta y Llegada de Segunda Linea (Perfil Mediapunta / Enganche)
JUG-010 (Volante) -> Grupo 3: Plan Mixto de Presion Alta y Llegada de Segunda Linea (Perfil Mediapunta / Enganche)
JUG-011 (Interior) -> Grupo 3: Plan Mixto de Presion Alta y Llegada de Segunda Linea (Perfil Mediapunta / Enganche)
JUG-012 (Mediocampista) -> Grupo 3: Plan Mixto de Presion Alta y Llegada de Segunda Linea (Perfil Mediapunta / Enganche)
JUG-013 (Mediapunta) -> Grupo 1: Plan de Cobertura, Marcaje y Juego Aereo (Perfil Defensivo)
JUG-014 (Enganche) -> Grupo 1: Plan de Cobertura, Marcaje y Juego Aereo (Perfil Defensivo)
JUG-015 (Falso 9) -> Grupo 1: Plan de Cobertura, Marcaje y Juego Aereo (Perfil Defensivo)
JUG-016 (Mediapunta) -> Grupo 1: Plan de Cobertura, Marcaje y Juego Aereo (Perfil Defensivo)
JUG-017 (Goleador) -> Grupo 2: Plan de Distribucion, Vision y Transicion Box-to-Box (Perfil Mediocampista)
JUG-018 (Defensa Central) -> Grupo 0: Plan de Finalizacion y Definicion en Area (Perfil Goleador Neto)

=== 4. PRUEBA CON NUEVO JUGADOR EN TIEMPO REAL ===
Nuevo Jugador (Goles=19, Entradas=10) -> Grupo 2: Plan de Distribucion, Vision y Transicion Box-to-Box (Perfil Mediocampista)

Grafica guardada correctamente en: resultados-0070\01_clusters_futbolistas_0070.png
```

---

## 4. Visualización Gráfica de Clústeres (K-Means)
![Segmentación de Futbolistas](./resultados-0070/01_clusters_futbolistas_0070.png)