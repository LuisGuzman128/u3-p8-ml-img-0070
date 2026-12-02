# ===========================================================================
# UIII Act 8: Aprendizaje No Supervisado (K-Means Clustering)
# Ejercicio No 26: Clasificacion de futbolistas por estadisticas de partido
# Alumno: Axel Guzman | NC: 0070 | Numero de Lista: 26
# ===========================================================================
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Paso 1: Crear carpeta 'datos' y dataset del Ejercicio No 26 (12 originales + 6 nuevos del reto = 18 jugadores)
os.makedirs('datos', exist_ok=True)
os.makedirs('resultados-0070', exist_ok=True)

datos_futbol = {
    'Jugador_ID': [f'JUG-{i:03d}' for i in range(1, 19)],
    'Goles_Temporada': [
        22, 25, 20, 24,   # Grupo Atacantes puros
        1, 2, 0, 1,       # Grupo Defensas
        8, 10, 7, 9,      # Grupo Mediocampistas
        16, 18, 15, 17,   # 4 nuevos: Segundos delanteros / Mediapuntas (4to cluster)
        23, 3             # 2 nuevos adicionales
    ],
    'Entradas_Defensivas': [
        5, 8, 6, 7,
        65, 72, 68, 75,
        32, 35, 30, 38,
        28, 31, 25, 29,
        9, 70
    ],
    'Posicion': [
        'Delantero', 'Extremo', 'Delantero', 'Goleador',
        'Defensa Central', 'Lateral', 'Contencion', 'Defensa Central',
        'Mediocampista', 'Volante', 'Interior', 'Mediocampista',
        'Mediapunta', 'Enganche', 'Falso 9', 'Mediapunta',
        'Goleador', 'Defensa Central'
    ]
}

df = pd.DataFrame(datos_futbol)
df.to_csv('datos/estadisticas_futbol-0070.csv', index=False)
print('=== 1. DATOS ORIGINALES DE FUTBOLISTAS (PRIMEROS 6 REGISTROS) ===')
print(df.head(6))

# Paso 2: Preprocesamiento y Escalado de Datos (Media = 0, Desviacion Estandar = 1)
X = df[['Goles_Temporada', 'Entradas_Defensivas']]
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# Paso 3: Entrenamiento del Modelo K-Means (n_clusters=4 cumpliendo el reto de evaluacion)
modelo_kmeans = KMeans(n_clusters=4, random_state=26, n_init=10)
df['Segmento'] = modelo_kmeans.fit_predict(X_escalado)

print('\n=== 2. FUTBOLISTAS AGRUPADOS POR EL MODELO K-MEANS ===')
print(df[['Jugador_ID', 'Goles_Temporada', 'Entradas_Defensivas', 'Posicion', 'Segmento']])

# Paso 4: Motor de Recomendacion Tactica y Entrenamiento por Perfil Descubierto
catalogo_recomendaciones = {
    0: 'Plan de Finalizacion y Definicion en Area (Perfil Goleador Neto)',
    1: 'Plan de Cobertura, Marcaje y Juego Aereo (Perfil Defensivo)',
    2: 'Plan de Distribucion, Vision y Transicion Box-to-Box (Perfil Mediocampista)',
    3: 'Plan Mixto de Presion Alta y Llegada de Segunda Linea (Perfil Mediapunta / Enganche)'
}

df['Recomendacion_Tactica'] = df['Segmento'].map(catalogo_recomendaciones)
print('\n=== 3. SISTEMA DE RECOMENDACION TACTICA ACTIVO ===')
for _, fila in df.iterrows():
    print(f"{fila['Jugador_ID']} ({fila['Posicion']}) -> Grupo {fila['Segmento']}: {fila['Recomendacion_Tactica']}")

# Paso 5: Funcion de Evaluacion en Tiempo Real (Reto: prediccion para un nuevo jugador)
def recomendar_nuevo_jugador(goles, entradas):
    nuevo_df = pd.DataFrame([[goles, entradas]], columns=['Goles_Temporada', 'Entradas_Defensivas'])
    cluster_pred = modelo_kmeans.predict(scaler.transform(nuevo_df))[0]
    return cluster_pred, catalogo_recomendaciones[cluster_pred]

goles_prueba, entradas_prueba = 19, 10
seg_nuevo, rec_nueva = recomendar_nuevo_jugador(goles_prueba, entradas_prueba)
print('\n=== 4. PRUEBA CON NUEVO JUGADOR EN TIEMPO REAL ===')
print(f'Nuevo Jugador (Goles={goles_prueba}, Entradas={entradas_prueba}) -> Grupo {seg_nuevo}: {rec_nueva}')

# Paso 6: Visualizacion Grafica de los Clusteres
plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=df,
    x='Entradas_Defensivas',
    y='Goles_Temporada',
    hue='Segmento',
    palette='viridis',
    s=160,
    edgecolor='black'
)
for _, r in df.iterrows():
    plt.text(r['Entradas_Defensivas'] + 1.0, r['Goles_Temporada'] + 0.3, r['Jugador_ID'], fontsize=8)
plt.scatter(entradas_prueba, goles_prueba, color='red', s=220, marker='*', label=f'Nuevo Jugador (Grupo {seg_nuevo})')
plt.title('Segmentacion de Futbolistas con K-Means (Lista #26 - Axel Guzman NC 0070)', fontsize=12, fontweight='bold')
plt.xlabel('Entradas Defensivas por Temporada', fontsize=11)
plt.ylabel('Goles por Temporada', fontsize=11)
plt.legend(title='Cluster Asignado')
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
ruta_grafica = os.path.join('resultados-0070', '01_clusters_futbolistas_0070.png')
plt.savefig(ruta_grafica, dpi=150)
plt.close()
print(f'\nGrafica guardada correctamente en: {ruta_grafica}')
print(" Axel Guzman | NC: 0070 | Numero de Lista: 26")