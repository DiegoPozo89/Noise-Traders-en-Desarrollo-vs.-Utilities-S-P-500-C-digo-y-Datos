# -*- coding: utf-8 -*-
"""
Created on Mon Jun 16 17:12:34 2025

@author: diego
"""

import pandas as pd

# Cargar los archivos CSV en DataFrames
df_unido_utilities = pd.read_csv('df_unido_utilities.csv')
df_unido_desarrollo = pd.read_csv('df_unido_desarrollo.csv')

# Verificar que se cargaron correctamente (opcional)
print(df_unido_utilities.head())
print(df_unido_desarrollo.head())
# %%

# PLANTILLA 1 PARA CÁLCULO DEL K ÓPTIMO SEMANAL PARA CADA EMPRESA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

def analizar_k_optimo_por_empresa_semanal(df_merged, ticker, variables, k_max=10):
    print(f"\n📊 Analizando K óptimo SEMANAL para la empresa: {ticker}")
    
    # 1. Filtrar y preparar datos
    df_empresa = df_merged[df_merged['Ticker'] == ticker].copy()
    df_empresa['Date'] = pd.to_datetime(df_empresa['Date'])  # Conversión a datetime
    df_empresa.set_index('Date', inplace=True)
    df_empresa_numerico = df_empresa.select_dtypes(include='number')
    
    # 2. Agrupación SEMANAL
    df_semanal = df_empresa_numerico.resample('W').mean().dropna()
    
    # 3. Normalizar variables seleccionadas
    X = df_semanal[variables]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 4. Evaluar K
    inertias = []
    silhouette_scores = []
    K_range = range(2, k_max + 1)
    
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42)
        labels = kmeans.fit_predict(X_scaled)
        inertias.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(X_scaled, labels))
    
    # 5. Método del Codo
    plt.figure(figsize=(8, 5))
    plt.plot(K_range, inertias, marker='o', color='orange')
    plt.title(f'Método del Codo - {ticker} (Semanal)')
    plt.xlabel('Número de clusters (K)')
    plt.ylabel('Inercia')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # 6. Puntaje Silhouette
    plt.figure(figsize=(8, 5))
    plt.plot(K_range, silhouette_scores, marker='o', color='green')
    plt.title(f'Puntaje de Silueta - {ticker} (Semanal)')
    plt.xlabel('Número de clusters (K)')
    plt.ylabel('Silhouette Score')
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    
    print("\n✅ Observa los gráficos y elige el mejor K para usar en la función de clustering.")

# %%
# Métodos del Codo y Silhouette para empresas de desarrollo (versión SEMANAL)

variables_usadas = ['Variación_Diaria', 'Momentum_10d', 'Momentum_30d',
                    'Volatilidad_10d', 'Spread', 'Interes_Busqueda']

# AAPL
analizar_k_optimo_por_empresa_semanal(df_unido_desarrollo, 'AAPL', variables_usadas, k_max=10)

# MSFT
analizar_k_optimo_por_empresa_semanal(df_unido_desarrollo, 'MSFT', variables_usadas, k_max=10)

# NVDA
analizar_k_optimo_por_empresa_semanal(df_unido_desarrollo, 'NVDA', variables_usadas, k_max=10)

# META
analizar_k_optimo_por_empresa_semanal(df_unido_desarrollo, 'META', variables_usadas, k_max=10)

# TSLA
analizar_k_optimo_por_empresa_semanal(df_unido_desarrollo, 'TSLA', variables_usadas, k_max=10)

# AMZN
analizar_k_optimo_por_empresa_semanal(df_unido_desarrollo, 'AMZN', variables_usadas, k_max=10)

# GOOGL
analizar_k_optimo_por_empresa_semanal(df_unido_desarrollo, 'GOOGL', variables_usadas, k_max=10)

# ADBE
analizar_k_optimo_por_empresa_semanal(df_unido_desarrollo, 'ADBE', variables_usadas, k_max=10)

# CRM
analizar_k_optimo_por_empresa_semanal(df_unido_desarrollo, 'CRM', variables_usadas, k_max=10)

# CSCO
analizar_k_optimo_por_empresa_semanal(df_unido_desarrollo, 'CSCO', variables_usadas, k_max=10)
# %%
# Método del Codo y Método de Silhouette para empresas de Utilities (versión SEMANAL)

variables_usadas = ['Variación_Diaria', 'Momentum_10d', 'Momentum_30d',
                    'Volatilidad_10d', 'Spread', 'Interes_Busqueda']

# NEE
analizar_k_optimo_por_empresa_semanal(df_unido_utilities, 'NEE', variables_usadas, k_max=10)

# DUK
analizar_k_optimo_por_empresa_semanal(df_unido_utilities, 'DUK', variables_usadas, k_max=10)

# AWK
analizar_k_optimo_por_empresa_semanal(df_unido_utilities, 'AWK', variables_usadas, k_max=10)

# EXC
analizar_k_optimo_por_empresa_semanal(df_unido_utilities, 'EXC', variables_usadas, k_max=10)

# ATO
analizar_k_optimo_por_empresa_semanal(df_unido_utilities, 'ATO', variables_usadas, k_max=10)

# SRE
analizar_k_optimo_por_empresa_semanal(df_unido_utilities, 'SRE', variables_usadas, k_max=10)

# PEG
analizar_k_optimo_por_empresa_semanal(df_unido_utilities, 'PEG', variables_usadas, k_max=10)

# ES
analizar_k_optimo_por_empresa_semanal(df_unido_utilities, 'ES', variables_usadas, k_max=10)

# ETR
analizar_k_optimo_por_empresa_semanal(df_unido_utilities, 'ETR', variables_usadas, k_max=10)

# WTRG
analizar_k_optimo_por_empresa_semanal(df_unido_utilities, 'WTRG', variables_usadas, k_max=10)

# %%

def clustering_por_empresa(df_merged, ticker, variables, k):
    """
    Aplica clustering semanal con K personalizado para una empresa.
    
    Parámetros:
    - df_merged: DataFrame con todas las empresas
    - ticker: str (ej. 'TSLA')
    - variables: lista de variables numéricas usadas en el clustering
    - k: número de clusters elegido
    
    Devuelve:
    - df_centroides: Centroides desnormalizados + cantidad de semanas por cluster
    - df_semanal_clustered: DataFrame semanal con la etiqueta del cluster
    """
    print(f"\n🚀 Aplicando clustering con K={k} para {ticker} (semanal)")

    # 1. Filtrar y preparar datos
    df_empresa = df_merged[df_merged['Ticker'] == ticker].copy()
    df_empresa['Date'] = pd.to_datetime(df_empresa['Date'])  # ✅ Conversión a datetime
    df_empresa.set_index('Date', inplace=True)
    df_empresa_numerico = df_empresa.select_dtypes(include='number')
    df_semanal = df_empresa_numerico.resample('W').mean().dropna()

    # 2. Normalización
    X = df_semanal[variables]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 3. Aplicar KMeans
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(X_scaled)
    df_semanal_clustered = df_semanal.copy()
    df_semanal_clustered['Cluster'] = labels

    # 4. Desnormalizar los centroides
    centroides_norm = kmeans.cluster_centers_
    centroides_desnorm = pd.DataFrame(
        scaler.inverse_transform(centroides_norm),
        columns=variables
    )
    centroides_desnorm['Cluster'] = centroides_desnorm.index

    # 5. Contar semanas por cluster
    conteo = df_semanal_clustered['Cluster'].value_counts().sort_index().reset_index()
    conteo.columns = ['Cluster', 'Cantidad_de_Semanas']

    # 6. Unir centroides + frecuencia
    df_centroides = pd.merge(centroides_desnorm, conteo, on='Cluster')

    print("\n📊 Centroides desnormalizados + frecuencia de semanas por cluster:")
    print(df_centroides)

    return df_centroides, df_semanal_clustered; centroides_norm

# %%

# Lista de K óptimos semanales para cada empresa
k_optimos_desarrollo_semanal = {
    'AAPL': 3,
    'MSFT': 3,
    'NVDA': 5,
    'META': 3,
    'TSLA': 3,
    'AMZN': 3,
    'GOOGL': 3,
    'ADBE': 4,
    'CRM': 3,
    'CSCO': 3
}

# Variables a usar en el clustering
variables_usadas = ['Variación_Diaria', 'Momentum_10d', 'Momentum_30d',
                    'Volatilidad_10d', 'Spread', 'Interes_Busqueda']

# Diccionarios para guardar los resultados
resultados_centroides_desarrollo_semanal = {}
resultados_semanales_desarrollo = {}

# Ejecutar clustering para cada empresa con su K correspondiente
for ticker, k in k_optimos_desarrollo_semanal.items():
    centroides, semanal = clustering_por_empresa(df_unido_desarrollo, ticker, variables_usadas, k)
    resultados_centroides_desarrollo_semanal[ticker] = centroides
    resultados_semanales_desarrollo[ticker] = semanal
# %%

# Lista de K óptimos semanales para cada empresa del sector utilities
k_optimos_utilities_semanal = {
    'NEE': 2,
    'DUK': 3,
    'AWK': 3,
    'EXC': 4,
    'ATO': 3,
    'SRE': 3,
    'PEG': 3,
    'ES': 3,
    'ETR': 3,
    'WTRG': 4
}

# Variables a usar en el clustering
variables_usadas = ['Variación_Diaria', 'Momentum_10d', 'Momentum_30d',
                    'Volatilidad_10d', 'Spread', 'Interes_Busqueda']

# Diccionarios para guardar los resultados
resultados_centroides_utilities_semanal = {}
resultados_semanales_utilities = {}

# Ejecutar clustering para cada empresa con su K correspondiente
for ticker, k in k_optimos_utilities_semanal.items():
    centroides, semanal = clustering_por_empresa(df_unido_utilities, ticker, variables_usadas, k)
    resultados_centroides_utilities_semanal[ticker] = centroides
    resultados_semanales_utilities[ticker] = semanal

# %%

# Diccionario con interpretaciones por cantidad de clusters
interpretaciones_clusters = {
    2: [
        "Alta Presencia de Noise Traders",
        "Baja o Nula Presencia de Noise Traders"
    ],
    3: [
        "Alta Presencia de Noise Traders",
        "Presencia Moderada de Noise Traders",
        "Baja Presencia de Noise Traders"
    ],
    4: [
        "Alta presencia de Noise Traders",
        "Moderada presencia",
        "Baja presencia",
        "Neutro o ambiguo"
    ],
    5: [
        "Muy alta presencia de Noise Traders",
        "Alta presencia",
        "Moderada presencia",
        "Baja presencia",
        "Ausencia de Noise Traders"
    ]
}

# Variable clave para ordenar los clusters (puedes cambiarla)
variable_clave = 'Volatilidad_10d'

# Aplicar interpretación a cada DataFrame, ordenando primero por la variable clave
for ticker, df_centroides in resultados_centroides_desarrollo_semanal.items():
    k = df_centroides.shape[0]
    interpretaciones = interpretaciones_clusters.get(k, ["Sin interpretación disponible"] * k)

    # Ordenar clusters por la variable clave (de mayor a menor)
    df_ordenado = df_centroides.sort_values(by=variable_clave, ascending=False).reset_index(drop=True)
    
    # Asignar interpretaciones según orden
    df_ordenado['Interpretación'] = interpretaciones

    # Restaurar el índice original del cluster
    df_ordenado['Cluster'] = df_ordenado.index

    # Reordenar columnas si se desea
    cols = ['Cluster', 'Interpretación'] + [col for col in df_ordenado.columns if col not in ['Cluster', 'Interpretación']]
    df_ordenado = df_ordenado[cols]

    # Actualizar el diccionario
    resultados_centroides_desarrollo_semanal[ticker] = df_ordenado
# %%
#CENTROIDES NORMALIZADOS (z-scores) – SECTOR DESARROLLO
import numpy as np  # por si no está importado arriba

def construir_centroides_z_sector(
    df_diario: pd.DataFrame,
    dict_centroides: dict,
    variables_usadas: list,
    col_ticker: str = 'Ticker',
    col_fecha: str = 'Date',
    col_cluster: str = 'Cluster',
    col_weeks: str = 'Cantidad_de_Semanas',
    col_interp: str = 'Interpretación'
) -> pd.DataFrame:
    """
    Crea una única tabla sectorial con los centroides estandarizados (z-scores),
    apilando empresa–clúster, aunque cada empresa tenga K distinto.
    Los z-scores se calculan por empresa usando medias y desviaciones estándar
    de las variables a frecuencia semanal (promedio L–D) tomadas de df_diario.
    """

    # A) Estadísticos semanales por empresa (mu, sigma) en variables_usadas
    df_diario = df_diario.copy()
    df_diario[col_fecha] = pd.to_datetime(df_diario[col_fecha])
    weekly = (
        df_diario
        .set_index(col_fecha)
        .groupby(col_ticker)[variables_usadas]
        .resample('W').mean()       # promedio semanal coherente con tu clustering
        .reset_index()
    )
    stats = weekly.groupby(col_ticker)[variables_usadas].agg(['mean','std'])
    mu = stats.xs('mean', level=1, axis=1)                  # DataFrame: index=ticker, cols=variables
    sigma = stats.xs('std',  level=1, axis=1).replace(0, np.nan)

    # B) Transformar cada DataFrame de centroides (escala original) a z-scores y apilar
    tablas = []
    for tkr, df_c in dict_centroides.items():
        # por seguridad: quedarnos con variables que existan realmente en df_c
        vars_ok = [v for v in variables_usadas if v in df_c.columns]
        if not vars_ok or tkr not in mu.index:
            continue

        # z-scores por alineación de nombres de columnas (no uses .values)
        Z = df_c[vars_ok].sub(mu.loc[tkr, vars_ok], axis='columns') \
                         .div(sigma.loc[tkr, vars_ok], axis='columns')
        Z = Z.rename(columns={c: f'Z_{c}' for c in Z.columns})

        # metadatos disponibles
        cols_meta = [c for c in [col_cluster, col_weeks, col_interp] if c in df_c.columns]
        bloque = pd.concat([
            pd.Series(tkr, name=col_ticker).repeat(len(df_c)).reset_index(drop=True),
            df_c[cols_meta].reset_index(drop=True),
            Z.reset_index(drop=True)
        ], axis=1)

        tablas.append(bloque)

    df_z = pd.concat(tablas, ignore_index=True)

    # C) Orden homogéneo: por Z_Volatilidad_10d si existe; si no, por norma del vector z
    if 'Z_Volatilidad_10d' in df_z.columns:
        df_z = df_z.sort_values([col_ticker, 'Z_Volatilidad_10d'],
                                ascending=[True, False], ignore_index=True)
    else:
        cols_z = [c for c in df_z.columns if c.startswith('Z_')]
        df_z['_Z_norm'] = np.sqrt((df_z[cols_z]**2).sum(axis=1))
        df_z = df_z.sort_values([col_ticker, '_Z_norm'],
                                ascending=[True, False], ignore_index=True) \
                   .drop(columns=['_Z_norm'])

    return df_z

# Construir la tabla sectorial de Desarrollo (usa tus objetos ya creados arriba)
df_centroides_desarrollo_z = construir_centroides_z_sector(
    df_diario=df_unido_desarrollo,
    dict_centroides=resultados_centroides_desarrollo_semanal,
    variables_usadas=variables_usadas
)

print("\n✅ 'df_centroides_desarrollo_z' creado (centroides normalizados por empresa).")  # Print útil para ver el progreso del código en consola
print(df_centroides_desarrollo_z.head())

# (Opcional) Guardar a Excel para anexos / figuras
df_centroides_desarrollo_z.to_excel('centroides_estandarizados_desarrollo.xlsx', index=False)
   

# %%

# Interpretaciones por cantidad de clusters
interpretaciones_clusters = {
    2: [
        "Alta Presencia de Noise Traders",
        "Baja o Nula Presencia de Noise Traders"
    ],
    3: [
        "Alta Presencia de Noise Traders",
        "Presencia Moderada de Noise Traders",
        "Baja Presencia de Noise Traders"
    ],
    4: [
        "Alta presencia de Noise Traders",
        "Moderada presencia",
        "Baja presencia",
        "Neutro o ambiguo"
    ],
    5: [
        "Muy alta presencia de Noise Traders",
        "Alta presencia",
        "Moderada presencia",
        "Baja presencia",
        "Ausencia de Noise Traders"
    ]
}

# Variable clave para ordenar los clusters
variable_clave = 'Volatilidad_10d'

# Aplicar interpretación en empresas utilities
for ticker, df_centroides in resultados_centroides_utilities_semanal.items():
    k = df_centroides.shape[0]
    interpretaciones = interpretaciones_clusters.get(k, ["Sin interpretación disponible"] * k)

    # Ordenar por la métrica clave
    df_ordenado = df_centroides.sort_values(by=variable_clave, ascending=False).reset_index(drop=True)

    # Agregar columna de interpretación
    df_ordenado['Interpretación'] = interpretaciones

    # Restaurar el índice del cluster
    df_ordenado['Cluster'] = df_ordenado.index

    # Reordenar columnas si se desea
    cols = ['Cluster', 'Interpretación'] + [col for col in df_ordenado.columns if col not in ['Cluster', 'Interpretación']]
    df_ordenado = df_ordenado[cols]

    # Actualizar el diccionario
    resultados_centroides_utilities_semanal[ticker] = df_ordenado
# %%
#CENTROIDES NORMALIZADOS (z-scores) – SECTOR SERVICIOS PÚBLICOS (UTILITIES)
import numpy as np  # por si no está importado arriba

def construir_centroides_z_sector(
    df_diario: pd.DataFrame,
    dict_centroides: dict,
    variables_usadas: list,
    col_ticker: str = 'Ticker',
    col_fecha: str = 'Date',
    col_cluster: str = 'Cluster',
    col_weeks: str = 'Cantidad_de_Semanas',
    col_interp: str = 'Interpretación'
) -> pd.DataFrame:
    """
    Crea una única tabla sectorial con los centroides estandarizados (z-scores),
    apilando empresa–clúster, aunque cada empresa tenga K distinto.
    Los z-scores se calculan por empresa usando medias y desviaciones estándar
    de las variables a frecuencia semanal (promedio L–D) tomadas de df_diario.
    """

    # A) Estadísticos semanales por empresa (mu, sigma) en variables_usadas
    df_diario = df_diario.copy()
    df_diario[col_fecha] = pd.to_datetime(df_diario[col_fecha])
    weekly = (
        df_diario
        .set_index(col_fecha)
        .groupby(col_ticker)[variables_usadas]
        .resample('W').mean()       # promedio semanal coherente con tu clustering
        .reset_index()
    )
    stats = weekly.groupby(col_ticker)[variables_usadas].agg(['mean','std'])
    mu = stats.xs('mean', level=1, axis=1)                  # DataFrame: index=ticker, cols=variables
    sigma = stats.xs('std',  level=1, axis=1).replace(0, np.nan)

    # B) Transformar cada DataFrame de centroides (escala original) a z-scores y apilar
    tablas = []
    for tkr, df_c in dict_centroides.items():
        # por seguridad: quedarnos con variables que existan realmente en df_c
        vars_ok = [v for v in variables_usadas if v in df_c.columns]
        if not vars_ok or tkr not in mu.index:
            continue

        # z-scores por alineación de nombres de columnas (no uses .values)
        Z = df_c[vars_ok].sub(mu.loc[tkr, vars_ok], axis='columns') \
                         .div(sigma.loc[tkr, vars_ok], axis='columns')
        Z = Z.rename(columns={c: f'Z_{c}' for c in Z.columns})

        # metadatos disponibles
        cols_meta = [c for c in [col_cluster, col_weeks, col_interp] if c in df_c.columns]
        bloque = pd.concat([
            pd.Series(tkr, name=col_ticker).repeat(len(df_c)).reset_index(drop=True),
            df_c[cols_meta].reset_index(drop=True),
            Z.reset_index(drop=True)
        ], axis=1)

        tablas.append(bloque)

    df_z = pd.concat(tablas, ignore_index=True)

    # C) Orden homogéneo: por Z_Volatilidad_10d si existe; si no, por norma del vector z
    if 'Z_Volatilidad_10d' in df_z.columns:
        df_z = df_z.sort_values([col_ticker, 'Z_Volatilidad_10d'],
                                ascending=[True, False], ignore_index=True)
    else:
        cols_z = [c for c in df_z.columns if c.startswith('Z_')]
        df_z['_Z_norm'] = np.sqrt((df_z[cols_z]**2).sum(axis=1))
        df_z = df_z.sort_values([col_ticker, '_Z_norm'],
                                ascending=[True, False], ignore_index=True) \
                   .drop(columns=['_Z_norm'])

    return df_z

# Construir la tabla sectorial de Utilities (usa tus objetos ya creados arriba)
df_centroides_utilities_z = construir_centroides_z_sector(
    df_diario=df_unido_utilities,                       # diario del sector Utilities
    dict_centroides=resultados_centroides_utilities_semanal,  # {ticker: df_centroides_desnorm}
    variables_usadas=variables_usadas
)

print("\n✅ 'df_centroides_utilities_z' creado (centroides normalizados por empresa).")
print(df_centroides_utilities_z.head())

# (Opcional) Guardar a Excel para anexos / figuras
df_centroides_utilities_z.to_excel('centroides_estandarizados_utilities.xlsx', index=False)

# %%
import pandas as pd
import matplotlib.pyplot as plt

# Ruta al archivo
archivo = "semanales_desarrollo.xlsx"

# Lista de empresas que quieres graficar
empresas = ["MSFT", "NVDA", "TSLA"]

# Crear un gráfico individual para cada empresa
for empresa in empresas:
    # Leer la hoja correspondiente
    df = pd.read_excel(archivo, sheet_name=empresa)

    # Crear el gráfico de líneas
    plt.figure(figsize=(14, 5))
    plt.plot(df['Volatilidad_10d'], color='blue', linewidth=1.5)

    # Personalizar el gráfico
    plt.title(f"Evolución semanal de la Volatilidad - {empresa}")
    plt.xlabel("Semana")
    plt.ylabel("Volatilidad")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
# %%

import pandas as pd
import matplotlib.pyplot as plt

# Ruta al archivo Excel
archivo = "semanales_utilities.xlsx"

# Lista de empresas que deseas graficar
empresas = ["PEG", "DUK", "ATO"]

# Generar un gráfico individual para cada empresa
for empresa in empresas:
    # Leer la hoja correspondiente del archivo
    df = pd.read_excel(archivo, sheet_name=empresa)

    # Crear el gráfico de líneas para la volatilidad
    plt.figure(figsize=(14, 5))
    plt.plot(df['Volatilidad_10d'], color='purple', linewidth=1.5)

    # Personalizar el gráfico
    plt.title(f"Evolución semanal de la Volatilidad - {empresa}")
    plt.xlabel("Semana")
    plt.ylabel("Volatilidad")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# %%
# === Heatmaps de centroides estandarizados (z-scores) desde Excel ===
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

# Rutas a tus archivos exportados
path_des = "centroides_estandarizados_desarrollo.xlsx"
path_uti = "centroides_estandarizados_utilities.xlsx"

def _first_col(df, candidates):
    """Devuelve el primer nombre de columna que exista en df entre candidates (insensible a mayúsculas/acentos)."""
    low = {c.lower(): c for c in df.columns}
    for cand in candidates:
        c = cand.lower()
        if c in low: 
            return low[c]
    # búsqueda parcial
    for cand in candidates:
        for k in low:
            if cand.lower() in k:
                return low[k]
    return None

def plot_heatmap_from_excel(excel_path, title, output_png=None):
    # 1) Leer
    df = pd.read_excel(excel_path)

    # 2) Detectar columnas meta
    col_ticker = _first_col(df, ["Ticker","Empresa","Symbol"])
    col_cluster = _first_col(df, ["Cluster"])
    col_weeks = _first_col(df, ["Cantidad_de_Semanas","Semanas","Frecuencia"])
    col_interp = _first_col(df, ["Interpretación","Interpretacion","Etiqueta","Label"])

    # 3) Etiquetas de filas
    if col_ticker in df.columns:
        df[col_ticker] = df[col_ticker].ffill()
    # Orden sugerido (si existe z de volatilidad, ordenar por esa columna dentro de cada ticker)
    if "Z_Volatilidad_10d" in df.columns:
        df = df.sort_values([col_ticker, "Z_Volatilidad_10d"], ascending=[True, False], ignore_index=True)
    else:
        z_cols_tmp = [c for c in df.columns if str(c).startswith("Z_")]
        if z_cols_tmp:
            df["_Z_norm"] = np.sqrt((df[z_cols_tmp]**2).sum(axis=1))
            df = df.sort_values([col_ticker, "_Z_norm"], ascending=[True, False], ignore_index=True).drop(columns="_Z_norm")

    # 4) Columnas Z (en orden amigable si existen; si no, todas las Z encontradas)
    preferred = ["Z_Variación_Diaria","Z_Variacion_Diaria","Z_Momentum_10d","Z_Momentum_30d",
                 "Z_Volatilidad_10d","Z_Spread","Z_Interes_Busqueda","Z_Interés_Busqueda","Z_Google","Z_Interes"]
    z_cols = [c for c in preferred if c in df.columns]
    z_cols += [c for c in df.columns if str(c).startswith("Z_") and c not in z_cols]
    if not z_cols:
        raise ValueError("No se encontraron columnas que comiencen con 'Z_' en el Excel.")

    # 5) Matriz y etiquetas
    M = df[z_cols].to_numpy(dtype=float)
    labels = []
    for i in range(len(df)):
        t = str(df[col_ticker].iloc[i]) if col_ticker else ""
        c = str(df[col_cluster].iloc[i]) if col_cluster else str(i)
        interp = str(df[col_interp].iloc[i]) if col_interp else ""
        sem = df[col_weeks].iloc[i] if col_weeks in df.columns else None
        tag = f"{t} C{c}"
        if interp and interp != "nan":
            tag += f" ({interp})"
        if sem is not None and pd.notna(sem):
            tag += f" [{int(sem)} sem]"
        labels.append(tag)

    # 6) Escala centrada en 0 y manejo de NaN
    M_mask = np.ma.masked_invalid(M)
    vmax = float(np.nanmax(np.abs(M))) if np.isfinite(M).any() else 1.0
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad(color="lightgray")  # celdas sin dato

    # 7) Figura
    fig_h = max(6, min(0.4 * len(labels), 20))  # alto dinámico
    fig_w = max(8, 1.1 * len(z_cols))           # ancho dinámico
    plt.figure(figsize=(fig_w, fig_h))
    plt.imshow(M_mask, aspect="auto", cmap=cmap, norm=norm)
    plt.title(title)
    plt.xlabel("Variables (z-score)")
    plt.ylabel("Empresa – Clúster (Etiqueta)")

    # Ticks
    plt.xticks(range(len(z_cols)), [c.replace("Z_","") for c in z_cols], rotation=45, ha="right")
    step = max(1, len(labels)//40)  # si hay muchas filas, espaciar
    y_ticks = range(0, len(labels), step)
    plt.yticks(y_ticks, [labels[i] for i in y_ticks])

    cbar = plt.colorbar()
    cbar.set_label("z-score", rotation=90)

    plt.tight_layout()
    if output_png:
        plt.savefig(output_png, dpi=200, bbox_inches="tight")
    plt.show()

# === Llamadas para ambos sectores ===
plot_heatmap_from_excel(
    path_des,
    title="Heatmap de centroides estandarizados – Desarrollo",
    output_png="heatmap_centroides_desarrollo.png"
)

plot_heatmap_from_excel(
    path_uti,
    title="Heatmap de centroides estandarizados – Servicios Públicos",
    output_png="heatmap_centroides_utilities.png"
)

# %%










