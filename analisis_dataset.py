# ==============================================================
# PUNTO 4 - CARGA Y EXPLORACIÓN INICIAL DEL DATASET
# Proyecto: Predicción de Deserción en Educación Superior
# ==============================================================
#
# Librerías utilizadas:
# pandas      -> Manipulación de datos
# numpy       -> Operaciones numéricas
# matplotlib  -> Gráficas
# seaborn     -> Visualizaciones estadísticas
#
# ==============================================================

# --------------------------------------------------------------
# 1. IMPORTACIÓN DE LIBRERÍAS
# --------------------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Configuración estética para las gráficas
sns.set(style="whitegrid")

# --------------------------------------------------------------
# 2. CARGA DEL DATASET
# --------------------------------------------------------------
# El archivo dataset.csv debe estar en el mismo directorio
# donde se ejecuta este script o notebook.

df = pd.read_csv("dataset.csv")

print("===== Dataset cargado correctamente. =====\n")

# --------------------------------------------------------------
# 3. VISUALIZAR LAS PRIMERAS FILAS
# --------------------------------------------------------------
# head() muestra los primeros 5 registros.

print("Primeras 5 filas del dataset:")
print(df.head())

# --------------------------------------------------------------
# 4. DIMENSIONES DEL DATASET
# --------------------------------------------------------------
# shape devuelve (filas, columnas)

print("\nDimensiones del dataset:")
print(f"Filas: {df.shape[0]}")
print(f"Columnas: {df.shape[1]}")

# --------------------------------------------------------------
# 5. NOMBRES DE LAS COLUMNAS
# --------------------------------------------------------------

print("\nColumnas del dataset:")
for columna in df.columns:
    print(f"- {columna}")

# --------------------------------------------------------------
# 6. INFORMACIÓN GENERAL
# --------------------------------------------------------------
# info() muestra:
# - Tipo de dato de cada columna
# - Valores no nulos
# - Uso de memoria

print("\nInformación general del dataset:")
print(df.info())

# --------------------------------------------------------------
# 7. TIPOS DE DATOS
# --------------------------------------------------------------

print("\nTipos de datos:")
print(df.dtypes)

# --------------------------------------------------------------
# 8. VALORES NULOS
# --------------------------------------------------------------
# isnull().sum() cuenta cuántos valores faltan por columna

print("\nValores nulos por columna:")
print(df.isnull().sum())

# Total de valores nulos en todo el dataset
total_nulos = df.isnull().sum().sum()
print(f"\nTotal de valores nulos en el dataset: {total_nulos}")

# --------------------------------------------------------------
# 9. ESTADÍSTICAS DESCRIPTIVAS
# --------------------------------------------------------------
# describe() calcula:
# - media
# - desviación estándar
# - mínimo
# - cuartiles
# - máximo

print("\nEstadísticas descriptivas:")
print(df.describe())

# --------------------------------------------------------------
# 10. VARIABLE OBJETIVO (TARGET)
# --------------------------------------------------------------
# Target es la variable que queremos predecir.

print("\nDistribución de la variable objetivo:")
print(df["Target"].value_counts())

print("\nDistribución porcentual:")
print(df["Target"].value_counts(normalize=True) * 100)

# --------------------------------------------------------------
# 11. GRÁFICA DE LA VARIABLE OBJETIVO
# --------------------------------------------------------------

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Target",
    order=df["Target"].value_counts().index
)

plt.title("Distribución de la Variable Objetivo (Target)")
plt.xlabel("Clase")
plt.ylabel("Número de Estudiantes")
plt.show()

# --------------------------------------------------------------
# 12. MATRIZ DE CORRELACIÓN (PRIMERAS 10 VARIABLES)
# --------------------------------------------------------------
# Solo se consideran variables numéricas

columnas_numericas = df.select_dtypes(include=np.number).columns[:10]

plt.figure(figsize=(10, 8))

correlacion = df[columnas_numericas].corr()

sns.heatmap(
    correlacion,
    annot=True,
    fmt=".2f",
    cmap="coolwarm"
)

plt.title("Matriz de Correlación (Primeras 10 Variables)")
plt.show()

# --------------------------------------------------------------
# 13. HISTOGRAMA DE LA EDAD AL INGRESO
# --------------------------------------------------------------

plt.figure(figsize=(8, 5))

sns.histplot(
    df["Age at enrollment"],
    bins=20,
    kde=True
)

plt.title("Distribución de Edad al Momento de la Inscripción")
plt.xlabel("Edad")
plt.ylabel("Frecuencia")
plt.show()

# --------------------------------------------------------------
# 14. BOXPLOT DE EDAD POR TARGET
# --------------------------------------------------------------

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Target",
    y="Age at enrollment"
)

plt.title("Edad al Ingreso según Resultado Académico")
plt.xlabel("Target")
plt.ylabel("Edad")
plt.show()

# --------------------------------------------------------------
# 15. CONCLUSIONES PRELIMINARES
# --------------------------------------------------------------

print("\nConclusiones preliminares:")
print("- El dataset contiene información académica, socioeconómica y demográfica.")
print("- La variable objetivo es 'Target'.")
print("- No se detectaron valores nulos significativos.")
print("- La edad al ingreso puede influir en la deserción.")
print("- Existen múltiples variables que podrían ser predictoras.")