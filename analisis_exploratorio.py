# ==============================================================
# PUNTO 4 - Análisis Exploratorio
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
from graficas import mostrar_graficas



# --------------------------------------------------------------
# 2. CARGA DEL DATASET
# --------------------------------------------------------------
# El archivo dataset.csv debe estar en el mismo directorio
# donde se ejecuta este script o notebook.

df = pd.read_csv("dataset.csv")
# FRECUENCIA DEL ESTADO CIVIL
# --------------------------------------------------------------

print("=" * 60)
print("ESTADO CIVIL DE LOS ESTUDIANTES")
print("=" * 60)

# Conteo absoluto
conteo_estado_civil = df["Marital status"].value_counts()

# Porcentaje
porcentaje_estado_civil = df["Marital status"].value_counts(normalize=True) * 100

print("\nConteo absoluto:")
print(conteo_estado_civil)

print("\nPorcentaje:")
print(porcentaje_estado_civil.round(2).map("{:.2f}%".format))

# --------------------------------------------------------------
# DISTRIBUCIÓN DE LA VARIABLE TARGET
# --------------------------------------------------------------

print("\n" + "=" * 60)
print("DISTRIBUCIÓN DE LA VARIABLE OBJETIVO")
print("=" * 60)

conteo_target = df["Target"].value_counts()
porcentaje_target = df["Target"].value_counts(normalize=True) * 100

print("\nConteo absoluto:")
print(conteo_target)

print("\nPorcentaje:")
print(porcentaje_target.round(2))

# --------------------------------------------------------------
# ESTADÍSTICAS DE EDAD
# --------------------------------------------------------------

print("\n" + "=" * 60)
print("ANÁLISIS DE EDAD")
print("=" * 60)

edad_media = df["Age at enrollment"].mean()
edad_mediana = df["Age at enrollment"].median()
edad_moda = df["Age at enrollment"].mode()[0]
edad_min = df["Age at enrollment"].min()
edad_max = df["Age at enrollment"].max()

print(f"Edad promedio (media): {edad_media:.2f} años")
print(f"Edad mediana: {edad_mediana:.2f} años")
print(f"Edad más frecuente (moda): {edad_moda} años")
print(f"Edad mínima: {edad_min} años")
print(f"Edad máxima: {edad_max} años")

# --------------------------------------------------------------
# EDAD PROMEDIO POR TARGET
# --------------------------------------------------------------

print("\n" + "=" * 60)
print("EDAD PROMEDIO SEGÚN RESULTADO ACADÉMICO")
print("=" * 60)

edad_por_target = df.groupby("Target")["Age at enrollment"].agg([
    "count",
    "mean",
    "median",
    "min",
    "max"
])

print(edad_por_target.round(2))

# --------------------------------------------------------------
# DISTRIBUCIÓN POR GÉNERO
# --------------------------------------------------------------

print("\n" + "=" * 60)
print("DISTRIBUCIÓN POR GÉNERO")
print("=" * 60)

print(df["Gender"].value_counts())
print("\nPorcentaje:")
print((df["Gender"].value_counts(normalize=True) * 100).round(2))

# --------------------------------------------------------------
# ESTUDIANTES CON BECA
# --------------------------------------------------------------

print("\n" + "=" * 60)
print("ESTUDIANTES CON BECA")
print("=" * 60)

print(df["Scholarship holder"].value_counts())
print("\nPorcentaje:")
print((df["Scholarship holder"].value_counts(normalize=True) * 100).round(2))

# --------------------------------------------------------------
# ESTUDIANTES CON ADEUDOS
# --------------------------------------------------------------

print("\n" + "=" * 60)
print("ESTUDIANTES CON ADEUDOS")
print("=" * 60)

print(df["Debtor"].value_counts())
print("\nPorcentaje:")
print((df["Debtor"].value_counts(normalize=True) * 100).round(2))

# --------------------------------------------------------------
# DISTRIBUCIÓN DE LA VARIABLE: EDUCATIONAL SPECIAL NEEDS
# --------------------------------------------------------------
# Esta variable indica si el estudiante presenta necesidades
# educativas especiales.
#
# Codificación:
#   0 = No
#   1 = Sí
# --------------------------------------------------------------

print("\n" + "=" * 60)
print("DISTRIBUCIÓN DE NECESIDADES EDUCATIVAS ESPECIALES")
print("=" * 60)


# Conteo absoluto
conteo_special_needs = (
    df["Educational special needs"].value_counts()
)

# Porcentaje
porcentaje_special_needs = (
    df["Educational special needs"].value_counts(normalize=True) * 100
)

print("\nConteo absoluto:")
print(conteo_special_needs)

print("\nPorcentaje:")
print(porcentaje_special_needs.round(2))

# Ejecutar las gráficas
mostrar_graficas(df)