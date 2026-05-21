# --------------------------------------------------------------
# DISTRIBUCIÓN DE DESERTORES, INSCRITOS Y GRADUADOS
# AGRUPADA POR NECESIDADES EDUCATIVAS ESPECIALES
# --------------------------------------------------------------
#
# VARIABLE ANALIZADA:
#   Educational special needs
#
# CODIFICACIÓN:
#   0 = No
#   1 = Sí
#
# VARIABLE OBJETIVO:
#   Target:
#     - Dropout   -> Desertó
#     - Enrolled  -> Continúa inscrito
#     - Graduate  -> Se graduó
# --------------------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------------------------
# 2. CARGA DEL DATASET
# --------------------------------------------------------------
# El archivo dataset.csv debe estar en el mismo directorio
# donde se ejecuta este script o notebook.

df = pd.read_csv("dataset.csv")

print("\n" + "=" * 60)
print("RESULTADO ACADÉMICO AGRUPADO POR NECESIDADES EDUCATIVAS ESPECIALES")
print("=" * 60)

# Diccionario para traducir códigos numéricos
special_needs_map = {
    0: "No",
    1: "Si"
}

# Crear columna descriptiva
df["Estudiantes con necesidades especiales"] = (
    df["Educational special needs"].map(special_needs_map)
)

# --------------------------------------------------------------
# TABLA DE CONTEOS ABSOLUTOS
# --------------------------------------------------------------
# Muestra cuántos estudiantes:
#   - Desertaron
#   - Continúan inscritos
#   - Se graduaron
#
# separados en:
#   - No tienen necesidades educativas especiales
#   - Sí tienen necesidades educativas especiales

tabla_special_needs_target = pd.crosstab(
    df["Estudiantes con necesidades especiales"],
    df["Target"],
    margins=True   # Agrega fila y columna de totales
)

print("\nConteo absoluto:")
print(tabla_special_needs_target)

# --------------------------------------------------------------
# TABLA DE PORCENTAJES POR GRUPO
# --------------------------------------------------------------
# Calcula el porcentaje dentro de cada grupo (Sí o No).

porcentaje_special_needs_target = (
    pd.crosstab(
        df["Estudiantes con necesidades especiales"],
        df["Target"],
        normalize="index"
    ) * 100
)

print("\nPorcentaje por grupo:")
print(porcentaje_special_needs_target.round(2))

# ==============================================================
# GRÁFICA: RESULTADO ACADÉMICO AGRUPADO POR
# NECESIDADES EDUCATIVAS ESPECIALES
# ==============================================================
#
# Esta gráfica muestra visualmente cuántos estudiantes:
#   - Desertaron (Dropout)
#   - Continúan inscritos (Enrolled)
#   - Se graduaron (Graduate)
#
# agrupados según:
#   - No tienen necesidades educativas especiales
#   - Sí tienen necesidades educativas especiales
#
# Eje X:
#   Presencia de necesidades educativas especiales
#
# Eje Y:
#   Número de estudiantes
#
# Colores:
#   Categorías de la variable Target
#
# ==============================================================

# --------------------------------------------------------------
# CONFIGURACIÓN GENERAL DEL ESTILO
# --------------------------------------------------------------

sns.set(style="whitegrid")
plt.figure(figsize=(10, 6))


# --------------------------------------------------------------
# CREACIÓN DE LA GRÁFICA
# --------------------------------------------------------------
# x   -> Grupo (Sí / No)
# hue -> Resultado académico (Target)
# --------------------------------------------------------------

sns.countplot(
    data=df,
    x="Estudiantes con necesidades especiales",
    hue="Target",
    order=["No", "Si"]   # Fuerza el orden lógico en el eje X
)


# --------------------------------------------------------------
# PERSONALIZACIÓN DE LA GRÁFICA
# --------------------------------------------------------------

plt.title(
    "Distribución de Desertores, Inscritos y Graduados\n"
    "según Necesidades Educativas Especiales",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel(
    "Necesidades Educativas Especiales",
    fontsize=12
)

plt.ylabel(
    "Número de Estudiantes",
    fontsize=12
)

# Título de la leyenda
plt.legend(title="Resultado Académico")

# Ajustar automáticamente márgenes y etiquetas
plt.tight_layout()


# --------------------------------------------------------------
# MOSTRAR LA GRÁFICA
# --------------------------------------------------------------

plt.show()