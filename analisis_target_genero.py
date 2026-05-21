import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns



# ==============================================================================
# ESTADÍSTICA: DISTRIBUCIÓN DE TARGET AGRUPADA POR GÉNERO
# ==============================================================================
#
# OBJETIVO:
# Mostrar cuántos estudiantes:
#   - Desertaron      (Dropout)
#   - Se graduaron    (Graduate)
#   - Continúan inscritos (Enrolled)
#
# agrupados por género:
#   - Mujer
#   - Hombre
#
# REQUISITO:
# Haber ejecutado previamente:
#   01_carga_dataset_y_variables_categoricas.py
#
# VARIABLES UTILIZADAS:
#   - Gender label  -> Etiqueta descriptiva del género
#   - Target        -> Variable objetivo
#
# ==============================================================================


# ------------------------------------------------------------------------------
# 1. TABLA CRUZADA (CONTEOS ABSOLUTOS)
# ------------------------------------------------------------------------------
# pd.crosstab() crea una tabla de contingencia:
#
#                   Dropout   Enrolled   Graduate
# Mujer (0)                ...
# Hombre (1)               ...
#
# Cada celda contiene el número de estudiantes en esa combinación.

# --------------------------------------------------------------
# 2. CARGA DEL DATASET
# --------------------------------------------------------------
# El archivo dataset.csv debe estar en el mismo directorio
# donde se ejecuta este script o notebook.

df = pd.read_csv("dataset.csv")

print("\n" + "=" * 80)
print("DISTRIBUCIÓN DE DESERTORES, INSCRITOS Y GRADUADOS AGRUPADA POR GÉNERO")
print("=" * 80)

tabla_genero_target = pd.crosstab(
    df["Gender"],   # Filas
    df["Target"],         # Columnas
    margins=True          # Agrega totales
)

print("\nCONTEOS ABSOLUTOS")
print(tabla_genero_target)


# ------------------------------------------------------------------------------
# 2. TABLA DE PORCENTAJES POR GÉNERO
# ------------------------------------------------------------------------------
# normalize="index" divide cada fila entre su total.
#
# Ejemplo:
# Si existen 100 mujeres y 20 desertaron,
# el porcentaje será 20%.

print("\n" + "=" * 80)
print("PORCENTAJES POR GÉNERO")
print("=" * 80)

tabla_porcentajes = pd.crosstab(
    df["Gender"],
    df["Target"],
    normalize="index"
) * 100

print(tabla_porcentajes.round(2))


# ------------------------------------------------------------------------------
# 3. INTERPRETACIÓN AUTOMÁTICA
# ------------------------------------------------------------------------------
# Identificamos el grupo con mayor número de desertores.

print("\n" + "=" * 80)
print("INTERPRETACIÓN AUTOMÁTICA")
print("=" * 80)

# Conteo de desertores por género
desertores_por_genero = pd.crosstab(
    df["Gender"],
    df["Target"]
)["Dropout"]

# Género con más desertores
genero_mas_desercion = desertores_por_genero.idxmax()
cantidad_mas_desercion = desertores_por_genero.max()

print(
    f"El género con mayor número absoluto de desertores es: "
    f"{genero_mas_desercion} ({cantidad_mas_desercion} estudiantes)."
)


# ------------------------------------------------------------------------------
# 4. PORCENTAJE DE DESERCIÓN POR GÉNERO
# ------------------------------------------------------------------------------
# Se calcula qué porcentaje de cada género desertó.

porcentaje_desercion = tabla_porcentajes["Dropout"]

genero_mayor_riesgo = porcentaje_desercion.idxmax()
porcentaje_mayor_riesgo = porcentaje_desercion.max()

print(
    f"El género con mayor porcentaje de deserción es: "
    f"{genero_mayor_riesgo} ({porcentaje_mayor_riesgo:.2f}%)."
)


# ------------------------------------------------------------------------------
# 5. CONCLUSIÓN GENERAL
# ------------------------------------------------------------------------------

print("\n" + "=" * 80)
print("CONCLUSIÓN")
print("=" * 80)
print("Esta tabla permite comparar el comportamiento académico entre hombres y")
print("mujeres, identificando diferencias en las tasas de deserción, permanencia")
print("y graduación.")
print("=" * 80)

# ==============================================================================
# 6. GRÁFICA: DISTRIBUCIÓN DE TARGET AGRUPADA POR GÉNERO
# ==============================================================================
#
# Esta gráfica muestra visualmente cuántos estudiantes:
#   - Desertaron (Dropout)
#   - Continúan inscritos (Enrolled)
#   - Se graduaron (Graduate)
#
# para cada género.
#
# Se utiliza:
#   - Eje X: Género
#   - Colores: Categorías de Target
#   - Eje Y: Número de estudiantes
#
# countplot() cuenta automáticamente las observaciones.
#
# ==============================================================================

# --------------------------------------------------------------------------
# OPCIONAL: CREAR ETIQUETAS MÁS DESCRIPTIVAS
# --------------------------------------------------------------------------
# En el dataset:
#   0 = Femenino
#   1 = Masculino
#
# Creamos una nueva columna con etiquetas más amigables para la gráfica.
# --------------------------------------------------------------------------

df["Gender label"] = df["Gender"].map({
    0: "Mujer",
    1: "Hombre"
})


# --------------------------------------------------------------------------
# CONFIGURACIÓN GENERAL DEL ESTILO
# --------------------------------------------------------------------------

sns.set(style="whitegrid")
plt.figure(figsize=(10, 6))


# --------------------------------------------------------------------------
# CREACIÓN DE LA GRÁFICA
# --------------------------------------------------------------------------
# x     -> Variable del eje horizontal (género)
# hue   -> Variable que separa por colores (Target)
# --------------------------------------------------------------------------

sns.countplot(
    data=df,
    x="Gender label",
    hue="Target"
)


# --------------------------------------------------------------------------
# PERSONALIZACIÓN DE LA GRÁFICA
# --------------------------------------------------------------------------

plt.title(
    "Distribución de Desertores, Inscritos y Graduados por Género",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Género", fontsize=12)
plt.ylabel("Número de Estudiantes", fontsize=12)

# Mostrar leyenda con título
plt.legend(title="Resultado Académico")

# Ajustar automáticamente márgenes y etiquetas
plt.tight_layout()


# --------------------------------------------------------------------------
# MOSTRAR LA GRÁFICA
# --------------------------------------------------------------------------

plt.show()