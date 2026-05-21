# ==============================================================
# ARCHIVO: graficas.py
# ==============================================================
#
# En este archivo colocamos todas las funciones relacionadas
# con las visualizaciones.
#
# ==============================================================

# ==============================================================
# 5. VISUALIZACIONES GRÁFICAS
# ==============================================================
#
# Estas gráficas permiten interpretar visualmente:
# - La distribución de la variable objetivo (Target)
# - La distribución de edades
# - La edad según resultado académico
# - La distribución por género
# - La relación entre beca y resultado académico
# - La relación entre deudas y resultado académico
#
# ==============================================================

import matplotlib.pyplot as plt
import seaborn as sns

"""
    Genera todas las gráficas del análisis exploratorio.

    Parámetros:
        df (DataFrame): Dataset cargado con pandas.
"""

def mostrar_graficas(df):
    # Configuración general de estilo
    sns.set(style="whitegrid")
    plt.rcParams["figure.figsize"] = (8, 5)

    # --------------------------------------------------------------
    # 1. DISTRIBUCIÓN DE LA VARIABLE TARGET
    # --------------------------------------------------------------
    # Permite visualizar cuántos estudiantes:
    # - Desertaron (Dropout)
    # - Continúan inscritos (Enrolled)
    # - Se graduaron (Graduate)
    # --------------------------------------------------------------

    plt.figure()
    sns.countplot(data=df, x="Target")
    plt.title("Distribución de la Variable Objetivo (Target)")
    plt.xlabel("Resultado Académico")
    plt.ylabel("Número de Estudiantes")
    plt.show()


    # --------------------------------------------------------------
    # 2. HISTOGRAMA DE EDAD
    # --------------------------------------------------------------
    # Muestra la frecuencia de edades al momento de inscripción.
    # --------------------------------------------------------------

    plt.figure()
    sns.histplot(
        data=df,
        x="Age at enrollment",
        bins=20,
        kde=True
    )
    plt.title("Distribución de Edad al Ingreso")
    plt.xlabel("Edad")
    plt.ylabel("Frecuencia")
    plt.show()


    # --------------------------------------------------------------
    # 3. BOXPLOT DE EDAD POR TARGET
    # --------------------------------------------------------------
    # Permite comparar:
    # - Mediana
    # - Cuartiles
    # - Valores atípicos
    # --------------------------------------------------------------

    plt.figure()
    sns.boxplot(
        data=df,
        x="Target",
        y="Age at enrollment"
    )
    plt.title("Edad por Resultado Académico")
    plt.xlabel("Resultado Académico")
    plt.ylabel("Edad")
    plt.show()


    # --------------------------------------------------------------
    # 4. DISTRIBUCIÓN POR GÉNERO
    # --------------------------------------------------------------
    # Gender:
    # 0 = Femenino
    # 1 = Masculino
    # --------------------------------------------------------------

    plt.figure()
    sns.countplot(data=df, x="Gender")
    plt.title("Distribución por Género")
    plt.xlabel("Género (0=Femenino, 1=Masculino)")
    plt.ylabel("Número de Estudiantes")
    plt.show()


    # --------------------------------------------------------------
    # 5. ESTUDIANTES CON BECA
    # --------------------------------------------------------------
    # Scholarship holder:
    # 0 = No
    # 1 = Sí
    # --------------------------------------------------------------

    plt.figure()
    sns.countplot(data=df, x="Scholarship holder")
    plt.title("Estudiantes con Beca")
    plt.xlabel("Beca (0=No, 1=Sí)")
    plt.ylabel("Número de Estudiantes")
    plt.show()


    # --------------------------------------------------------------
    # 6. ESTUDIANTES CON ADEUDOS
    # --------------------------------------------------------------
    # Debtor:
    # 0 = No
    # 1 = Sí
    # --------------------------------------------------------------

    plt.figure()
    sns.countplot(data=df, x="Debtor")
    plt.title("Estudiantes con Adeudos")
    plt.xlabel("Adeudo (0=No, 1=Sí)")
    plt.ylabel("Número de Estudiantes")
    plt.show()


    # --------------------------------------------------------------
    # 7. NECESIDADES EDUCATIVAS ESPECIALES
    # --------------------------------------------------------------
    # Educational special needs:
    # 0 = No
    # 1 = Sí
    # --------------------------------------------------------------

    plt.figure()
    sns.countplot(data=df, x="Educational special needs")
    plt.title("Necesidades Educativas Especiales")
    plt.xlabel("Necesidades Especiales (0=No, 1=Sí)")
    plt.ylabel("Número de Estudiantes")
    plt.show()


    # --------------------------------------------------------------
    # 8. TARGET SEGÚN BECA
    # --------------------------------------------------------------
    # Permite observar si los estudiantes con beca tienen
    # menor probabilidad de desertar.
    # --------------------------------------------------------------

    plt.figure(figsize=(10, 6))
    sns.countplot(
        data=df,
        x="Scholarship holder",
        hue="Target"
    )
    plt.title("Resultado Académico según Beca")
    plt.xlabel("Beca (0=No, 1=Sí)")
    plt.ylabel("Número de Estudiantes")
    plt.legend(title="Target")
    plt.show()


    # --------------------------------------------------------------
    # 9. TARGET SEGÚN ADEUDOS
    # --------------------------------------------------------------
    # Permite observar si tener deudas está relacionado
    # con la deserción escolar.
    # --------------------------------------------------------------

    plt.figure(figsize=(10, 6))
    sns.countplot(
        data=df,
        x="Debtor",
        hue="Target"
    )
    plt.title("Resultado Académico según Adeudos")
    plt.xlabel("Adeudos (0=No, 1=Sí)")
    plt.ylabel("Número de Estudiantes")
    plt.legend(title="Target")
    plt.show()


    # --------------------------------------------------------------
    # 10. MATRIZ DE CORRELACIÓN
    # --------------------------------------------------------------
    # Analiza la relación entre variables numéricas.
    # El código verifica automáticamente qué columnas existen
    # en el dataset para evitar errores.
    # --------------------------------------------------------------

    plt.figure(figsize=(12, 8))

    # Lista de columnas que nos interesa analizar
    variables_numericas = [
        "Age at enrollment",
        "Previous qualification (grade)",
        "Admission grade",
        "Curricular units 1st sem (approved)",
        "Curricular units 2nd sem (approved)"
    ]

    # Filtrar únicamente las columnas que sí existen en el DataFrame
    columnas_existentes = [
        col for col in variables_numericas
        if col in df.columns
    ]

    print("\nColumnas encontradas para la matriz de correlación:")
    print(columnas_existentes)

    # Verificar que existan al menos dos columnas
    if len(columnas_existentes) >= 2:

        # Calcular matriz de correlación
        matriz_correlacion = df[columnas_existentes].corr()

        # Dibujar heatmap
        sns.heatmap(
            matriz_correlacion,
            annot=True,
            cmap="coolwarm",
            fmt=".2f"
        )

        plt.title("Matriz de Correlación")
        plt.show()

    else:
        print(
            "No hay suficientes columnas numéricas "
            "para generar la matriz de correlación."
        )