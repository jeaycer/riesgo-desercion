# ==============================================================================
# PROYECTO: PREDICCIÓN DE DESERCIÓN ESTUDIANTIL
# DATASET: Predict Students' Dropout and Academic Success (UCI)
#
# ARCHIVO 3:
#   03_preprocesamiento_datos.py
#
# OBJETIVO:
#   1. Verificar valores faltantes.
#   2. Detectar valores atípicos (outliers) con el método IQR.
#   3. Visualizar outliers mediante boxplots.
#   4. Eliminar columnas descriptivas creadas para el análisis.
#   5. Separar variables predictoras (X) y variable objetivo (y).
#   6. Codificar la variable objetivo.
#   7. Dividir los datos en entrenamiento y prueba.
#   8. Estandarizar las variables numéricas.
#
# RESULTADO FINAL:
#   X_train_scaled, X_test_scaled, y_train, y_test
#
# ==============================================================================


# ------------------------------------------------------------------------------
# 1. IMPORTACIÓN DE LIBRERÍAS
# ------------------------------------------------------------------------------

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

def preprocesar_datos():

    # ------------------------------------------------------------------------------
    # 2. CARGA DEL DATASET
    # ------------------------------------------------------------------------------
    # Se carga el archivo original del dataset.

    df = pd.read_csv("dataset.csv")

    print("=" * 70)
    print("DATASET CARGADO CORRECTAMENTE")
    print("=" * 70)
    print(f"Registros: {df.shape[0]}")
    print(f"Variables: {df.shape[1]}")


    # ------------------------------------------------------------------------------
    # 3. VERIFICACIÓN DE VALORES NULOS
    # ------------------------------------------------------------------------------
    # Se cuentan los valores faltantes por columna y el total general.

    print("\n" + "=" * 70)
    print("VERIFICACIÓN DE VALORES NULOS")
    print("=" * 70)

    nulos_por_columna = df.isnull().sum()
    total_nulos = nulos_por_columna.sum()

    print(f"Total de valores nulos en el dataset: {total_nulos}")

    if total_nulos == 0:
        print("No existen valores faltantes.")
    else:
        print("\nColumnas con valores nulos:")
        print(nulos_por_columna[nulos_por_columna > 0])


    # ------------------------------------------------------------------------------
    # 4. DETECCIÓN DE VALORES ATÍPICOS (OUTLIERS)
    # ------------------------------------------------------------------------------
    # Se utiliza el método del Rango Intercuartílico (IQR):
    #
    # IQR = Q3 - Q1
    #
    # Un valor es atípico si:
    #   x < Q1 - 1.5 * IQR
    #   x > Q3 + 1.5 * IQR
    #
    # Variables seleccionadas:
    #   - Age at enrollment
    #   - Admission grade
    #   - Previous qualification (grade)
    # ------------------------------------------------------------------------------

    print("\n" + "=" * 70)
    print("DETECCIÓN DE VALORES ATÍPICOS")
    print("=" * 70)

    variables_numericas = [
        "Age at enrollment",
        "Admission grade",
        "Previous qualification (grade)"
    ]

    for variable in variables_numericas:

        if variable in df.columns:

            print("\n" + "-" * 70)
            print(f"Variable analizada: {variable}")
            print("-" * 70)

            # Calcular cuartiles
            q1 = df[variable].quantile(0.25)
            q3 = df[variable].quantile(0.75)

            # Calcular IQR
            iqr = q3 - q1

            # Límites para detectar outliers
            limite_inferior = q1 - 1.5 * iqr
            limite_superior = q3 + 1.5 * iqr

            # Filtrar valores atípicos
            outliers = df[
                (df[variable] < limite_inferior) |
                (df[variable] > limite_superior)
            ]

            # Mostrar resultados
            print(f"Q1 (25%): {q1:.2f}")
            print(f"Q3 (75%): {q3:.2f}")
            print(f"IQR: {iqr:.2f}")
            print(f"Límite inferior: {limite_inferior:.2f}")
            print(f"Límite superior: {limite_superior:.2f}")
            print(f"Número de valores atípicos: {len(outliers)}")

            # ----------------------------------------------------------------------
            # BOXPLOT
            # ----------------------------------------------------------------------
            # El boxplot muestra:
            #   - Caja: rango entre Q1 y Q3
            #   - Línea central: mediana
            #   - Puntos externos: valores atípicos
            # ----------------------------------------------------------------------

            plt.figure(figsize=(8, 4))
            sns.boxplot(x=df[variable])
            plt.title(f"Boxplot de {variable}")
            plt.xlabel(variable)
            plt.show()


    # ------------------------------------------------------------------------------
    # 5. ELIMINAR COLUMNAS DESCRIPTIVAS (SI EXISTEN)
    # ------------------------------------------------------------------------------
    # Estas columnas se utilizan únicamente para el análisis exploratorio y no deben
    # incluirse en el entrenamiento del modelo.

    columnas_descriptivas = [
        "Marital status label",
        "Gender label",
        "Debtor label",
        "Scholarship holder label",
        "Tuition fees up to date label",
        "International label",
        "Educational special needs label"
    ]

    for columna in columnas_descriptivas:
        if columna in df.columns:
            df.drop(columns=columna, inplace=True)


    # ------------------------------------------------------------------------------
    # 6. SEPARAR VARIABLES PREDICTORAS Y VARIABLE OBJETIVO
    # ------------------------------------------------------------------------------

    X = df.drop("Target", axis=1)
    y = df["Target"]

    print("\n" + "=" * 70)
    print("SEPARACIÓN DE VARIABLES")
    print("=" * 70)
    print(f"Número de variables predictoras: {X.shape[1]}")
    print(f"Número de registros: {X.shape[0]}")


    # ------------------------------------------------------------------------------
    # 7. CODIFICACIÓN DE LA VARIABLE OBJETIVO
    # ------------------------------------------------------------------------------
    # Conversión típica (dependiendo del orden alfabético):
    #   Dropout  -> 0
    #   Enrolled -> 1
    #   Graduate -> 2

    print("\n" + "=" * 70)
    print("CODIFICACIÓN DE LA VARIABLE OBJETIVO")
    print("=" * 70)

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    for indice, clase in enumerate(label_encoder.classes_):
        print(f"{clase} -> {indice}")


    # ------------------------------------------------------------------------------
    # 8. DIVISIÓN EN ENTRENAMIENTO Y PRUEBA
    # ------------------------------------------------------------------------------
    # 80% entrenamiento
    # 20% prueba
    #
    # stratify=y_encoded mantiene la proporción de clases.

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.20,
        random_state=42,
        stratify=y_encoded
    )

    print("\n" + "=" * 70)
    print("DIVISIÓN DEL DATASET")
    print("=" * 70)
    print(f"X_train: {X_train.shape}")
    print(f"X_test : {X_test.shape}")
    print(f"y_train: {y_train.shape}")
    print(f"y_test : {y_test.shape}")


    # ------------------------------------------------------------------------------
    # 9. ESTANDARIZACIÓN DE VARIABLES
    # ------------------------------------------------------------------------------
    # StandardScaler transforma cada variable para que tenga:
    #   - Media = 0
    #   - Desviación estándar = 1
    #
    # Fórmula:
    # z = (x - media) / desviación estándar
    #
    # Esto es importante para algoritmos sensibles a la escala como:
    #   - KNN
    #   - SVM
    #   - Regresión logística
    #   - Redes neuronales

    scaler = StandardScaler()

    # Ajustar únicamente con el conjunto de entrenamiento
    X_train_scaled = scaler.fit_transform(X_train)

    # Aplicar la misma transformación al conjunto de prueba
    X_test_scaled = scaler.transform(X_test)


    # ------------------------------------------------------------------------------
    # 10. VERIFICACIÓN FINAL
    # ------------------------------------------------------------------------------

    print("\n" + "=" * 70)
    print("PREPROCESAMIENTO FINALIZADO CORRECTAMENTE")
    print("=" * 70)
    print(f"X_train_scaled: {X_train_scaled.shape}")
    print(f"X_test_scaled : {X_test_scaled.shape}")
    print()
    print("Los datos están listos para entrenar modelos de Machine Learning.")
    print("=" * 70)

    return X_train_scaled, X_test_scaled, y_train, y_test