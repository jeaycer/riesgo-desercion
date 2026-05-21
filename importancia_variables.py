# ==============================================================================
# IMPORTANCIA DE VARIABLES
# ==============================================================================

import pandas as pd
import matplotlib.pyplot as plt

from entrenamiento_modelo import entrenar_modelo
from preprocesamiento_datos import preprocesar_datos


def analizar_importancia_variables():
    """
    Calcula y visualiza la importancia de las variables del modelo Random Forest.
    """

    print("=" * 60)
    print("IMPORTANCIA DE VARIABLES")
    print("=" * 60)

    # 1. Obtener el modelo entrenado
    modelo, X_test_scaled, y_test = entrenar_modelo()

    # 2. Obtener nuevamente X_train para conocer los nombres de columnas
    X_train_scaled, X_test_scaled, y_train, y_test = preprocesar_datos()
    X, _ = None, None  # Marcador para claridad conceptual

    # Volver a cargar el dataset para obtener los nombres originales
    import pandas as pd
    df = pd.read_csv("dataset.csv")
    nombres_variables = df.drop("Target", axis=1).columns

    # 3. Crear DataFrame con importancias
    importancia = pd.DataFrame({
        "Variable": nombres_variables,
        "Importancia": modelo.feature_importances_
    })

    # 4. Ordenar de mayor a menor
    importancia = importancia.sort_values(
        by="Importancia",
        ascending=False
    )

    # 5. Mostrar las 20 variables más importantes
    print("\nTOP 20 VARIABLES MÁS IMPORTANTES")
    print(importancia.head(20))

    # 6. Graficar
    top_20 = importancia.head(20).sort_values("Importancia")

    plt.figure(figsize=(10, 8))
    plt.barh(top_20["Variable"], top_20["Importancia"])
    plt.title("Top 20 Variables Más Importantes")
    plt.xlabel("Importancia")
    plt.ylabel("Variable")
    plt.tight_layout()
    plt.show()

    return importancia


if __name__ == "__main__":
    analizar_importancia_variables()