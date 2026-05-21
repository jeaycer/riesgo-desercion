# ==============================================================================
# EVALUACIÓN DEL MODELO
# ==============================================================================

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from entrenamiento_modelo import entrenar_modelo


def evaluar_modelo():
    """
    Evalúa el modelo entrenado utilizando el conjunto de prueba.
    """

    print("=" * 60)
    print("EVALUACIÓN DEL MODELO")
    print("=" * 60)

    # 1. Obtener modelo entrenado y datos de prueba
    modelo, X_test_scaled, y_test = entrenar_modelo()

    # 2. Realizar predicciones
    y_pred = modelo.predict(X_test_scaled)

    # 3. Accuracy
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\nAccuracy (Exactitud): {accuracy:.4f}")
    print(f"Accuracy (%): {accuracy * 100:.2f}%")

    # 4. Reporte de clasificación
    print("\nREPORTE DE CLASIFICACIÓN")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["Dropout", "Enrolled", "Graduate"]
    ))

    # 5. Matriz de confusión
    matriz = confusion_matrix(y_test, y_pred)

    print("MATRIZ DE CONFUSIÓN")
    print(matriz)

    # 6. Visualización
    plt.figure(figsize=(8, 6))

    sns.heatmap(
        matriz,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Dropout", "Enrolled", "Graduate"],
        yticklabels=["Dropout", "Enrolled", "Graduate"]
    )

    plt.title("Matriz de Confusión")
    plt.xlabel("Predicción")
    plt.ylabel("Valor Real")
    plt.show()


# Permite ejecutar el archivo directamente
if __name__ == "__main__":
    evaluar_modelo()