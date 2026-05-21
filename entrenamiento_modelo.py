# ==============================================================================
# ENTRENAMIENTO DEL MODELO
# ==============================================================================

# Importar la función que prepara los datos
from preprocesamiento_datos import preprocesar_datos

# Importar la función que crea el modelo
from seleccion_modelo import crear_modelo


def entrenar_modelo():
    """
    Preprocesa los datos, crea el modelo y lo entrena.

    Returns:
        tuple:
            modelo entrenado,
            X_test_scaled,
            y_test
    """

    print("=" * 60)
    print("INICIANDO ENTRENAMIENTO DEL MODELO")
    print("=" * 60)

    # 1. Obtener datos preprocesados
    X_train_scaled, X_test_scaled, y_train, y_test = preprocesar_datos()

    # 2. Crear el modelo
    modelo = crear_modelo()

    # 3. Entrenar el modelo
    modelo.fit(X_train_scaled, y_train)

    print("\n" + "=" * 60)
    print("MODELO ENTRENADO CORRECTAMENTE")
    print("=" * 60)

    # Devolver el modelo entrenado y el conjunto de prueba
    return modelo, X_test_scaled, y_test


# Permite ejecutar el archivo directamente
if __name__ == "__main__":
    entrenar_modelo()