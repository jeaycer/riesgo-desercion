# ==============================================================================
# SELECCIÓN DEL MODELO
# ==============================================================================

from sklearn.ensemble import RandomForestClassifier


def crear_modelo():
    """
    Crea y devuelve un modelo Random Forest configurado.

    Returns:
        RandomForestClassifier: modelo listo para ser entrenado.
    """

    modelo = RandomForestClassifier(
        n_estimators=100,   # Número de árboles del bosque
        random_state=42,    # Garantiza resultados reproducibles
        n_jobs=-1           # Utiliza todos los núcleos del procesador
    )

    print("=" * 60)
    print("MODELO SELECCIONADO")
    print("=" * 60)
    print("Random Forest Classifier")
    print("El modelo está listo para ser entrenado.")

    return modelo