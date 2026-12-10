"""Arquitectura y controles del pipeline de la Fase 4."""

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

SEMILLA = 42
PROPORCION_PRUEBA = 0.20

VARIABLES_PROHIBIDAS = {
    "survived",
    "alive",
    "passenger_id",
    "_merge"
}


def validar_predictores(X, y):
    """Valida la estructura de los predictores y objetivo."""

    assert isinstance(X, pd.DataFrame)
    assert isinstance(y, pd.Series)

    assert len(X) == len(y)
    assert X.index.equals(y.index)
    assert X.index.is_unique
    assert X.columns.is_unique

    assert X.shape[1] > 0

    prohibidas = VARIABLES_PROHIBIDAS.intersection(X.columns)

    assert not prohibidas, (
        f"Predictores prohibidos: {prohibidas}"
    )

    assert y.name == "survived"
    assert not y.isna().any()
    assert set(y.unique()) == {0, 1}

    return True


def particionar_datos(X, y):
    """Genera una particion estratificada reproducible."""

    validar_predictores(X, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=PROPORCION_PRUEBA,
        random_state=SEMILLA,
        stratify=y
    )

    assert len(X_train) + len(X_test) == len(X)

    assert not set(X_train.index).intersection(X_test.index)

    assert set(X_train.index).union(X_test.index) == set(X.index)

    assert X_train.index.equals(y_train.index)
    assert X_test.index.equals(y_test.index)

    return X_train, X_test, y_train, y_test


def validar_matriz(matriz, filas_esperadas):
    """Comprueba dimensiones y valores numericos finitos."""

    if hasattr(matriz, "toarray"):
        matriz = matriz.toarray()

    valores = np.asarray(matriz, dtype=float)

    assert valores.ndim == 2
    assert valores.shape[0] == filas_esperadas
    assert valores.shape[1] > 0
    assert np.isfinite(valores).all()

    return True


def aplicar_preprocesador(preprocesador, X_train, X_test):
    """Ajusta exclusivamente sobre entrenamiento."""

    matriz_train = preprocesador.fit_transform(X_train)

    matriz_test = preprocesador.transform(X_test)

    validar_matriz(matriz_train, len(X_train))
    validar_matriz(matriz_test, len(X_test))

    assert matriz_train.shape[1] == matriz_test.shape[1]

    return matriz_train, matriz_test


def resumen_particion(y, y_train, y_test):
    """Resume la distribucion de la variable objetivo."""

    conjuntos = {
        "Original": y,
        "Entrenamiento": y_train,
        "Prueba": y_test
    }

    registros = []

    for nombre, objetivo in conjuntos.items():

        registros.append({
            "conjunto": nombre,
            "registros": len(objetivo),
            "supervivientes": int(objetivo.sum()),
            "no_supervivientes": int(
                len(objetivo) - objetivo.sum()
            ),
            "supervivencia_pct": round(
                objetivo.mean() * 100, 4
            )
        })

    return pd.DataFrame(registros)


if __name__ == "__main__":

    from cargar_datos import cargar_datos_integrados

    datos = cargar_datos_integrados()

    # Predictores provisionales para validar la arquitectura.
    # No representan la seleccion definitiva de Rodrigo.

    columnas_provisionales = [
        "pclass",
        "sex",
        "age",
        "sibsp",
        "parch",
        "fare",
        "embarked"
    ]

    X = datos[columnas_provisionales].copy()
    y = datos["survived"].copy()

    X_train, X_test, y_train, y_test = particionar_datos(X, y)

    print("SUMATIVA 3 - PIPELINE BASE")
    print("-" * 50)

    print("Predictores provisionales:", X.shape)
    print("Entrenamiento:", X_train.shape)
    print("Prueba:", X_test.shape)
    print("Semilla:", SEMILLA)

    print("\nDISTRIBUCION DE LA VARIABLE OBJETIVO")

    print(
        resumen_particion(
            y, y_train, y_test
        ).to_string(index=False)
    )

    print("\nVALIDACION DE PREDICTORES: OK")
    print("PARTICION ESTRATIFICADA: OK")
    print("CONSERVACION DE REGISTROS: OK")
    print("SEPARACION DE ENTRENAMIENTO Y PRUEBA: OK")
