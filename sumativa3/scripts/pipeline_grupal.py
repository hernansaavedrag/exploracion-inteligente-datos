"""Pipeline grupal definitivo - Sumativa 3, Fase 4."""

import numpy as np
import pandas as pd

from cargar_datos import cargar_datos_integrados
from transformaciones import crear_preprocesador
from pipeline_final import (
    particionar_datos,
    aplicar_preprocesador,
    resumen_particion,
    validar_predictores
)

NUMERICAS = [
    "age",
    "fare",
    "family_size",
    "log_fare_per_person",
    "tiene_cubierta",
    "fare_is_zero"
]

CATEGORICAS = [
    "pclass",
    "sex",
    "embarked",
    "pclass_sex"
]


def crear_variables_definitivas(datos):
    """Construye caracteristicas sin aprender parametros globales."""

    df = datos.copy(deep=True)

    df["family_size"] = df["sibsp"] + df["parch"] + 1

    df["log_fare_per_person"] = np.log1p(
        df["fare"] / df["family_size"]
    )

    df["tiene_cubierta"] = df["deck"].notna().astype(int)

    df["fare_is_zero"] = (df["fare"] == 0).astype(int)

    df["pclass_sex"] = (
        "C" + df["pclass"].astype(str)
        + "_" + df["sex"].astype(str)
    )

    assert len(df) == len(datos)

    pd.testing.assert_frame_equal(
        df[datos.columns],
        datos
    )

    return df


def seleccionar_variables_definitivas(datos):
    """Seleccion preliminar fija y documentada."""

    X = datos[NUMERICAS + CATEGORICAS].copy()
    y = datos["survived"].copy()

    validar_predictores(X, y)

    return X, y, NUMERICAS.copy(), CATEGORICAS.copy()


def ejecutar_pipeline():
    """Integra las tres contribuciones metodologicas."""

    datos = cargar_datos_integrados()

    derivados = crear_variables_definitivas(datos)

    X, y, numericas, categoricas = (
        seleccionar_variables_definitivas(derivados)
    )

    X_train, X_test, y_train, y_test = (
        particionar_datos(X, y)
    )

    preprocesador = crear_preprocesador(
        numericas,
        categoricas
    )

    Xt_train, Xt_test = aplicar_preprocesador(
        preprocesador,
        X_train,
        X_test
    )

    nombres = list(
        preprocesador.get_feature_names_out()
    )

    assert len(nombres) == Xt_train.shape[1]
    assert len(nombres) == len(set(nombres))
    assert len(X_train) + len(X_test) == len(datos)
    assert y_train.sum() + y_test.sum() == y.sum()

    return {
        "datos": datos,
        "derivados": derivados,
        "X": X,
        "y": y,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "Xt_train": Xt_train,
        "Xt_test": Xt_test,
        "preprocesador": preprocesador,
        "nombres": nombres,
        "resumen": resumen_particion(
            y, y_train, y_test
        )
    }


if __name__ == "__main__":

    r = ejecutar_pipeline()

    print("SUMATIVA 3 - PIPELINE GRUPAL")
    print("=" * 55)

    for clave in [
        "datos", "derivados", "X",
        "X_train", "X_test",
        "Xt_train", "Xt_test"
    ]:
        print(f"{clave}: {r[clave].shape}")

    print("\nDISTRIBUCION DEL OBJETIVO")
    print(r["resumen"].to_string(index=False))

    print("\nCARACTERISTICAS FINALES")

    for i, nombre in enumerate(r["nombres"], 1):
        print(f"{i:02d}. {nombre}")

    print("\nPIPELINE GRUPAL: OK")
