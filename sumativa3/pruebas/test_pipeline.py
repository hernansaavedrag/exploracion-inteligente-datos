"""Pruebas automatizadas de integridad y reproducibilidad."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer


BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR / "scripts"))

from cargar_datos import (
    cargar_titanic,
    cargar_geonames,
    cargar_datos_integrados
)

from pipeline_final import (
    validar_predictores,
    particionar_datos,
    validar_matriz,
    aplicar_preprocesador
)


@pytest.fixture(scope="module")
def datos():
    return cargar_datos_integrados()


@pytest.fixture
def xy(datos):

    columnas = [
        "pclass",
        "sex",
        "age",
        "sibsp",
        "parch",
        "fare",
        "embarked"
    ]

    return (
        datos[columnas].copy(),
        datos["survived"].copy()
    )


# BLOQUE 1 - INTEGRIDAD DE FUENTES

def test_dimensiones_titanic():

    original = cargar_titanic()

    assert original.shape == (891, 15)


def test_dimension_geonames():

    puertos = cargar_geonames()

    assert puertos.shape == (3, 8)
    assert puertos["embarked"].is_unique


def test_dimensiones_integracion(datos):

    assert datos.shape == (891, 24)


def test_identificadores_unicos(datos):

    assert datos["passenger_id"].is_unique
    assert datos["passenger_id"].notna().all()


def test_conservacion_supervivientes(datos):

    assert datos["survived"].sum() == 342
    assert set(datos["survived"].unique()) == {0, 1}


def test_cobertura_geonames(datos):

    assert datos["_merge"].eq("both").sum() == 889
    assert datos["_merge"].eq("left_only").sum() == 2


def test_conservacion_faltantes_originales(datos):

    assert datos["age"].isna().sum() == 177
    assert datos["embarked"].isna().sum() == 2


# BLOQUE 2 - PREDICTORES Y FUGA DE INFORMACION

def test_predictores_validos(xy):

    X, y = xy

    assert validar_predictores(X, y)


@pytest.mark.parametrize(
    "variable",
    ["survived", "alive", "passenger_id", "_merge"]
)
def test_rechazar_predictores_prohibidos(xy, variable):

    X, y = xy

    X[variable] = 1

    with pytest.raises(AssertionError):
        validar_predictores(X, y)


# BLOQUE 3 - PARTICION Y REPRODUCIBILIDAD

def test_dimensiones_particion(xy):

    X, y = xy

    X_train, X_test, y_train, y_test = particionar_datos(X, y)

    assert len(X_train) == 712
    assert len(X_test) == 179
    assert len(y_train) + len(y_test) == 891


def test_particiones_disjuntas(xy):

    X, y = xy

    X_train, X_test, _, _ = particionar_datos(X, y)

    assert not set(X_train.index).intersection(X_test.index)

    assert set(X_train.index).union(X_test.index) == set(X.index)


def test_estratificacion(xy):

    X, y = xy

    _, _, y_train, y_test = particionar_datos(X, y)

    assert abs(y_train.mean() - y.mean()) < 0.01
    assert abs(y_test.mean() - y.mean()) < 0.01


def test_reproducibilidad_particion(xy):

    X, y = xy

    primera = particionar_datos(X, y)
    segunda = particionar_datos(X, y)

    for a, b in zip(primera, segunda):

        if isinstance(a, pd.DataFrame):
            pd.testing.assert_frame_equal(a, b)
        else:
            pd.testing.assert_series_equal(a, b)


# BLOQUE 4 - PREPROCESAMIENTO

def test_matriz_finita():

    matriz = np.array([
        [1.0, 2.0],
        [3.0, 4.0]
    ])

    assert validar_matriz(matriz, 2)


def test_rechazar_matriz_no_finita():

    matriz = np.array([
        [1.0, np.nan],
        [2.0, np.inf]
    ])

    with pytest.raises(AssertionError):
        validar_matriz(matriz, 2)


def test_ajuste_exclusivo_entrenamiento():

    X_train = pd.DataFrame({
        "valor": [1.0, 2.0, 3.0, 4.0]
    })

    X_test = pd.DataFrame({
        "valor": [1000.0, 2000.0]
    })

    preprocesador = ColumnTransformer([
        ("numericas", StandardScaler(), ["valor"])
    ])

    train, test = aplicar_preprocesador(
        preprocesador,
        X_train,
        X_test
    )

    scaler = preprocesador.named_transformers_["numericas"]

    # La media aprendida debe corresponder solo
    # al conjunto de entrenamiento: 2.5.

    assert np.isclose(scaler.mean_[0], 2.5)

    assert np.isclose(train.mean(), 0.0)

    assert train.shape == (4, 1)
    assert test.shape == (2, 1)


def test_preprocesamiento_completo(xy):

    X, y = xy

    X_train, X_test, _, _ = particionar_datos(X, y)

    numericas = Pipeline([
        ("imputacion", SimpleImputer(strategy="median")),
        ("escalamiento", StandardScaler())
    ])

    categoricas = Pipeline([
        ("imputacion", SimpleImputer(strategy="most_frequent")),
        ("codificacion", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    preprocesador = ColumnTransformer([
        (
            "numericas",
            numericas,
            ["pclass", "age", "sibsp", "parch", "fare"]
        ),
        (
            "categoricas",
            categoricas,
            ["sex", "embarked"]
        )
    ])

    train, test = aplicar_preprocesador(
        preprocesador,
        X_train,
        X_test
    )

    assert train.shape[0] == 712
    assert test.shape[0] == 179

    assert train.shape[1] == test.shape[1]

    assert np.isfinite(train).all()
    assert np.isfinite(test).all()
