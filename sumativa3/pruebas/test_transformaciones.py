"""Pruebas automatizadas del módulo de transformaciones (Lenin)."""

from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd
import pytest

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted


BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR / "scripts"))

from cargar_datos import cargar_datos_integrados

from pipeline_final import (
    particionar_datos,
    aplicar_preprocesador
)

from transformaciones import (
    CATEGORIA_FALTANTE,
    ImputadorMedianaPorGrupo,
    crear_preprocesador,
    evaluar_transformacion_log
)


NUMERICAS = ["pclass", "age", "sibsp", "parch", "fare"]
CATEGORICAS = ["sex", "embarked"]


@pytest.fixture(scope="module")
def datos():
    return cargar_datos_integrados()


@pytest.fixture(scope="module")
def particion(datos):
    X = datos[NUMERICAS + CATEGORICAS].copy()
    y = datos["survived"].copy()
    return particionar_datos(X, y)


@pytest.fixture(scope="module")
def ajustado(particion):
    X_train, X_test, _, _ = particion
    preprocesador = crear_preprocesador(NUMERICAS, CATEGORICAS)
    train, test = aplicar_preprocesador(preprocesador, X_train, X_test)
    return preprocesador, train, test


# --- Contrato ---------------------------------------------------------

def test_retorna_column_transformer_sin_ajustar():
    preprocesador = crear_preprocesador(NUMERICAS, CATEGORICAS)

    assert isinstance(preprocesador, ColumnTransformer)

    with pytest.raises(NotFittedError):
        check_is_fitted(preprocesador)


def test_es_clonable_y_serializable():
    preprocesador = crear_preprocesador(NUMERICAS, CATEGORICAS)
    copia = clone(preprocesador)
    assert isinstance(copia, ColumnTransformer)
    assert pickle.loads(pickle.dumps(preprocesador)) is not None


@pytest.mark.parametrize("prohibida", [
    "survived", "alive", "passenger_id", "_merge"
])
def test_rechaza_variables_prohibidas(prohibida):
    with pytest.raises(ValueError):
        crear_preprocesador(NUMERICAS + [prohibida], CATEGORICAS)


def test_rechaza_columnas_en_ambas_listas():
    with pytest.raises(ValueError):
        crear_preprocesador(["age", "fare"], ["fare", "sex"])


def test_rechaza_listas_vacias():
    with pytest.raises(ValueError):
        crear_preprocesador([], [])


# --- Integridad de la salida ------------------------------------------

def test_dimensiones_y_valores_finitos(ajustado, particion):
    _, train, test = ajustado
    X_train, X_test, _, _ = particion

    assert train.shape == (len(X_train), 12)
    assert test.shape == (len(X_test), 12)
    assert list(train.columns) == list(test.columns)
    assert np.isfinite(train.to_numpy(dtype=float)).all()
    assert np.isfinite(test.to_numpy(dtype=float)).all()


def test_indices_preservados(ajustado, particion):
    _, train, test = ajustado
    X_train, X_test, _, _ = particion
    assert train.index.equals(X_train.index)
    assert test.index.equals(X_test.index)


def test_nombres_en_snake_case(ajustado):
    _, train, _ = ajustado
    for nombre in train.columns:
        assert nombre == nombre.lower()
        assert " " not in nombre


# --- Ajuste exclusivo sobre entrenamiento -----------------------------

def test_medianas_aprendidas_solo_con_entrenamiento(ajustado, particion):
    preprocesador, _, _ = ajustado
    X_train, _, _, _ = particion

    imputador = (
        preprocesador.named_transformers_["edad"]
        .named_steps["imputacion"]
    )

    esperadas = X_train.groupby(["pclass", "sex"])["age"].median()

    pd.testing.assert_series_equal(
        imputador.medianas_.sort_index(),
        esperadas.sort_index(),
        check_names=False
    )


def test_escalador_aprende_solo_con_entrenamiento(ajustado, particion):
    preprocesador, train, test = ajustado
    X_train, _, _, _ = particion

    escalador = (
        preprocesador.named_transformers_["numericas"]
        .named_steps["escalamiento"]
    )

    assert np.allclose(
        escalador.mean_,
        X_train[["pclass", "sibsp", "parch"]].mean().to_numpy()
    )

    # Entrenamiento queda centrado; prueba no tiene por qué estarlo.
    assert np.allclose(train[["age", "log_fare", "sibsp"]].mean(), 0,
                       atol=1e-10)
    assert not np.allclose(test[["age", "log_fare", "sibsp"]].mean(), 0,
                           atol=1e-3)


def test_ajuste_con_todo_el_dataset_difiere(datos, ajustado):
    """Evidencia de fuga: ajustar con todos los datos cambia parámetros."""
    preprocesador, _, _ = ajustado

    completo = crear_preprocesador(NUMERICAS, CATEGORICAS)
    completo.fit(datos[NUMERICAS + CATEGORICAS])

    medias_train = (
        preprocesador.named_transformers_["tarifa"]
        .named_steps["escalamiento"].mean_
    )
    medias_todo = (
        completo.named_transformers_["tarifa"]
        .named_steps["escalamiento"].mean_
    )

    assert not np.allclose(medias_train, medias_todo)


# --- Imputación de edad -----------------------------------------------

def test_edades_observadas_no_cambian(particion):
    X_train, X_test, _, _ = particion

    imputador = ImputadorMedianaPorGrupo().fit(X_train)
    resultado = imputador.transform(X_test)["age"]

    observadas = X_test["age"].notna()

    pd.testing.assert_series_equal(
        resultado[observadas],
        X_test.loc[observadas, "age"],
        check_names=False
    )
    assert not resultado.isna().any()


def test_imputa_con_mediana_del_grupo(particion):
    X_train, X_test, _, _ = particion

    imputador = ImputadorMedianaPorGrupo().fit(X_train)
    resultado = imputador.transform(X_test)["age"]

    for indice in X_test.index[X_test["age"].isna()]:
        clave = (X_test.at[indice, "pclass"], X_test.at[indice, "sex"])
        assert resultado.at[indice] == imputador.medianas_.loc[clave]


def test_grupo_no_visto_usa_mediana_global():
    train = pd.DataFrame({
        "age": [10.0, 20.0, 30.0, 40.0],
        "pclass": [1, 1, 2, 2],
        "sex": ["male", "male", "female", "female"]
    })
    test = pd.DataFrame({
        "age": [np.nan],
        "pclass": [3],
        "sex": ["male"]
    })

    imputador = ImputadorMedianaPorGrupo().fit(train)

    assert imputador.transform(test)["age"].iloc[0] == 25.0


def test_indicador_marca_edades_imputadas(ajustado, particion):
    _, train, test = ajustado
    X_train, X_test, _, _ = particion

    assert train["edad_imputada"].sum() == X_train["age"].isna().sum()
    assert test["edad_imputada"].sum() == X_test["age"].isna().sum()
    assert set(train["edad_imputada"].unique()) <= {0, 1}
    assert train["edad_imputada"].sum() + test["edad_imputada"].sum() == 177


def test_imputar_edad_global_opcional(particion):
    X_train, _, _, _ = particion

    preprocesador = crear_preprocesador(
        NUMERICAS, CATEGORICAS, imputar_edad_por_grupo=False
    ).fit(X_train)

    imputador = (
        preprocesador.named_transformers_["edad"]
        .named_steps["imputacion"]
    )

    assert imputador.grupos == ()
    assert imputador.mediana_global_ == X_train["age"].median()


# --- Tarifa -----------------------------------------------------------

def test_log1p_reduce_asimetria_de_tarifa(particion):
    X_train, _, _, _ = particion
    tabla = evaluar_transformacion_log(X_train["fare"])

    assert tabla.loc["log1p", "asimetria"] < 1
    assert tabla.loc["original", "asimetria"] > 4
    assert tabla.loc["log1p", "atipicos_iqr"] < tabla.loc["original", "atipicos_iqr"]


def test_tarifas_cero_se_conservan(particion):
    X_train, X_test, _, _ = particion
    preprocesador = crear_preprocesador(["fare"], []).fit(X_train)
    salida = preprocesador.transform(X_test)

    assert len(salida) == len(X_test)
    assert np.isfinite(salida["log_fare"]).all()


def test_tarifa_negativa_genera_error():
    train = pd.DataFrame({"fare": [1.0, 2.0, -3.0]})
    with pytest.raises(ValueError):
        crear_preprocesador(["fare"], []).fit(train)


def test_tarifa_sin_log_opcional(particion):
    X_train, X_test, _, _ = particion
    salida = crear_preprocesador(
        ["fare"], [], transformar_tarifa=False
    ).fit(X_train).transform(X_test)

    assert list(salida.columns) == ["fare"]


# --- One-Hot ----------------------------------------------------------

def test_one_hot_una_categoria_por_variable(ajustado):
    _, train, test = ajustado

    for prefijo in ["sex_", "embarked_"]:
        columnas = [c for c in train.columns if c.startswith(prefijo)]
        assert (train[columnas].sum(axis=1) == 1).all()


def test_puerto_faltante_como_desconocido(ajustado, particion):
    _, train, _ = ajustado
    X_train, _, _, _ = particion

    columna = f"embarked_{CATEGORIA_FALTANTE}"
    assert columna in train.columns
    assert train[columna].sum() == X_train["embarked"].isna().sum()


def test_categoria_no_vista_no_falla(ajustado, particion):
    preprocesador, _, _ = ajustado
    _, X_test, _, _ = particion

    nuevo = X_test.head(1).copy()
    nuevo["embarked"] = "Z"

    salida = preprocesador.transform(nuevo)
    columnas = [c for c in salida.columns if c.startswith("embarked_")]

    assert (salida[columnas].to_numpy() == 0).all()


def test_pclass_puede_ser_categorica(particion):
    X_train, X_test, _, _ = particion

    preprocesador = crear_preprocesador(
        ["age", "fare"], ["pclass", "sex", "embarked"]
    ).fit(X_train)

    salida = preprocesador.transform(X_test)

    assert {"pclass_1", "pclass_2", "pclass_3"} <= set(salida.columns)
    assert not salida.isna().any().any()


def test_booleanos_como_numericos(datos):
    X = datos[["alone", "adult_male", "fare"]]
    salida = crear_preprocesador(
        ["alone", "adult_male", "fare"], []
    ).fit_transform(X)

    assert np.isfinite(salida.to_numpy(dtype=float)).all()
