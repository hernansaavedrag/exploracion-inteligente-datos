"""Pruebas de integracion grupal - Sumativa 3."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from sklearn.base import clone

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "scripts"))

from pipeline_grupal import (
    ejecutar_pipeline,
    crear_variables_definitivas,
    seleccionar_variables_definitivas,
    NUMERICAS,
    CATEGORICAS
)


@pytest.fixture(scope="module")
def resultado():
    return ejecutar_pipeline()


def test_01_conservacion_registros(resultado):
    assert resultado["datos"].shape == (891, 24)
    assert resultado["derivados"].shape == (891, 29)


def test_02_fuente_original_intacta(resultado):
    datos = resultado["datos"]
    derivados = resultado["derivados"]

    pd.testing.assert_frame_equal(
        datos,
        derivados[datos.columns]
    )


def test_03_identificadores_unicos(resultado):
    assert resultado["derivados"]["passenger_id"].is_unique


def test_04_conservacion_objetivo(resultado):
    assert resultado["y"].sum() == 342
    assert len(resultado["y"]) == 891


def test_05_family_size(resultado):
    df = resultado["derivados"]

    esperado = df["sibsp"] + df["parch"] + 1

    np.testing.assert_array_equal(
        df["family_size"], esperado
    )


def test_06_tarifa_por_persona(resultado):
    df = resultado["derivados"]

    esperado = np.log1p(
        df["fare"] / df["family_size"]
    )

    np.testing.assert_allclose(
        df["log_fare_per_person"], esperado
    )


def test_07_indicadores_binarios(resultado):
    df = resultado["derivados"]

    np.testing.assert_array_equal(
        df["tiene_cubierta"],
        df["deck"].notna().astype(int)
    )

    np.testing.assert_array_equal(
        df["fare_is_zero"],
        (df["fare"] == 0).astype(int)
    )


def test_08_interaccion_clase_sexo(resultado):
    df = resultado["derivados"]

    esperado = (
        "C" + df["pclass"].astype(str)
        + "_" + df["sex"].astype(str)
    )

    np.testing.assert_array_equal(
        df["pclass_sex"], esperado
    )


def test_09_ingenieria_independiente_objetivo(resultado):
    datos = resultado["datos"].copy()

    datos["survived"] = 1 - datos["survived"]

    derivados = crear_variables_definitivas(datos)

    X, _, _, _ = seleccionar_variables_definitivas(
        derivados
    )

    pd.testing.assert_frame_equal(
        X, resultado["X"]
    )


def test_10_seleccion_definitiva(resultado):
    assert resultado["X"].shape == (891, 10)

    assert list(resultado["X"].columns) == (
        NUMERICAS + CATEGORICAS
    )

    assert not set(NUMERICAS) & set(CATEGORICAS)


def test_11_ausencia_predictores_prohibidos(resultado):
    prohibidos = {
        "survived",
        "alive",
        "passenger_id",
        "_merge",
        "age_imputed",
        "edad_imputada",
        "log_fare"
    }

    assert not prohibidos & set(resultado["X"].columns)


def test_12_faltantes_antes_particion(resultado):
    X = resultado["X"]

    assert X["age"].isna().sum() == 177
    assert X["embarked"].isna().sum() == 2
    assert X.isna().sum().sum() == 179


def test_13_particiones_disjuntas(resultado):
    train = resultado["X_train"]
    test = resultado["X_test"]

    assert train.shape == (712, 10)
    assert test.shape == (179, 10)

    assert set(train.index).isdisjoint(test.index)

    assert set(train.index) | set(test.index) == (
        set(resultado["X"].index)
    )


def test_14_estratificacion(resultado):
    assert resultado["y_train"].sum() == 273
    assert resultado["y_test"].sum() == 69

    original = resultado["y"].mean()

    assert abs(
        resultado["y_train"].mean() - original
    ) < 0.01

    assert abs(
        resultado["y_test"].mean() - original
    ) < 0.01


def test_15_medianas_solo_entrenamiento(resultado):
    pre = resultado["preprocesador"]

    imputador = (
        pre.named_transformers_["edad"]
        .named_steps["imputacion"]
    )

    esperadas = (
        resultado["X_train"]
        .groupby(["pclass", "sex"])["age"]
        .median()
    )

    pd.testing.assert_series_equal(
        imputador.medianas_.sort_index(),
        esperadas.sort_index(),
        check_names=False,
        check_dtype=False
    )

    assert np.isclose(
        imputador.mediana_global_,
        resultado["X_train"]["age"].median()
    )


def test_16_escalamiento_tarifa_solo_train(resultado):
    pre = resultado["preprocesador"]

    escalador = (
        pre.named_transformers_["tarifa"]
        .named_steps["escalamiento"]
    )

    tarifa_train = np.log1p(
        resultado["X_train"]["fare"]
    )

    np.testing.assert_allclose(
        escalador.mean_,
        [tarifa_train.mean()]
    )

    np.testing.assert_allclose(
        escalador.var_,
        [tarifa_train.var(ddof=0)]
    )


def test_17_indicador_edad_correcto(resultado):
    for conjunto in ["train", "test"]:

        X = resultado[f"X_{conjunto}"]
        Xt = resultado[f"Xt_{conjunto}"]

        np.testing.assert_array_equal(
            Xt["edad_imputada"],
            X["age"].isna().astype(int)
        )


def test_18_matrices_finales_finitas(resultado):
    train = resultado["Xt_train"]
    test = resultado["Xt_test"]

    assert train.shape == (712, 22)
    assert test.shape == (179, 22)

    assert np.isfinite(np.asarray(train)).all()
    assert np.isfinite(np.asarray(test)).all()

    assert train.index.equals(
        resultado["X_train"].index
    )

    assert test.index.equals(
        resultado["X_test"].index
    )


def test_19_caracteristicas_finales(resultado):
    nombres = resultado["nombres"]

    assert len(nombres) == 22
    assert len(set(nombres)) == 22

    assert list(
        resultado["Xt_train"].columns
    ) == nombres

    assert list(
        resultado["Xt_test"].columns
    ) == nombres

    assert nombres.count("edad_imputada") == 1
    assert nombres.count("log_fare") == 1


def test_20_prueba_no_modifica_aprendizaje(resultado):
    pre = clone(resultado["preprocesador"])

    X_train = resultado["X_train"]
    X_test = resultado["X_test"].copy()

    pre.fit(X_train)

    imputador = (
        pre.named_transformers_["edad"]
        .named_steps["imputacion"]
    )

    medianas_antes = imputador.medianas_.copy()

    escalador = (
        pre.named_transformers_["tarifa"]
        .named_steps["escalamiento"]
    )

    media_antes = escalador.mean_.copy()

    # Alteracion artificial del conjunto de prueba.
    X_test["age"] = X_test["age"] + 1000
    X_test["fare"] = X_test["fare"] + 100000

    transformado = pre.transform(X_test)

    pd.testing.assert_series_equal(
        imputador.medianas_,
        medianas_antes
    )

    np.testing.assert_array_equal(
        escalador.mean_,
        media_antes
    )

    assert np.isfinite(
        np.asarray(transformado)
    ).all()
