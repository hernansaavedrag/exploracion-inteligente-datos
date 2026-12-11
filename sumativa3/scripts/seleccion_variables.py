from typing import Tuple, List
import pandas as pd


def seleccionar_variables(
    datos: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series, List[str], List[str]]:
    """
    Selecciona el subconjunto preliminar de predictores relevantes y sin fuga de información.

    Parámetros
    ----------
    datos : pd.DataFrame
        DataFrame resultante de `crear_variables(datos)`.

    Retorna
    -------
    Tuple[pd.DataFrame, pd.Series, List[str], List[str]]
        - X: DataFrame con exclusivamente los predictores seleccionados.
        - y: Serie con la variable objetivo ('survived').
        - columnas_numericas: Lista de nombres de columnas numéricas en X.
        - columnas_categoricas: Lista de nombres de columnas categóricas en X.
    """
    assert "survived" in datos.columns, "El DataFrame debe contener la variable objetivo 'survived'."

    y = datos["survived"].copy()

    # Selección fundamentada de predictores (sin fugas, sin IDs, sin redundancias exactas)
    columnas_numericas = [
        "age_imputed",
        "sibsp",
        "parch",
        "family_size",
        "log_fare",
        "log_fare_per_person",
        "edad_imputada",
        "tiene_cubierta",
        "is_alone",
        "is_child",
        "fare_is_zero",
    ]

    columnas_categoricas = [
        "pclass",
        "sex",
        "embarked_clean",
        "family_group",
        "age_group",
        "pclass_sex",
    ]

    # Verificación de existencia en el DataFrame
    faltantes = set(columnas_numericas + columnas_categoricas) - set(datos.columns)
    assert not faltantes, f"Faltan columnas requeridas en el DataFrame: {faltantes}"

    # Garantizar listas disjuntas
    assert set(columnas_numericas).isdisjoint(set(columnas_categoricas)), (
        "Las listas de columnas numéricas y categóricas deben ser disjuntas."
    )

    columnas_seleccionadas = columnas_numericas + columnas_categoricas
    X = datos[columnas_seleccionadas].copy()

    # Asegurar tipado explícito para el pipeline posterior
    for col in columnas_categoricas:
        X[col] = X[col].astype(str)

    assert list(X.columns) == columnas_seleccionadas
    assert len(X.columns) == len(columnas_numericas) + len(columnas_categoricas)

    return X, y, columnas_numericas, columnas_categoricas