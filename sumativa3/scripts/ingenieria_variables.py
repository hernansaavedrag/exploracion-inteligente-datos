import numpy as np
import pandas as pd


def crear_variables(datos: pd.DataFrame) -> pd.DataFrame:
    """
    Construye variables derivadas deterministas e independientes de la variable objetivo.

    Parámetros
    ----------
    datos : pd.DataFrame
        DataFrame integrado con datos de Titanic y GeoNames (891 registros).

    Retorna
    -------
    pd.DataFrame
        Copia del DataFrame original con las nuevas características incorporadas,
        conservando todos los registros, identificadores y la variable objetivo.
    """
    df = datos.copy(deep=True)

    # 1. Indicadores de valores faltantes estructurales (Fase 2/3)
    df["edad_imputada"] = df["age"].isna().astype(int)
    df["tiene_cubierta"] = df["deck"].notna().astype(int)
    df["puerto_desconocido"] = df["embarked"].isna().astype(int)

    # 2. Imputación determinista de edad por mediana de clase y sexo (Fase 2/3)
    # Nota: En un flujo con partición train/test estricta, si se recalcula la mediana,
    # debe ajustarse solo en train; aquí se aplica la regla determinista acordada en Fase 2.
    medianas_edad = df.groupby(["pclass", "sex"])["age"].transform("median")
    df["age_imputed"] = df["age"].fillna(medianas_edad)

    # 3. Estructura familiar (Fase 2/3 + extensiones)
    df["family_size"] = df["sibsp"] + df["parch"] + 1
    df["is_alone"] = (df["family_size"] == 1).astype(int)
    df["has_sibsp"] = (df["sibsp"] > 0).astype(int)
    df["has_parch"] = (df["parch"] > 0).astype(int)

    df["family_group"] = pd.cut(
        df["family_size"],
        bins=[0, 1, 4, np.inf],
        labels=["Solo (1)", "Familia pequeña (2-4)", "Familia numerosa (5+)"],
        ordered=True,
    ).astype(str)

    # 4. Transformación monetaria y tarifa relativa por integrante (Fase 2/3 + nueva)
    df["log_fare"] = np.log1p(df["fare"])
    df["fare_is_zero"] = (df["fare"] == 0).astype(int)
    df["fare_per_person"] = df["fare"] / df["family_size"]
    df["log_fare_per_person"] = np.log1p(df["fare_per_person"])

    # 5. Segmentación demográfica determinista (sin depender de 'who' para evitar ambigüedad)
    df["is_child"] = (df["age_imputed"] < 16).astype(int)
    df["age_group"] = pd.cut(
        df["age_imputed"],
        bins=[0, 12, 17, 35, 60, np.inf],
        labels=["Niño (0-12)", "Adolescente (13-17)", "Adulto joven (18-35)", "Adulto (36-60)", "Mayor (60+)"],
        ordered=True,
    ).astype(str)

    # 6. Interacción socioeconómica-demográfica (Clase x Sexo)
    df["pclass_sex"] = "C" + df["pclass"].astype(str) + "_" + df["sex"].astype(str)

    # 7. Imputación explícita de categoría faltante para puerto en variable categórica limpia
    df["embarked_clean"] = df["embarked"].fillna("Desconocido")

    return df