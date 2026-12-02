from pathlib import Path

import pandas as pd

URL_TITANIC = (
    "https://raw.githubusercontent.com/"
    "mwaskom/seaborn-data/master/titanic.csv"
)

BASE_DIR = Path(__file__).resolve().parent.parent
RUTA_DATOS = BASE_DIR / "datos" / "titanic.csv"


def cargar_titanic():
    """Carga y valida el dataset original Titanic."""

    if RUTA_DATOS.exists():
        df = pd.read_csv(RUTA_DATOS)
        origen = "Archivo local"
    else:
        print("Descargando dataset desde la fuente original...")
        df = pd.read_csv(URL_TITANIC)
        origen = URL_TITANIC

    columnas_esperadas = {
        "survived", "pclass", "sex", "age",
        "sibsp", "parch", "fare", "embarked",
        "class", "who", "adult_male", "deck",
        "embark_town", "alive", "alone"
    }

    if df.shape != (891, 15):
        raise ValueError(
            f"Dimensiones inesperadas: {df.shape}"
        )

    if set(df.columns) != columnas_esperadas:
        raise ValueError("Estructura de columnas incorrecta")

    if not df["survived"].isin([0, 1]).all():
        raise ValueError("Valores de supervivencia invalidos")

    if not RUTA_DATOS.exists():
        RUTA_DATOS.parent.mkdir(
            parents=True, exist_ok=True
        )
        df.to_csv(RUTA_DATOS, index=False)

    print(f"Origen: {origen}")
    print(f"Registros: {df.shape[0]}")
    print(f"Variables: {df.shape[1]}")
    print(f"Supervivientes: {df['survived'].sum()}")
    print("Validacion estructural: OK")

    return df


if __name__ == "__main__":
    titanic_raw = cargar_titanic()
    print(titanic_raw.head())
