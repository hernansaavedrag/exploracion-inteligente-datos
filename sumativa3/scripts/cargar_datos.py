"""Carga e integración reproducible de las fuentes de la Fase 4."""

from pathlib import Path
import hashlib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
DATOS_DIR = BASE_DIR / "datos"
EXTERNOS_DIR = DATOS_DIR / "externos"

SHA256_TITANIC = (
    "43af81a01f25a7771c9a42809a31625f4d"
    "0de3f335cdf29961f9ba179a86c13d"
)


def calcular_sha256(ruta):
    """Calcula la huella digital de un archivo."""
    return hashlib.sha256(Path(ruta).read_bytes()).hexdigest()


def cargar_titanic():
    """Carga y valida el dataset original Titanic."""

    ruta = DATOS_DIR / "titanic.csv"

    assert calcular_sha256(ruta) == SHA256_TITANIC, (
        "La fuente Titanic no coincide con la versión validada."
    )

    datos = pd.read_csv(ruta)

    assert datos.shape == (891, 15)
    assert datos["survived"].isin([0, 1]).all()
    assert datos["survived"].sum() == 342
    assert datos["age"].isna().sum() == 177
    assert datos["embarked"].isna().sum() == 2

    return datos


def cargar_geonames():
    """Carga y valida la dimensión geográfica."""

    ruta = EXTERNOS_DIR / "puertos_geonames.csv"
    puertos = pd.read_csv(ruta)

    assert len(puertos) == 3
    assert puertos["embarked"].is_unique
    assert puertos["geoname_id"].is_unique
    assert set(puertos["embarked"]) == {"S", "C", "Q"}
    assert not puertos.isna().any().any()
    assert puertos["port_latitude"].between(-90, 90).all()
    assert puertos["port_longitude"].between(-180, 180).all()

    return puertos


def cargar_datos_integrados():
    """Integra Titanic y GeoNames sin eliminar pasajeros."""

    titanic = cargar_titanic()
    puertos = cargar_geonames()

    base = titanic.copy(deep=True)

    base.insert(
        0,
        "passenger_id",
        range(1, len(base) + 1)
    )

    integrado = base.merge(
        puertos,
        on="embarked",
        how="left",
        validate="many_to_one",
        indicator=True,
        sort=False
    )

    assert len(integrado) == 891
    assert integrado["passenger_id"].is_unique
    assert integrado["survived"].sum() == 342

    assert integrado["_merge"].eq("both").sum() == 889
    assert integrado["_merge"].eq("left_only").sum() == 2

    assert integrado.loc[
        integrado["_merge"].eq("left_only"),
        "embarked"
    ].isna().all()

    pd.testing.assert_frame_equal(
        base.reset_index(drop=True),
        integrado[base.columns].reset_index(drop=True)
    )

    return integrado


if __name__ == "__main__":

    original = cargar_titanic()
    puertos = cargar_geonames()
    integrado = cargar_datos_integrados()

    print("SUMATIVA 3 - VALIDACION DE FUENTES")
    print("-" * 45)

    print("Titanic original:", original.shape)
    print("Dimension GeoNames:", puertos.shape)
    print("Dataset integrado:", integrado.shape)

    print("Pasajeros:", len(integrado))
    print("Supervivientes:", integrado["survived"].sum())
    print("Edades faltantes:", integrado["age"].isna().sum())

    coincidencias = integrado["_merge"].eq("both").sum()

    print("Coincidencias GeoNames:", coincidencias)
    print("Sin coincidencia:", len(integrado) - coincidencias)

    print(
        "Cobertura geografica:",
        f"{coincidencias / len(integrado):.2%}"
    )

    print("\nCOLUMNAS DEL DATASET INTEGRADO")

    for numero, columna in enumerate(integrado.columns, 1):
        print(f"{numero:02d}. {columna}")

    print("\nINTEGRIDAD DE FUENTES: OK")
    print("INTEGRACION GEONAMES: OK")
    print("CONSERVACION DE REGISTROS: OK")
