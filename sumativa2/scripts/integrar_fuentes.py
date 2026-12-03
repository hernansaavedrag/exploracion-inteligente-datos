from pathlib import Path

import pandas as pd

from cargar_datos import cargar_titanic

BASE_DIR = Path(__file__).resolve().parent.parent
DATOS_DIR = BASE_DIR / "datos"
EXTERNOS_DIR = DATOS_DIR / "externos"


def preparar_puertos():

    candidatos = pd.read_csv(
        EXTERNOS_DIR / "geonames_candidatos.csv"
    )

    ids_esperados = {
        "S": 2637487,
        "C": 3025466,
        "Q": 2965260
    }

    puertos = candidatos[
        candidatos.apply(
            lambda fila:
            ids_esperados.get(fila["embarked"])
            == fila["geonameid"],
            axis=1
        )
    ].copy()

    puertos = puertos.rename(columns={
        "geonameid": "geoname_id",
        "name": "port_current_name",
        "latitude": "port_latitude",
        "longitude": "port_longitude",
        "country_code": "port_country_code"
    })

    puertos["port_name"] = puertos["embarked"].map({
        "S": "Southampton",
        "C": "Cherbourg",
        "Q": "Queenstown"
    })

    puertos["port_country"] = puertos["embarked"].map({
        "S": "United Kingdom",
        "C": "France",
        "Q": "Ireland"
    })

    columnas = [
        "embarked",
        "geoname_id",
        "port_name",
        "port_current_name",
        "port_country",
        "port_country_code",
        "port_latitude",
        "port_longitude"
    ]

    puertos = puertos[columnas]

    assert len(puertos) == 3
    assert puertos["embarked"].is_unique
    assert puertos["geoname_id"].is_unique
    assert set(puertos["embarked"]) == {"S", "C", "Q"}
    assert not puertos.isna().any().any()

    assert puertos["port_latitude"].between(
        -90, 90
    ).all()

    assert puertos["port_longitude"].between(
        -180, 180
    ).all()

    puertos.to_csv(
        EXTERNOS_DIR / "puertos_geonames.csv",
        index=False
    )

    return puertos


def integrar_fuentes():

    titanic_raw = cargar_titanic()

    pasajeros = titanic_raw.copy()

    pasajeros.insert(
        0,
        "passenger_id",
        range(1, len(pasajeros) + 1)
    )

    puertos = preparar_puertos()

    titanic_integrado = pasajeros.merge(
        puertos,
        on="embarked",
        how="left",
        validate="many_to_one",
        indicator=True
    )

    total = len(titanic_integrado)

    vinculados = int(
        (titanic_integrado["_merge"] == "both").sum()
    )

    no_vinculados = int(
        (titanic_integrado["_merge"] == "left_only").sum()
    )

    cobertura = vinculados / total * 100

    # Validaciones de integridad

    assert total == len(titanic_raw)
    assert titanic_integrado["passenger_id"].is_unique

    assert vinculados == 889
    assert no_vinculados == 2

    assert titanic_integrado.loc[
        titanic_integrado["_merge"] == "left_only",
        "embarked"
    ].isna().all()

    pd.testing.assert_frame_equal(
        titanic_raw.reset_index(drop=True),
        titanic_integrado[
            titanic_raw.columns
        ].reset_index(drop=True)
    )

    assert (
        titanic_integrado["survived"].sum()
        == titanic_raw["survived"].sum()
    )

    print("\n=== TABLA DE PUERTOS ===")
    print(puertos.to_string(index=False))

    print("\n=== VALIDACION DE INTEGRACION ===")
    print(f"Registros originales: {len(titanic_raw)}")
    print(f"Registros integrados: {total}")
    print(f"Registros vinculados: {vinculados}")
    print(f"Registros sin vincular: {no_vinculados}")
    print(f"Cobertura: {cobertura:.2f}%")
    print("Cardinalidad: muchos a uno (N:1)")
    print("Integridad de datos originales: OK")
    print("Identificadores unicos: OK")
    print("Supervivencia original conservada: OK")

    print("\n=== DISTRIBUCION POR PUERTO ===")

    resumen = titanic_integrado.groupby(
        ["port_name", "port_country"],
        dropna=False
    ).agg(
        pasajeros=("passenger_id", "count"),
        supervivientes=("survived", "sum"),
        tasa_supervivencia=("survived", "mean")
    ).reset_index()

    resumen["tasa_supervivencia"] *= 100

    print(resumen.to_string(index=False))

    titanic_integrado.to_csv(
        DATOS_DIR / "titanic_integrado.csv",
        index=False
    )

    resumen.to_csv(
        DATOS_DIR / "resumen_puertos.csv",
        index=False
    )

    print("\nIntegracion finalizada correctamente")

    return titanic_integrado


if __name__ == "__main__":
    integrar_fuentes()
