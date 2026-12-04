from pathlib import Path
from urllib.request import urlopen
from datetime import datetime, timezone
from io import BytesIO
from zipfile import ZipFile
import hashlib
import json

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RUTA_SALIDA = BASE_DIR / "datos" / "externos"

URL_BASE = "https://download.geonames.org/export/dump/"

COLUMNAS = [
    "geonameid",
    "name",
    "asciiname",
    "alternatenames",
    "latitude",
    "longitude",
    "feature_class",
    "feature_code",
    "country_code",
    "cc2",
    "admin1_code",
    "admin2_code",
    "admin3_code",
    "admin4_code",
    "population",
    "elevation",
    "dem",
    "timezone",
    "modification_date"
]

PUERTOS = {
    "S": {
        "pais": "GB",
        "nombre": "Southampton"
    },
    "C": {
        "pais": "FR",
        "nombre": "Cherbourg"
    },
    "Q": {
        "pais": "IE",
        "nombre": "Cobh"
    }
}


def extraer_localidades():
    resultados = []
    trazabilidad = []

    for codigo, puerto in PUERTOS.items():

        pais = puerto["pais"]
        nombre = puerto["nombre"]
        url = f"{URL_BASE}{pais}.zip"

        print(f"\nDescargando: {url}")

        with urlopen(url, timeout=120) as respuesta:
            contenido = respuesta.read()
            ultima_modificacion = respuesta.headers.get(
                "Last-Modified"
            )

        trazabilidad.append({
            "pais": pais,
            "url": url,
            "fecha_descarga_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "ultima_modificacion": ultima_modificacion,
            "sha256": hashlib.sha256(
                contenido
            ).hexdigest()
        })

        with ZipFile(BytesIO(contenido)) as archivo:
            with archivo.open(f"{pais}.txt") as datos:
                df = pd.read_csv(
                    datos,
                    sep="\t",
                    header=None,
                    names=COLUMNAS,
                    dtype=str,
                    keep_default_na=False,
                    encoding="utf-8"
                )

        nombres = df["name"].str.casefold()
        nombres_ascii = df["asciiname"].str.casefold()

        coincidencias = df[
            (
                nombres.str.contains(
                    nombre.casefold(), regex=False
                )
                |
                nombres_ascii.str.contains(
                    nombre.casefold(), regex=False
                )
            )
            &
            (df["feature_class"] == "P")
        ].copy()

        coincidencias["embarked"] = codigo

        columnas_salida = [
            "embarked",
            "geonameid",
            "name",
            "latitude",
            "longitude",
            "feature_class",
            "feature_code",
            "country_code",
            "population",
            "modification_date"
        ]

        coincidencias = coincidencias[columnas_salida]

        print(f"Localidad buscada: {nombre}")
        print(f"Candidatos: {len(coincidencias)}")
        print(coincidencias.to_string(index=False))

        resultados.append(coincidencias)

    candidatos = pd.concat(
        resultados,
        ignore_index=True
    )

    RUTA_SALIDA.mkdir(
        parents=True,
        exist_ok=True
    )

    candidatos.to_csv(
        RUTA_SALIDA / "geonames_candidatos.csv",
        index=False
    )

    (RUTA_SALIDA / "geonames_trazabilidad.json").write_text(
        json.dumps(
            trazabilidad,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\nExtraccion finalizada")
    print(f"Total candidatos: {len(candidatos)}")

    return candidatos


if __name__ == "__main__":
    extraer_localidades()
