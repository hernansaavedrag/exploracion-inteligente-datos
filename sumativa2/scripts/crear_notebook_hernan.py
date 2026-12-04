from pathlib import Path
import nbformat as nbf

BASE = Path(__file__).resolve().parent.parent
SCRIPTS = BASE / "scripts"
NOTEBOOKS = BASE / "notebooks"

nb = nbf.v4.new_notebook()

nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3.11 - Magister EDA",
        "language": "python",
        "name": "exploracion-datos"
    },
    "language_info": {
        "name": "python",
        "version": "3.11.9"
    }
}

celdas = []


def md(texto):
    celdas.append(
        nbf.v4.new_markdown_cell(texto)
    )


def codigo(texto):
    celdas.append(
        nbf.v4.new_code_cell(texto)
    )


md("""# Sumativa 2 - Fases 2 y 3

## Exploración Inteligente para la Ciencia de Datos

**Universidad Andrés Bello**

**Magíster en Ciencia de Datos e Inteligencia Artificial**

**Asignatura:** MCDI503

**Profesor:** Raúl Alonso

**Integrantes:**

- Hernán Saavedra
- Lenin Morales Salas
- Rodrigo Gómez

**Dataset:** Titanic

**Aporte individual:** Hernán Saavedra

**Fecha:** Diciembre de 2026
""")

md("""## I. Contexto y objetivo

El presente trabajo profundiza el análisis exploratorio
del dataset Titanic iniciado en la Sumativa 1.

El objetivo es desarrollar un proceso reproducible de
diagnóstico, limpieza, integración, transformación y
exploración de datos, identificando patrones asociados
con la supervivencia de los pasajeros.

Se incorpora GeoNames como fuente independiente para
contextualizar geográficamente los puertos de embarque.

El alcance es exploratorio y descriptivo. No se pretende
establecer relaciones causales ni construir un modelo
predictivo definitivo.
""")

md("""## II. Configuración y reproducibilidad

El proyecto utiliza Python 3.11 y las dependencias
registradas en el archivo requirements.txt.

La carga del dataset admite dos alternativas:

1. Lectura desde el archivo CSV local.
2. Descarga automática desde la fuente original.

La integración geográfica utiliza una copia local de
los registros seleccionados desde GeoNames, conservando
su trazabilidad.
""")

codigo("""from pathlib import Path
import sys
import platform
from importlib.metadata import version

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

candidatos = [
    Path.cwd(),
    Path.cwd().parent,
    Path.cwd() / "sumativa2"
]

BASE_DIR = next(
    (
        ruta for ruta in candidatos
        if (ruta / "scripts" / "cargar_datos.py").exists()
    ),
    None
)

if BASE_DIR is None:
    raise FileNotFoundError(
        "No se encontro la estructura del proyecto"
    )

sys.path.insert(
    0,
    str(BASE_DIR / "scripts")
)

print("Python:", platform.python_version())

for paquete in [
    "pandas", "numpy", "matplotlib",
    "seaborn", "scipy"
]:
    print(paquete, version(paquete))

print("Entorno configurado correctamente")
""")

md("""## III. Carga y validación del dataset original

Fuente: repositorio seaborn-data.

Se comprueba la estructura esperada, la cantidad de
registros y el dominio de la variable survived.
""")

codigo("""from cargar_datos import cargar_titanic

titanic_raw = cargar_titanic()

display(titanic_raw.head())

print("Dimensiones:", titanic_raw.shape)
""")

md("""## IV. Fuente externa: GeoNames

GeoNames proporciona información geográfica de
localidades contemporáneas.

Se seleccionaron tres registros correspondientes a:

- Southampton: 2637487.
- Cherbourg: 3025466.
- Cobh, históricamente Queenstown: 2965260.

La extracción se realizó desde los archivos oficiales
GB.zip, FR.zip e IE.zip.

La trazabilidad registra las URL, fechas de descarga,
última modificación y huellas SHA-256.
""")

codigo("""import json

ruta_externos = BASE_DIR / "datos" / "externos"

trazabilidad = json.loads(
    (ruta_externos / "geonames_trazabilidad.json")
    .read_text(encoding="utf-8")
)

display(pd.DataFrame(trazabilidad))

display(
    pd.read_csv(
        ruta_externos / "geonames_candidatos.csv"
    )
)
""")

md("""## V. Integración y validación de fuentes

Se utiliza el código embarked como clave de integración.

La tabla de pasajeros contiene múltiples registros
asociados a cada localidad, mientras que la dimensión
geográfica contiene una fila por código de embarque.

Se aplica LEFT JOIN con cardinalidad muchos a uno,
preservando los pasajeros sin puerto identificado.

El identificador passenger_id es una clave técnica
generada para este análisis y no corresponde a un
identificador histórico.
""")

codigo("""from integrar_fuentes import integrar_fuentes

titanic_integrado = integrar_fuentes()

display(titanic_integrado.head())

print("Dimensiones:", titanic_integrado.shape)
""")

md("""### V.1. Auditoría de la integración

Se verifica la conservación de los registros,
la unicidad de identificadores, la cobertura y
la preservación de los valores originales.
""")

codigo("""total = len(titanic_integrado)

vinculados = (
    titanic_integrado["_merge"] == "both"
).sum()

sin_vincular = (
    titanic_integrado["_merge"] == "left_only"
).sum()

auditoria = pd.DataFrame({
    "Indicador": [
        "Registros originales",
        "Registros integrados",
        "Registros vinculados",
        "Registros sin correspondencia",
        "Cobertura porcentual",
        "Supervivientes"
    ],
    "Resultado": [
        len(titanic_raw),
        total,
        vinculados,
        sin_vincular,
        round(vinculados / total * 100, 2),
        titanic_integrado["survived"].sum()
    ]
})

display(auditoria)

assert total == 891
assert vinculados == 889
assert sin_vincular == 2

assert titanic_integrado["passenger_id"].is_unique

print("Auditoria de integracion: OK")
""")

md("""### V.2. Interpretación

La integración conserva los 891 registros originales
y vincula 889 pasajeros con información geográfica.

Los dos pasajeros restantes presentan valores
faltantes en embarked y se mantienen sin asignarles
una ubicación artificial.

La cobertura alcanza el 99,78 %, sin multiplicación
de registros ni modificación de los datos originales.
""")

md("""## VI. Exploración complementaria por puerto
""")

codigo("""resumen = (
    titanic_integrado
    .dropna(subset=["port_name"])
    .groupby("port_name")
    .agg(
        pasajeros=("passenger_id", "count"),
        supervivientes=("survived", "sum"),
        tasa_supervivencia=("survived", "mean")
    )
    .reset_index()
)

resumen["tasa_supervivencia"] *= 100

resumen = resumen.sort_values(
    "tasa_supervivencia",
    ascending=False
)

display(resumen.round(2))

fig, ax = plt.subplots(figsize=(9, 5))

barras = ax.bar(
    resumen["port_name"],
    resumen["tasa_supervivencia"],
    color="steelblue"
)

ax.bar_label(
    barras,
    fmt="%.2f%%",
    padding=4
)

ax.set_ylim(0, 100)
ax.set_ylabel("Supervivencia (%)")
ax.set_xlabel("Puerto de embarque")
ax.set_title("Supervivencia por puerto de embarque")

sns.despine()
plt.tight_layout()

plt.savefig(
    BASE_DIR / "figuras" / "supervivencia_puertos.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
""")

md("""### VI.1. Hallazgo mediante metodología CER

**Afirmación:** La supervivencia observada difiere
según el puerto de embarque.

**Evidencia:** Cherbourg registra una tasa de
supervivencia del 55,36 %, Queenstown del 38,96 %
y Southampton del 33,70 %.

**Razonamiento:** Las diferencias evidencian una
asociación descriptiva entre el puerto de embarque
y la supervivencia. Sin embargo, la composición de
los pasajeros por clase, sexo y otras características
podría explicar parte de esta asociación.

No se establece causalidad.
""")

md("""## VII. Decisiones y limitaciones

- Se conservan los 891 registros originales.
- Los dos puertos desconocidos permanecen sin
  asignación geográfica.
- La información de GeoNames es contemporánea.
- Las coordenadas representan localidades actuales,
  no los muelles históricos de 1912.
- El país de embarque no representa la nacionalidad
  de los pasajeros.
- El enriquecimiento geográfico proporciona contexto,
  pero no necesariamente nueva capacidad predictiva
  respecto del código embarked.
- Las fuentes web pueden actualizarse, por lo que
  se conserva una copia de los registros extraídos.
""")

md("""## VIII. Fuentes y referencias

- Seaborn-data. Dataset Titanic.
  https://github.com/mwaskom/seaborn-data

- GeoNames. Geographical database.
  https://www.geonames.org/

- GeoNames. Data export.
  https://www.geonames.org/export/

- GeoNames. Country dump files.
  https://download.geonames.org/export/dump/

Fecha de extracción de GeoNames: 3 de diciembre de 2026.
""")

nb.cells = celdas

nbf.validate(nb)

ruta = NOTEBOOKS / "hernan_f23.ipynb"

nbf.write(nb, ruta)

print("Notebook creado:", ruta)
print("Total celdas:", len(nb.cells))
print("Validacion estructural: OK")
