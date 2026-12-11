"""Genera la plantilla común de la Sumativa 3."""

from pathlib import Path
import nbformat as nbf

BASE_DIR = Path(__file__).resolve().parent.parent
DESTINO = BASE_DIR / "notebooks" / "sumativa3_base.ipynb"

nb = nbf.v4.new_notebook()

nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3"
    },
    "language_info": {
        "name": "python",
        "version": "3.11.9"
    }
}

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

nb.cells = [
    md("""# Sumativa 3 - Fase 4
## Ingeniería de variables y selección preliminar de características

**Universidad Andrés Bello**

**Magíster en Ciencia de Datos e Inteligencia Artificial**

**Asignatura:** MCDI503 - Exploración Inteligente para la Ciencia de Datos

**Docente:** Raúl Alonso

**Grupo 1**

- Hernán Saavedra
- Lenin Morales Salas
- Rodrigo Gómez

**Dataset:** Titanic + GeoNames
"""),

    md("""## I. Encabezado e identificación del notebook

### Objetivo general

Construir un pipeline exploratorio reproducible que
integre transformaciones, ingeniería de variables
y selección preliminar de características, a partir
de los hallazgos de las fases anteriores.

### Alcance

Preparar el dataset para una eventual etapa de
modelamiento predictivo, sin entrenar un modelo
como parte obligatoria de esta evaluación.
"""),

    md("## II. Carga de datos y preparación del entorno"),

    code("""from pathlib import Path
from importlib.metadata import version
import sys
import platform

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from IPython.display import display

candidatos = [
    Path.cwd(),
    Path.cwd().parent,
    Path.cwd() / "sumativa3"
]

BASE_DIR = next(
    (
        ruta.resolve()
        for ruta in candidatos
        if (ruta / "scripts" / "cargar_datos.py").exists()
    ),
    None
)

assert BASE_DIR is not None, "No se encontró sumativa3."

sys.path.insert(0, str(BASE_DIR / "scripts"))

from cargar_datos import cargar_datos_integrados

print("Python:", platform.python_version())

for paquete in [
    "pandas", "numpy", "matplotlib",
    "seaborn", "scipy", "scikit-learn"
]:
    print(paquete, version(paquete))

datos = cargar_datos_integrados()

print("Dimensiones:", datos.shape)
display(datos.head())
"""),

    md("## III. Revisión inicial del dataset"),

    code("""diagnostico = pd.DataFrame({
    "tipo": datos.dtypes.astype(str),
    "faltantes": datos.isna().sum(),
    "porcentaje_faltantes": datos.isna().mean() * 100,
    "valores_unicos": datos.nunique()
})

display(diagnostico)

assert datos.shape == (891, 24)
assert datos["passenger_id"].is_unique
assert datos["survived"].sum() == 342

print("Diagnóstico inicial validado.")
"""),

    md("""## IV. Transformaciones y normalizaciones aplicadas

**Responsable:** Lenin Morales Salas.

Documentar variable de origen, hallazgo del EDA,
transformación aplicada, justificación y efecto.
"""),

    code("# Pendiente: transformaciones y normalizaciones."),

    md("""## V. Variables derivadas o creadas

**Responsable:** Rodrigo Gómez.

Documentar variables de origen, regla de construcción,
utilidad analítica y evidencia de resultados.
"""),

    code("# Pendiente: ingeniería de variables."),

    md("""## VI. Selección preliminar de características

**Responsable:** Rodrigo Gómez.

Documentar criterios de relevancia, redundancia,
interpretabilidad y prevención de fuga de información.
"""),

    code("# Pendiente: selección preliminar de características."),

    md("""## VII. Documentación y trazabilidad del pipeline

**Responsable:** Hernán Saavedra.

Integrar los módulos, documentar la secuencia técnica,
registrar decisiones y validar la reproducibilidad.
"""),

    code("# Pendiente: integración y validaciones."),

    md("## VIII. Resultado final del dataset preparado"),

    code("# Pendiente: resultados y controles finales."),

    md("""## IX. Supuestos, limitaciones y cierre del notebook

Pendiente de consolidación grupal.

### Referencias bibliográficas

Pendiente de completar en formato APA 7.
""")
]

nbf.validate(nb)

DESTINO.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, DESTINO)

print("Notebook base generado:", DESTINO)
print("Total de celdas:", len(nb.cells))
print("ESTRUCTURA DEL NOTEBOOK: OK")
