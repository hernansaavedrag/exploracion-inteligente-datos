from pathlib import Path

import nbformat as nbf

BASE_DIR = Path(__file__).resolve().parent.parent
RUTA = BASE_DIR / "notebooks" / "sumativa2_base.ipynb"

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

secciones = [
    (
        "I. Encabezado e identificación",
        "Hernán",
        """# Sumativa 2 - Fases 2 y 3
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

**Fecha:** Diciembre de 2026
"""
    ),
    (
        "II. Carga y descripción inicial",
        "Hernán",
        "Carga reproducible, procedencia y descripción del dataset."
    ),
    (
        "III. Revisión inicial del contenido",
        "Lenin",
        "Dimensiones, tipos de datos y significado de las variables."
    ),
    (
        "IV. Diagnóstico de calidad",
        "Lenin",
        "Datos faltantes, duplicados, inconsistencias y redundancias."
    ),
    (
        "V. Limpieza, validación e integración",
        "Lenin y Hernán",
        "Decisiones de limpieza, integración y controles de calidad."
    ),
    (
        "VI. Transformaciones y preparación",
        "Lenin",
        "Variables derivadas, transformaciones y justificación."
    ),
    (
        "VII. Análisis univariado",
        "Lenin",
        "Distribuciones, medidas descriptivas y visualizaciones."
    ),
    (
        "VIII. Análisis bivariado",
        "Rodrigo",
        "Relaciones entre variables, asociaciones y correlaciones."
    ),
    (
        "IX. Patrones, anomalías y hallazgos",
        "Rodrigo",
        "Valores atípicos, patrones y evidencia de los hallazgos."
    ),
    (
        "X. Supuestos, limitaciones y cierre",
        "Equipo completo",
        "Decisiones metodológicas, supuestos y limitaciones."
    ),
    (
        "XI. Cierre y continuidad",
        "Equipo completo",
        "Conclusiones y posibilidades de análisis posteriores."
    )
]

celdas = []

for titulo, responsable, contenido in secciones:
    celdas.append(
        nbf.v4.new_markdown_cell(
            f"## {titulo}\n\n"
            f"**Responsable:** {responsable}\n\n"
            f"{contenido}"
        )
    )

    if titulo.startswith(
        ("II.", "III.", "IV.", "V.", "VI.", "VII.", "VIII.", "IX.")
    ):
        celdas.append(
            nbf.v4.new_code_cell(
                "# Pendiente de desarrollo"
            )
        )

nb.cells = celdas

nbf.validate(nb)
nbf.write(nb, RUTA)

print(f"Notebook creado: {RUTA}")
print(f"Cantidad de celdas: {len(nb.cells)}")
print("Validacion del notebook: OK")
