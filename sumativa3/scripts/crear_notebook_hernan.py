"""Generador del notebook individual de Hernán Saavedra."""

from pathlib import Path
from textwrap import dedent
import nbformat as nbf

BASE_DIR = Path(__file__).resolve().parent.parent
DESTINO = BASE_DIR / "notebooks" / "hernan_f4.ipynb"

nb = nbf.v4.new_notebook()

nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3 - MCDI503 Sumativa 3",
        "language": "python",
        "name": "mcdi503-s3"
    },
    "language_info": {
        "name": "python",
        "version": "3.11.9"
    }
}

celdas = []


def md(texto):
    celdas.append(
        nbf.v4.new_markdown_cell(dedent(texto).strip())
    )


def codigo(texto):
    celdas.append(
        nbf.v4.new_code_cell(dedent(texto).strip())
    )


# I. IDENTIFICACION

md("""
# Sumativa 3 - Fase 4
## Arquitectura, integración y reproducibilidad del pipeline

**Universidad Andrés Bello**

**Magíster en Ciencia de Datos e Inteligencia Artificial**

**Asignatura:** MCDI503 - Exploración Inteligente para la Ciencia de Datos

**Docente:** Raúl Alonso

**Integrante:** Hernán Saavedra

**Grupo:** 1

**Dataset:** Titanic + GeoNames

**Rama de desarrollo:** `hernan-f4`

## I. Objetivos del aporte individual

Diseñar y validar una arquitectura modular y reproducible
que permita integrar las transformaciones, variables
derivadas y selección preliminar de características
desarrolladas por el equipo.

### Objetivos específicos

- Garantizar la integridad de las fuentes originales.
- Separar predictores y variable objetivo.
- Implementar una partición estratificada reproducible.
- Evitar el ajuste de transformaciones sobre datos de prueba.
- Incorporar controles automatizados.
- Documentar las decisiones y limitaciones metodológicas.

La partición tiene carácter demostrativo. No se entrena
ni evalúa un modelo predictivo en este aporte.
""")


# II. ENTORNO

md("""
## II. Entorno y carga reproducible

Se utiliza un entorno virtual independiente con
Python 3.11.9 y dependencias versionadas.

Las fuentes se conservan localmente y se verifica
la integridad del Titanic mediante SHA256.
""")

codigo("""
from pathlib import Path
from importlib.metadata import version

import sys
import platform
import subprocess
import hashlib

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import gaussian_kde

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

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

assert BASE_DIR is not None

sys.path.insert(0, str(BASE_DIR / "scripts"))

from cargar_datos import (
    cargar_titanic,
    cargar_geonames,
    cargar_datos_integrados,
    calcular_sha256
)

from pipeline_final import (
    SEMILLA,
    PROPORCION_PRUEBA,
    validar_predictores,
    particionar_datos,
    aplicar_preprocesador,
    validar_matriz,
    resumen_particion
)

print("Python:", platform.python_version())

bibliotecas = [
    "pandas", "numpy", "matplotlib", "seaborn",
    "scipy", "scikit-learn", "pytest",
    "nbformat", "nbconvert", "ipykernel"
]

display(pd.DataFrame({
    "biblioteca": bibliotecas,
    "version": [version(b) for b in bibliotecas]
}))
""")

codigo("""
titanic_original = cargar_titanic()
puertos = cargar_geonames()
datos = cargar_datos_integrados()

print("Titanic original:", titanic_original.shape)
print("GeoNames:", puertos.shape)
print("Dataset integrado:", datos.shape)

display(datos.head())

print(
    "SHA256 Titanic:",
    calcular_sha256(BASE_DIR / "datos" / "titanic.csv")
)
""")


# III. CONTINUIDAD

md("""
## III. Continuidad con las fases anteriores

Los resultados de las fases anteriores orientan las
decisiones de ingeniería y preparación de datos.

Se conservan los registros originales, los valores
extremos y la dimensión geográfica integrada.

La edad observada se mantiene sin imputación global,
para permitir posteriormente un ajuste estadístico
exclusivo sobre entrenamiento.
""")

codigo("""
diagnostico = pd.DataFrame({
    "variable": datos.columns,
    "faltantes": datos.isna().sum().values,
    "porcentaje_faltantes": (
        datos.isna().mean().values * 100
    )
})

display(
    diagnostico.sort_values(
        "porcentaje_faltantes",
        ascending=False
    ).round(4)
)

indicadores = pd.DataFrame({
    "indicador": [
        "Pasajeros",
        "Supervivientes",
        "Edades faltantes",
        "Puertos faltantes",
        "Coincidencias GeoNames",
        "Sin coincidencia GeoNames"
    ],
    "resultado": [
        len(datos),
        datos["survived"].sum(),
        datos["age"].isna().sum(),
        datos["embarked"].isna().sum(),
        datos["_merge"].eq("both").sum(),
        datos["_merge"].eq("left_only").sum()
    ]
})

display(indicadores)
""")


# IV. ARQUITECTURA

md("""
## IV. Arquitectura modular del pipeline

La arquitectura propuesta separa las responsabilidades
de carga, ingeniería, selección, transformación y
validación.

### Secuencia de ejecución

1. Carga y validación de fuentes.
2. Ingeniería determinista de variables.
3. Selección preliminar por criterios del dominio.
4. Separación de predictores y variable objetivo.
5. Partición estratificada.
6. Ajuste del preprocesador sobre entrenamiento.
7. Transformación de entrenamiento y prueba.
8. Validaciones de integridad y trazabilidad.

Cualquier selección estadística supervisada deberá
ajustarse exclusivamente sobre entrenamiento.

Los módulos definitivos de ingeniería y transformación
serán incorporados durante la integración grupal.
""")


# V. FUGA DE INFORMACION

md("""
## V. Prevención de fuga de información

La fuga de información ocurre cuando se incorporan
datos que no estarían disponibles en el escenario
de predicción o cuando se utilizan observaciones de
prueba para ajustar transformaciones.

Se excluyen explícitamente:

- `survived`: variable objetivo.
- `alive`: representación directa del resultado.
- `passenger_id`: identificador técnico.
- `_merge`: indicador técnico de integración.

La exclusión de identificadores técnicos responde
también a criterios de pertinencia analítica.

Para validar la arquitectura se utiliza un conjunto
provisional de siete predictores. Esta selección no
representa la decisión definitiva del equipo.
""")

codigo("""
columnas_provisionales = [
    "pclass", "sex", "age", "sibsp",
    "parch", "fare", "embarked"
]

X = datos[columnas_provisionales].copy()
y = datos["survived"].copy()

assert validar_predictores(X, y)

print("Predictores provisionales:", X.shape)
print("Variable objetivo:", y.shape)

display(X.head())
""")


# VI. PARTICION

md("""
## VI. Partición estratificada reproducible

Se utiliza una proporción de prueba del 20% y una
semilla fija de 42.

La estratificación conserva aproximadamente la
distribución de supervivencia en ambos conjuntos.

Esta partición demuestra la preparación del pipeline
para un eventual modelamiento posterior.
""")

codigo("""
X_train, X_test, y_train, y_test = particionar_datos(X, y)

resumen = resumen_particion(y, y_train, y_test)

display(resumen)

assert len(X_train) == 712
assert len(X_test) == 179

assert not set(X_train.index).intersection(X_test.index)

assert len(X_train) + len(X_test) == len(X)

print("Particion reproducible: OK")
""")

codigo("""
fig, ax = plt.subplots(figsize=(9, 4))

barras = ax.bar(
    resumen["conjunto"],
    resumen["supervivencia_pct"],
    color=["#64748b", "#2563eb", "#16a34a"]
)

ax.bar_label(barras, fmt="%.2f%%")

ax.set_ylim(0, 50)
ax.set_ylabel("Supervivencia (%)")
ax.set_title("Conservacion de la distribucion del objetivo")

plt.tight_layout()
plt.show()
""")

md("""
### Interpretación

La tasa de supervivencia original es aproximadamente
38,38%, mientras que entrenamiento y prueba mantienen
proporciones cercanas.

Esto evidencia que la partición estratificada conserva
la distribución de la variable objetivo, aunque no
garantiza por sí sola representatividad respecto de
todas las características del dataset.
""")


# VII. PREPROCESAMIENTO

md("""
## VII. Demostración del preprocesamiento

Se utiliza un preprocesador provisional para comprobar
el funcionamiento de la arquitectura.

Las variables numéricas se imputan mediante mediana
y se estandarizan. Las categóricas se imputan mediante
moda y se codifican con One-Hot Encoding.

Estas estrategias son demostrativas y serán reemplazadas
o ajustadas según el análisis definitivo de Lenin
y Rodrigo.
""")

codigo("""
columnas_numericas = [
    "pclass", "age", "sibsp", "parch", "fare"
]

columnas_categoricas = ["sex", "embarked"]

numericas = Pipeline([
    ("imputacion", SimpleImputer(strategy="median")),
    ("escalamiento", StandardScaler())
])

categoricas = Pipeline([
    ("imputacion", SimpleImputer(strategy="most_frequent")),
    ("codificacion", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

preprocesador = ColumnTransformer([
    ("numericas", numericas, columnas_numericas),
    ("categoricas", categoricas, columnas_categoricas)
])

matriz_train, matriz_test = aplicar_preprocesador(
    preprocesador,
    X_train,
    X_test
)

nombres = preprocesador.get_feature_names_out()

print("Entrenamiento transformado:", matriz_train.shape)
print("Prueba transformada:", matriz_test.shape)

display(pd.DataFrame(
    matriz_train,
    columns=nombres,
    index=X_train.index
).head())

assert validar_matriz(matriz_train, 712)
assert validar_matriz(matriz_test, 179)
""")

codigo("""
imputador = (
    preprocesador
    .named_transformers_["numericas"]
    .named_steps["imputacion"]
)

comparacion = pd.DataFrame({
    "variable": columnas_numericas,
    "mediana_entrenamiento": (
        X_train[columnas_numericas].median().values
    ),
    "mediana_aprendida": imputador.statistics_,
    "mediana_dataset_completo": (
        X[columnas_numericas].median().values
    )
})

display(comparacion.round(4))

assert np.allclose(
    comparacion["mediana_entrenamiento"],
    comparacion["mediana_aprendida"]
)

print("Imputacion ajustada sobre entrenamiento: OK")
""")

md("""
### Interpretación

Los parámetros de imputación coinciden con las medianas
del conjunto de entrenamiento.

La transformación del conjunto de prueba reutiliza los
parámetros aprendidos sin volver a ajustarlos.

La matriz resultante contiene valores numéricos finitos
y conserva todos los registros de ambas particiones.
""")


# VIII. PRUEBAS AUTOMATIZADAS

md("""
## VIII. Pruebas automatizadas de reproducibilidad

Se incorporan 20 casos de prueba mediante Pytest.

Los controles abarcan:

- Integridad de las fuentes.
- Conservación de registros.
- Exclusión de predictores prohibidos.
- Particiones disjuntas y reproducibles.
- Conservación de la distribución del objetivo.
- Validación de matrices numéricas.
- Ajuste exclusivo sobre entrenamiento.

Las pruebas se ejecutan nuevamente desde el notebook,
utilizando el mismo intérprete de Python.
""")

codigo("""
resultado = subprocess.run(
    [
        sys.executable,
        "-m", "pytest",
        str(BASE_DIR / "pruebas" / "test_pipeline.py"),
        "-q"
    ],
    capture_output=True,
    text=True,
    encoding="utf-8",
    errors="replace"
)

print(resultado.stdout)

if resultado.stderr:
    print(resultado.stderr)

assert resultado.returncode == 0

print("Pruebas automatizadas: OK")
""")


# IX. COMPATIBILIDAD GRAFICA

md("""
## IX. Compatibilidad gráfica

Como medida preventiva de reproducibilidad se evalúan
dos alternativas para generar gráficos de densidad.

La primera utiliza Seaborn y la segunda utiliza
SciPy con Matplotlib.

Ambas permiten representar la distribución de las
edades observadas sin imputar los valores faltantes.

La validación local no garantiza compatibilidad
universal entre sistemas operativos y versiones.
""")

codigo("""
edades = datos["age"].dropna().to_numpy(dtype=float)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

try:
    sns.kdeplot(x=edades, ax=axes[0])
    axes[0].set_title("Densidad - Seaborn")
    estado_seaborn = "OK"

except Exception as error:
    axes[0].clear()
    axes[0].hist(edades, bins=25, density=True)
    axes[0].set_title("Alternativa: histograma")
    estado_seaborn = type(error).__name__

kde = gaussian_kde(edades)

dominio = np.linspace(
    edades.min(),
    edades.max(),
    300
)

axes[1].plot(dominio, kde(dominio))
axes[1].set_title("Densidad - SciPy y Matplotlib")

for ax in axes:
    ax.set_xlabel("Edad")
    ax.set_ylabel("Densidad")

plt.tight_layout()
plt.show()

print("Seaborn:", estado_seaborn)
print("SciPy y Matplotlib: OK")
""")


# X. BITACORA

md("""
## X. Bitácora de decisiones técnicas

| ID | Decisión | Justificación |
|---|---|---|
| H01 | Conservar fuentes originales | Integridad y trazabilidad |
| H02 | Mantener los 891 pasajeros | Evitar pérdida injustificada de información |
| H03 | Verificar SHA256 | Identificar modificaciones de la fuente |
| H04 | Arquitectura modular | Facilitar integración y mantenimiento |
| H05 | Separar X e y | Evitar inclusión directa del objetivo |
| H06 | Excluir alive | Prevenir fuga directa de información |
| H07 | Partición estratificada 80/20 | Conservar proporciones del objetivo |
| H08 | Semilla 42 | Reproducibilidad de la partición |
| H09 | Ajuste exclusivo sobre entrenamiento | Evitar contaminación del conjunto de prueba |
| H10 | Dependencias versionadas | Reducir variaciones del entorno |
| H11 | Pruebas automatizadas | Validar invariantes del pipeline |
| H12 | Alternativa gráfica | Reducir riesgos de incompatibilidad |

Estas decisiones se incorporarán a la documentación
consolidada de la Fase 4.
""")


# XI. LIMITACIONES

md("""
## XI. Limitaciones y conclusiones

### Limitaciones

- El conjunto Titanic corresponde a una muestra
  histórica y no representa necesariamente a todos
  los pasajeros.
- Las coordenadas GeoNames corresponden a referencias
  geográficas contemporáneas.
- La partición es demostrativa y no constituye
  una evaluación de capacidad predictiva.
- Los predictores y transformaciones utilizados
  son provisionales.
- Las pruebas verifican invariantes específicas,
  pero no garantizan ausencia de toda forma de fuga.
- El registro de dependencias corresponde inicialmente
  al entorno Windows con Python 3.11.9.
- Este notebook individual requiere los módulos
  y fuentes locales del repositorio.

### Conclusiones

La arquitectura permite conservar la integridad de
las fuentes, separar los predictores de la variable
objetivo y aplicar transformaciones sin ajustar sus
parámetros sobre el conjunto de prueba.

La incorporación de pruebas automatizadas fortalece
la reproducibilidad y facilita la detección de
regresiones durante la integración grupal.

El siguiente paso corresponde a integrar las
transformaciones y características definitivas
desarrolladas por los demás integrantes.
""")


# XII. REFERENCIAS

md("""
## XII. Referencias bibliográficas

GeoNames. (s. f.). *GeoNames geographical database*.
https://www.geonames.org/

Scikit-learn developers. (s. f.).
*Common pitfalls and recommended practices*.
https://scikit-learn.org/stable/common_pitfalls.html

Scikit-learn developers. (s. f.).
*ColumnTransformer*.
https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html

Waskom, M. (s. f.). *Seaborn-data* [Conjunto de datos].
GitHub.
https://github.com/mwaskom/seaborn-data

Pytest developers. (s. f.). *Pytest documentation*.
https://docs.pytest.org/

Las referencias institucionales del módulo serán
incorporadas durante la consolidación bibliográfica.
""")

nb.cells = celdas

nbf.validate(nb)
nbf.write(nb, DESTINO)

print("Notebook generado:", DESTINO)
print("Total de celdas:", len(nb.cells))

print(
    "Celdas de codigo:",
    sum(c.cell_type == "code" for c in nb.cells)
)

print(
    "Celdas Markdown:",
    sum(c.cell_type == "markdown" for c in nb.cells)
)

print("GENERACION NOTEBOOK HERNAN: OK")
