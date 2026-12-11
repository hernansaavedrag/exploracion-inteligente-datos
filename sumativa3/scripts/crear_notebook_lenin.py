"""Generador del notebook individual de Lenin Morales Salas."""

from pathlib import Path
from textwrap import dedent
import nbformat as nbf

BASE_DIR = Path(__file__).resolve().parent.parent
DESTINO = BASE_DIR / "notebooks" / "lenin_f4.ipynb"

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
    celdas.append(nbf.v4.new_markdown_cell(dedent(texto).strip()))


def codigo(texto):
    celdas.append(nbf.v4.new_code_cell(dedent(texto).strip()))


# =====================================================================
# I. IDENTIFICACION
# =====================================================================

md("""
# Sumativa 3 - Fase 4
## Transformaciones y normalizaciones del dataset Titanic

**Universidad Andrés Bello**

**Magíster en Ciencia de Datos e Inteligencia Artificial**

**Asignatura:** MCDI503 - Exploración Inteligente para la Ciencia de Datos

**Docente:** Raúl Alonso

**Integrante:** Lenin Morales Salas

**Grupo:** 1

**Dataset:** Titanic + GeoNames

**Rama de desarrollo:** `lenin-f4`

**Módulo desarrollado:** `scripts/transformaciones.py`

## I. Objetivos del aporte individual

Diseñar, implementar y evidenciar las transformaciones que
dejan los predictores del Titanic en condiciones de ser usados
por un modelo, sin fuga de información desde el conjunto de prueba.

### Objetivos específicos

- Justificar cada transformación con hallazgos de las fases 2 y 3.
- Imputar la edad de forma reproducible y marcar las edades imputadas.
- Estandarizar las variables numéricas.
- Codificar con One-Hot las variables categóricas, incluidas las
  categorías faltantes y las no vistas.
- Evaluar la transformación logarítmica de la tarifa.
- Presentar evidencia cuantitativa y gráfica antes y después.
- Documentar decisiones, efectos y limitaciones.

La función principal `crear_preprocesador(columnas_numericas,
columnas_categoricas)` retorna un `ColumnTransformer` **sin ajustar**,
según el contrato de integración. Todos los parámetros estadísticos
se aprenden exclusivamente con el conjunto de entrenamiento.
""")


# =====================================================================
# II. ENTORNO
# =====================================================================

md("""
## II. Entorno y carga reproducible

Se reutilizan la carga validada (`cargar_datos.py`) y la partición
estratificada de la arquitectura común (`pipeline_final.py`), para que
las transformaciones se evalúen exactamente sobre la misma partición que
usará el pipeline integrado.
""")

codigo("""
from pathlib import Path
from importlib.metadata import version

import sys
import platform
import subprocess

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats
from sklearn.utils.validation import check_is_fitted
from sklearn.exceptions import NotFittedError

from IPython.display import display

candidatos = [Path.cwd(), Path.cwd().parent, Path.cwd() / "sumativa3"]

BASE_DIR = next(
    (
        ruta.resolve()
        for ruta in candidatos
        if (ruta / "scripts" / "transformaciones.py").exists()
    ),
    None
)

assert BASE_DIR is not None

sys.path.insert(0, str(BASE_DIR / "scripts"))

from cargar_datos import cargar_datos_integrados
from pipeline_final import (
    SEMILLA,
    particionar_datos,
    aplicar_preprocesador,
    validar_matriz
)
from transformaciones import (
    CATEGORIA_FALTANTE,
    ImputadorMedianaPorGrupo,
    crear_preprocesador,
    contar_atipicos_iqr,
    describir_forma,
    evaluar_transformacion_log
)

FIGURAS = BASE_DIR / "figuras"
FIGURAS.mkdir(exist_ok=True)

pd.set_option("display.float_format", "{:.4f}".format)
sns.set_theme(style="whitegrid")

print("Python:", platform.python_version())

bibliotecas = ["pandas", "numpy", "matplotlib", "seaborn",
               "scipy", "scikit-learn", "pytest"]

display(pd.DataFrame({
    "biblioteca": bibliotecas,
    "version": [version(b) for b in bibliotecas]
}))
""")

codigo("""
datos = cargar_datos_integrados()

print("Dataset integrado:", datos.shape)
print("Supervivientes:", datos["survived"].sum())
print("Edades faltantes:", datos["age"].isna().sum())
print("Puertos faltantes:", datos["embarked"].isna().sum())
""")


# =====================================================================
# III. JUSTIFICACION
# =====================================================================

md("""
## III. Hallazgos previos que justifican las transformaciones

Las decisiones no se toman por defecto: cada una responde a un
hallazgo del diagnóstico de calidad y del análisis exploratorio de las
fases 2 y 3. Se recalcula aquí la evidencia sobre el dataset integrado.

Esta revisión es descriptiva y usa los 891 registros, igual que el EDA
previo. Ningún parámetro de las transformaciones se calcula con ella:
los parámetros se aprenden más adelante, solo con entrenamiento.
""")

codigo("""
# 1. Valores faltantes en los predictores candidatos
candidatas = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]

faltantes = pd.DataFrame({
    "faltantes": datos[candidatas].isna().sum(),
    "porcentaje": datos[candidatas].isna().mean() * 100
})
display(faltantes[faltantes["faltantes"] > 0])

# 2. La falta de edad no es igual en todas las clases
tabla = pd.crosstab(datos["pclass"], datos["age"].isna())
chi2, p_valor, gl, _ = stats.chi2_contingency(tabla)

print("Edad faltante por clase (%):")
display((datos["age"].isna().groupby(datos["pclass"]).mean() * 100).round(2))
print(f"Chi-cuadrado = {chi2:.1f}; gl = {gl}; p = {p_valor:.2e}")

# 3. La edad observada cambia por clase y sexo
display(
    datos.groupby(["pclass", "sex"])["age"]
    .agg(["count", "median", "mean"])
    .rename(columns={"count": "n_observadas", "median": "mediana", "mean": "media"})
)
""")

codigo("""
# 4. Escalas muy distintas entre variables numéricas
numericas_eda = ["age", "fare", "sibsp", "parch", "pclass"]

escalas = datos[numericas_eda].agg(["mean", "std", "min", "max"]).T
escalas["rango"] = escalas["max"] - escalas["min"]
display(escalas)

# 5. Forma de la tarifa
forma_fare = describir_forma(datos["fare"])
print("Tarifa - asimetría:", round(forma_fare["asimetria"], 2),
      "| curtosis:", round(forma_fare["curtosis"], 2),
      "| atípicos IQR:", forma_fare["atipicos_iqr"],
      "| tarifas cero:", int((datos["fare"] == 0).sum()))

# 6. Variables categóricas nominales
for variable in ["sex", "embarked"]:
    print(variable, datos[variable].value_counts(dropna=False).to_dict())
""")

md("""
### III.1 Matriz de justificación

| # | Hallazgo previo (fases 2 y 3) | Evidencia | Transformación decidida |
|---|---|---|---|
| T1 | Edad con 177 faltantes (19,87 %) | Faltan más en 3ª clase; asociación con la clase (χ² = 46,1; p < 0,001) | Imputar con la **mediana por clase × sexo** y agregar el indicador `edad_imputada` |
| T2 | La edad típica cambia por clase y sexo | Medianas desde 21,5 años (3ª, mujeres) hasta 40 años (1ª, hombres) | Una mediana global asignaría la misma edad a perfiles muy distintos; se usa la del grupo |
| T3 | Tarifa con fuerte asimetría positiva y 116 atípicos por IQR | Asimetría 4,79; máximo 512,33; 15 tarifas cero | Evaluar **log1p** antes de estandarizar; conservar ceros y extremos |
| T4 | Escalas numéricas muy diferentes | Desviación de la tarifa ≈ 49,7 frente a ≈ 1,1 de `sibsp` | **Estandarizar** (media 0, desviación 1) con parámetros de entrenamiento |
| T5 | `sex` y `embarked` son nominales, sin orden | Categorías de texto | **One-Hot**, sin imponer un orden artificial |
| T6 | Dos puertos faltantes; en la Fase 2-3 se decidió no asignar puerto | 2 de 891 registros | Categoría explícita **`desconocido`**, no la moda |
| T7 | En el uso futuro pueden aparecer categorías no vistas | Requisito del contrato | `handle_unknown="ignore"`: una categoría nueva queda codificada con ceros |
""")


# =====================================================================
# IV. DISENO
# =====================================================================

md("""
## IV. Diseño del preprocesador

El preprocesador se construye con ramas paralelas de un
`ColumnTransformer`. Cada rama aplica una secuencia de pasos
(`Pipeline`) a un subconjunto de columnas.

Para la demostración se utilizan los siete predictores provisionales de
la arquitectura común. La selección definitiva corresponde al aporte de
Rodrigo; la función recibe cualquier lista de columnas que cumpla el
contrato.
""")

codigo("""
columnas_numericas = ["pclass", "age", "sibsp", "parch", "fare"]
columnas_categoricas = ["sex", "embarked"]

preprocesador = crear_preprocesador(columnas_numericas, columnas_categoricas)

# El contrato exige que la función retorne el preprocesador SIN AJUSTAR
try:
    check_is_fitted(preprocesador)
    ajustado_al_crear = True
except NotFittedError:
    ajustado_al_crear = False

print("Tipo:", type(preprocesador).__name__)
print("¿Ajustado al crearse?:", ajustado_al_crear)
assert not ajustado_al_crear

preprocesador
""")

codigo("""
ramas = pd.DataFrame([
    {
        "rama": "edad",
        "columnas": "age (+ pclass, sex como apoyo)",
        "pasos": "mediana por clase × sexo → StandardScaler",
        "aprendido en fit (solo entrenamiento)": "6 medianas de grupo + mediana global; media y desviación"
    },
    {
        "rama": "indicador_edad",
        "columnas": "age",
        "pasos": "1 si la edad faltaba, 0 si era observada",
        "aprendido en fit (solo entrenamiento)": "nada (regla determinista)"
    },
    {
        "rama": "tarifa",
        "columnas": "fare",
        "pasos": "mediana → log1p → StandardScaler",
        "aprendido en fit (solo entrenamiento)": "mediana; media y desviación de log1p(fare)"
    },
    {
        "rama": "numericas",
        "columnas": "pclass, sibsp, parch",
        "pasos": "a float → mediana → StandardScaler",
        "aprendido en fit (solo entrenamiento)": "medianas; medias y desviaciones"
    },
    {
        "rama": "categoricas",
        "columnas": "sex, embarked",
        "pasos": "a texto → 'desconocido' → One-Hot",
        "aprendido en fit (solo entrenamiento)": "categorías existentes"
    }
])

display(ramas)
""")


# =====================================================================
# V. PARTICION Y AJUSTE
# =====================================================================

md("""
## V. Partición demostrativa y ajuste exclusivo sobre entrenamiento

Se usa la partición estratificada común (80/20, semilla 42). El
preprocesador se ajusta con `fit_transform` sobre entrenamiento y solo
se **aplica** (`transform`) sobre prueba, mediante la función
`aplicar_preprocesador` de la arquitectura común.
""")

codigo("""
X = datos[columnas_numericas + columnas_categoricas].copy()
y = datos["survived"].copy()

X_train, X_test, y_train, y_test = particionar_datos(X, y)

matriz_train, matriz_test = aplicar_preprocesador(preprocesador, X_train, X_test)

print("Semilla:", SEMILLA)
print("Entrenamiento:", X_train.shape, "→", matriz_train.shape)
print("Prueba:", X_test.shape, "→", matriz_test.shape)

display(pd.DataFrame({
    "conjunto": ["Entrenamiento", "Prueba"],
    "edades_faltantes": [X_train["age"].isna().sum(), X_test["age"].isna().sum()],
    "puertos_faltantes": [X_train["embarked"].isna().sum(), X_test["embarked"].isna().sum()]
}))
""")

md("""
### V.1 Evidencia de prevención de fuga

Si el preprocesador se ajustara con los 891 registros, la información de
prueba influiría en las medianas y medias usadas para transformarla. Se
comparan los parámetros aprendidos con entrenamiento frente a los que se
habrían aprendido con todo el dataset.
""")

codigo("""
imputador = preprocesador.named_transformers_["edad"].named_steps["imputacion"]

medianas_train = imputador.medianas_.rename("mediana_entrenamiento")
medianas_todo = (
    datos.groupby(["pclass", "sex"])["age"].median().rename("mediana_todo_dataset")
)

comparacion_medianas = pd.concat([medianas_train, medianas_todo], axis=1)
comparacion_medianas["diferencia"] = (
    comparacion_medianas["mediana_entrenamiento"]
    - comparacion_medianas["mediana_todo_dataset"]
)
display(comparacion_medianas)

escalador_tarifa = preprocesador.named_transformers_["tarifa"].named_steps["escalamiento"]

print("Media de log1p(fare) aprendida en entrenamiento:",
      round(escalador_tarifa.mean_[0], 4))
print("Media de log1p(fare) en todo el dataset:      ",
      round(np.log1p(datos["fare"]).mean(), 4))
""")

md("""
Dos medianas de grupo y la media de la tarifa cambian según el conjunto
usado para ajustar. Las diferencias son pequeñas, pero demuestran que el
ajuste con todo el dataset filtraría información de prueba. Con el
diseño implementado, prueba se transforma solo con parámetros aprendidos
en entrenamiento.
""")


# =====================================================================
# VI. IMPUTACION
# =====================================================================

md("""
## VI. Imputación de la edad

Se comparan tres versiones de la edad en entrenamiento: las edades
observadas, la imputación global (alternativa descartada) y la
imputación por clase × sexo (decisión adoptada).
""")

codigo("""
edad_observada = X_train["age"].dropna()

edad_global = X_train["age"].fillna(X_train["age"].median())

edad_grupo = (
    ImputadorMedianaPorGrupo().fit(X_train).transform(X_train)["age"]
)

comparacion_edad = pd.DataFrame({
    "Observada": describir_forma(edad_observada),
    "Mediana global": describir_forma(edad_global),
    "Mediana clase × sexo": describir_forma(edad_grupo)
}).T

display(comparacion_edad)

# Edad media de los imputados por clase: ¿conserva el gradiente?
imputados = X_train["age"].isna()
gradiente = pd.DataFrame({
    "observada": X_train.loc[~imputados].groupby("pclass")["age"].mean(),
    "imputada_global": edad_global[imputados].groupby(X_train.loc[imputados, "pclass"]).mean(),
    "imputada_grupo": edad_grupo[imputados].groupby(X_train.loc[imputados, "pclass"]).mean()
})
print("Edad media por clase: observadas frente a imputadas")
display(gradiente)
""")

codigo("""
fig, ejes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)

bins = np.arange(0, 85, 5)

for eje, serie, titulo in [
    (ejes[0], edad_global, "Imputación con mediana global"),
    (ejes[1], edad_grupo, "Imputación por clase × sexo (adoptada)")
]:
    eje.hist(edad_observada, bins=bins, color="#4C72B0", alpha=0.85,
             label=f"Observadas (n = {edad_observada.size})")
    eje.hist(serie[imputados], bins=bins, color="#DD8452", alpha=0.9,
             label=f"Imputadas (n = {int(imputados.sum())})",
             bottom=np.histogram(edad_observada, bins=bins)[0])
    eje.set(title=titulo, xlabel="Edad (años)", ylabel="Pasajeros")
    eje.legend()

fig.suptitle("Figura VI.1. Edad en entrenamiento antes y después de imputar", y=1.02)
fig.tight_layout()
fig.savefig(FIGURAS / "lenin_f4_imputacion_edad.png", dpi=150, bbox_inches="tight")
plt.show()
""")

codigo("""
# Controles de la imputación sobre la salida final
edades_salida_test = (
    preprocesador.named_transformers_["edad"].named_steps["imputacion"]
    .transform(X_test)["age"]
)

observadas_test = X_test["age"].notna()

controles_imputacion = pd.DataFrame([
    ("Edades faltantes antes (entrenamiento + prueba)",
     int(X_train["age"].isna().sum() + X_test["age"].isna().sum())),
    ("Edades faltantes después de transformar",
     int(matriz_train["age"].isna().sum() + matriz_test["age"].isna().sum())),
    ("Edades marcadas con edad_imputada",
     int(matriz_train["edad_imputada"].sum() + matriz_test["edad_imputada"].sum())),
    ("Edades observadas de prueba modificadas",
     int((edades_salida_test[observadas_test] != X_test.loc[observadas_test, "age"]).sum()))
], columns=["control", "valor"])

display(controles_imputacion)

assert controles_imputacion["valor"].tolist() == [177, 0, 177, 0]
""")

md("""
La imputación por grupo mantiene el gradiente de edad entre clases que se
observa en los datos reales: los imputados de 1ª clase reciben edades
mayores que los de 3ª. La mediana global les asigna a todos la misma
edad y concentra 137 casos en un único valor (Figura VI.1).

Ambas imputaciones reducen la dispersión respecto de las edades
observadas, porque completan con valores centrales. La reducción es menor
con la mediana por grupo. Por eso el indicador `edad_imputada` permite
distinguir siempre las edades completadas de las observadas.
""")


# =====================================================================
# VII. TARIFA
# =====================================================================

md("""
## VII. Evaluación de la transformación logarítmica de la tarifa

Se usa `log1p(x) = log(1 + x)` porque el logaritmo de cero no existe y hay
pasajeros con tarifa cero. La evaluación se realiza con entrenamiento.
""")

codigo("""
evaluacion_log = evaluar_transformacion_log(X_train["fare"])
display(evaluacion_log)

atipicos_por_clase = pd.DataFrame({
    "atipicos_original": X_train.groupby("pclass")["fare"].apply(contar_atipicos_iqr),
    "atipicos_log1p": X_train.groupby("pclass")["fare"].apply(
        lambda s: contar_atipicos_iqr(np.log1p(s))
    )
})
print("Atípicos por IQR dentro de cada clase")
display(atipicos_por_clase)
""")

codigo("""
fig, ejes = plt.subplots(2, 2, figsize=(12, 7))

tarifa = X_train["fare"]
tarifa_log = np.log1p(tarifa)

ejes[0, 0].hist(tarifa, bins=40, color="#4C72B0")
ejes[0, 0].set(title=f"fare original (asimetría {tarifa.skew():.2f})",
               xlabel="Tarifa (£)", ylabel="Pasajeros")

ejes[0, 1].hist(tarifa_log, bins=40, color="#55A868")
ejes[0, 1].set(title=f"log1p(fare) (asimetría {tarifa_log.skew():.2f})",
               xlabel="log(1 + tarifa)", ylabel="Pasajeros")

sns.boxplot(x=X_train["pclass"], y=tarifa, ax=ejes[1, 0], color="#4C72B0")
ejes[1, 0].set(title="fare original por clase", xlabel="Clase", ylabel="Tarifa (£)")

sns.boxplot(x=X_train["pclass"], y=tarifa_log, ax=ejes[1, 1], color="#55A868")
ejes[1, 1].set(title="log1p(fare) por clase", xlabel="Clase", ylabel="log(1 + tarifa)")

fig.suptitle("Figura VII.1. Tarifa antes y después de log1p (entrenamiento)", y=1.01)
fig.tight_layout()
fig.savefig(FIGURAS / "lenin_f4_tarifa_log.png", dpi=150, bbox_inches="tight")
plt.show()
""")

codigo("""
# ¿Qué pasa si se estandariza sin logaritmo?
sin_log = crear_preprocesador(["fare"], [], transformar_tarifa=False).fit(X_train)
con_log = crear_preprocesador(["fare"], []).fit(X_train)

z_sin_log = sin_log.transform(X_train)["fare"]
z_con_log = con_log.transform(X_train)["log_fare"]

display(pd.DataFrame({
    "Estandarizada sin log": describir_forma(z_sin_log),
    "log1p + estandarizada": describir_forma(z_con_log)
}).T[["media", "desv_est", "min", "max", "asimetria", "atipicos_iqr"]])
""")

md("""
**Decisión: se adopta `log1p` antes de estandarizar.** En entrenamiento,
la asimetría baja de más de 4 a menos de 1 y la cantidad de atípicos por
IQR disminuye claramente. Sin el logaritmo, la estandarización conserva
la forma de la tarifa: la tarifa máxima queda a unas 10 desviaciones de la
media, y unos pocos valores dominarían cualquier modelo sensible a la
escala.

Dentro de cada clase, los atípicos bajan en 1ª (15 → 5) y 3ª (43 → 18),
pero suben en 2ª (7 → 11): el logaritmo comprime la cola derecha y deja
más visibles las tarifas bajas o cero de esa clase. Estos casos no se
eliminan; se trata de un efecto esperado de cambiar la escala, no de
nuevos errores.

La transformación no elimina pasajeros, conserva las tarifas cero
(`log1p(0) = 0`) y no garantiza normalidad. Las diferencias de tarifa
entre clases se mantienen después de transformar.
""")


# =====================================================================
# VIII. ESTANDARIZACION
# =====================================================================

md("""
## VIII. Estandarización de variables numéricas

`StandardScaler` resta la media y divide por la desviación estándar
aprendidas en entrenamiento: z = (x − media_train) / desv_train. El
resultado esperado es media 0 y desviación 1 **en entrenamiento**. En
prueba, los valores deben ser cercanos a esos, pero no exactos, porque se
usan los parámetros de entrenamiento.
""")

codigo("""
variables_escaladas = ["age", "log_fare", "pclass", "sibsp", "parch"]

antes = X_train.assign(log_fare=np.log1p(X_train["fare"]))

resumen_escala = pd.DataFrame({
    "media_antes_train": antes[variables_escaladas].mean(),
    "desv_antes_train": antes[variables_escaladas].std(),
    "media_despues_train": matriz_train[variables_escaladas].mean(),
    "desv_despues_train": matriz_train[variables_escaladas].std(ddof=0),
    "media_despues_test": matriz_test[variables_escaladas].mean(),
    "desv_despues_test": matriz_test[variables_escaladas].std(ddof=0)
})

display(resumen_escala)

assert np.allclose(resumen_escala["media_despues_train"], 0, atol=1e-10)
assert np.allclose(resumen_escala["desv_despues_train"], 1, atol=1e-10)
""")

codigo("""
fig, ejes = plt.subplots(1, 2, figsize=(12, 4.2))

antes_largo = X_train[["age", "fare", "pclass", "sibsp", "parch"]].melt(
    var_name="variable", value_name="valor"
)
despues_largo = matriz_train[variables_escaladas].melt(
    var_name="variable", value_name="valor"
)

sns.boxplot(data=antes_largo, x="variable", y="valor", ax=ejes[0], color="#4C72B0")
ejes[0].set(title="Antes: escalas originales", xlabel="", ylabel="Valor")

sns.boxplot(data=despues_largo, x="variable", y="valor", ax=ejes[1], color="#55A868")
ejes[1].axhline(0, color="black", linewidth=0.8)
ejes[1].set(title="Después: estandarizadas (z)", xlabel="", ylabel="z")

fig.suptitle("Figura VIII.1. Variables numéricas antes y después de estandarizar (entrenamiento)", y=1.02)
fig.tight_layout()
fig.savefig(FIGURAS / "lenin_f4_estandarizacion.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md("""
Antes de estandarizar, la tarifa ocupa un rango de cientos de libras y
domina visualmente al resto. Después, todas las variables quedan en la
misma escala, centradas en cero. La estandarización cambia la escala pero
no la forma: `sibsp` y `parch` siguen siendo discretas y asimétricas.
""")


# =====================================================================
# IX. ONE-HOT
# =====================================================================

md("""
## IX. Codificación One-Hot de variables categóricas

Cada categoría se convierte en una columna binaria. Las categorías se
aprenden en entrenamiento; el faltante de puerto se codifica como
`desconocido`, coherente con la decisión de no asignar un puerto
artificial tomada en las fases 2 y 3.
""")

codigo("""
codificador = preprocesador.named_transformers_["categoricas"].named_steps["one_hot"]

display(pd.DataFrame({
    "variable": columnas_categoricas,
    "categorias_aprendidas": [list(c) for c in codificador.categories_]
}))

columnas_one_hot = [c for c in matriz_train.columns if c.startswith(("sex_", "embarked_"))]

display(pd.DataFrame({
    "columna": columnas_one_hot,
    "unos_entrenamiento": matriz_train[columnas_one_hot].sum().astype(int).values,
    "unos_prueba": matriz_test[columnas_one_hot].sum().astype(int).values
}))

for prefijo in ["sex_", "embarked_"]:
    grupo = [c for c in columnas_one_hot if c.startswith(prefijo)]
    assert (matriz_train[grupo].sum(axis=1) == 1).all()
    assert (matriz_test[grupo].sum(axis=1) == 1).all()

print("Cada pasajero tiene exactamente una categoría activa por variable: OK")
""")

codigo("""
# Ejemplo antes/después: los 2 puertos faltantes y 2 pasajeros más
ejemplo = X_train[X_train["embarked"].isna()].index.tolist() + X_train.index[:2].tolist()

print("Antes")
display(X_train.loc[ejemplo, columnas_categoricas])
print("Después")
display(matriz_train.loc[ejemplo, columnas_one_hot])
""")

codigo("""
# Categoría no vista: un puerto inexistente en entrenamiento
nuevo = X_test.head(1).copy()
nuevo["embarked"] = "Z"

salida_nueva = preprocesador.transform(nuevo)

display(salida_nueva[[c for c in columnas_one_hot if c.startswith("embarked_")]])
print("Una categoría no vista no genera error y queda codificada con ceros.")
""")


# =====================================================================
# X. VALIDACION
# =====================================================================

md("""
## X. Validación integral del preprocesador

Se consolidan los controles en una tabla y se ejecutan las pruebas
automatizadas del módulo (`pruebas/test_transformaciones.py`).
""")

codigo("""
validar_matriz(matriz_train, len(X_train))
validar_matriz(matriz_test, len(X_test))

controles = pd.DataFrame([
    ("Retorna ColumnTransformer sin ajustar", not ajustado_al_crear),
    ("Mismas columnas en entrenamiento y prueba",
     list(matriz_train.columns) == list(matriz_test.columns)),
    ("Índices de pasajeros preservados",
     matriz_train.index.equals(X_train.index) and matriz_test.index.equals(X_test.index)),
    ("Sin valores faltantes tras transformar",
     int(matriz_train.isna().sum().sum() + matriz_test.isna().sum().sum()) == 0),
    ("Todos los valores son finitos",
     bool(np.isfinite(matriz_train.to_numpy(float)).all()
          and np.isfinite(matriz_test.to_numpy(float)).all())),
    ("Medianas de edad aprendidas solo con entrenamiento",
     imputador.medianas_.equals(X_train.groupby(["pclass", "sex"])["age"].median())),
    ("Edades observadas sin cambios", controles_imputacion["valor"].iloc[3] == 0),
    ("177 edades imputadas marcadas", controles_imputacion["valor"].iloc[2] == 177),
    ("Entrenamiento estandarizado (media 0, desv. 1)",
     bool(np.allclose(resumen_escala["media_despues_train"], 0, atol=1e-10))),
    ("Una categoría activa por variable categórica", True),
    ("Categoría no vista codificada sin error", bool((salida_nueva.filter(like="embarked_") == 0).all().all())),
    ("Nombres de salida en snake_case",
     all(c == c.lower() and " " not in c for c in matriz_train.columns))
], columns=["control", "resultado"])

controles["estado"] = np.where(controles["resultado"], "OK", "FALLA")
display(controles)

assert controles["resultado"].all()
print(f"Controles superados: {controles['resultado'].sum()}/{len(controles)}")
""")

codigo("""
resultado = subprocess.run(
    [sys.executable, "-m", "pytest",
     str(BASE_DIR / "pruebas" / "test_transformaciones.py"),
     "-q", "-p", "no:cacheprovider"],
    capture_output=True, text=True, cwd=BASE_DIR
)

print(resultado.stdout.strip().splitlines()[-1])
assert resultado.returncode == 0
""")

codigo("""
print("Variables de salida:", matriz_train.shape[1])
display(pd.DataFrame({
    "n": range(1, matriz_train.shape[1] + 1),
    "variable_salida": matriz_train.columns
}).set_index("n").T)

display(matriz_train.head())
""")


# =====================================================================
# XI. DECISIONES Y LIMITACIONES
# =====================================================================

md("""
## XI. Decisiones, efectos y limitaciones

### XI.1 Registro de decisiones

| ID | Decisión | Evidencia (sección) | Efecto en los datos |
|---|---|---|---|
| L01 | Ajustar todos los parámetros solo con entrenamiento | V.1 | Prueba se transforma con medianas, medias y categorías de entrenamiento |
| L02 | Edad: mediana por clase × sexo | III, VI | 177 edades completadas; el gradiente por clase se conserva |
| L03 | Indicador `edad_imputada` | VI | Las edades imputadas quedan identificadas en el modelo y en el análisis |
| L04 | Grupo no visto: mediana global de entrenamiento | Prueba automatizada | La imputación no falla ante combinaciones nuevas |
| L05 | Tarifa: log1p antes de estandarizar | VII | Asimetría de entrenamiento < 1; se conservan los ceros y los extremos |
| L06 | Estandarización de numéricas | VIII | Media 0 y desviación 1 en entrenamiento; escalas comparables |
| L07 | One-Hot para nominales | IX | `sex` y `embarked` sin orden artificial; 6 columnas binarias |
| L08 | Puerto faltante como `desconocido` | III, IX | 2 pasajeros conservados sin inventar puerto |
| L09 | Categorías no vistas ignoradas | IX | Codificación con ceros, sin error |
| L10 | Salida en DataFrame con nombres snake_case | X | Trazabilidad de cada columna en el notebook final y el informe |

### XI.2 Supuestos

- La edad faltante puede aproximarse con la mediana de pasajeros de
  la misma clase y sexo. No se sabe si la falta es aleatoria dentro de
  cada grupo.
- La tarifa refleja un precio no negativo; un valor negativo se
  considera un error y detiene la transformación.
- La partición demostrativa representa adecuadamente la distribución
  de las variables, porque está estratificada por `survived`.

### XI.3 Limitaciones

- **La imputación no recupera edades reales.** Reduce la dispersión y
  concentra valores en seis medianas. Por eso se marca con
  `edad_imputada` y se recomienda contrastar resultados con y sin
  imputados.
- **Estandarizar no corrige la asimetría.** En `sibsp` y `parch` se
  conservan la forma discreta y los extremos. El logaritmo se aplicó
  solo a la tarifa, donde el EDA mostró el problema más fuerte.
- **One-Hot sin eliminar una categoría** genera columnas linealmente
  dependientes (por ejemplo, `sex_female` + `sex_male` = 1). Es adecuado
  para la exploración y para modelos de árboles; un modelo lineal sin
  regularización requeriría `drop="first"`.
- **La categoría `desconocido` tiene solo 2 casos**, todos en
  entrenamiento. Su aporte estadístico es mínimo; su propósito es la
  trazabilidad.
- **Estas transformaciones no se validaron todavía contra el desempeño
  de un modelo**, porque la Fase 4 no contempla entrenarlo.
- Los predictores son provisionales; con la selección final de Rodrigo,
  las dimensiones de salida pueden cambiar.
""")


# =====================================================================
# XII. CIERRE
# =====================================================================

md("""
## XII. Cierre y uso en la integración

El módulo `transformaciones.py` queda listo para el pipeline común. Con
la selección de variables de Rodrigo, la integración se resume en:

```python
X, y, columnas_numericas, columnas_categoricas = seleccionar_variables(datos)
X_train, X_test, y_train, y_test = particionar_datos(X, y)

preprocesador = crear_preprocesador(columnas_numericas, columnas_categoricas)
matriz_train, matriz_test = aplicar_preprocesador(preprocesador, X_train, X_test)
```

Si las listas incluyen `age`, se aplica la imputación por grupo cuando
`pclass` y `sex` también son predictores. Si alguna de ellas falta, la
edad se imputa con la mediana global de entrenamiento. Si incluyen
`fare`, se aplica log1p. Cualquier otra numérica derivada (por ejemplo,
`family_size`) recibe mediana y estandarización; cualquier categórica
recibe `desconocido` y One-Hot.

**Figuras generadas para el informe y la presentación:**
`figuras/lenin_f4_imputacion_edad.png`, `figuras/lenin_f4_tarifa_log.png`
y `figuras/lenin_f4_estandarizacion.png`.

## Referencias

Kuhn, M., & Johnson, K. (2019). *Feature engineering and selection: A
practical approach for predictive models*. CRC Press.
https://doi.org/10.1201/9781315108230

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B.,
Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V.,
Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., &
Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal
of Machine Learning Research, 12*, 2825-2830.

Scikit-learn developers. (s. f.). *Column transformer with mixed types*.
https://scikit-learn.org/stable/auto_examples/compose/plot_column_transformer_mixed_types.html

Scikit-learn developers. (s. f.). *Common pitfalls and recommended
practices*. https://scikit-learn.org/stable/common_pitfalls.html

Scikit-learn developers. (s. f.). *Preprocessing data*.
https://scikit-learn.org/stable/modules/preprocessing.html

Waskom, M. (s. f.). *Seaborn-data: Titanic* [Conjunto de datos]. GitHub.
https://github.com/mwaskom/seaborn-data
""")


nb.cells = celdas

nbf.validate(nb)
nbf.write(nb, DESTINO)

print("Notebook generado:", DESTINO)
print("Total de celdas:", len(nb.cells))
print("Celdas de codigo:", sum(c.cell_type == "code" for c in nb.cells))
print("Celdas Markdown:", sum(c.cell_type == "markdown" for c in nb.cells))
print("GENERACION NOTEBOOK LENIN: OK")
