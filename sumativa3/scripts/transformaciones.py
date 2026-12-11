"""Transformaciones y normalizaciones de la Fase 4.

Aporte de Lenin Morales Salas (rama lenin-f4).

El módulo construye un ColumnTransformer de scikit-learn SIN AJUSTAR.
Todos los parámetros estadísticos (medianas, medias, desviaciones y
categorías) se aprenden recién cuando el pipeline llama a ``fit`` con
los datos de entrenamiento, y se reutilizan sin cambios en prueba.

Decisiones implementadas (justificadas en notebooks/lenin_f4.ipynb):

- Edad: imputación por mediana de clase x sexo, aprendida en
  entrenamiento, más el indicador ``edad_imputada``.
- Tarifa: log1p antes de estandarizar, para reducir la asimetría
  sin eliminar tarifas cero ni valores extremos.
- Otras numéricas: imputación por mediana y estandarización.
- Categóricas: categoría explícita ``desconocido`` para faltantes y
  codificación One-Hot que ignora categorías no vistas.
"""

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler
)
from sklearn.utils.validation import check_is_fitted


COLUMNA_EDAD = "age"
COLUMNA_TARIFA = "fare"
GRUPOS_EDAD = ("pclass", "sex")
CATEGORIA_FALTANTE = "desconocido"

VARIABLES_PROHIBIDAS = {
    "survived",
    "alive",
    "passenger_id",
    "_merge"
}


# ---------------------------------------------------------------------
# Imputación de edad por grupo
# ---------------------------------------------------------------------

class ImputadorMedianaPorGrupo(BaseEstimator, TransformerMixin):
    """Imputa una variable numérica con la mediana de su grupo.

    En ``fit`` aprende la mediana de la variable observada para cada
    combinación de los grupos (por defecto clase x sexo) y una mediana
    global de respaldo. En ``transform`` solo completa los faltantes:
    los valores observados no se modifican.

    Devuelve únicamente la columna imputada; las columnas de grupo se
    utilizan como apoyo y no se duplican en la salida.
    """

    def __init__(self, columna=COLUMNA_EDAD, grupos=GRUPOS_EDAD):
        self.columna = columna
        self.grupos = grupos

    def _validar_entrada(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "ImputadorMedianaPorGrupo requiere un DataFrame."
            )
        faltantes = [
            c for c in [self.columna, *self.grupos]
            if c not in X.columns
        ]
        if faltantes:
            raise KeyError(f"Columnas ausentes: {faltantes}")

    def fit(self, X, y=None):
        self._validar_entrada(X)

        observados = X.loc[X[self.columna].notna()]

        if observados.empty:
            raise ValueError(
                f"No hay valores observados de {self.columna}."
            )

        self.mediana_global_ = float(
            observados[self.columna].median()
        )

        if self.grupos:
            self.medianas_ = (
                observados
                .groupby(list(self.grupos), observed=True)[self.columna]
                .median()
            )
        else:
            self.medianas_ = pd.Series(dtype=float)

        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]

        return self

    def transform(self, X):
        check_is_fitted(self, "medianas_")
        self._validar_entrada(X)

        valores = X[self.columna].astype(float).copy()
        faltantes = valores.isna()

        if faltantes.any():
            reemplazo = pd.Series(
                self.mediana_global_,
                index=X.index,
                dtype=float
            )

            if self.grupos and len(self.medianas_):
                claves = pd.MultiIndex.from_frame(
                    X[list(self.grupos)]
                ) if len(self.grupos) > 1 else X[self.grupos[0]]

                por_grupo = pd.Series(
                    self.medianas_.reindex(claves).to_numpy(),
                    index=X.index
                )
                reemplazo = por_grupo.fillna(reemplazo)

            valores = valores.where(~faltantes, reemplazo)

        return pd.DataFrame({self.columna: valores}, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return np.asarray([self.columna], dtype=object)


# ---------------------------------------------------------------------
# Funciones auxiliares sin parámetros aprendidos
# ---------------------------------------------------------------------

def indicar_faltantes(X):
    """Marca con 1 los valores faltantes y con 0 los observados."""
    return pd.DataFrame(X).isna().astype(int)


def nombre_indicador_edad(transformador, columnas):
    """Nombre de salida del indicador de edad imputada."""
    return np.asarray(["edad_imputada"], dtype=object)


def log1p_no_negativo(X):
    """Aplica log(1 + x) y rechaza valores negativos."""
    datos = pd.DataFrame(X).astype(float)

    if (datos < 0).any().any():
        raise ValueError(
            "La transformación log1p requiere valores no negativos."
        )

    return np.log1p(datos)


def nombre_log(transformador, columnas):
    """Antepone log_ al nombre de cada variable transformada."""
    return np.asarray([f"log_{c}" for c in columnas], dtype=object)


def a_numerico(X):
    """Convierte booleanos o enteros a float, conservando NaN."""
    return pd.DataFrame(X).astype(float)


def nombre_one_hot(variable, categoria):
    """Nombre snake_case para cada columna One-Hot (embarked_c)."""
    texto = str(categoria).strip().lower().replace(" ", "_")
    return f"{variable}_{texto}"


def a_texto(X):
    """Normaliza categorías como texto, conservando los faltantes.

    Evita que una misma categoría aparezca como 1 y '1', y deja los
    faltantes como NaN para que la imputación los haga visibles.
    """
    datos = pd.DataFrame(X).astype(object)
    return datos.where(datos.isna(), datos.astype(str))


# ---------------------------------------------------------------------
# Validación de argumentos
# ---------------------------------------------------------------------

def _validar_columnas(columnas_numericas, columnas_categoricas):
    numericas = list(columnas_numericas)
    categoricas = list(columnas_categoricas)

    for columna in numericas + categoricas:
        if not isinstance(columna, str) or not columna:
            raise ValueError(f"Nombre de columna inválido: {columna!r}")

    if not numericas and not categoricas:
        raise ValueError("Debe indicarse al menos una columna.")

    if len(set(numericas)) != len(numericas):
        raise ValueError("Hay columnas numéricas repetidas.")

    if len(set(categoricas)) != len(categoricas):
        raise ValueError("Hay columnas categóricas repetidas.")

    comunes = set(numericas) & set(categoricas)
    if comunes:
        raise ValueError(
            f"Columnas en ambas listas: {sorted(comunes)}"
        )

    prohibidas = VARIABLES_PROHIBIDAS & set(numericas + categoricas)
    if prohibidas:
        raise ValueError(
            f"Variables prohibidas como predictores: {sorted(prohibidas)}"
        )

    return numericas, categoricas


# ---------------------------------------------------------------------
# Función principal acordada en el contrato
# ---------------------------------------------------------------------

def crear_preprocesador(
    columnas_numericas,
    columnas_categoricas,
    *,
    transformar_tarifa=True,
    imputar_edad_por_grupo=True
):
    """Crea el ColumnTransformer de la Fase 4, sin ajustar.

    Parámetros
    ----------
    columnas_numericas : list[str]
        Predictores numéricos. Si incluye ``age``, recibe imputación por
        clase x sexo más el indicador ``edad_imputada``. Si incluye
        ``fare``, se transforma con log1p antes de estandarizar.
    columnas_categoricas : list[str]
        Predictores categóricos, codificados con One-Hot.
    transformar_tarifa : bool, opcional
        Permite desactivar log1p en ``fare`` para comparar escenarios.
    imputar_edad_por_grupo : bool, opcional
        Si es False, la edad se imputa con la mediana global.

    Retorna
    -------
    sklearn.compose.ColumnTransformer
        Preprocesador sin ajustar, con salida en DataFrame de pandas.
    """

    numericas, categoricas = _validar_columnas(
        columnas_numericas,
        columnas_categoricas
    )

    disponibles = set(numericas) | set(categoricas)

    ramas = []

    # Edad: imputación por grupo + estandarización + indicador.
    if COLUMNA_EDAD in numericas:

        grupos = tuple(
            g for g in GRUPOS_EDAD
            if imputar_edad_por_grupo and g in disponibles
        )

        ramas.append((
            "edad",
            Pipeline([
                (
                    "imputacion",
                    ImputadorMedianaPorGrupo(
                        columna=COLUMNA_EDAD,
                        grupos=grupos
                    )
                ),
                ("escalamiento", StandardScaler())
            ]),
            [COLUMNA_EDAD, *grupos]
        ))

        ramas.append((
            "indicador_edad",
            FunctionTransformer(
                indicar_faltantes,
                feature_names_out=nombre_indicador_edad
            ),
            [COLUMNA_EDAD]
        ))

    # Tarifa: log1p + estandarización.
    if transformar_tarifa and COLUMNA_TARIFA in numericas:

        ramas.append((
            "tarifa",
            Pipeline([
                ("imputacion", SimpleImputer(strategy="median")),
                (
                    "logaritmo",
                    FunctionTransformer(
                        log1p_no_negativo,
                        feature_names_out=nombre_log
                    )
                ),
                ("escalamiento", StandardScaler())
            ]),
            [COLUMNA_TARIFA]
        ))

    especiales = {COLUMNA_EDAD}
    if transformar_tarifa:
        especiales.add(COLUMNA_TARIFA)

    otras_numericas = [c for c in numericas if c not in especiales]

    # Resto de numéricas: mediana + estandarización.
    if otras_numericas:

        ramas.append((
            "numericas",
            Pipeline([
                (
                    "tipo",
                    FunctionTransformer(
                        a_numerico,
                        feature_names_out="one-to-one"
                    )
                ),
                ("imputacion", SimpleImputer(strategy="median")),
                ("escalamiento", StandardScaler())
            ]),
            otras_numericas
        ))

    # Categóricas: 'desconocido' + One-Hot.
    if categoricas:

        ramas.append((
            "categoricas",
            Pipeline([
                (
                    "tipo",
                    FunctionTransformer(
                        a_texto,
                        feature_names_out="one-to-one"
                    )
                ),
                (
                    "imputacion",
                    SimpleImputer(
                        strategy="constant",
                        fill_value=CATEGORIA_FALTANTE
                    )
                ),
                (
                    "one_hot",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False,
                        feature_name_combiner=nombre_one_hot
                    )
                )
            ]),
            categoricas
        ))

    preprocesador = ColumnTransformer(
        ramas,
        remainder="drop",
        verbose_feature_names_out=False
    )

    preprocesador.set_output(transform="pandas")

    return preprocesador


# ---------------------------------------------------------------------
# Utilidades de evidencia para el notebook y el informe
# ---------------------------------------------------------------------

def contar_atipicos_iqr(serie, factor=1.5):
    """Cuenta valores fuera de [Q1 - k*IQR, Q3 + k*IQR]."""
    serie = pd.Series(serie).dropna()
    q1, q3 = serie.quantile([0.25, 0.75])
    iqr = q3 - q1
    return int(((serie < q1 - factor * iqr)
                | (serie > q3 + factor * iqr)).sum())


def describir_forma(serie):
    """Resume tendencia, dispersión y forma de una variable."""
    serie = pd.Series(serie).dropna().astype(float)
    return {
        "n": int(serie.size),
        "media": serie.mean(),
        "mediana": serie.median(),
        "desv_est": serie.std(),
        "min": serie.min(),
        "max": serie.max(),
        "asimetria": serie.skew(),
        "curtosis": serie.kurt(),
        "atipicos_iqr": contar_atipicos_iqr(serie)
    }


def evaluar_transformacion_log(serie):
    """Compara la forma de una variable antes y después de log1p."""
    serie = pd.Series(serie).dropna().astype(float)
    return pd.DataFrame({
        "original": describir_forma(serie),
        "log1p": describir_forma(np.log1p(serie))
    }).T


if __name__ == "__main__":

    from cargar_datos import cargar_datos_integrados
    from pipeline_final import particionar_datos, aplicar_preprocesador

    datos = cargar_datos_integrados()

    numericas = ["pclass", "age", "sibsp", "parch", "fare"]
    categoricas = ["sex", "embarked"]

    X = datos[numericas + categoricas].copy()
    y = datos["survived"].copy()

    X_train, X_test, _, _ = particionar_datos(X, y)

    preprocesador = crear_preprocesador(numericas, categoricas)

    matriz_train, matriz_test = aplicar_preprocesador(
        preprocesador, X_train, X_test
    )

    print("SUMATIVA 3 - TRANSFORMACIONES")
    print("-" * 45)
    print("Entrenamiento transformado:", matriz_train.shape)
    print("Prueba transformada:", matriz_test.shape)
    print("Variables de salida:")
    for numero, nombre in enumerate(matriz_train.columns, 1):
        print(f"{numero:02d}. {nombre}")

    print("\nFALTANTES TRAS TRANSFORMAR:",
          int(matriz_train.isna().sum().sum()
              + matriz_test.isna().sum().sum()))
    print("PREPROCESADOR AJUSTADO SOLO CON ENTRENAMIENTO: OK")
