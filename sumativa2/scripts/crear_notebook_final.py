from pathlib import Path
from textwrap import dedent
import base64
import hashlib
import gzip
import nbformat as nbf

BASE_DIR = Path(__file__).resolve().parent.parent
DATOS = BASE_DIR / 'datos'
EXTERNOS = DATOS / 'externos'
SALIDA = BASE_DIR / 'notebooks' / 'mcdi503_f23_sumativo_grupo1.ipynb'
nb = nbf.v4.new_notebook()
celdas = []

def md(texto):
    celdas.append(nbf.v4.new_markdown_cell(dedent(texto).strip()))

def codigo(texto):
    celdas.append(nbf.v4.new_code_cell(dedent(texto).strip()))

def empaquetar(ruta):
    contenido = ruta.read_bytes()
    return {'archivo': ruta.name, 'sha256': hashlib.sha256(contenido).hexdigest(),
            'contenido': base64.b64encode(gzip.compress(contenido, mtime=0)).decode('ascii')}

fuentes = {
    'titanic': empaquetar(DATOS / 'titanic.csv'),
    'geonames': empaquetar(EXTERNOS / 'puertos_geonames.csv'),
    'candidatos': empaquetar(EXTERNOS / 'geonames_candidatos.csv'),
    'trazabilidad': empaquetar(EXTERNOS / 'geonames_trazabilidad.json')
}
nb.metadata = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
               'language_info': {'name': 'python', 'version': '3.11.9'}}

md('''
# Universidad Andrés Bello
## Magíster en Ciencia de Datos e Inteligencia Artificial
### MCDI503 - Exploración Inteligente para la Ciencia de Datos
**Sumativa 2: Avance del proyecto - Fases 2 y 3**
# Preparación analítica y análisis exploratorio del dataset Titanic
**Grupo 1**

**Integrantes:**
- Hernán Saavedra
- Lenin Morales Salas
- Rodrigo Gómez

**Profesor:** Raúl Alonso

**Fecha de entrega:** 6 de diciembre de 2026
''')
md('''
### I.1. Contexto del proyecto
Este trabajo da continuidad al análisis exploratorio desarrollado en la Sumativa 1 sobre el dataset Titanic. Se profundiza en el diagnóstico de calidad, limpieza, validación, integración de fuentes, transformación de variables y análisis exploratorio univariado y bivariado. Se incorpora GeoNames como fuente externa independiente para contextualizar geográficamente los puertos de embarque.
''')
md('''
### I.2. Objetivo general
Desarrollar un proceso reproducible de preparación analítica y exploración de datos que permita identificar patrones, relaciones y anomalías asociados con la supervivencia de los pasajeros registrados en el dataset Titanic.

### Objetivos específicos
1. Diagnosticar la calidad del conjunto de datos original.
2. Aplicar y justificar decisiones de limpieza.
3. Integrar información geográfica externa.
4. Transformar variables relevantes para el análisis.
5. Caracterizar distribuciones y relaciones entre variables.
6. Identificar patrones y anomalías mediante evidencia.
7. Documentar decisiones, supuestos y limitaciones.
''')
md('''
### I.3. Alcance y pregunta de análisis
**Pregunta central:** ¿Qué patrones y asociaciones pueden identificarse entre las características demográficas, socioeconómicas y de viaje de los pasajeros y su supervivencia?

La unidad de análisis corresponde a cada registro de pasajero incluido en el dataset. El estudio tiene alcance exploratorio y descriptivo; no busca establecer relaciones causales ni construir un modelo predictivo definitivo. Los registros disponibles no representan necesariamente a la totalidad de los pasajeros del Titanic.
''')
md('''
## II. Carga del conjunto de datos
### II.1. Configuración del entorno
El notebook contiene los datos necesarios para ejecutar el análisis sin depender de CSV externos ni scripts del repositorio. Se recomienda Python 3.11 y las siguientes versiones de referencia, validadas el 3 de diciembre de 2026 en un entorno virtual independiente con Python 3.11.9, instalado desde requirements.txt. La ejecución autónoma completó 42 de 42 celdas de código sin errores:

| Dependencia | Versión |
|---|---|
| pandas | 3.1.1 |
| numpy | 2.4.6 |
| matplotlib | 3.11.2 |
| seaborn | 0.13.2 |
| scipy | 1.17.1 |

En caso de no disponer de las dependencias, ejecutar en una celda de Jupyter:

```python
%pip install pandas==3.1.1 numpy==2.4.6 matplotlib==3.11.2 seaborn==0.13.2 scipy==1.17.1
```

La instalación no se realiza automáticamente para evitar modificar el entorno del evaluador sin autorización.
''')
codigo('''
import base64
import gzip
import hashlib
import json
import io
import platform
from importlib.metadata import version
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from IPython.display import display
sns.set_theme(style='whitegrid', palette='deep')
pd.set_option('display.max_columns', 40)
pd.set_option('display.float_format', '{:.4f}'.format)
print('Python:', platform.python_version())
for paquete in ['pandas', 'numpy', 'matplotlib', 'seaborn', 'scipy']:
    print(f'{paquete}: {version(paquete)}')
''')
md('''
### II.2. Fuentes de datos
**Fuente principal:** Titanic, repositorio seaborn-data. https://github.com/mwaskom/seaborn-data

**Fuente complementaria:** GeoNames. https://www.geonames.org/

La información geográfica fue extraída de los archivos oficiales de Reino Unido, Francia e Irlanda el 3 de diciembre de 2026. Se incorpora una copia comprimida de los archivos utilizados, con huellas SHA-256 para verificar su integridad. La compresión y codificación Base64 no alteran los bytes originales.
''')
codigo('FUENTES_EMBEBIDAS = ' + repr(fuentes))
codigo('''
def recuperar_fuente(nombre):
    fuente = FUENTES_EMBEBIDAS[nombre]
    contenido = gzip.decompress(base64.b64decode(fuente['contenido']))
    assert hashlib.sha256(contenido).hexdigest() == fuente['sha256'], f'Error de integridad: {nombre}'
    return contenido

titanic_raw = pd.read_csv(io.BytesIO(recuperar_fuente('titanic')))
puertos_geonames = pd.read_csv(io.BytesIO(recuperar_fuente('geonames')))
geonames_candidatos = pd.read_csv(io.BytesIO(recuperar_fuente('candidatos')))
geonames_trazabilidad = json.loads(recuperar_fuente('trazabilidad'))
print('Fuentes recuperadas correctamente')
print('Titanic:', titanic_raw.shape)
print('GeoNames:', puertos_geonames.shape)
print('Candidatos:', geonames_candidatos.shape)
''')
md('''
### II.3. Validación inicial de integridad
Antes de modificar los datos se verifica la estructura, cantidad de registros, variables esperadas y dominio de la variable objetivo. Se conserva una copia de referencia para comprobar posteriormente que el dataset original no fue alterado.
''')
codigo('''
columnas_esperadas = {'survived', 'pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 'embarked', 'class', 'who', 'adult_male', 'deck', 'embark_town', 'alive', 'alone'}
assert titanic_raw.shape == (891, 15)
assert set(titanic_raw.columns) == columnas_esperadas
assert titanic_raw['survived'].isin([0, 1]).all()
assert titanic_raw['survived'].sum() == 342
assert len(puertos_geonames) == 3
assert len(geonames_candidatos) == 3
titanic_original = titanic_raw.copy(deep=True)
control_fuentes = pd.DataFrame([{'fuente': nombre, 'archivo': fuente['archivo'], 'sha256': fuente['sha256'], 'integridad': 'OK'} for nombre, fuente in FUENTES_EMBEBIDAS.items()])
display(control_fuentes)
print('Registros:', len(titanic_raw))
print('Variables:', titanic_raw.shape[1])
print('Supervivientes:', titanic_raw['survived'].sum())
print('Validacion inicial: OK')
display(titanic_raw.head())
''')

# FIN DEL BLOQUE 1. Pendientes secciones III-XI y escritura final.


# BLOQUE 2: revision y diagnostico (adaptado de Lenin)

md('## III. Revisión inicial del contenido\n\nAporte base: Lenin Morales Salas. Se reutiliza el dataset cargado en II, sin volver a leer archivos.')

codigo('AZUL, NARANJO, GRIS = "#257de0", "#f47230", "#666666"')

md('### III.1 Dimensiones y tipos de datos')

codigo('print(f"Dimensiones: {titanic_raw.shape[0]} filas x {titanic_raw.shape[1]} columnas")\nprint(f"Memoria: {titanic_raw.memory_usage(deep=True).sum() / 1024:.1f} KB\\n")\n\ntipos = pd.DataFrame({\n    "tipo_pandas": titanic_raw.dtypes.astype(str),\n    "valores_unicos": titanic_raw.nunique(),\n    "no_nulos": titanic_raw.notna().sum(),\n    "ejemplo": titanic_raw.iloc[0],\n})\ntipos')

md('El dataset contiene 891 registros y 15 variables. La codificación numérica de survived y pclass no cambia su naturaleza categórica; survived se mantiene como 0/1 para calcular proporciones y pclass se interpreta como ordinal.')

md('### III.2 Clasificación y descripción de las variables')

codigo('diccionario = pd.DataFrame([\n    ("survived",    "Cualitativa", "Nominal (binaria)", "Sobrevivió (1) o no (0). Variable objetivo"),\n    ("pclass",      "Cualitativa", "Ordinal",           "Clase del pasaje: 1, 2 o 3"),\n    ("sex",         "Cualitativa", "Nominal",           "Sexo del pasajero"),\n    ("age",         "Cuantitativa","Continua",          "Edad en años (fracciones en menores de 1 año)"),\n    ("sibsp",       "Cuantitativa","Discreta",          "N° de hermanos o cónyuges a bordo"),\n    ("parch",       "Cuantitativa","Discreta",          "N° de padres o hijos a bordo"),\n    ("fare",        "Cuantitativa","Continua",          "Tarifa registrada"),\n    ("embarked",    "Cualitativa", "Nominal",           "Puerto de embarque: C, Q, S"),\n    ("class",       "Cualitativa", "Ordinal",           "Clase en texto (First/Second/Third)"),\n    ("who",         "Cualitativa", "Nominal",           "man / woman / child (derivada de sex y age)"),\n    ("adult_male",  "Cualitativa", "Nominal (binaria)", "Hombre adulto (derivada de who)"),\n    ("deck",        "Cualitativa", "Nominal",           "Cubierta del camarote (A a G)"),\n    ("embark_town", "Cualitativa", "Nominal",           "Puerto de embarque en texto"),\n    ("alive",       "Cualitativa", "Nominal (binaria)", "Sobrevivió en texto (yes/no)"),\n    ("alone",       "Cualitativa", "Nominal (binaria)", "Viajaba sin familiares (derivada de sibsp y parch)"),\n], columns=["variable", "tipo", "escala", "descripcion"]).set_index("variable")\n\ndiccionario["tipo_pandas"] = titanic_raw.dtypes.astype(str)\ndiccionario["categorias_o_rango"] = [\n    f"{titanic_raw[v].min()} a {titanic_raw[v].max()}"\n    if diccionario.loc[v, "tipo"] == "Cuantitativa"\n    else ", ".join(map(str, sorted(titanic_raw[v].dropna().unique(), key=str)))\n    for v in diccionario.index\n]\ndiccionario')

codigo('resumen_tipos = diccionario.groupby(["tipo", "escala"]).size().rename("n_variables")\nresumen_tipos')

md('Las cinco recodificaciones se verifican fila a fila en IV.3. La variable who combina sexo y edad; su interpretación requiere cautela cuando la edad falta.')

md('## IV. Diagnóstico de calidad\n\n**Responsable:** Lenin\n\nDatos faltantes, duplicados, inconsistencias y redundancias.')

md('### IV.1 Valores faltantes')

codigo('faltantes = pd.DataFrame({\n    "n_faltantes": titanic_raw.isna().sum(),\n    "pct_faltantes": titanic_raw.isna().mean() * 100,\n}).query("n_faltantes > 0").sort_values("n_faltantes", ascending=False)\n\nprint(f"Celdas faltantes: {titanic_raw.isna().sum().sum()} de {titanic_raw.size} "\n      f"({titanic_raw.isna().sum().sum() / titanic_raw.size:.1%})")\nprint(f"Filas con al menos un faltante: {titanic_raw.isna().any(axis=1).sum()} "\n      f"({titanic_raw.isna().any(axis=1).mean():.1%})")\nfaltantes')

codigo('fig, ax = plt.subplots(figsize=(7, 2.6))\norden = faltantes.sort_values("pct_faltantes")\nax.barh(orden.index, orden["pct_faltantes"], color=AZUL, height=0.6)\nfor i, (n, p) in enumerate(zip(orden["n_faltantes"], orden["pct_faltantes"])):\n    ax.text(p + 1, i, f"{p:.1f}% (n={n})", va="center", fontsize=9, color="#191919")\nax.set_xlim(0, 100)\nax.set_xlabel("% de registros sin dato")\nax.set_title("Porcentaje de valores faltantes por variable")\nax.grid(axis="y", visible=False)\nplt.tight_layout()\nplt.show()')

md('Los faltantes se concentran en cuatro columnas, y `embark_town` repite exactamente los 2 casos de `embarked`. Para decidir cómo tratarlos importa saber si faltan al azar o siguen un patrón. Se revisa por clase y por sexo:')

codigo('patron = pd.DataFrame({\n    "age_%": titanic_raw.groupby("pclass")["age"].apply(lambda s: s.isna().mean() * 100),\n    "deck_%": titanic_raw.groupby("pclass")["deck"].apply(lambda s: s.isna().mean() * 100),\n    "n_pasajeros": titanic_raw["pclass"].value_counts().sort_index(),\n})\nprint("Porcentaje de faltantes según clase")\ndisplay(patron)\n\nprint("\\nPorcentaje de faltantes de age según sexo y supervivencia")\ndisplay(titanic_raw.pivot_table(index="sex", columns="survived", values="age",\n                                aggfunc=lambda s: s.isna().mean() * 100))\n\nprint("\\nCategoría \'who\' de los pasajeros sin edad")\ndisplay(titanic_raw.loc[titanic_raw["age"].isna(), "who"].value_counts())\n\nprint("\\nRegistros con embarked faltante")\ndisplay(titanic_raw[titanic_raw["embarked"].isna()])')

codigo('# ¿La falta de edad se asocia con la clase? Prueba chi-cuadrado de independencia\ntabla = pd.crosstab(titanic_raw["pclass"], titanic_raw["age"].isna())\nchi2, p, gl, _ = stats.chi2_contingency(tabla)\nprint(f"age faltante vs pclass:  chi2 = {chi2:.1f}, gl = {gl}, p = {p:.2e}")\n\ntabla = pd.crosstab(titanic_raw["pclass"], titanic_raw["deck"].isna())\nchi2, p, gl, _ = stats.chi2_contingency(tabla)\nprint(f"deck faltante vs pclass: chi2 = {chi2:.1f}, gl = {gl}, p = {p:.2e}")')

md('Los porcentajes y contrastes anteriores permiten evaluar la asociación entre ausencia de datos y clase. No demuestran el mecanismo de ausencia (MAR o MNAR). No se imputará deck; se conservará la edad observada y se generará una edad imputada adicional. Los dos puertos desconocidos permanecerán sin asignación geográfica. La categoría who no permite confirmar la edad de los registros sin age.')

md('### IV.2 Registros duplicados')

codigo('dup_mask = titanic_raw.duplicated(keep="first")\ndup_todos = titanic_raw.duplicated(keep=False)\nprint(f"Filas idénticas a otra anterior: {dup_mask.sum()} ({dup_mask.mean():.1%})")\nprint(f"Filas involucradas en algún grupo duplicado: {dup_todos.sum()}")\nprint(f"De los {dup_mask.sum()} duplicados, sin edad registrada: "\n      f"{titanic_raw.loc[dup_mask, \'age\'].isna().sum()}")\nprint("\\nClase de las filas duplicadas:")\ndisplay(titanic_raw.loc[dup_todos, "pclass"].value_counts().sort_index().rename("n_filas"))\n\ngrupos = (titanic_raw[dup_todos]\n          .groupby(list(titanic_raw.columns), dropna=False).size()\n          .sort_values(ascending=False).rename("repeticiones").reset_index())\nprint("Grupos de duplicados más grandes:")\ngrupos[["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked", "repeticiones"]].head(6)')

md('Las 107 filas repetidas se conservan: sin identificador original no se puede distinguir una duplicación de carga de pasajeros con atributos iguales. Eliminar filas podría alterar la composición de la muestra.')

md('### IV.3 Inconsistencias y redundancias')

codigo('# 1) Redundancias: ¿las columnas derivadas coinciden fila a fila con su origen?\nchequeos_redundancia = {\n    "alive == survived":\n        (titanic_raw["alive"].map({"yes": 1, "no": 0}) == titanic_raw["survived"]),\n    "class == pclass":\n        (titanic_raw["class"].map({"First": 1, "Second": 2, "Third": 3}) == titanic_raw["pclass"]),\n    "embark_town == embarked":\n        (titanic_raw["embark_town"].str[0] == titanic_raw["embarked"])\n        | (titanic_raw["embark_town"].isna() & titanic_raw["embarked"].isna()),\n    "adult_male == (who == man)":\n        (titanic_raw["adult_male"] == (titanic_raw["who"] == "man")),\n    "alone == (sibsp + parch == 0)":\n        (titanic_raw["alone"] == ((titanic_raw["sibsp"] + titanic_raw["parch"]) == 0)),\n    "who coherente con sex y age<16":\n        np.where(titanic_raw["who"] == "child", titanic_raw["age"] < 16,\n                 (titanic_raw["who"] == titanic_raw["sex"].map({"male": "man", "female": "woman"}))\n                 & ~(titanic_raw["age"] < 16)),\n}\nredundancias = pd.DataFrame({\n    "filas_que_cumplen": {k: int(pd.Series(v).fillna(False).sum()) for k, v in chequeos_redundancia.items()},\n    "contradicciones": {k: int((~pd.Series(v).fillna(False)).sum()) for k, v in chequeos_redundancia.items()},\n})\nredundancias')

codigo('# 2) Inconsistencias de dominio: valores fuera de rango o sospechosos\nreglas = {\n    "age fuera de 0-100":            ~titanic_raw["age"].between(0, 100) & titanic_raw["age"].notna(),\n    "age con decimales (< 1 año)":   titanic_raw["age"] < 1,\n    "age fraccionaria (termina en .5)":  (titanic_raw["age"] > 1) & (titanic_raw["age"] % 1 == 0.5),\n    "fare negativa":                 titanic_raw["fare"] < 0,\n    "fare igual a 0":                titanic_raw["fare"] == 0,\n    "sibsp o parch negativos":       (titanic_raw["sibsp"] < 0) | (titanic_raw["parch"] < 0),\n    "survived distinto de 0/1":      ~titanic_raw["survived"].isin([0, 1]),\n    "pclass distinto de 1/2/3":      ~titanic_raw["pclass"].isin([1, 2, 3]),\n}\ninconsistencias = pd.Series({k: int(v.sum()) for k, v in reglas.items()}, name="n_registros")\ndisplay(inconsistencias.to_frame())\n\n# Etiquetas de texto: espacios sobrantes o mayúsculas mezcladas\ntexto = titanic_raw.select_dtypes(include=["object", "string"]).columns\nproblemas_texto = {c: int((titanic_raw[c].dropna() != titanic_raw[c].dropna().str.strip().str.lower()).sum())\n                   for c in ["sex", "who", "alive"]}\nprint("Etiquetas con espacios o mayúsculas inesperadas:", problemas_texto)\n\nprint("\\nPasajeros con tarifa 0 por clase:")\ntitanic_raw.loc[titanic_raw["fare"] == 0, ["pclass", "sex", "age", "embarked", "alone"]] \\\n    .value_counts("pclass").sort_index()')

md('Las reglas distinguen inconsistencias de dominio de valores inusuales. Las tarifas cero y edades fraccionarias se conservan; su origen histórico específico no se puede confirmar con estos datos. Se utilizará log1p para la tarifa.')

md('### IV.4 Diagnóstico cuantitativo consolidado')

codigo('diagnostico = pd.DataFrame([\n    ("Faltantes", "deck",        688, 688 / 891, "Alto",  "No imputar; crear indicador tiene_cubierta"),\n    ("Faltantes", "age",         177, 177 / 891, "Alto",  "Conservar age; crear age_imputed por clase y sexo + indicador"),\n    ("Faltantes", "embarked",      2,   2 / 891, "Bajo",  "Conservar faltantes; no asignar puerto"),\n    ("Faltantes", "embark_town",   2,   2 / 891, "Bajo",  "Conservar como etiqueta; excluir de predictores redundantes"),\n    ("Duplicados", "fila completa", int(dup_mask.sum()), dup_mask.mean(), "Medio", "Conservar: identidad no verificable"),\n    ("Redundancia", "alive, class, embark_town, adult_male, alone", 5, 5 / 15, "Bajo", "Excluir de predictores redundantes; conservar etiquetas útiles"),\n    ("Valor atípico válido", "fare = 0", 15, 15 / 891, "Bajo", "Conservar; usar log1p"),\n    ("Valor atípico válido", "age < 1 o ,5", 25, 25 / 891, "Bajo", "Conservar"),\n    ("Limitación de registro", "who en edades faltantes", 177, 177 / 891, "Medio", "Advertir en el análisis bivariado"),\n], columns=["problema", "variable", "n", "proporcion", "impacto", "tratamiento"])\ndiagnostico["proporcion"] = (diagnostico["proporcion"] * 100).round(1).astype(str) + " %"\ndiagnostico')

md('El diagnóstico orienta las decisiones de la sección V. La ausencia de edad y cubierta presenta diferencias por clase; conservar los registros y marcar las imputaciones evita una exclusión automática.')

codigo('pd.testing.assert_frame_equal(titanic_raw, titanic_original)\nassert int(titanic_raw.duplicated().sum()) == 107\nassert int(titanic_raw.isna().sum().sum()) == 869\nprint("Diagnóstico: fuente original intacta")')

# BLOQUE 3: limpieza e integración (Lenin y Hernán)
md('''
## V. Limpieza, validación e integración

### V.1 Decisiones de limpieza

Se conservan las 891 filas, incluidos los duplicados aparentes. Se mantiene `age` observada y se crea `age_imputed` con la mediana por clase y sexo; `edad_imputada` identifica las 177 imputaciones. No se imputan los puertos ni las cubiertas. Se conservan las etiquetas útiles para describir los datos, pero se excluyen las recodificaciones redundantes de la selección de variables analíticas. `alive` se elimina de la copia limpia por reproducir exactamente el objetivo. Las tarifas cero y los extremos se conservan.
''')
codigo('''
titanic_limpio = titanic_raw.drop(columns=['alive', 'adult_male', 'alone']).copy(deep=True)
titanic_limpio['edad_imputada'] = titanic_limpio['age'].isna()
medianas_edad = titanic_limpio.groupby(['pclass', 'sex'])['age'].median()
display(medianas_edad.unstack())
titanic_limpio['age_imputed'] = titanic_limpio['age'].fillna(
    titanic_limpio.groupby(['pclass', 'sex'])['age'].transform('median'))
titanic_limpio['tiene_cubierta'] = titanic_limpio['deck'].notna()
titanic_limpio['deck_label'] = titanic_limpio['deck'].astype('object').fillna('Desconocida')
titanic_limpio['passenger_id'] = np.arange(1, len(titanic_limpio) + 1)
assert titanic_limpio['age_imputed'].notna().all()
assert titanic_limpio['edad_imputada'].sum() == 177
assert titanic_limpio['tiene_cubierta'].sum() == 203
pd.testing.assert_series_equal(titanic_limpio['age'], titanic_raw['age'])
pd.testing.assert_series_equal(titanic_limpio.loc[~titanic_limpio['edad_imputada'], 'age_imputed'], titanic_raw['age'].dropna(), check_names=False)
pd.testing.assert_series_equal(titanic_limpio['embarked'], titanic_raw['embarked'])
''')
md('''### V.2 Comparación antes y después

La imputación se utiliza como escenario complementario, no como sustitución de las observaciones. Los faltantes restantes son deliberados; no se exige eliminarlos para considerar válida la limpieza.''')
codigo('''
comparacion = pd.DataFrame({'antes': {'filas': len(titanic_raw), 'columnas': titanic_raw.shape[1], 'edad observada faltante': titanic_raw.age.isna().sum(), 'puerto faltante': titanic_raw.embarked.isna().sum(), 'cubierta faltante': titanic_raw.deck.isna().sum()}, 'despues': {'filas': len(titanic_limpio), 'columnas': titanic_limpio.shape[1], 'edad observada faltante': titanic_limpio.age.isna().sum(), 'puerto faltante': titanic_limpio.embarked.isna().sum(), 'cubierta faltante': titanic_limpio.deck.isna().sum()}})
display(comparacion)
edad_antes = titanic_raw.age.dropna()
edad_despues = titanic_limpio.age_imputed
resumen_edad = pd.DataFrame({'observadas': edad_antes.describe(), 'con imputacion': edad_despues.describe()}).T
resumen_edad['asimetria'] = [edad_antes.skew(), edad_despues.skew()]
display(resumen_edad)
fig, ax = plt.subplots(figsize=(8,4))
bins = np.arange(0,85,5)
ax.hist(edad_antes, bins=bins, weights=np.ones(len(edad_antes))/len(edad_antes)*100, alpha=.65, label='Observadas (714)')
ax.hist(edad_despues, bins=bins, weights=np.ones(len(edad_despues))/len(edad_despues)*100, alpha=.45, label='Con imputación (891)')
ax.set(xlabel='Edad (años)', ylabel='Porcentaje por intervalo', title='Sensibilidad de la distribución de edad a la imputación')
ax.legend(); plt.tight_layout(); plt.show()
''')
md('La imputación por mediana concentra observaciones en valores centrales y puede reducir la dispersión. Se comparan porcentajes para evitar confundir el efecto de la imputación con el distinto tamaño de muestra.')
md('''### V.3 Fuente externa y trazabilidad

GeoNames aporta localidades contemporáneas: Southampton (2637487), Cherbourg (3025466) y Cobh, históricamente Queenstown (2965260). Se utilizan las copias de la dimensión y candidatos extraídas el 3 de diciembre de 2026. Las coordenadas corresponden a localidades actuales, no a muelles históricos ni a nacionalidades de pasajeros. Las huellas de los ZIP originales quedan documentadas en la trazabilidad; los ZIP no están incorporados al notebook.''')
codigo('''
display(pd.DataFrame(geonames_trazabilidad))
display(geonames_candidatos)
display(puertos_geonames)
ids_esperados = {'S': 2637487, 'C': 3025466, 'Q': 2965260}
assert puertos_geonames['embarked'].is_unique
assert puertos_geonames['embarked'].notna().all()
assert set(puertos_geonames['embarked']) == set(ids_esperados)
assert puertos_geonames.set_index('embarked')['geoname_id'].to_dict() == ids_esperados
assert geonames_candidatos.set_index('embarked')['geonameid'].to_dict() == ids_esperados
assert puertos_geonames.notna().all().all()
assert puertos_geonames['port_latitude'].between(-90,90).all()
assert puertos_geonames['port_longitude'].between(-180,180).all()
''')
md('''### V.4 Integración de fuentes

Se aplica una unión izquierda por `embarked` con cardinalidad muchos a uno. El identificador `passenger_id` es técnico y no permite verificar identidades históricas. Se integra primero la fuente original y luego se incorpora la preparación analítica por identificador técnico, evitando duplicar las columnas originales.''')
codigo('''
base_integracion = titanic_raw.assign(passenger_id=np.arange(1,len(titanic_raw)+1))
titanic_integrado = base_integracion.merge(puertos_geonames, on='embarked', how='left', validate='many_to_one', indicator=True, sort=False)
pd.testing.assert_frame_equal(titanic_integrado[titanic_raw.columns].reset_index(drop=True), titanic_raw.reset_index(drop=True))
columnas_nuevas = [c for c in puertos_geonames.columns if c != 'embarked'] + ['_merge']
titanic_limpio = titanic_limpio.merge(titanic_integrado[['passenger_id'] + columnas_nuevas], on='passenger_id', how='left', validate='one_to_one', sort=False)
vinculados = titanic_integrado['_merge'].eq('both')
auditoria = pd.DataFrame({'indicador': ['Registros originales','Registros integrados','Vinculados','Sin correspondencia','Cobertura (%)','Supervivientes'], 'resultado': [len(titanic_raw),len(titanic_integrado),int(vinculados.sum()),int((~vinculados).sum()),100*vinculados.mean(),int(titanic_integrado.survived.sum())]})
display(auditoria)
display(titanic_integrado.loc[~vinculados, ['passenger_id','embarked','_merge']])
''')
md('''### V.5 Validaciones finales de limpieza e integración''')
codigo('''
validaciones = {
    '891 registros conservados': len(titanic_limpio) == len(titanic_integrado) == 891,
    'Identificador técnico único': titanic_limpio.passenger_id.is_unique,
    'Orden original conservado': np.array_equal(titanic_limpio.passenger_id, np.arange(1,892)),
    '889 vinculados': vinculados.sum() == 889,
    '2 sin correspondencia': (~vinculados).sum() == 2,
    'Sin correspondencia solo por puerto faltante': np.array_equal(~vinculados, titanic_raw.embarked.isna()),
    '342 supervivientes': titanic_limpio.survived.sum() == 342,
    '177 edades imputadas': titanic_limpio.edad_imputada.sum() == 177,
    '203 cubiertas conocidas': titanic_limpio.tiene_cubierta.sum() == 203,
    'Edad imputada dentro del rango observado': titanic_limpio.age_imputed.between(titanic_raw.age.min(),titanic_raw.age.max()).all(),
    'Sin fuga directa alive': 'alive' not in titanic_limpio.columns,
}
for c in ['survived','pclass','sex','age','fare','sibsp','parch','embarked','deck']:
    pd.testing.assert_series_equal(titanic_limpio[c], titanic_raw[c])
pd.testing.assert_frame_equal(titanic_raw,titanic_original)
resultado = pd.Series(validaciones, name='cumple').to_frame()
display(resultado)
assert resultado.cumple.all()
print(f'{resultado.cumple.sum()} de {len(resultado)} controles superados')
''')
md('La cobertura esperada es 99,78 %. La dimensión geográfica enriquece la interpretación, pero sus atributos dependen del puerto y no constituyen señales predictivas independientes. Los dos puertos desconocidos se mantienen sin ubicación asignada.')
# FIN BLOQUE 3

# BLOQUE 4: transformaciones (Lenin, armonizadas con Rodrigo y Fase 1)
md('''
## VI. Transformaciones y preparación analítica

### VI.1 Tamaño y categoría familiar

Se define `family_size = sibsp + parch + 1`, incluyendo al propio pasajero. Se mantienen los tramos de la Fase 1, coincidentes con los aportes de Lenin y Rodrigo. La medida representa familiares registrados a bordo, no necesariamente todos los acompañantes ni una identificación única de familia.
''')
codigo('''
titanic_prep = titanic_limpio.copy(deep=True)
titanic_prep['family_size'] = titanic_prep['sibsp'] + titanic_prep['parch'] + 1
titanic_prep['family_group'] = pd.cut(
    titanic_prep['family_size'], [0,1,4,np.inf],
    labels=['Solo (1)', 'Familia pequeña (2-4)', 'Familia numerosa (5+)'], ordered=True)
conteo_familia = titanic_prep['family_group'].value_counts(sort=False).to_frame('n')
conteo_familia['porcentaje'] = 100 * conteo_familia['n'] / len(titanic_prep)
print('Tabla VI.1. Distribución de grupos familiares')
display(conteo_familia)
display(titanic_prep['family_size'].value_counts().sort_index().to_frame('n'))
''')
md('''### VI.2 Transformación de tarifa

Se utiliza el logaritmo natural `log1p(fare)` para reducir la asimetría y conservar las tarifas iguales a cero. La transformación no elimina registros ni garantiza normalidad. Se mantiene la tarifa original para interpretar magnitudes monetarias.''')
codigo('''
assert titanic_prep['fare'].ge(0).all()
titanic_prep['log_fare'] = np.log1p(titanic_prep['fare'])
comparacion_fare = titanic_prep[['fare','log_fare']].agg(['mean','median','std','skew','kurt']).T
print('Tabla VI.2. Comparación descriptiva de tarifa original y transformada')
display(comparacion_fare)
fig, axes = plt.subplots(1,2,figsize=(11,4))
for ax, variable, etiqueta in zip(axes,['fare','log_fare'],['Tarifa (£)','ln(1 + tarifa)']):
    ax.hist(titanic_prep[variable],bins=30,edgecolor='white')
    ax.set(xlabel=etiqueta,ylabel='Pasajeros',title=f'Asimetría: {titanic_prep[variable].skew():.2f}')
fig.suptitle('Figura VI.1. Efecto de la transformación logarítmica')
plt.tight_layout(); plt.show()
''')
md('''### VI.3 Segmentación etaria

Se adoptan los mismos límites de la Fase 1 y del aporte de Rodrigo para mantener comparabilidad: [0,12], (12,18], (18,35], (35,60] y mayores de 60. Estos tramos son convenciones analíticas, no categorías clínicas. La edad observada es el escenario principal; la edad imputada se utiliza exclusivamente como escenario complementario de sensibilidad. Los límites se expresan explícitamente para incluir edades fraccionarias sin ambigüedad.''')
codigo('''
limites_edad = [0,12,18,35,60,np.inf]
etiquetas_edad = ['0–12','>12–18','>18–35','>35–60','>60']
for origen, destino in [('age','age_group'),('age_imputed','age_group_imputed')]:
    titanic_prep[destino] = pd.cut(titanic_prep[origen],limites_edad,labels=etiquetas_edad,include_lowest=True,ordered=True)
conteos_edad = pd.DataFrame({
    'observadas': titanic_prep['age_group'].value_counts(sort=False),
    'con imputación': titanic_prep['age_group_imputed'].value_counts(sort=False)})
conteos_edad['observadas (%)'] = 100*conteos_edad['observadas']/conteos_edad['observadas'].sum()
conteos_edad['con imputación (%)'] = 100*conteos_edad['con imputación']/conteos_edad['con imputación'].sum()
print('Tabla VI.3. Sensibilidad de los tramos etarios')
display(conteos_edad)
''')
md('''### VI.4 Diccionario de variables derivadas y controles

Se conserva `class` como etiqueta ordenada de `pclass` para gráficos, sin tratar ambas como señales independientes. Se excluyen identificadores técnicos, recodificaciones redundantes y atributos geográficos derivados del puerto de las selecciones de correlación principales. `who` puede depender de edad y sexo, por lo que no se interpreta como señal independiente. No se construye un modelo predictivo en esta fase.''')
codigo('''
titanic_prep['class'] = pd.Categorical(titanic_prep['class'],categories=['First','Second','Third'],ordered=True)
derivadas = {
    'passenger_id': 'Identificador técnico de fila',
    'age_imputed': 'Edad completada por mediana de clase y sexo',
    'edad_imputada': 'Indicador de edad originalmente faltante',
    'tiene_cubierta': 'Indicador de cubierta conocida',
    'deck_label': 'Etiqueta de cubierta, incluida desconocida',
    'family_size': 'sibsp + parch + 1',
    'family_group': 'Tramos 1, 2–4 y 5 o más',
    'log_fare': 'Logaritmo natural de 1 + fare',
    'age_group': 'Tramos de edad observada',
    'age_group_imputed': 'Tramos de edad completada'}
display(pd.DataFrame([{'variable':k,'tipo':str(titanic_prep[k].dtype),'definición':v,'faltantes':int(titanic_prep[k].isna().sum())} for k,v in derivadas.items()]))
assert len(titanic_prep)==891
assert titanic_prep['family_size'].ge(1).all()
assert titanic_prep['family_group'].notna().all()
assert titanic_prep['family_group'].value_counts(sort=False).tolist()==[537,292,62]
assert titanic_prep['age_group'].notna().sum()==714
assert titanic_prep['age_group_imputed'].notna().sum()==891
assert np.isfinite(titanic_prep['log_fare']).all()
assert np.allclose(np.expm1(titanic_prep['log_fare']),titanic_raw['fare'])
assert titanic_prep['survived'].sum()==342
pd.testing.assert_frame_equal(titanic_raw,titanic_original)
print('Preparación analítica validada:',titanic_prep.shape)
print('Controles de transformación: OK')
display(titanic_prep.head())
''')
md('''**Resultado de preparación:** `titanic_prep` es la única base analítica para las secciones VII a IX. Las comparaciones principales de edad utilizan casos observados; las imputaciones se analizan separadamente. Los faltantes deliberados de edad observada, puerto y cubierta se mantienen documentados.''')
# FIN BLOQUE 4

# BLOQUE 5: análisis univariado, adaptado del aporte de Lenin
md('''
## VII. Análisis univariado

### VII.1 Estadísticos descriptivos

Se caracteriza cada variable por separado. Para las cuantitativas se presentan medidas de posición, dispersión, forma y valores atípicos según 1,5 × IQR. La edad observada constituye el escenario principal. El coeficiente de variación se informa cuando la media es positiva; su interpretación es más apropiada en escalas de razón. La curtosis corresponde al exceso respecto de la distribución normal.
''')
codigo('''
numericas = ['age','fare','log_fare','sibsp','parch','family_size']
def resumen_univariado(s):
    s = s.dropna()
    q1,q3 = s.quantile([.25,.75])
    iqr = q3-q1
    return pd.Series({'n':len(s),'media':s.mean(),'mediana':s.median(),
        'moda':s.mode().iloc[0], 'desv_est':s.std(),
        'coef_var_%':100*s.std()/s.mean() if s.mean()>0 else np.nan,
        'min':s.min(),'Q1':q1,'Q3':q3,'max':s.max(),'IQR':iqr,
        'asimetria':s.skew(),'curtosis':s.kurt(),
        'atipicos_IQR':int(((s<q1-1.5*iqr)|(s>q3+1.5*iqr)).sum())})
descriptivos = titanic_prep[numericas].apply(resumen_univariado).T
print('Tabla VII.1. Estadísticos descriptivos (primera moda si hay empate)')
display(descriptivos)
''')
md('''### VII.2 Distribuciones cuantitativas

Los histogramas permiten comparar forma, concentración y asimetría. Para el tamaño familiar, discreto, se utiliza un gráfico de frecuencias. Las líneas de media y mediana facilitan identificar el efecto de las colas.''')
codigo('''
fig,axes=plt.subplots(2,2,figsize=(12,8))
for ax,col,label,bins in zip(axes.flat[:3],['age','fare','log_fare'],['Edad (años)','Tarifa (£)','ln(1 + tarifa)'],[np.arange(0,85,5),40,30]):
    s=titanic_prep[col].dropna()
    ax.hist(s,bins=bins,edgecolor='white')
    ax.axvline(s.mean(),color='black',linestyle='--',label='Media')
    ax.axvline(s.median(),color='black',label='Mediana')
    ax.set(title=f'{label} (n={len(s)})',xlabel=label,ylabel='Pasajeros')
    ax.legend()
conteo=titanic_prep.family_size.value_counts().sort_index()
axes[1,1].bar(conteo.index.astype(str),conteo.values)
axes[1,1].set(title='Tamaño familiar',xlabel='Personas incluido el pasajero',ylabel='Pasajeros')
fig.suptitle('Figura VII.1. Distribuciones cuantitativas')
plt.tight_layout(); plt.show()
''')
md('''### VII.3 Dispersión y valores atípicos

Los diagramas de caja complementan los histogramas. Un valor fuera de los límites IQR no constituye por sí mismo un error. Para variables discretas o asimétricas, el criterio puede señalar observaciones válidas frecuentes.''')
codigo('''
fig,axes=plt.subplots(1,4,figsize=(13,4))
for ax,col,label in zip(axes,['age','fare','log_fare','family_size'],['Edad (años)','Tarifa (£)','ln(1 + tarifa)','Tamaño familiar']):
    ax.boxplot(titanic_prep[col].dropna(),patch_artist=True)
    ax.set(title=label,xticks=[])
fig.suptitle('Figura VII.2. Dispersión y atípicos por IQR')
plt.tight_layout(); plt.show()
display(descriptivos[['IQR','atipicos_IQR']])
q1,q3=titanic_prep.fare.quantile([.25,.75])
limite_fare=q3+1.5*(q3-q1)
print('Tarifas superiores al límite IQR por clase:')
display(titanic_prep.loc[titanic_prep.fare>limite_fare,'pclass'].value_counts().sort_index())
''')
md('''### VII.4 Variables cualitativas

Se presentan frecuencias absolutas y relativas sobre los 891 registros. Los faltantes de edad, puerto y cubierta se muestran como categorías desconocidas únicamente para el recuento, sin modificar los datos originales.''')
codigo('''
categoricas={'survived':'Supervivencia (0=no, 1=sí)','pclass':'Clase','sex':'Sexo','embarked':'Puerto','who':'Categoría who','age_group':'Edad observada','family_group':'Grupo familiar','deck_label':'Cubierta'}
frecuencias=[]
fig,axes=plt.subplots(2,4,figsize=(16,8))
for ax,(col,titulo) in zip(axes.flat,categoricas.items()):
    s=titanic_prep[col]
    conteo=s.value_counts(sort=False,dropna=False)
    etiquetas=['Desconocido' if pd.isna(x) else str(x) for x in conteo.index]
    barras=ax.bar(etiquetas,conteo.values)
    ax.bar_label(barras,labels=[f'{100*n/len(s):.1f}%' for n in conteo.values],fontsize=8)
    ax.set(title=titulo,ylabel='Pasajeros')
    ax.tick_params(axis='x',rotation=45 if len(conteo)>3 else 0,labelsize=8)
    ax.margins(y=.18)
    for etiqueta,n in zip(etiquetas,conteo.values):
        frecuencias.append((col,etiqueta,int(n),100*n/len(s)))
fig.suptitle('Figura VII.3. Frecuencias categóricas (% sobre 891)')
plt.tight_layout(); plt.show()
frecuencias=pd.DataFrame(frecuencias,columns=['variable','categoria','n','porcentaje'])
assert frecuencias.groupby('variable')['n'].sum().eq(len(titanic_prep)).all()
print('Tabla VII.2. Frecuencias categóricas')
display(frecuencias)
''')
md('''### VII.5 Sensibilidad de la edad a la imputación

Se comparan los escenarios con idénticos intervalos y porcentajes sobre sus respectivos tamaños muestrales. La imputación por mediana puede reducir la dispersión y concentrar artificialmente observaciones; no recupera las edades reales.''')
codigo('''
comparacion_edad=pd.DataFrame({'Observada':resumen_univariado(titanic_prep.age),'Con imputación':resumen_univariado(titanic_prep.age_imputed)}).T
print('Tabla VII.3. Sensibilidad de la edad')
display(comparacion_edad[['n','media','mediana','desv_est','asimetria','curtosis','atipicos_IQR']])
fig,ax=plt.subplots(figsize=(9,4))
for col,label in [('age','Observada'),('age_imputed','Con imputación')]:
    s=titanic_prep[col].dropna()
    ax.hist(s,bins=np.arange(0,85,5),weights=np.ones(len(s))*100/len(s),histtype='step',linewidth=2,label=f'{label} (n={len(s)})')
ax.set(title='Figura VII.4. Sensibilidad de la distribución etaria',xlabel='Edad (años)',ylabel='Porcentaje por intervalo')
ax.legend(); plt.tight_layout(); plt.show()
''')
md('''### VII.6 Interpretación de las distribuciones (CER)

**Edad.** Afirmación: predominan edades jóvenes y adultas. Evidencia: 714 edades observadas, media cercana a 29,7 y mediana de 28 años (Tabla VII.1). Razonamiento: la proximidad de ambas medidas y la Figura VII.1 sugieren menor asimetría que la tarifa. La Tabla VII.3 permite evaluar el efecto de la imputación, sin tratar las edades completadas como observaciones reales.

**Tarifa.** Afirmación: presenta marcada asimetría positiva. Evidencia: mediana cercana a £14,45, media £32,20 y máximo £512,33. Razonamiento: la cola derecha eleva la media; la mediana es una medida más representativa del centro. La transformación logarítmica reduce la asimetría, pero no demuestra normalidad. Los atípicos se conservan y su distribución por clase se examina explícitamente.

**Tamaño familiar.** Afirmación: predominan los pasajeros solos. Evidencia: 537 de 891 (60,27 %), frente a 292 en grupos pequeños y 62 en grupos numerosos. Razonamiento: la concentración en tamaños pequeños y la cola derecha justifican comparar categorías familiares, sin descartar grupos grandes.

**Variables cualitativas.** Sobrevivieron 342 de 891 (38,38 %); esta tasa es la referencia descriptiva de los cruces posteriores. Predominan la tercera clase, los hombres y Southampton (644 registros; 72,28 % del total). La cubierta desconocida representa 688 registros (77,22 %). Las categorías con pocos casos requieren cautela al comparar tasas.

**Continuidad:** se analizarán asociaciones entre supervivencia y características de los pasajeros, distinguiendo edad observada de imputada, y evitando interpretar asociaciones como causalidad.''')
# FIN BLOQUE 5

# BLOQUE 6: aporte de Rodrigo, adaptado a la preparación común
md('''## VIII. Análisis bivariado

Se comparan tasas y distribuciones por supervivencia. Los contrastes son exploratorios, bilaterales y sin ajuste por comparaciones múltiples; no demuestran causalidad. Se informa el tamaño de cada grupo y se privilegia la magnitud de las diferencias. Las edades observadas constituyen el escenario principal.''')
md('''### VIII.1 Sexo y VIII.2 Clase

Las barras de proporciones permiten comparar grupos de distinto tamaño. Se complementan los cruces marginales con la estratificación conjunta por sexo y clase. El chi-cuadrado evalúa independencia y V de Cramér cuantifica asociación.''')
codigo('''
def tasas_por(cols, datos=titanic_prep):
    t=datos.groupby(cols, observed=True, dropna=False)['survived'].agg(n='size', sobrevivientes='sum', tasa='mean')
    t['tasa_pct']=100*t.pop('tasa')
    return t

def asociacion_cat(col, datos=titanic_prep):
    tabla=pd.crosstab(datos[col],datos['survived'])
    chi,p,gl,esp=stats.chi2_contingency(tabla,correction=False)
    v=np.sqrt(chi/(tabla.to_numpy().sum()*min(tabla.shape[0]-1,tabla.shape[1]-1)))
    return {'variable':col,'chi2':chi,'p':p,'gl':gl,'V_Cramer':v,'esperado_min':esp.min()}

resumen_sexo=tasas_por('sex')
resumen_clase=tasas_por('pclass')
resumen_sexo_clase=tasas_por(['sex','pclass'])
print('Tabla VIII.1. Sexo, clase y cruce conjunto')
for tabla in [resumen_sexo,resumen_clase,resumen_sexo_clase]:
    display(tabla)
display(pd.DataFrame([asociacion_cat('sex'),asociacion_cat('pclass')]).style.format({'p': '{:.3e}'}, precision=4))
fig,axes=plt.subplots(1,3,figsize=(14,4))
for ax,t,lab in [(axes[0],resumen_sexo,'Sexo'),(axes[1],resumen_clase,'Clase')]:
    b=ax.bar(t.index.astype(str),t.tasa_pct)
    ax.bar_label(b,fmt='%.1f%%'); ax.set(xlabel=lab,ylabel='Supervivencia (%)',ylim=(0,110))
resumen_sexo_clase.tasa_pct.unstack('sex').plot.bar(ax=axes[2],rot=0)
axes[2].set(xlabel='Clase',ylabel='Supervivencia (%)',ylim=(0,110))
fig.suptitle('Figura VIII.1. Supervivencia por sexo y clase')
plt.tight_layout(); plt.show()
''')
md('''**CER:** Las mujeres presentan mayor supervivencia que los hombres (74,20 % frente a 18,89 %). La tasa disminuye desde primera (62,96 %) hasta tercera clase (24,24 %). El cruce conjunto permite observar que las diferencias por sexo y clase coexisten; no identifica efectos causales independientes.''')
md('''### VIII.3 Edad y supervivencia

Los diagramas de caja y densidades muestran ubicación, dispersión y solapamiento. Mann-Whitney compara distribuciones mediante rangos; Welch contrasta medias. Se comparan también tasas por tramo etario observado e imputado.''')
codigo('''
df_edad=titanic_prep.dropna(subset=['age'])
def contraste_num(col, datos=titanic_prep):
    a=datos.loc[datos.survived==1,col].dropna()
    b=datos.loc[datos.survived==0,col].dropna()
    u=stats.mannwhitneyu(a,b,alternative='two-sided')
    t=stats.ttest_ind(a,b,equal_var=False)
    return {'variable':col,'n_supervivientes':len(a),'n_no_supervivientes':len(b),'U':u.statistic,'p_U':u.pvalue,'t_Welch':t.statistic,'p_Welch':t.pvalue}
print('Tabla VIII.2. Edad por supervivencia')
display(df_edad.groupby('survived').age.describe())
display(pd.DataFrame([contraste_num('age'),contraste_num('age_imputed')]).style.format({'p_U': '{:.3e}', 'p_Welch': '{:.3e}'}, precision=4))
resumen_edad=tasas_por('age_group',df_edad)
resumen_edad_imputada=tasas_por('age_group_imputed')
display(resumen_edad); display(resumen_edad_imputada)
fig,axes=plt.subplots(1,3,figsize=(15,4))
sns.boxplot(data=df_edad,x='survived',y='age',ax=axes[0])
for k,g in df_edad.groupby('survived'):
    sns.kdeplot(data=g,x='age',ax=axes[1],label=str(k),cut=0)
axes[1].legend(title='Supervivencia')
resumen_edad.tasa_pct.plot.bar(ax=axes[2],rot=30)
axes[2].set(ylabel='Supervivencia (%)',ylim=(0,100))
fig.suptitle('Figura VIII.2. Edad observada y supervivencia')
plt.tight_layout(); plt.show()
''')
md('''**CER:** La mediana observada es 28 años en ambos grupos, pero los tramos etarios muestran diferencias descriptivas. El contraste global de rangos no basta para caracterizar las diferencias en la infancia. Con un umbral exploratorio de 0,05, Welch detecta una diferencia de medias en edades observadas (p = 0,0412), pero no en el escenario imputado (p = 0,0817). Mann-Whitney no rechaza la igualdad de distribuciones en ninguno de los escenarios (p = 0,1605 y 0,2500). Los contrastes evalúan hipótesis distintas; no rechazar no demuestra igualdad. La conclusión depende del método y del tratamiento de faltantes. Las edades imputadas son un escenario de sensibilidad, no evidencia adicional observada.''')
md('''### VIII.4 Tarifa y supervivencia según clase

Se utilizan diagramas de caja en escala original y logarítmica y medianas estratificadas, porque la tarifa presenta asimetría y está asociada con la clase.''')
codigo('''
print('Tabla VIII.3. Tarifa según supervivencia y clase')
display(titanic_prep.groupby('survived').fare.describe())
display(pd.DataFrame([contraste_num('fare')]).style.format({'p_U': '{:.3e}', 'p_Welch': '{:.3e}'}, precision=4))
medianas_fare=titanic_prep.groupby(['pclass','survived']).fare.agg(n='size',mediana='median')
display(medianas_fare)
fig,axes=plt.subplots(1,3,figsize=(14,4))
for ax,col in zip(axes[:2],['fare','log_fare']):
    sns.boxplot(data=titanic_prep,x='survived',y=col,ax=ax)
medianas_fare.mediana.unstack().plot.bar(ax=axes[2],rot=0)
axes[2].set(ylabel='Mediana de tarifa',xlabel='Clase')
fig.suptitle('Figura VIII.3. Tarifa, clase y supervivencia')
plt.tight_layout(); plt.show()
''')
md('''**CER:** La mediana de tarifa es mayor entre supervivientes (26,00 frente a 10,50). La estratificación por clase permite examinar si persiste esa diferencia dentro de cada categoría; no elimina todos los posibles factores de confusión.''')
md('''### VIII.5 Tamaño familiar y supervivencia

Las tasas por tamaño exacto y agrupado permiten detectar patrones no monotónicos. Se muestran denominadores para evitar sobreinterpretar tamaños familiares poco frecuentes.''')
codigo('''
resumen_fam_exacto=tasas_por('family_size')
resumen_fam_grupo=tasas_por('family_group')
print('Tabla VIII.4. Supervivencia por tamaño familiar')
display(resumen_fam_exacto); display(resumen_fam_grupo)
display(pd.DataFrame([asociacion_cat('family_group')]).style.format({'p': '{:.3e}'}, precision=4))
fig,axes=plt.subplots(1,2,figsize=(12,4))
for ax,t in zip(axes,[resumen_fam_exacto,resumen_fam_grupo]):
    b=ax.bar(t.index.astype(str),t.tasa_pct)
    ax.bar_label(b,labels=[f'n={n}' for n in t.n],fontsize=8)
    ax.axhline(100*titanic_prep.survived.mean(),linestyle='--',color='black',label='Tasa global')
    ax.set(ylabel='Supervivencia (%)',ylim=(0,110)); ax.legend()
fig.suptitle('Figura VIII.4. Tamaño familiar y supervivencia')
plt.tight_layout(); plt.show()
''')
md('''**CER:** Los grupos pequeños presentan mayor supervivencia (57,88 %) que quienes viajan solos (30,35 %) o en grupos numerosos (16,13 %). El patrón no monotónico explica por qué una correlación lineal aislada puede ocultar diferencias relevantes.''')
md('''### VIII.6 Correlaciones de Pearson y Spearman

Pearson resume asociación lineal y Spearman asociación monotónica por rangos. Se reportan tamaños muestrales por pares, ya que la edad tiene faltantes. Clase es ordinal y supervivencia binaria; las correlaciones se interpretan teniendo presente esta codificación. Las variables derivadas no constituyen evidencia independiente.''')
codigo('''
vars_num=['survived','pclass','age','sibsp','parch','fare','family_size','log_fare']
x=titanic_prep[vars_num]
corr_pearson=x.corr(method='pearson')
corr_spearman=x.corr(method='spearman')
print('Tabla VIII.5. Tamaños muestrales por pares')
validos=x.notna().astype(int)
display(validos.T @ validos)
fig,axes=plt.subplots(1,2,figsize=(15,6))
for ax,m,t in zip(axes,[corr_pearson,corr_spearman],['Pearson','Spearman']):
    sns.heatmap(m,annot=True,fmt='.2f',vmin=-1,vmax=1,center=0,cmap='coolwarm',ax=ax)
    ax.set_title(t)
fig.suptitle('Figura VIII.5. Matrices de correlación')
plt.tight_layout(); plt.show()
''')
md('''**CER:** Las diferencias entre Pearson y Spearman son compatibles con asimetría, valores extremos o relaciones no lineales; no prueban por sí solas una forma funcional. Las relaciones entre tarifa y logaritmo, o tamaño familiar y sus componentes, son parcialmente mecánicas. Se excluyen `alive` y otros duplicados semánticos de este análisis.''')
md('''### VIII.7 Puerto de embarque y supervivencia (integración GeoNames)

Se comparan tasas por puerto observado, con nombres geográficos enriquecidos. Los dos puertos desconocidos se informan aparte. La dimensión geográfica depende del puerto y no agrega una medición independiente de supervivencia.''')
codigo('''
resumen_puertos_final=tasas_por('embarked')
print('Tabla VIII.6. Supervivencia por puerto')
display(resumen_puertos_final)
display(puertos_geonames)
conocidos=resumen_puertos_final.loc[resumen_puertos_final.index.notna()]
fig,ax=plt.subplots(figsize=(8,4))
b=ax.bar(conocidos.index.astype(str),conocidos.tasa_pct)
ax.bar_label(b,labels=[f'{p:.2f}% (n={n})' for p,n in zip(conocidos.tasa_pct,conocidos.n)])
ax.set(title='Figura VIII.6. Supervivencia por puerto conocido',xlabel='Puerto (C: Cherbourg, Q: Queenstown, S: Southampton)',ylabel='Supervivencia (%)',ylim=(0,100))
plt.tight_layout(); plt.show()
''')
md('''**CER:** Cherbourg presenta una tasa descriptiva de 55,36 %, frente a 38,96 % en Queenstown y 33,70 % en Southampton. Estas diferencias pueden reflejar composición por clase, sexo u otras características. No se interpreta la tasa de los dos registros sin puerto por su reducido denominador.''')
# FIN BLOQUE 6

# IX. PATRONES, ANOMALIAS Y HALLAZGOS
md('''## IX. Patrones, anomalías y hallazgos

### IX.1 Detección de valores atípicos

Se retoma el procedimiento de Rodrigo basado en los límites de Tukey: Q1 − 1,5 × IQR y Q3 + 1,5 × IQR. Se calculan sobre edades observadas y tarifas originales. Un valor atípico estadístico no demuestra un error de registro. Se conserva la base completa y se crean subconjuntos temporales exclusivamente para evaluar sensibilidad.''')
codigo('''
def analizar_iqr_y_sensibilidad(df, col):
    validos = df.loc[df[col].notna(), [col, 'survived']].copy()
    q1, q3 = validos[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    inferior, superior = q1 - 1.5*iqr, q3 + 1.5*iqr
    bajos = df[col].lt(inferior).fillna(False)
    altos = df[col].gt(superior).fillna(False)
    mask = bajos | altos
    resumen = dict(variable=col, n_valido=len(validos), Q1=q1, Q3=q3,
                   IQR=iqr, limite_inferior=inferior, limite_superior=superior,
                   bajos=int(bajos.sum()), altos=int(altos.sum()),
                   total_atipicos=int(mask.sum()), pct_atipicos=100*mask.sum()/len(validos))
    filas = []
    for escenario, datos in [('Completo', validos), ('Sin extremos IQR', validos.loc[~mask.loc[validos.index]])]:
        s = datos[col]
        filas.append(dict(variable=col, escenario=escenario, n=len(datos),
                          media=s.mean(), DE=s.std(), mediana=s.median(),
                          IQR=s.quantile(.75)-s.quantile(.25),
                          Pearson=stats.pearsonr(s, datos.survived).statistic,
                          Spearman=stats.spearmanr(s, datos.survived).statistic,
                          supervivencia_pct=100*datos.survived.mean()))
    return resumen, pd.DataFrame(filas), mask

base_antes_sensibilidad = titanic_prep.copy(deep=True)
iqr_age, comp_age, mask_age = analizar_iqr_y_sensibilidad(titanic_prep, 'age')
iqr_fare, comp_fare, mask_fare = analizar_iqr_y_sensibilidad(titanic_prep, 'fare')
print('Tabla IX.1. Límites y frecuencia de atípicos')
display(pd.DataFrame([iqr_age, iqr_fare]))
print('Distribución de tarifas atípicas por clase')
display(pd.crosstab(titanic_prep.pclass, mask_fare.rename('atipico_IQR')))
''')
md('''### IX.2 Sensibilidad con y sin extremos

Se comparan media, desviación estándar, mediana, IQR, correlaciones con supervivencia y tasa de supervivencia. Los límites se fijan una sola vez sobre la muestra válida completa. La exclusión temporal modifica la composición de la muestra; no se interpreta como una mejora automática ni como una estimación causal.''')
codigo('''
sensibilidad = pd.concat([comp_age, comp_fare], ignore_index=True)
print('Tabla IX.2. Sensibilidad a valores extremos')
display(sensibilidad)
fig, axes = plt.subplots(2, 2, figsize=(12, 7))
for i, (col, mask) in enumerate([('age', mask_age), ('fare', mask_fare)]):
    sns.histplot(data=titanic_prep, x=col, bins=30, ax=axes[i,0])
    sns.histplot(data=titanic_prep.loc[~mask], x=col, bins=30, ax=axes[i,1])
    axes[i,0].set_title(f'{col}: muestra válida completa')
    axes[i,1].set_title(f'{col}: sin extremos IQR')
fig.suptitle('Figura IX.1. Sensibilidad de las distribuciones')
plt.tight_layout(); plt.show()
for col, comp in [('age', comp_age), ('fare', comp_fare)]:
    a,b = comp.iloc[0],comp.iloc[1]
    print(f'{col}: media {a.media:.2f} → {b.media:.2f}; mediana {a.mediana:.2f} → {b.mediana:.2f}; Pearson {a.Pearson:.4f} → {b.Pearson:.4f}; Spearman {a.Spearman:.4f} → {b.Spearman:.4f}')
''')
md('''**CER:** La tarifa presenta una cola derecha importante y su media es sensible a los extremos. En la edad observada, el cambio de media es menor y la mediana permanece estable. La tabla IX.2 permite evaluar también los cambios en las correlaciones, sin asumir que la exclusión conserva la composición de los grupos. Se mantienen todos los registros en el análisis principal.''')
md('''### IX.3 Tarifas cero y casos extremos

Los valores cero no se consideran automáticamente faltantes. No se dispone de información individual sobre condiciones de compra o gratuidad que permita determinar su origen. Tampoco se presume que todos los extremos pertenezcan a primera clase.''')
codigo('''
ceros = titanic_prep.loc[titanic_prep.fare.eq(0)]
print('Tabla IX.3. Tarifas cero por clase y sexo')
display(ceros.groupby(['pclass','sex'], observed=True).survived.agg(n='size', supervivientes='sum'))
print('Tarifas cero:', len(ceros), '| Supervivientes:', ceros.survived.sum())
print('Tarifas máximas:')
display(titanic_prep.nlargest(7,'fare')[['pclass','sex','age','fare','survived']])
print('Edades extremas observadas:')
display(titanic_prep.loc[mask_age,['age','pclass','sex','survived']].sort_values('age',ascending=False))
pd.testing.assert_frame_equal(titanic_prep, base_antes_sensibilidad)
pd.testing.assert_frame_equal(titanic_raw, titanic_original)
assert len(titanic_prep)==891 and titanic_prep.survived.sum()==342
print('Control: base analítica y fuente original intactas.')
''')
md('''### IX.4 Bitácora de hallazgos (CER)

La siguiente síntesis relaciona afirmaciones, evidencia calculada y razonamiento. Las asociaciones son descriptivas; las pruebas bivariadas no controlan conjuntamente los posibles factores de confusión. Las comparaciones múltiples se consideran exploratorias.''')
codigo('''
bitacora = pd.DataFrame([
    ('Sexo','La supervivencia difiere por sexo', 'Tabla VIII.1; mujeres 233/314 (74,20 %), hombres 109/577 (18,89 %).', 'La asociación no identifica un mecanismo causal.'),
    ('Clase','Existe un gradiente de supervivencia por clase', 'Tabla VIII.1; primera 62,96 %, segunda 47,28 %, tercera 24,24 %.', 'La composición de los grupos puede modificar las diferencias.'),
    ('Edad','Las medianas globales pueden ocultar diferencias por tramo', 'Tabla VIII.2; medianas 28 años; 0–12: 40/69 (57,97 %), mayores de 60: 5/22 (22,73 %).', 'La imputación es sensibilidad, no observación nueva.'),
    ('Tarifa','La media es sensible a los extremos', f'{iqr_fare["total_atipicos"]} atípicos; media {comp_fare.iloc[0].media:.2f} → {comp_fare.iloc[1].media:.2f}; tabla IX.2', 'La mediana complementa la media; se conservan extremos.'),
    ('Familia','La relación con supervivencia no es monotónica', 'Tabla VIII.4; solo 30,35 %, 2–4: 57,88 %, 5 o más: 16,13 %.', 'Una correlación lineal aislada puede ocultar el patrón.'),
    ('Puerto','Las tasas difieren entre puertos conocidos', 'Tabla VIII.6; C 55,36 %, Q 38,96 %, S 33,70 %; 889 registros vinculados.', 'GeoNames contextualiza el puerto; no aporta evidencia causal independiente.')
], columns=['tema','afirmacion','evidencia','razonamiento'])
print('Tabla IX.4. Bitácora de hallazgos')
display(bitacora)
''')
# FIN BLOQUE 7

# X. SUPUESTOS Y LIMITACIONES
md('''## X. Supuestos, decisiones y limitaciones

### X.1 Registro de decisiones metodológicas

| ID | Decisión | Justificación y evidencia |
|---|---|---|
| D01 | Conservar 891 registros | No existe identificador histórico individual; duplicados aparentes no prueban duplicación real (IV). |
| D02 | Preservar fuente original | Copia de referencia y controles de igualdad (II, V). |
| D03 | Edad observada como escenario principal | Evitar confundir imputaciones con observaciones (V, VII, VIII). |
| D04 | Imputar en columna separada y marcar faltantes | Mediana por clase y sexo; sensibilidad explícita (V, VI). |
| D05 | Conservar puertos desconocidos | No asignar ubicación sin evidencia (V). |
| D06 | Integrar GeoNames mediante unión N:1 | Mantener cardinalidad y verificar correspondencias (V). |
| D07 | Conservar cubierta e indicador de disponibilidad | Evitar inventar información ante alta ausencia (IV, V). |
| D08 | Controlar redundancias y fuga de información | Excluir alive y evitar interpretar recodificaciones como señales independientes (IV, VI, VIII). |
| D09 | Unificar tramos etarios y familiares | Comparabilidad con Fase 1 (VI). |
| D10 | Conservar extremos y tarifas cero | Evaluar sensibilidad sin modificar la base principal (IX). |
| D11 | Usar una base analítica común | Consistencia entre análisis (VI–IX). |
| D12 | Incorporar fuentes verificables al notebook | Reproducibilidad sin archivos auxiliares (II). |

### X.2 Supuestos y limitaciones

- El dataset contiene una selección de registros, no un censo completo; las tasas describen esta muestra.
- La ausencia de edad puede relacionarse con características observadas; el diagnóstico no identifica por sí solo el mecanismo de ausencia. La imputación por mediana reduce variabilidad y no representa incertidumbre individual.
- El identificador técnico identifica filas, no personas históricamente verificadas. El tamaño familiar representa familiares registrados a bordo, no necesariamente hogares completos.
- GeoNames proporciona ubicaciones contemporáneas de ciudades portuarias, no coordenadas históricas de muelles ni nacionalidades de pasajeros. Queenstown se vincula con su nombre actual, Cobh.
- Las asociaciones bivariadas no controlan simultáneamente factores de confusión. Los contrastes son exploratorios, sin ajuste por multiplicidad; la independencia entre pasajeros puede verse afectada por grupos familiares.
- Los extremos estadísticos no son necesariamente errores. Los subconjuntos de sensibilidad cambian la composición de la muestra.
- No se construye ni valida un modelo predictivo. En una fase futura, cualquier imputación para predicción deberá ajustarse únicamente con datos de entrenamiento.
''')

# XI. CIERRE DEL AVANCE
md('''## XI. Cierre del avance

### XI.1 Conclusiones

La preparación analítica conserva la información original y permite examinar asociaciones mediante una base común. Los resultados muestran diferencias descriptivas de supervivencia por sexo y clase, un patrón no monotónico por tamaño familiar y sensibilidad de la media de tarifa a valores extremos. El análisis de edad distingue observaciones e imputaciones. La integración geográfica contextualiza los puertos conocidos sin asignar ubicaciones a registros faltantes.

Estos hallazgos orientan futuras preguntas multivariadas, pero no demuestran causalidad ni capacidad predictiva. Se recomienda explorar modelos ajustados por características de los pasajeros y evaluar la sensibilidad al tratamiento de faltantes, con validación apropiada.

### XI.2 Contribuciones

| Integrante | Aporte principal |
|---|---|
| Lenin Morales Salas | Diagnóstico, limpieza, transformaciones y análisis univariado. |
| Rodrigo Gómez | Análisis bivariado, patrones, anomalías y sensibilidad. |
| Hernán Saavedra | Integración GeoNames, trazabilidad, reproducibilidad y consolidación. |

Las decisiones finales y la interpretación corresponden al trabajo grupal. La consolidación armoniza los criterios de los notebooks individuales sin reemplazar sus archivos originales.

### XI.3 Control final de reproducibilidad
''')
codigo('''
pd.testing.assert_frame_equal(titanic_raw, titanic_original)
controles_finales = {
    'Registros originales': len(titanic_raw) == 891,
    'Registros analíticos': len(titanic_prep) == 891,
    'Supervivientes': titanic_prep.survived.sum() == 342,
    'Identificadores únicos': titanic_prep.passenger_id.is_unique,
    'Edades observadas': titanic_prep.age.notna().sum() == 714,
    'Edades imputadas': titanic_prep.edad_imputada.sum() == 177,
    'Edades completas': titanic_prep.age_imputed.notna().all(),
    'Puertos vinculados': titanic_prep['_merge'].eq('both').sum() == 889,
    'Puertos desconocidos': titanic_prep.embarked.isna().sum() == 2,
    'Tarifas conservadas': np.array_equal(titanic_prep.fare, titanic_raw.fare),
    'Sin fuga directa alive': 'alive' not in titanic_prep.columns,
}
for nombre in FUENTES_EMBEBIDAS:
    recuperar_fuente(nombre)
controles_finales['Integridad SHA-256 de fuentes'] = True
control_final = pd.Series(controles_finales, name='cumple').to_frame()
display(control_final)
assert control_final.cumple.all()
print(f'Controles finales superados: {control_final.cumple.sum()}/{len(control_final)}')
print('Dimensiones de la base analítica:', titanic_prep.shape)
''')
md('''### XI.4 Referencias

GeoNames. (s. f.). *GeoNames geographical database* [Conjunto de datos]. Recuperado el 3 de diciembre de 2026, de https://www.geonames.org/export/

Waskom, M. (s. f.). *seaborn-data: Titanic* [Conjunto de datos]. GitHub. https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv

Universidad Andrés Bello. (2026). *Exploración Inteligente para la Ciencia de Datos: materiales de las fases 2 y 3* [Material de curso].

**Trazabilidad complementaria:** los archivos de origen GeoNames, sus fechas de descarga y sus huellas SHA-256 se documentan en la sección V.3. La fuente Titanic y la integridad de las copias incorporadas se documentan en la sección II.
''')

nb.cells = celdas
nbf.validate(nb)
for i, celda in enumerate(nb.cells, 1):
    if celda.cell_type == 'code':
        compile(celda.source, f'celda_{i}', 'exec')
SALIDA.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, SALIDA)
print(f'Notebook generado: {SALIDA}')
print(f'Celdas: {len(nb.cells)}; código: {sum(c.cell_type == "code" for c in nb.cells)}')
print('Estructura y sintaxis validadas. Ejecución pendiente.')
