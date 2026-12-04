# Sumativa 2 - Fases 2 y 3

## Identificación académica

- Universidad Andrés Bello (UNAB).
- Magíster en Ciencia de Datos e Inteligencia Artificial.
- Asignatura: MCDI503 - Exploración Inteligente para la Ciencia de Datos.
- Evaluación: Sumativa 2, Fases 2 y 3.
- Grupo: 1.
- Profesor: Raúl Alonso.
- Fecha: diciembre de 2026.

## Integrantes

- Hernán Saavedra.
- Lenin Morales Salas.
- Rodrigo Gómez.

## 1. Descripción del proyecto

Este proyecto continúa el análisis exploratorio del dataset
Titanic desarrollado en la Sumativa 1.

Se profundiza en el diagnóstico de calidad, limpieza,
integración de fuentes, transformación de variables,
análisis univariado y bivariado, identificación de patrones
y evaluación de anomalías.

El análisis es exploratorio y no pretende establecer
relaciones causales.

## 2. Entregables definitivos

- [Notebook ejecutado](notebooks/mcdi503_f23_sumativo_grupo1.ipynb)
- [Informe institucional PDF](informes/mcdi503_f23_sumativo_grupo1.pdf)
- [Informe editable Word](informes/mcdi503_f23_sumativo_grupo1.docx)
- [Dependencias](requirements.txt)
- [Generador del notebook](scripts/crear_notebook_final.py)

## 3. Fuentes de datos

### Fuente principal

Dataset Titanic, distribuido mediante seaborn-data.

https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv

### Fuente complementaria

GeoNames: información geográfica de los puertos de embarque.

https://www.geonames.org/

https://download.geonames.org/export/dump/

La integración conserva los 891 registros originales.
Se vinculan 889 registros con la dimensión geográfica,
alcanzando una cobertura del 99,78 %.

Los dos registros sin puerto de embarque se conservan
sin asignarles una ubicación artificial.

## 4. Estructura del proyecto

| Directorio | Contenido |
|---|---|
| datos/ | Datos originales, integrados y fuentes externas |
| notebooks/ | Notebooks individuales y notebook definitivo |
| scripts/ | Carga, extracción, integración y generación |
| figuras/ | Evidencias gráficas |
| informes/ | Informe institucional PDF y Word |

## 5. Instalación y ejecución

Se recomienda utilizar Python 3.11.9.

Desde la raíz del repositorio, en Windows con Git Bash:

```bash
python -m venv .venv-sumativa2
source .venv-sumativa2/Scripts/activate
python -m pip install -r sumativa2/requirements.txt
python -m pip check
```

Para ejecutar el notebook:

```bash
python -m nbconvert \
  --to notebook \
  --execute \
  --inplace \
  --ExecutePreprocessor.timeout=300 \
  --ExecutePreprocessor.kernel_name=python3 \
  sumativa2/notebooks/mcdi503_f23_sumativo_grupo1.ipynb
```

El kernel python3 debe corresponder al entorno virtual
creado para esta evaluación.

El notebook contiene las fuentes de datos necesarias
embebidas, con controles de integridad SHA-256.

No requiere descargar nuevamente los CSV ni ejecutar
los scripts auxiliares para reproducir el análisis.

## 6. Validación de reproducibilidad

El 3 de diciembre de 2026 se realizó una prueba de
ejecución en un entorno virtual independiente,
instalando las dependencias desde requirements.txt.

El notebook fue copiado a una carpeta temporal,
sin los archivos auxiliares del repositorio.

| Indicador | Original | Entorno limpio |
|---|---:|---:|
| Celdas totales | 103 | 103 |
| Celdas Markdown | 61 | 61 |
| Celdas de código | 42 | 42 |
| Celdas ejecutadas | 42 | 42 |
| Celdas pendientes | 0 | 0 |
| Errores | 0 | 0 |
| Resultados gráficos | 14 | 14 |
| Resultados HTML | 56 | 56 |

Controles superados:

- Instalación de dependencias.
- Compatibilidad mediante pip check.
- Validación del ejecutable del kernel independiente.
- Ejecución autónoma del notebook.
- Equivalencia estructural.
- Identidad del contenido de las celdas.
- Validación del formato mediante nbformat.

La prueba acredita reproducibilidad técnica y autonomía
respecto de los archivos auxiliares. No constituye una
comparación numérica exhaustiva de todas las salidas
ni una prueba de ejecución sin conexión a Internet.

## 7. Principales resultados

| Indicador | Resultado |
|---|---:|
| Registros originales conservados | 891 |
| Variables originales | 15 |
| Variables de la base analítica | 30 |
| Supervivencia general | 38,38 % |
| Edades faltantes tratadas mediante imputación separada | 177 |
| Registros vinculados con GeoNames | 889 |
| Cobertura de integración | 99,78 % |
| Controles finales de integridad superados | 12/12 |

Las edades observadas se conservan y las imputadas
se utilizan como escenario complementario de sensibilidad.

Los valores extremos se analizan sin eliminarlos
automáticamente.

## 8. Distribución del trabajo colaborativo

| Integrante | Responsabilidad principal | Rama |
|---|---|---|
| Lenin Morales Salas | Diagnóstico, limpieza y análisis univariado | lenin-f23 |
| Rodrigo Gómez | Análisis bivariado, patrones y anomalías | rodrigo-f23 |
| Hernán Saavedra | Integración de fuentes, trazabilidad y reproducibilidad | hernan-f23 |

La consolidación final integra los aportes individuales
y las decisiones metodológicas del grupo.

## 9. Organización del control de versiones

- sumativa2-base: estructura inicial y dependencias.
- lenin-f23: aporte individual.
- rodrigo-f23: aporte individual.
- hernan-f23: aporte individual.
- sumativa2-integracion: integración de los aportes.
- sumativa2-final: consolidación de los entregables.

Las ramas individuales se conservan como evidencia
del desarrollo colaborativo.

## 10. Consideraciones metodológicas

- Conservación de los datos originales.
- Validación de cardinalidad en la integración.
- Tratamiento justificado de valores faltantes.
- Control de redundancias y posibles fugas de información.
- Análisis de sensibilidad ante imputaciones y anomalías.
- Interpretación de hallazgos mediante metodología CER:
  afirmación, evidencia y razonamiento.
- Distinción entre asociación estadística y causalidad.

El detalle metodológico, los resultados estadísticos
y las referencias bibliográficas se encuentran en el
notebook definitivo y en el informe institucional.
