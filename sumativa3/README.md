# Sumativa 3 - Fase 4

## Ingeniería y selección de características para el análisis predictivo de supervivencia en el Titanic

**Universidad Andrés Bello**
Magíster en Ciencia de Datos e Inteligencia Artificial

- Asignatura: MCDI503 - Exploración Inteligente para la Ciencia de Datos.
- Docente: Raúl Alonso.
- Grupo: 1.
- Fecha: diciembre de 2026.
- Dataset: Titanic + GeoNames.

## Integrantes y contribuciones

| Integrante | Responsabilidad |
|---|---|
| Lenin Morales Salas | Transformaciones, imputación y normalización |
| Rodrigo Gómez | Ingeniería y selección preliminar de variables |
| Hernán Saavedra | Arquitectura, pipeline, integración y reproducibilidad |

## Entregables definitivos

- [Notebook grupal ejecutado](notebooks/mcdi503_f4_sumativo_grupo1.ipynb)
- [Informe académico PDF](informes/mcdi503_f4_sumativo_grupo1.pdf)
- [Informe académico editable](informes/mcdi503_f4_sumativo_grupo1.docx)
- [Presentación PowerPoint](presentacion/mcdi503_f4_presentacion_grupo1.pptx)

## 1. Contexto y objetivo

Esta evaluación continúa el trabajo desarrollado en las fases
anteriores, conservando las fuentes originales y los hallazgos
del análisis exploratorio.

El objetivo es construir una representación analítica reproducible,
mediante transformaciones, ingeniería de variables y selección
preliminar de características, como preparación para un futuro
modelo predictivo de supervivencia.

## 2. Continuidad académica

| Fase | Trabajo desarrollado |
|---|---|
| Fase 1 | Exploración inicial y diagnóstico del dataset |
| Fase 2 | Calidad, limpieza e integración de fuentes |
| Fase 3 | Análisis de relaciones, patrones y valores atípicos |
| Fase 4 | Transformaciones, ingeniería y selección de características |

## 3. Fuentes y calidad de datos

| Indicador | Resultado |
|---|---:|
| Registros originales | 891 |
| Variables originales | 15 |
| Variables del dataset integrado | 24 |
| Supervivientes | 342 |
| Tasa de supervivencia | 38,38 % |
| Edades faltantes | 177 |
| Coincidencias GeoNames | 889 |
| Cobertura GeoNames | 99,78 % |
| Registros conservados | 100 % |

Las fuentes originales se mantienen intactas y se verifican
mediante controles de integridad SHA-256.

## 4. Transformaciones y normalización

- Imputación de edad mediante medianas por clase y sexo.
- Mediana global de entrenamiento como respaldo.
- Indicador explícito de edad imputada.
- Transformación logarítmica log1p de la tarifa.
- Estandarización mediante StandardScaler.
- Tratamiento explícito de categorías desconocidas.
- Codificación OneHotEncoder.
- Conservación de observaciones extremas válidas.

Los parámetros de preprocesamiento se aprenden exclusivamente
con los datos de entrenamiento y se aplican posteriormente
al conjunto de prueba.

La asimetría de la tarifa en entrenamiento disminuye
de 4,6462 a 0,3125, equivalente a una reducción del 93,27 %.

## 5. Ingeniería de variables

| Variable | Definición |
|---|---|
| family_size | sibsp + parch + 1 |
| log_fare_per_person | log1p(fare / family_size) |
| tiene_cubierta | Indicador de disponibilidad de cubierta |
| fare_is_zero | Indicador de tarifa igual a cero |
| pclass_sex | Interacción categórica entre clase y sexo |

La tarifa relativa por persona es una aproximación analítica
y no representa necesariamente el precio individual real
del pasaje.

## 6. Selección preliminar

La selección considera relevancia analítica, redundancia,
interpretabilidad, disponibilidad y riesgo de fuga de información.

| Indicador | Propuesta inicial | Versión definitiva |
|---|---:|---:|
| Predictores de entrada | 17 | 10 |
| Características transformadas | 34 | 22 |

- Reducción de predictores: 41,18 %.
- Reducción de características transformadas: 35,29 %.

Se excluyen identificadores, variables derivadas directamente
del objetivo y representaciones redundantes seleccionadas.

La selección es preliminar y conserva algunas relaciones
entre predictores que deberán evaluarse durante el modelamiento.

## 7. Arquitectura del pipeline

```mermaid
flowchart TD
    A[Titanic y GeoNames] --> B[Validación e integración]
    B --> C[Ingeniería determinista de variables]
    C --> D[Selección preliminar]
    D --> E[Partición estratificada]
    E --> F[Entrenamiento]
    E --> G[Prueba]
    F --> H[Ajustar y transformar]
    H --> I[Preprocesador ajustado]
    I --> J[Transformar prueba]
    G --> J
    H --> K[Matriz 712 x 22]
    J --> L[Matriz 179 x 22]
```

La partición utiliza una semilla fija de 42 y estratificación
respecto de la variable objetivo survived.

## 8. Resultados finales

| Conjunto | Dimensiones |
|---|---|
| Dataset original | 891 x 15 |
| Dataset integrado | 891 x 24 |
| Dataset con variables derivadas | 891 x 29 |
| Predictores seleccionados | 891 x 10 |
| Entrenamiento antes de transformar | 712 x 10 |
| Prueba antes de transformar | 179 x 10 |
| Entrenamiento transformado | 712 x 22 |
| Prueba transformada | 179 x 22 |

Las matrices finales contienen valores numéricos finitos,
sin datos faltantes y con columnas consistentes.

## 9. Configuración del entorno

Python 3.11.9.

Ejecutar los comandos desde la raíz del repositorio.

### Windows - Git Bash

```bash
mkdir -p ~/venvs
python -m venv ~/venvs/s3
source ~/venvs/s3/Scripts/activate
python -m pip install -r sumativa3/requirements.txt
python -m pip check
```

Se recomienda una ruta corta para el entorno virtual debido
a las limitaciones de longitud de rutas de Windows.

### Linux

```bash
python3.11 -m venv .venv-sumativa3
source .venv-sumativa3/bin/activate
python -m pip install -r sumativa3/requirements.txt
python -m pip check
```

## 10. Reproducción del pipeline

```bash
python sumativa3/scripts/cargar_datos.py
python sumativa3/scripts/pipeline_grupal.py
```

## 11. Pruebas automatizadas

```bash
python -m pytest sumativa3/pruebas/ -v
```

| Conjunto de pruebas | Cantidad |
|---|---:|
| Arquitectura original | 20 |
| Transformaciones | 28 |
| Integración grupal | 20 |
| Total | 68 |

Las pruebas verifican integridad, conservación de registros,
transformaciones, selección, partición, prevención de fuga
durante el preprocesamiento y consistencia de matrices.

## 12. Reproducción del notebook

El notebook incorpora las fuentes de datos y los módulos
necesarios para reconstruir el pipeline sin requerir
los archivos originales por separado.

Para regenerarlo desde el repositorio:

```bash
python sumativa3/scripts/crear_notebook_grupal.py
```

Registrar el kernel:

```bash
python -m ipykernel install --user \
  --name mcdi503-s3 \
  --display-name "Python MCDI503 S3"
```

Ejecutar el notebook:

```bash
python -m nbconvert \
  --to notebook \
  --execute \
  --inplace \
  --ExecutePreprocessor.timeout=300 \
  --ExecutePreprocessor.kernel_name=mcdi503-s3 \
  sumativa3/notebooks/mcdi503_f4_sumativo_grupo1.ipynb
```

Las pruebas pytest se ejecutan de manera independiente
del kernel Jupyter.

## 13. Validación multiplataforma

La ejecución número 14 de GitHub Actions, correspondiente
al commit d935b85, finalizó correctamente en ambas plataformas.

| Control | Ubuntu 24.04 | Windows |
|---|---|---|
| Pruebas automatizadas | 68/68 | 68/68 |
| Celdas de código ejecutadas | 16/16 | 16/16 |
| Gráficos incorporados | 9 | 9 |
| Errores de ejecución | 0 | 0 |
| Celdas pendientes | 0 | 0 |
| Ejecución autónoma | Aprobada | Aprobada |

El notebook contiene 39 celdas: 23 Markdown y 16 de código.

La ejecución autónoma se verificó desde un directorio
temporal externo al repositorio, con las dependencias
previamente instaladas.

[Evidencia de GitHub Actions - Ejecución 14](https://github.com/hernansaavedrag/exploracion-inteligente-datos/actions)

## 14. Documentación y trazabilidad

- [Contrato de integración](CONTRATO_INTEGRACION.md)
- [Notebook base](notebooks/sumativa3_base.ipynb)
- [Dependencias principales](requirements.txt)
- [Referencia de dependencias Windows](requirements-lock.txt)
- [Pipeline grupal](scripts/pipeline_grupal.py)
- [Transformaciones](scripts/transformaciones.py)
- [Pruebas automatizadas](pruebas/)

## 15. Estructura del proyecto

```text
sumativa3/
├── datos/
├── notebooks/
├── scripts/
├── figuras/
├── pruebas/
├── informes/
├── presentacion/
├── CONTRATO_INTEGRACION.md
├── requirements.txt
├── requirements-lock.txt
└── README.md
```

## 16. Limitaciones

- El dataset corresponde a una muestra de pasajeros.
- La imputación no recupera las edades reales desconocidas.
- La información de GeoNames representa referencias geográficas
  contemporáneas, no necesariamente condiciones históricas.
- La tarifa relativa por persona es una aproximación.
- La selección conserva posibles redundancias residuales.
- El análisis exploratorio previo utilizó el dataset completo.
- No se ha entrenado ni evaluado un modelo predictivo.
- La reducción dimensional no demuestra una mejora predictiva.

## 17. Fuentes

- Titanic - Seaborn Data:
  https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv
- GeoNames:
  https://www.geonames.org/
- Scikit-learn:
  https://scikit-learn.org/stable/
- Pandas:
  https://pandas.pydata.org/docs/

## Estado final

Desarrollo grupal integrado, pipeline validado,
notebook ejecutado y documentos académicos preparados.

Validación automatizada aprobada en Windows y Linux.

Proyecto preparado para la siguiente etapa de modelamiento.

