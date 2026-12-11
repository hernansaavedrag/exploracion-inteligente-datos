# Contrato de integración - Sumativa 3

## Identificación

- Asignatura: MCDI503
- Evaluación: Sumativa 3 - Fase 4
- Grupo: 1
- Dataset: Titanic + GeoNames
- Integrantes:
  - Hernán Saavedra
  - Lenin Morales Salas
  - Rodrigo Gómez

## 1. Fuente común

Todos los integrantes utilizarán la función:

    cargar_datos_integrados()

Disponible en scripts/cargar_datos.py.

Estado inicial validado:

- 891 registros.
- 24 columnas.
- 342 supervivientes.
- 177 edades faltantes.
- 2 puertos faltantes.
- 889 coincidencias GeoNames.
- Identificador técnico: passenger_id.
- Variable objetivo: survived.

## 2. Reglas comunes

- No modificar las fuentes originales.
- No eliminar pasajeros sin justificación.
- Conservar passenger_id para trazabilidad.
- No utilizar passenger_id como predictor.
- No utilizar survived como predictor.
- Excluir alive por fuga de información.
- Conservar las edades observadas.
- Identificar explícitamente las edades imputadas.
- No eliminar valores extremos automáticamente.
- Mantener nombres de variables en snake_case.
- Documentar cada decisión mediante evidencia del EDA.
- No ajustar transformaciones sobre datos de prueba.
- No utilizar la variable objetivo para crear predictores.

## 3. Responsabilidades de Lenin

Rama: lenin-f4

Archivos:

- scripts/transformaciones.py
- notebooks/lenin_f4.ipynb

Funciones acordadas:

    crear_preprocesador(columnas_numericas,
                        columnas_categoricas)

La función debe retornar un ColumnTransformer
de scikit-learn sin ajustar.

Responsabilidades:

- Imputación reproducible.
- Estandarización de variables numéricas.
- Codificación One-Hot de variables categóricas.
- Manejo de categorías desconocidas.
- Evidencia cuantitativa antes y después.
- Justificación basada en hallazgos previos.
- Documentación de efectos y limitaciones.

Las transformaciones estadísticas deben ajustarse
exclusivamente con datos de entrenamiento cuando
se realice una partición demostrativa.

## 4. Responsabilidades de Rodrigo

Rama: rodrigo-f4

Archivos:

- scripts/ingenieria_variables.py
- scripts/seleccion_variables.py
- notebooks/rodrigo_f4.ipynb

Funciones acordadas:

    crear_variables(datos)

Retorna un DataFrame nuevo, conservando registros,
identificadores y variable objetivo.

    seleccionar_variables(datos)

Retorna una tupla:

    X, y, columnas_numericas, columnas_categoricas

Donde:

- X contiene exclusivamente predictores.
- y contiene survived.
- Las listas de columnas son disjuntas.
- Las listas cubren todas las columnas de X.

Responsabilidades:

- Ingeniería de variables justificadas.
- Evaluación de relevancia y redundancia.
- Selección preliminar de características.
- Matriz de decisiones por variable.
- Prevención de fuga de información.
- Documentación de efectos y limitaciones.

Las variables derivadas deben construirse mediante
reglas deterministas independientes de survived.

## 5. Responsabilidades de Hernán

Rama: hernan-f4

Archivos:

- scripts/pipeline_final.py
- pruebas/test_pipeline.py
- notebooks/hernan_f4.ipynb

Responsabilidades:

- Arquitectura del pipeline.
- Integración de los módulos individuales.
- Partición demostrativa reproducible.
- Ajuste exclusivo sobre entrenamiento.
- Validaciones de integridad.
- Pruebas automatizadas.
- Auditoría de dependencias.
- Reproducibilidad del notebook.
- Consolidación del informe y presentación.

## 6. Secuencia de integración

1. Cargar Titanic y GeoNames.
2. Crear variables derivadas.
3. Seleccionar características.
4. Separar X e y.
5. Realizar partición demostrativa estratificada.
6. Ajustar el preprocesador con entrenamiento.
7. Transformar entrenamiento y prueba.
8. Validar dimensiones, dominios y valores faltantes.
9. Documentar resultados y decisiones.
10. Consolidar el notebook final.

## 7. Alcance

La Fase 4 corresponde a ingeniería de variables
y selección preliminar de características.

No se requiere entrenar un modelo predictivo.

La partición demostrativa tiene como finalidad
evidenciar el uso correcto del preprocesador
y prevenir fuga de información.

## 8. Reproducibilidad

- Python 3.11.9.
- requirements.txt con versiones principales.
- requirements-lock.txt como referencia del entorno Windows.
- Notebook ejecutado de principio a fin.
- Pruebas automatizadas.
- Evidencia de aportes individuales mediante GitHub.

