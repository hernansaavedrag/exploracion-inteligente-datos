# Sumativa 3 - Fase 4

## Ingeniería de variables y selección preliminar de características

Universidad Andrés Bello

Magíster en Ciencia de Datos e Inteligencia Artificial

- Asignatura: MCDI503
- Docente: Raúl Alonso
- Grupo: 1
- Dataset: Titanic + GeoNames

## Integrantes

| Integrante | Responsabilidad |
|---|---|
| Lenin Morales Salas | Transformaciones y normalización |
| Rodrigo Gómez | Ingeniería y selección de variables |
| Hernán Saavedra | Pipeline, integración y reproducibilidad |

## Continuidad académica

Esta evaluación continúa el trabajo desarrollado
en las fases anteriores, conservando las fuentes
originales y los hallazgos del análisis exploratorio.

## Estado inicial validado

- Titanic: 891 registros y 15 variables.
- Dataset integrado: 891 registros y 24 variables.
- Supervivientes: 342.
- Edades faltantes: 177.
- Coincidencias GeoNames: 889.
- Cobertura geográfica: 99,78%.

## Documentación

- [Contrato de integración](CONTRATO_INTEGRACION.md)
- [Notebook base](notebooks/sumativa3_base.ipynb)
- [Dependencias principales](requirements.txt)
- [Dependencias del entorno Windows](requirements-lock.txt)

## Configuración del entorno

Python 3.11.9.

En Windows, utilizando Git Bash:

    mkdir -p ~/venvs
    python -m venv ~/venvs/s3
    source ~/venvs/s3/Scripts/activate
    python -m pip install -r sumativa3/requirements.txt
    python -m pip check

Se recomienda una ruta corta para el entorno virtual
debido a las limitaciones de longitud de rutas de Windows.

## Validación de fuentes

    python sumativa3/scripts/cargar_datos.py

## Estructura

- datos/: fuentes originales y datos procesados.
- notebooks/: desarrollo individual y consolidado.
- scripts/: módulos reutilizables.
- figuras/: evidencia gráfica.
- pruebas/: controles automatizados.
- informes/: informe académico.
- presentacion/: material audiovisual y guiones.

## Fuentes

- Titanic: https://github.com/mwaskom/seaborn-data
- GeoNames: https://www.geonames.org/

## Estado

Base común validada. Desarrollo individual pendiente.

