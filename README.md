# Modelo predictivo de agotados

Proyecto académico de Especialización en Analítica de Datos. Código de referencia para la predicción del estado binario de agotamiento en la siguiente quincena, en puntos de venta y productos del canal tradicional.

**Alcance:** este repositorio contiene el código metodológico y una prueba funcional opcional con datos artificiales, no la base empresarial ni sus resultados observados. El prototipo Power BI y los artefactos ajustados se conservan fuera de Git.

## Reproducción y confidencialidad

- Las observaciones originales, las desidentificadas, las correspondencias, las matrices, los modelos, las predicciones individuales y las evidencias de ejecución real no se distribuyen.
- Las fechas originales y las referencias de conciliación se externalizaron en `datos_privados/configuracion_local.json`. El ejemplo solo define sus campos; no contiene valores reales.
- La validación con datos reales requiere acceso legítimo y las autorizaciones aplicables. El aval académico no equivale a autorización empresarial.
- Los identificadores ficticios no garantizan anonimato irreversible; las correspondencias y resultados individuales son restringidos.
- No se concede una licencia de uso de los datos. No se cargan artefactos joblib externos no confiables.

## Entorno

En el proyecto se utilizó Python 3.15.2. El archivo requirements.txt registra las versiones verificadas de las bibliotecas instaladas en el entorno de ejecución del proyecto. No se han incluido rutas locales.

En PowerShell, desde una copia del repositorio:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

## Demostración técnica opcional

La demostración genera **datos íntegramente artificiales**, mediante un proceso arbitrario que no se ajusta a los datos de la empresa. No demuestra la validez empírica del estudio ni reproduce sus métricas. Nunca mezclar sus salidas con las evidencias del proyecto real. Se debe usar una copia nueva del repositorio; el generador se detiene si ya existen directorios de datos o resultados.

```powershell
.\.venv\Scripts\python.exe demo.py --ejecutar 08
```

La prueba hasta la etapa 08 verifica extracción, conciliación, limpieza, conversión e ingeniería de características. Para intentar el flujo completo (requiere XGBoost y demás dependencias) ejecutar en otra copia limpia:

```powershell
.\.venv\Scripts\python.exe demo.py --ejecutar 11
```

Las salidas se guardan localmente en directorios excluidos de Git. Los mapas de identificadores se generan aleatoriamente, por lo que su asignación no es idéntica entre ejecuciones. Las métricas de una demostración son únicamente ilustrativas. La prueba completa debe validarse en el entorno del usuario.

## Procedimiento técnico

| Etapa | Script | Propósito |
|---|---|---|
| 01 | 01_auditoria_extraccion.py | Auditoría de archivos mensuales |
| 02 | 02_consolidacion_y_normalizacion.py | Integración y normalización |
| 03 | 03_perfilamiento_calidad.py | Perfilamiento y diagnóstico |
| 04 | 04_validacion_producto_y_temporal.py | Validación de identidad operativa y temporal |
| 05 | 05_limpieza_y_desidentificacion.py | Limpieza, resolución de claves y desidentificación |
| 05A | 05A_conversion_parquet.py | Conversión y verificación de equivalencia |
| 06 | 06_analisis_exploratorio.py | EDA de observaciones válidas |
| 07 | 07_ingenieria_caracteristicas.py | Objetivo consecutivo y variables históricas |
| 08 | 08_particion_temporal_y_preprocesamiento.py | División temporal y ajuste exclusivo en entrenamiento |
| 09 | 09_entrenamiento_modelos.py | Ajuste y fijación de umbrales en validación |
| 10 | 10_evaluacion_final.py | Evaluación, importancia y calibración |
| 11 | 11_preparacion_tablero_powerbi.py | Insumos privados del tablero |

El flujo original comparte código con una actividad académica de Machine Learning (ACA 1). La clasificación común comprende regresión logística y Random Forest; XGBoost corresponde al proyecto de grado. SVM lineal y regresión lineal pertenecen al ACA, no al alcance del grado. La etapa 10 original integra ambos recorridos, por lo que su ejecución requiere los tres grupos de la etapa 09: `--grupo comun`, `--grupo aca` y `--grupo grado`. La selección de regresión logística en el proyecto real se realizó con AP de validación; no se escoge nuevamente utilizando la prueba ni la demostración.

Para el flujo con datos autorizados, preparar las carpetas privadas y copiar `configuracion.ejemplo.json` a `datos_privados/configuracion_local.json`; completar las fechas y referencias verificadas. El diseño mantiene 65 quincenas (desde el 1 de enero hasta el 15 de septiembre dos años después). Los Excel autorizados se ubican en `datos_privados/originales` con nombres YYYY_MM.xlsx y cabeceras acordes con la etapa 01. Ejecutar scripts en el orden de la tabla (05 antes de 05A), incluyendo los tres grupos de 09. No sobrescribir ni mezclar versiones de resultados. No se incluyen insumos reales para ejecutar esta modalidad.

## Lectura e interpretación

Consultar [Metodología técnica](documentacion/metodologia.md). Q066 es una proyección sin resultado real observado: no admite métricas de prueba futuras. Las alertas son predicciones y no agotamientos confirmados. Las bandas de probabilidad son descriptivas y no equivalen al umbral sobre la puntuación sin calibrar.

Las referencias académicas y los resultados del estudio se encuentran en el documento institucional; no se han añadido referencias ni resultados no verificados aquí.

