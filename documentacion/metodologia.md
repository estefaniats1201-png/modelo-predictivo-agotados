# Metodología técnica

## Unidad de análisis y objetivo

Una observación corresponde a un par punto de venta–producto en una quincena. Los únicos estados de interés son Disponible (0) y Agotado (1). La regla de inclusión combina causal vacía con Value verdadero, o causal Agotado con Value falso. Otras causales y contradicciones se excluyen; no se las modela.

La identidad operativa de producto se define por su nombre normalizado (decisión del equipo), no por el código comercial original. La categoría es un atributo observado. Se descartan registros con campos esenciales ausentes, se eliminan excesos de duplicados exactos y se conserva la última fecha válida por clave. Cuando la última fecha presenta estados o categorías incompatibles se excluye la clave según las reglas de la etapa 05. No se supone un orden intradía no observado.

## Base analítica privada

| Campo | Significado |
|---|---|
| pdv_id | Identificador ficticio de punto de venta |
| sku_id | Identificador ficticio de producto operativo |
| categoria_id | Identificador ficticio de categoría |
| quincena_id | Quincena relativa, sin fecha original |
| estado_agotado | Estado 0 o 1 |

La desidentificación mantiene la secuencia temporal relativa. Los mapas de correspondencia no se comparten. La falta de observación no se interpreta como disponibilidad.

## Predicción y validación

El objetivo de clasificación es el estado en Q(t+1), únicamente si el mismo par está observado en dos quincenas consecutivas. Las variables se calculan hasta t: categoría, estado actual, número de observaciones durante cuatro quincenas, tasa histórica correspondiente, tiempo desde agotamiento previo y rezago inmediato candidato. La exclusión de ese rezago se decide según una regla de ausencia superior al 90% en entrenamiento; la demostración puede conservarlo.

Los cortes por quincena objetivo son Q002–Q042 (entrenamiento), Q043–Q052 (validación) y Q053–Q065 (prueba). El preprocesamiento se ajusta solo en entrenamiento; se utiliza imputación constante para ausencias numéricas, indicadores de ausencia, escalamiento y codificación categórica según corresponda. Se ajustan modelos con ponderación de clases sin introducir observaciones por sobremuestreo. El umbral maximiza F1 en validación; en empate se conserva el mayor umbral.

La comparación usa las reglas de persistencia y clase mayoritaria además de los modelos aprendidos. ROC-AUC y AP evalúan discriminación y ordenamiento; precisión, sensibilidad y F1 dependen del umbral. La calibración sigmoide de la regresión logística se ajusta en validación antes de consultar prueba y no modifica las alertas congeladas.

La proyección Q066 se limita a los pares observados en Q065. No existen etiquetas futuras para medir su desempeño. Se definen bandas descriptivas: bajo (hasta 30%), medio (superior a 30% y hasta 60%) y alto (superior a 60%). La alerta usa la puntuación original y su umbral fijo, no las bandas descriptivas.

## Límites de publicación

No publicar las bases empresariales, los mapas, las matrices, los modelos, los resultados individuales ni el PBIX. Evaluar y autorizar cualquier resultado agregado antes de incorporarlo al repositorio. Las versiones públicas de los primeros scripts externalizan referencias de conciliación y calendario original; el resto conserva la lógica de las copias de código revisadas. No se ha repetido la investigación real en este paquete.
