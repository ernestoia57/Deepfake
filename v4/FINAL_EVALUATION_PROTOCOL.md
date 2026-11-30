# v4 — Protocolo final: ensemble congelado y test independiente

## Decisión final, tomada antes de evaluar test

- Ensemble seleccionado: v4.9 Fusion Mean, tres checkpoints de 15 épocas (semillas 42, 43, 44).
- Arquitectura: ramas RGB-CNN + GRU y FFT temporal fusionadas.
- Muestras: 4 clips faciales indexados por video; 16 frames, resolución 64 × 64, crop Haar.
- Agregación: promedio de cuatro probabilidades por checkpoint y promedio de tres checkpoints (pesos iguales).
- Objetivo del umbral: maximizar balanced accuracy sobre el conjunto VAL completo.
- Decisión de clasificación: predicción FAKE cuando la probabilidad promedio es mayor o igual al umbral congelado.
- Ni las semillas ni los pesos ni el umbral ni el número de clips se elegirán usando test.
- Los videos inspeccionados en el notebook anterior pertenecían exclusivamente a VAL.

La selección responde al mayor equilibrio entre accuracy, precision, recall y F1 bajo el protocolo exploratorio. No volver a entrenar.

## Referencia validada en v4.9 (exploratoria)

| Métrica | Ensemble Fusion Mean, 4 clips |
| --- | ---: |
| Videos | 296 (148 reales, 148 falsos) |
| Grupos de fuente | 74 |
| ROC-AUC | 0,98543644996 |
| Accuracy cross-fit | 282/296 = 95,27 % |
| Precision FAKE | 139/144 = 96,53 % |
| Recall FAKE | 139/148 = 93,92 % |
| F1 FAKE | 278/292 = 95,21 % |
| TN / FP / FN / TP | 143 / 5 / 9 / 139 |

Estos resultados son exploratorios y optimistas potencialmente: los checkpoints fueron seleccionados usando esa misma validación. El cross-fit evita utilizar las etiquetas de los grupos evaluados para determinar sus respectivos umbrales, pero no deshace la selección anterior. No son métricas de test ni demuestran generalización fuera de FF++ RAW YouTube/Deepfakes.

## Paso 1: obtener la rama y ejecutar tests

Desde Anaconda Prompt en Windows:

    cd /d C:\Deepfake\Deepfake_v4
    conda activate deepfake_v4
    git fetch origin pull/14/head:v4-final
    git switch v4-final
    python -m pytest -q v4\tests

Comprobar que los datos de usuario permanecen locales en manifests/ y runs/. No subir videos, checkpoints, matrices, predicciones con rutas privadas ni los outputs de test al repositorio remoto.

## Paso 2: congelar el sistema SOLO con validación

    python -m v4.final_eval freeze ^
      --manifest manifests\ffpp_v4_youtube_pairs.csv ^
      --index runs\v4_9_windows_f16_s64_eval4.json ^
      --baseline-index runs\v4_3_windows_f16_s64_eval2.json ^
      --predictions-root runs\v4_9_multiclip_val\c4 ^
      --out runs\v4_final\freeze.json

Este comando:

1. Comprueba SHA256 original del manifest: a0a1eff7dfe120da715a6a04d02d955d32d9bc1910aafbf0e1066cedad128b48.
2. Comprueba SHA256 del índice: 83508a7bdf64e62e37eacb2c83ddd4ea8e4b6eea7ac82d07f3fb8304ec497d78.
3. Verifica los tres checkpoints, su configuración, origen y presupuesto de 15 épocas.
4. Verifica las huellas de los CSV de validación con cuatro clips y sus metadatos del experimento multiclip.
5. Reproduce la matriz de confusión y el AUC de la referencia v4.9.
6. Calcula un ÚNICO umbral ajustado sobre todos los videos de VAL.
7. Guarda umbral, rutas absolutas, hashes, versión de código y métricas exploratorias en runs\v4_final\freeze.json.

**No abre videos de test ni calcula predicciones de test.** Los cinco umbrales del cross-fit son solo estimadores para reportar métricas exploratorias; no se usan individualmente durante el test.

Si aparece un error de procedencia, detenerse y revisar rutas/configuraciones; nunca sustituir otros checkpoints basándose en test.

## Paso 3: auditoría previa SIN evaluar test

    python -m v4.final_eval test ^
      --lock runs\v4_final\freeze.json ^
      --out runs\v4_final\test_once

Por defecto test actúa en modo DRY_RUN: verifica la integridad del congelamiento y muestra el umbral fijo, **sin inferencia**. Revisar el archivo freeze.json y aprobar el protocolo antes de iniciar la evaluación definitiva.

## Paso 4: evaluar UNA SOLA VEZ el test independiente

Después de congelar la decisión:

    python -m v4.final_eval test ^
      --lock runs\v4_final\freeze.json ^
      --out runs\v4_final\test_once ^
      --batch 4 --workers 0 --bootstrap 2000 ^
      --run-test

Esta instrucción es la única que ejecuta inferencia de test. Se generan:

- runs/v4_final/test_once/individual_models/fusion_s42/predictions.csv
- runs/v4_final/test_once/individual_models/fusion_s43/predictions.csv
- runs/v4_final/test_once/individual_models/fusion_s44/predictions.csv
- runs/v4_final/test_once/ensemble_test_predictions.csv
- runs/v4_final/test_once/final_test_report.json

El último informe contiene accuracy, precision FAKE, recall FAKE, F1 FAKE, especificidad REAL, AUC, average precision, Brier y matriz de confusión, así como intervalos de confianza descriptivos bootstrap por source_group (2.000 remuestreos).

Se prohíbe sobrescribir el directorio de test. Si el trabajo se interrumpe, preservar el registro de error y documentar cualquier intento de completar la misma evaluación sin cambiar el protocolo; no obtener múltiples resultados independientes en nuevos directorios con la intención de seleccionar el más favorable.

## Limitaciones y presentación científica

- Los checkpoints se eligieron en validación exploratoria; el test debe reportarse aunque no alcance las metas originales del 95 %.
- El umbral del test fue fijado antes del test. No recalibrar, cambiar pesos ni optimizar en test.
- La distribución de test es FF++ RAW YouTube/Deepfakes; no implica robustez con otras manipulaciones, C23, DFDC o contenido in-the-wild.
- Los intervalos por grupo representan variabilidad condicional al modelo y datos usados; no cubren incertidumbre de nuevos entrenamientos o selección previa.
- Conservar de forma reproducible el lock, el manifest, el índice de cuatro ventanas, los checkpoints y sus hashes.
- Reportar A/B/C/D, las ablaciones y los ensembles B+D únicamente como estudios exploratorios en VAL. No reabrir selección al ver test.

La decisión final es metodológica: evidenciar rendimiento y límites de la arquitectura, sin optimización retrospectiva basada en test.
