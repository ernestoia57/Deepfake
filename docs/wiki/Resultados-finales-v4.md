# Resultados finales — Deepfake v4 (FF++ RAW)

> **Estado:** evaluación final realizada con el ensemble congelado; sin entrenamientos posteriores ni reajuste de umbrales usando test. Esta página está preparada para importarse a la Wiki de GitHub. No reemplaza el informe local ni los artefactos con hashes.

## 1. Resumen ejecutivo

Se estudió la detección binaria de videos **REALES** y **FAKE** con un clasificador de fusión espacial y frecuencial. La configuración seleccionada *antes de abrir el conjunto de test* fue el promedio de probabilidades de tres modelos **fusion** (semillas 42, 43 y 44) con cuatro clips por video.

**Resultado final de test:**
- **Accuracy:** 92,57 % (274/296).
- **Precision (clase FAKE):** 97,01 % (130/134).
- **Recall (clase FAKE):** 87,84 % (130/148).
- **F1 (clase FAKE):** 92,20 %.
- **ROC-AUC:** 0,979821.
- **Especificidad REAL:** 97,30 % (144/148).
- **Average precision (clase FAKE):** 0,983707.
- **Brier score:** 0,068962.

**Interpretación:** el modelo presenta buena discriminación y muy pocas falsas alarmas, pero deja pasar 18 de los 148 videos falsificados del test. Las metas previas de ≥95 % se alcanzaron para *precision* y la meta complementaria de AUC ≥0,97, pero **no** para accuracy, recall ni F1.

## 2. Diseño experimental

| Elemento | Configuración |
| --- | --- |
| Dataset | FaceForensics++ (FF++), videos YouTube originales y Deepfakes en calidad RAW |
| Clases | REAL (0), FAKE (1) |
| Total de videos del protocolo | 2.000 |
| Partición | Train: 1.408; validación: 296; test: 296 |
| Prevención de fuga | Separación por grupos de fuentes (`source_group`) |
| Arquitectura | Fusión de características RGB espaciales/temporales (CNN + GRU) y frecuencia temporal FFT (CNN) |
| Modelos congelados | `fusion_s42`, `fusion_s43`, `fusion_s44` (checkpoints de 15 épocas) |
| Inferencia | 4 clips de 16 frames, recorte facial Haar prevalidado, 64 × 64 píxeles |
| Agregación | Media de las cuatro predicciones por modelo; media de los tres modelos |
| Umbral final | **0,5151386124760695** |
| Procedencia del umbral | Balanced accuracy optimizada exclusivamente sobre validación completa |
| Evaluación | Un único cálculo final con pesos e índice congelados, sin selección posterior |

**Nota:** el índice de ventanas verifica la disponibilidad del recorte Haar y la decodificación; no certifica la identidad facial ni asegura generalización a nuevos códecs.

## 3. Selección mediante validación (exploratoria)

La selección del ensemble final se apoyó en métricas agrupadas mediante *cross-fitting* de umbrales por `source_group`. En cada fold el umbral se ajustó utilizando grupos distintos a los evaluados, mientras que el AUC se calculó sobre las puntuaciones continuas.

| Métrica | Validación: fusion mean, 4 clips |
| --- | ---: |
| Videos / grupos de fuente | 296 / 74 |
| ROC-AUC | **0,985436** |
| Accuracy cross-fit | **95,27 %** (282/296) |
| Precision FAKE | **96,53 %** |
| Recall FAKE | **93,92 %** |
| F1 FAKE | **95,21 %** |
| Especificidad REAL | **96,62 %** |
| TN / FP / FN / TP | **143 / 5 / 9 / 139** |

**Advertencia de comparabilidad:** las métricas de decisión de validación emplean umbrales distintos por fold; la evaluación final de test usa un **solo umbral congelado**. Por tanto, no deben interpretarse las diferencias de accuracy o recall como una comparación perfectamente aislada de pérdida de generalización. El AUC sí es independiente del umbral.

Estos valores de validación son **exploratorios y posteriores a la selección de checkpoints usando validación**. El cross-fit del umbral no elimina ese sesgo de selección.

## 4. Evaluación final independiente (test)

**Tamaño de test: 296 videos, 148 reales y 148 falsos, 74 grupos de fuente.**

### Matriz de confusión

| Clase verdadera | Predicho REAL | Predicho FAKE |
| --- | ---: | ---: |
| **REAL** | **144** (TN) | 4 (FP) |
| **FAKE** | 18 (FN) | **130** (TP) |

### Métricas con IC 95 % por bootstrap de grupos

| Métrica | Estimación puntual | IC 95 % |
| --- | ---: | ---: |
| Accuracy | 0,925676 | [0,895270; 0,956081] |
| Precision FAKE | 0,970149 | [0,941176; 0,992701] |
| Recall FAKE | 0,878378 | [0,817568; 0,932432] |
| F1 FAKE | 0,921986 | [0,886447; 0,954394] |
| Especificidad REAL | 0,972973 | [0,945946; 0,993243] |
| ROC-AUC | 0,979821 | [0,964755; 0,992832] |

- **Average precision FAKE:** 0,9837068335461767.
- **False positive rate:** 0,02702702702702703.
- **Brier score:** 0,0689621116767086.
- **Umbral empleado:** 0,5151386124760695, fijado antes de test.
- **Incertidumbre:** bootstrap por `source_group`, 2.000 remuestreos, semilla 2026. Los IC describen variabilidad condicional y no abarcan la incertidumbre de volver a entrenar o seleccionar modelos.

### AUC de los modelos individuales en test (descriptivo)

| Checkpoint | ROC-AUC test | Balanced accuracy con 0,5 |
| --- | ---: | ---: |
| Fusion s42 | 0,951014 | 88,85 % |
| Fusion s43 | 0,956127 | 90,20 % |
| Fusion s44 | 0,975210 | 91,55 % |
| **Ensemble de tres modelos** | **0,979821** | **92,57 % accuracy con umbral congelado 0,515139** |

**No** comparar la accuracy del ensemble (umbral congelado) como si también utilizara 0,5. Los resultados individuales se reportan solo para caracterizar, no para reconsiderar la selección final.

## 5. Comparación descriptiva validación–test

| Métrica | Validación (cross-fit) | Test (umbral fijo) | Variación |
| --- | ---: | ---: | ---: |
| Accuracy | 95,27 % | 92,57 % | −2,70 puntos porcentuales |
| Precision FAKE | 96,53 % | 97,01 % | +0,49 pp |
| Recall FAKE | 93,92 % | 87,84 % | −6,08 pp |
| F1 FAKE | 95,21 % | 92,20 % | −3,01 pp |
| ROC-AUC | 0,985436 | 0,979821 | −0,005615 |

El cambio más importante corresponde al recall, que pasa de 93,92 % (validación exploratoria) a 87,84 % en test. Aun así, la precision permanece alta. La diferencia puede reflejar cambios en los videos, en las distribuciones de puntuaciones y la aplicación de un umbral único; con estos resultados no puede atribuirse causalmente a un factor aislado.

## 6. Estudios exploratorios adicionales (solo validación)

Durante la investigación se examinaron:
- Ramas individuales RGB y FFT frente a fusión, y ensembles de tres semillas.
- Comparación emparejada de **2 vs. 4 clips**, con bootstrap por grupos. Para `fusion_mean`: AUC 2 clips = 0,973589 y AUC 4 clips = 0,985436, diferencia = +0,011847, IC 95 % exploratorio [0,001644; 0,023193].
- Experimentos de entrenamiento de la semilla 42, con 15 frente a 30 épocas, scheduler coseno con warmup y pesos EMA (brazos A, B, C, D). Se mantuvieron como ablaciones exploratorias y **no sustituyeron** el ensemble seleccionado antes del test.

No se realizaron entrenamientos ni optimizaciones basados en el test.

## 7. Alcance y limitaciones

1. **Ámbito:** estos resultados describen FF++ RAW, YouTube original frente a Deepfakes. No demuestran robustez frente a Face2Face, FaceSwap, C23, DFDC ni videos en condiciones reales no controladas.
2. **Sensibilidad:** 18/148 videos falsos pasaron inadvertidos; para casos de uso sensibles a falsos negativos, este sigue siendo el principal límite operativo.
3. **Selección exploratoria:** el mismo conjunto de validación se usó para seleccionar checkpoints y analizar diseños; las cifras de validación pueden ser optimistas.
4. **Incertidumbre:** los intervalos de test se estimaron por bootstrap de grupos, condicionales al sistema congelado.
5. **Procesamiento facial:** Haar y la elección de ventanas pueden fallar fuera de las condiciones evaluadas.
6. **Sin reajuste post-test:** el protocolo y resultados aquí reportados se conservan sin seleccionar otro umbral o modelo por su desempeño en test.

## 8. Reproducibilidad y artefactos

El procedimiento quedó registrado en el código del repositorio y en el protocolo [`v4/FINAL_EVALUATION_PROTOCOL.md`](https://github.com/ernestoia57/Deepfake/blob/main/v4/FINAL_EVALUATION_PROTOCOL.md).

Los siguientes artefactos se conservan **localmente** y deben guardarse con sus hashes, sin subir videos ni pesos accidentalmente a un repositorio público:

- `runs/v4_final/freeze.json`: identidad de checkpoints, hashes, índice, umbral y referencia de validación.
- `runs/v4_final/test_once/final_test_report.json`: métricas finales, intervalos de confianza y trazabilidad.
- `runs/v4_final/test_once/ensemble_test_predictions.csv`: predicciones por video (manejar con cuidado las rutas/identificadores).
- `runs/v4_9_multiclip_val/paired_multiclip_summary.json`: experimento de dos frente a cuatro clips.
- Checkpoints `runs/v4_3_fusion_15ep_s42/s43/s44/best.pt` y sus `config.json`.

### Comprobación independiente de los tres registros aportados

Se recibieron y contrastaron `freeze.json`, `final_test_report.json` y `paired_multiclip_summary.json`. La verificación SHA-256 del archivo completo de congelamiento **coincide** con el campo `freeze_sha256` del informe de test. El modelo, el umbral, el hash del manifest y el hash del índice son consistentes entre registros.

| Registro de investigación | SHA-256 del archivo completo |
| --- | --- |
| `freeze.json` | `c22d929a51ff26f6d709bf746e39a69772663a42a29471b04185f64500242dad` |
| `final_test_report.json` | `954a9d7d2776b09468437d5e8a0747da594f8b3af034cc56cdcf47dfe2c5e2c3` |
| `paired_multiclip_summary.json` | `6756c34a274e80bb46948c4e44623010e51127b1be7f413d111cd4c4ce941439` |

**Identidad del sistema** (sin publicar rutas de la máquina local):
- Manifest: `a0a1eff7dfe120da715a6a04d02d955d32d9bc1910aafbf0e1066cedad128b48`.
- Índice de cuatro ventanas: `83508a7bdf64e62e37eacb2c83ddd4ea8e4b6eea7ac82d07f3fb8304ec497d78`.
- Checkpoints de fusión por semillas: s42 `4966c33a3931a4338ec290046214aad6c26f61bdb320f192253e53ca4413fefe`; s43 `bfedb03e3626e0a53e01bc5719ece71c76e8328ababf10d5c238c87fea684843`; s44 `56ed650ad5d0f639da97600aef902dec2ff3b777bf730da0e2bf1704ad8c7e5c`.
- El valor `status=frozen_val_only_no_test_access` en el archivo de congelamiento registra el estado **en el momento de congelarlo**; no niega la ejecución posterior de test, confirmada por `status=final_frozen_holdout_evaluation` en el informe final.

El registro de comparación emparejada se analiza con todas sus seis configuraciones en [Ablación: 2 frente a 4 clips](Ablacion-2-vs-4-clips).

**Protocolo cerrado:** no modificar pesos, semillas, clips o umbral después de la evaluación de test. Cualquier futuro sistema distinto necesitaría un nuevo diseño experimental y evaluación apropiada.
