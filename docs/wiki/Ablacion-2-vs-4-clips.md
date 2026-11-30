# Ablación v4.9 — Dos frente a cuatro clips por video

> **Alcance:** comparación exploratoria **solo en validación** (FF++ RAW YouTube/Deepfakes), con las mismas 296 observaciones y 74 grupos de origen en cada condición. Las predicciones se obtuvieron sobre **el mismo índice de ventanas de cuatro clips**, utilizando sus 2 o 4 ventanas predefinidas por video. No se usa el conjunto de test para esta comparación.

## 1. Protocolo y procedencia

- Manifest SHA-256: `a0a1eff7dfe120da715a6a04d02d955d32d9bc1910aafbf0e1066cedad128b48`.
- Índice SHA-256: `83508a7bdf64e62e37eacb2c83ddd4ea8e4b6eea7ac82d07f3fb8304ec497d78`.
- Semillas de entrenamiento originales: 42, 43 y 44; pesos fijos.
- AUC calculado por las mismas 296 etiquetas y las puntuaciones de cada configuración.
- Incertidumbre de ΔAUC (4 − 2 clips): 2.000 remuestreos bootstrap **pareados por `source_group`**, semilla 2026; todos válidos.
- Los intervalos son exploratorios, condicionales a los modelos previamente seleccionados sobre validación. **No** corrigen selección previa ni múltiples comparaciones.

## 2. Efecto en discriminación (ROC-AUC)

| Configuración | AUC 2 clips | AUC 4 clips | ΔAUC | IC 95 % para ΔAUC |
| --- | ---: | ---: | ---: | --- |
| Ensemble de todos los modos (`all_mean`) | 0,987468 | 0,991098 | +0,003629 | [−0,002557; +0,010888] |
| **Ensemble fusion (`fusion_mean`)** | 0,973589 | 0,985436 | **+0,011847** | [+0,001644; +0,023193] |
| Ensemble frecuencia (`freq_mean`) | 0,960441 | 0,976991 | +0,016549 | [+0,003651; +0,030611] |
| Ensemble RGB + frecuencia (`rgb_freq_mean`) | 0,986098 | 0,986395 | +0,000297 | [−0,004931; +0,005434] |
| Fusión, semilla 44 (`fusion_s44`) | 0,972311 | 0,981236 | +0,008925 | [−0,004406; +0,024064] |
| Frecuencia, semilla 44 (`freq_s44`) | 0,959118 | 0,979958 | +0,020841 | [+0,006276; +0,036797] |

**Lectura:** cuatro clips mejoraron el AUC puntual de las seis configuraciones analizadas. En los intervalos condicionales del ensemble fusion, ensemble frecuencia y frecuencia s44, el límite inferior de ΔAUC fue positivo; para los otros tres intervalos se incluyó cero. Esto no constituye evidencia confirmatoria por tratarse de comparaciones exploratorias múltiples.

## 3. Efecto en las decisiones con umbrales cross-fit

**Importante:** cada condición reajustó el umbral dentro del protocolo de cross-fitting por grupos; por lo tanto, los cambios de accuracy/F1 incluyen **el efecto de ese reajuste** y no aíslan únicamente la adición de clips.

| Configuración | Accuracy 2 clips | Accuracy 4 clips | F1 2 clips | F1 4 clips | Recall 2 → 4 |
| --- | ---: | ---: | ---: | ---: | --- |
| `all_mean` | 94,93 % | 94,26 % | 94,92 % | 94,24 % | 94,59 % → 93,92 % |
| **`fusion_mean`** | 93,24 % | **95,27 %** | 93,33 % | **95,21 %** | 94,59 % → 93,92 % |
| `freq_mean` | 90,54 % | 92,57 % | 90,67 % | 92,47 % | 91,89 % → 91,22 % |
| `rgb_freq_mean` | 94,59 % | 94,93 % | 94,63 % | 94,95 % | 95,27 % → 95,27 % |

El ensemble de fusión mejoró en **2,03 puntos porcentuales** de accuracy (276 → 282 aciertos) y **1,87 puntos** de F1, mientras que su recall disminuyó 0,68 puntos. Esta mejora operativa de validación no implica que cuatro clips garanticen una mejora similar en datos externos.

## 4. Relación con el modelo final

El ensemble final fue `fusion_mean_s42_s43_s44_c4`, seleccionado a partir de los resultados exploratorios de validación. El modelo, sus pesos y el umbral se congelaron antes de la **única evaluación final de test**; no se utilizó el test para decidir entre dos y cuatro clips.

Véase [Resultados finales v4](Resultados-finales-v4) y el [protocolo de evaluación final](https://github.com/ernestoia57/Deepfake/blob/main/v4/FINAL_EVALUATION_PROTOCOL.md).

## 5. Limitaciones

1. Los checkpoints fueron elegidos utilizando la misma validación; los intervalos no corrigen ese proceso.
2. Se empleó FF++ RAW, solo YouTube original frente a Deepfakes.
3. Las comparaciones de accuracy/F1 usan umbrales distintos entre condiciones y folds.
4. La verificación del crop Haar no garantiza la identidad del rostro ni la calidad semántica de todas las ventanas.
5. No se interpreta la fracción de bootstrap con ΔAUC positiva como un valor p.
