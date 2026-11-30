# v4.10 — Convergencia de los experimentos A–D (validación)

> **Estado:** análisis exploratorio de historiales de entrenamiento aportados por el investigador. Estos datos corresponden **solo a validación** (296 videos). No se volvió a entrenar ni a evaluar test. **Los checkpoints del ensemble final v4.9, el umbral y el informe de test permanecen congelados.**

## Objetivo

Analizar el efecto observado de ampliar el entrenamiento de 15 a 30 épocas, emplear warmup y cosine learning-rate schedule, e incorporar pesos EMA para la evaluación. Las comparaciones corresponden a una sola semilla (42) y **no** constituyen evidencia de mejora generalizable.

## 1. Configuraciones y mejores checkpoints

El criterio original de selección del checkpoint fue **máximo ROC-AUC de validación**, no máximo accuracy a umbral 0,5.

| Experimento | Configuración | Épocas ejecutadas | Mejor época por AUC | ROC-AUC en esa época | Balanced accuracy @0,5 en esa época | EER aprox. en esa época |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | LR constante, pesos raw | 15 | 14 | 0,976625 | 89,19 % | 0,084459 |
| B | LR constante, pesos raw | 30 | 29 | **0,979912** | 93,24 % | 0,081081 |
| C | Warmup + cosine, pesos raw | 30 | 29 | 0,976032 | 92,91 % | 0,064189 |
| D | Warmup + cosine, pesos EMA | 30 | 21 | 0,978817 | **94,26 %** | **0,054054** |

En este protocolo val está balanceado (148 REAL, 148 FAKE); por eso la **balanced accuracy a umbral 0,5 coincide numéricamente con accuracy**. La métrica \`eer_approx\` es una aproximación discreta, no una estimación continua exacta.

### Mejor época por accuracy @0,5 (solo diagnóstico; NO usada para elegir checkpoint)

| Experimento | Época con máxima accuracy @0,5 | Máxima accuracy @0,5 | Época seleccionada por AUC |
| --- | ---: | ---: | ---: |
| A | 9 | 90,54 % | 14 |
| B | 27 | 93,92 % | 29 |
| C | 26 | 93,24 % | 29 |
| D | 21 | 94,26 % | 21 |

La discordancia entre máximos de AUC y accuracy para A, B y C es consistente con la dependencia de accuracy respecto al punto de corte fijo; **no** autoriza seleccionar retrospectivamente otro checkpoint.

## 2. Hallazgos verificables de los cuatro JSON

**Continuación de A hacia B.** Las primeras 15 entradas completas de A y B son **idénticas** (época, pérdida, learning rate, ROC-AUC, balanced accuracy, EER y pesos de validación). En consecuencia, B no es un experimento de entrenamiento independiente de A: prolonga la misma trayectoria de 15 a 30 épocas. El mejor AUC pasa de 0,976625 (época 14) a 0,979912 (época 29), cambio descriptivo **+0,003287**; la accuracy @0,5 del checkpoint seleccionado cambia de 89,19 % a 93,24 % (**+4,05 puntos**). El loss al finalizar pasa de 0,444999 (época 15) a 0,326014 (época 30).

**C frente a D: pesos EMA.** Los 30 valores de \`train_loss\` y de \`learning_rate\` coinciden exactamente entre C y D. En cada época C registra \`validation_weights=raw\` y D \`validation_weights=ema\`. Esto identifica la misma trayectoria de entrenamiento y distintas representaciones de pesos para evaluación. En los respectivos mejores checkpoints por AUC, D presenta accuracy @0,5 de 94,26 % frente a 92,91 % de C (**+1,35 puntos**), pero esas métricas corresponden a épocas **distintas** (21 frente a 29). Al comparar **la misma época 21**: C muestra AUC 0,973293 y accuracy 91,22 %; D muestra AUC 0,978817 y accuracy 94,26 %. Es una observación de una sola semilla, no evidencia concluyente del efecto general de EMA.

**Schedule.** En A y B, \`learning_rate\` permanece en 1e-4. En C y D inicia en 5e-5, llega a 1e-4 en época 2 y disminuye progresivamente hasta 5e-6 en época 30. C y D terminan con loss 0,312555, frente a 0,326014 de B, pero una menor pérdida de entrenamiento **no prueba** mejor generalización.

**Interpretación de AUC.** B alcanza el mayor ROC-AUC de estos cuatro historiales: 0,979912. El modelo D consigue la mayor balanced accuracy @0,5 en su checkpoint seleccionado: 94,26 %. Ambos se examinaron solo en validación; **no reemplazan** al ensemble final elegido de v4.9.

## 3. Figuras reproducibles

El script [\`docs/scripts/plot_v410_histories.py\`](https://github.com/ernestoia57/Deepfake/blob/main/docs/scripts/plot_v410_histories.py) genera cuatro figuras PNG de alta resolución y un CSV de resumen sin abrir checkpoints ni videos:

1. \`01_auc_validacion.png\` — evolución del ROC-AUC, con la mejor época marcada.
2. \`02_accuracy_validacion.png\` — balanced accuracy a umbral 0,5.
3. \`03_perdida_entrenamiento.png\` — pérdida de entrenamiento. C/D aparecen como una misma curva porque sus registros son idénticos.
4. \`04_learning_rate.png\` — comparación LR constante vs. warmup y decaimiento coseno.

En Windows CMD, desde la raíz del repositorio:

~~~bat
python -m pip install "matplotlib>=3.8,<4"
python docs\scripts\plot_v410_histories.py --root . --out docs\figures\v4_10
~~~

Los archivos de origen se leen exclusivamente desde las carpetas locales \`runs/v4_10_fusion_A_15ep_s42\`, \`runs/v4_10_fusion_B_30ep_s42\`, \`runs/v4_10_fusion_C_cosine_s42\` y \`runs/v4_10_fusion_D_cosine_ema_s42\`. La ejecución no requiere pandas y **no toca test**. Las figuras generadas deben adjuntarse como imágenes a la Wiki después de su revisión; el archivo Markdown, por sí solo, no incorpora automáticamente los PNG.

## 4. Integridad y trazabilidad de los registros

SHA-256 de los **archivos JSON completos** aportados:

| Archivo | SHA-256 |
| --- | --- |
| \`A_history.json\` | \`8997c0b440b64a4710f989592897182f255fa205bde0a192abd195168da55480\` |
| \`B_history.json\` | \`e635340aca6c40f8f95c8a33017819b10768622732dab735b15365d205c9d102\` |
| \`C_history.json\` | \`5405d6e28c53f0238744058f7ae8d79ecc4bd8832e0513360d699dc9fa0afa5b\` |
| \`D_history.json\` | \`53c176567dea3c1e6f5181baf716150ae4d8a9d67dd23cf7b0e9e220f8cdfa87\` |

Los historiales documentan métricas de cada época, \`train_loss\`, \`learning_rate\` y clase de pesos utilizados para validar. **No incluyen curvas de pérdida de validación ni parámetros completos del optimizer**: para la configuración integral consultar los \`config.json\` locales de entrenamiento.

## 5. Limitaciones e integración con resultados finales

- No se dispone de múltiples semillas para este estudio controlado A–D.
- Se experimentó repetidamente sobre el mismo conjunto de validación; sus cifras son exploratorias y susceptibles a sesgo de selección.
- Estos registros solo contienen métricas agregadas; sin predicciones completas por época no se pueden obtener intervalos pareados del AUC para cada época.
- La evolución del train loss por sí sola no permite concluir si existe sobreajuste. No se reportó val loss en estos archivos.
- **La evaluación final de test del ensemble v4.9 permanece cerrada**, con accuracy 92,57 %, precision FAKE 97,01 %, recall FAKE 87,84 %, F1 FAKE 92,20 % y AUC 0,979821; son resultados distintos, de otro ensemble.

Véanse [Resultados finales v4](Resultados-finales-v4) y [Ablación 2 frente a 4 clips](Ablacion-2-vs-4-clips). La selección final no se reabre a partir de estos análisis.
