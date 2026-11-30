# Wiki — Proyecto Deepfake

Documentación reproducible de la investigación sobre detección de videos manipulados mediante fusión de información espacial, frecuencial y temporal.

## Resultados

- **[Resultados finales v4 — FF++ RAW](Resultados-finales-v4)**: protocolo, ensemble congelado de tres semillas, métricas finales de test, matriz de confusión, intervalos de confianza y trazabilidad SHA-256.
- **[Ablación de 2 frente a 4 clips](Ablacion-2-vs-4-clips)**: seis comparaciones emparejadas de AUC, intervalos bootstrap por grupos y métricas cross-fit de validación.
- **[Convergencia de entrenamiento v4.10 (A–D)](Convergencia-entrenamiento-v4-10)**: evolución por época de ROC-AUC, balanced accuracy, pérdida y learning rate; análisis controlado de EMA y selección de checkpoints.
- [Protocolo de evaluación final](https://github.com/ernestoia57/Deepfake/blob/main/v4/FINAL_EVALUATION_PROTOCOL.md): instrucciones reproducibles de congelamiento, auditoría y evaluación independiente.
- [Protocolo v4.9 multiventana](https://github.com/ernestoia57/Deepfake/blob/main/v4/DATA_PROTOCOL_v4_9_MULTICLIP.md): evaluación pareada de dos y cuatro clips de validación.
- [Protocolo v4.10 de entrenamiento](https://github.com/ernestoia57/Deepfake/blob/main/v4/DATA_PROTOCOL_v4_10.md): estudio exploratorio de épocas, cosine schedule y EMA.

## Alcance

Los resultados finales describen una evaluación binaria sobre FF++ RAW (videos originales de YouTube frente a Deepfakes), con partición por fuentes y sistema congelado antes de test. No constituyen evidencia de generalización a otras manipulaciones, niveles de compresión ni dominios externos.

## Estado de la documentación

Esta carpeta sirve de **fuente versionada** de las páginas. La opción Wiki del repositorio está habilitada, pero las páginas no se publican automáticamente desde este directorio: se deben copiar/importar a la Wiki de GitHub. Los resultados científicos y sus métricas permanecen sin modificación post-test.
