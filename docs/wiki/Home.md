# Wiki — Proyecto Deepfake

Documentación reproducible de la investigación sobre detección de videos manipulados mediante fusión de información espacial, frecuencial y temporal.

## Resultados

- **[Resultados finales v4 — FF++ RAW](Resultados-finales-v4)**: resumen del protocolo, ensemble congelado de tres semillas, métricas de test, matriz de confusión, intervalos de confianza, interpretación y limitaciones.
- [Protocolo de evaluación final](https://github.com/ernestoia57/Deepfake/blob/main/v4/FINAL_EVALUATION_PROTOCOL.md): instrucciones reproducibles de congelamiento, auditoría y evaluación independiente.
- [Protocolo v4.9 multiventana](https://github.com/ernestoia57/Deepfake/blob/main/v4/DATA_PROTOCOL_v4_9_MULTICLIP.md): evaluación pareada de dos y cuatro clips de validación.
- [Protocolo v4.10 de entrenamiento](https://github.com/ernestoia57/Deepfake/blob/main/v4/DATA_PROTOCOL_v4_10.md): estudio exploratorio de épocas, cosine schedule y EMA.

## Alcance

Los resultados finales describen una evaluación binaria sobre FF++ RAW (videos originales de YouTube frente a Deepfakes), con partición por fuentes y sistema congelado antes de test. No constituyen evidencia de generalización a otras manipulaciones, niveles de compresión ni dominios externos.

## Estado de la documentación

Esta carpeta sirve de **borrador versionado**. La Wiki del repositorio debe habilitarse antes de copiar/importar las páginas. Los resultados científicos y sus métricas permanecen sin modificación post-test.
