# Resultados (media ± desviación entre semillas)

▲/▼ junto a un valor: el caminito (`cam_dec`) es significativamente mejor/peor que ese método en esa métrica (Wilcoxon pareado por imagen, corrección de Holm, p < 0.05). En **negrita**, el mejor de la columna. GMACs y ms son por imagen e incluyen todas las muestras.


## LIDC-IDRI

| Método | GED 16 ↓ | GED 100 ↓ | HM-IoU rect. ↑ | HM-IoU repl. ↑ | Dice ↑ | Dice esp. ↑ | NCC ↑ | ECE ↓ | Diversidad | GMACs (16) | GMACs (100) | ms (100) | Parámetros | Semillas |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| U-Net determinista | 0.596 ± 0.014▲ | 0.596 ± 0.014▲ | 0.771 ± 0.013▲ | 0.502 ± 0.007▲ | 0.625 ± 0.012▼ | **0.552 ± 0.005**▼ | **0.767 ± 0.003**▼ | **0.001 ± 0.000** | 0.000 ± 0.000 | 5.47 | 5.47 | 0.30 | 4.7M | 3 |
| Prob. U-Net | 0.270 ± 0.003▲ | 0.234 ± 0.004▲ | 0.872 ± 0.000▼ | 0.533 ± 0.003▲ | 0.500 ± 0.021▲ | 0.396 ± 0.005▲ | 0.585 ± 0.033▲ | 0.030 ± 0.002 | 0.669 ± 0.003 | 8.98 | 13.5 | 2.16 | 11.8M | 3 |
| SSN (rango 10) | 0.247 ± 0.004▲ | 0.215 ± 0.003 | **0.891 ± 0.002**▼ | 0.566 ± 0.002 | 0.448 ± 0.007▲ | 0.450 ± 0.001▲ | 0.730 ± 0.006▲ | 0.020 ± 0.004 | 0.600 ± 0.003 | 5.53 | 5.56 | 0.40 | 4.7M | 3 |
| Flow-SSN (T=10) | 0.231 ± 0.006▼ | 0.199 ± 0.005▼ | 0.858 ± 0.001▼ | 0.582 ± 0.007 | 0.585 ± 0.016▲ | 0.486 ± 0.004▲ | 0.739 ± 0.005 | 0.067 ± 0.002 | 0.541 ± 0.004 | 128 | 771 | 187 | 4.9M | 3 |
| Flow-SSN (T=50) | 0.222 ± 0.004▼ | 0.189 ± 0.004▼ | 0.862 ± 0.002 | 0.590 ± 0.006▼ | 0.587 ± 0.014▲ | 0.485 ± 0.004▲ | 0.742 ± 0.005 | 0.046 ± 0.001 | 0.549 ± 0.004 | 618 | 3836 | 933 | 4.9M | 3 |
| FM estándar, T=1 | 0.486 ± 0.020▲ | – | – | 0.501 ± 0.008▲ | 0.587 ± 0.012▲ | 0.516 ± 0.002▼ | 0.327 ± 0.014▲ | 0.278 ± 0.007 | – | 87.6 | – | – | 4.7M | 3 |
| FM estándar, T=2 | 0.332 ± 0.013▲ | – | – | 0.509 ± 0.009▲ | 0.554 ± 0.021▲ | 0.480 ± 0.002▲ | 0.627 ± 0.009▲ | 0.183 ± 0.002 | – | 175 | – | – | 4.7M | 3 |
| FM estándar, T=4 | 0.260 ± 0.006▲ | – | – | 0.554 ± 0.006▲ | 0.566 ± 0.015▲ | 0.482 ± 0.002▲ | 0.688 ± 0.004▲ | 0.132 ± 0.001 | – | 350 | – | – | 4.7M | 3 |
| FM estándar (U-Net iterada, T=8) | 0.227 ± 0.001▼ | 0.201 ± 0.001▼ | 0.851 ± 0.001▼ | 0.580 ± 0.002 | 0.591 ± 0.012▲ | 0.486 ± 0.003▲ | 0.743 ± 0.001 | 0.061 ± 0.001 | 0.548 ± 0.005 | 701 | 4381 | 308 | 4.7M | 3 |
| FM estándar, T=16 | 0.226 ± 0.000▼ | – | – | 0.583 ± 0.002 | 0.583 ± 0.004▲ | 0.481 ± 0.003▲ | 0.702 ± 0.002▲ | 0.071 ± 0.000 | – | 1402 | – | – | 4.7M | 3 |
| Caminito (nuestro): decoder | 0.242 ± 0.003 | 0.218 ± 0.003 | 0.846 ± 0.002 | 0.574 ± 0.008 | 0.607 ± 0.010 | 0.495 ± 0.007 | 0.745 ± 0.004 | 0.096 ± 0.015 | 0.517 ± 0.018 | 13.4 | 55.2 | 6.13 | 4.9M | 3 |
| Caminito, 2 subpasos por cabeza | 0.220 ± 0.001▼ | 0.195 ± 0.001▼ | 0.865 ± 0.000▼ | 0.598 ± 0.006▼ | 0.617 ± 0.008 | 0.502 ± 0.006▼ | 0.754 ± 0.001▼ | 0.073 ± 0.013 | 0.517 ± 0.016 | 21.4 | 105 | 11.8 | 4.9M | 3 |
| Caminito, 4 subpasos por cabeza | 0.212 ± 0.001▼ | 0.187 ± 0.001▼ | 0.870 ± 0.000▼ | 0.608 ± 0.006▼ | 0.624 ± 0.010 | 0.505 ± 0.005▼ | 0.757 ± 0.001▼ | 0.061 ± 0.013 | 0.515 ± 0.013 | 37.3 | 204 | 23.2 | 4.9M | 3 |
| Caminito, 8 subpasos por cabeza | **0.209 ± 0.001**▼ | **0.183 ± 0.001**▼ | 0.871 ± 0.000▼ | **0.613 ± 0.005**▼ | **0.627 ± 0.010** | 0.506 ± 0.004▼ | 0.758 ± 0.000▼ | 0.054 ± 0.012 | 0.514 ± 0.012 | 69.1 | 403 | 46.4 | 4.9M | 3 |
| Caminito, entrenamiento local | 0.246 ± 0.002▲ | 0.222 ± 0.002▲ | 0.842 ± 0.003▲ | 0.573 ± 0.001 | 0.604 ± 0.008▲ | 0.496 ± 0.002▼ | 0.738 ± 0.002▲ | 0.106 ± 0.001 | 0.507 ± 0.003 | 13.4 | 55.2 | 6.12 | 4.9M | 3 |

**Ablaciones del caminito (LIDC-IDRI)**

| Variante | GED 16 ↓ | GED 100 ↓ | HM-IoU rect. ↑ | Dice ↑ | NCC ↑ | GMACs (100) | Semillas |
|---|---|---|---|---|---|---|---|
| Caminito (nuestro): decoder | 0.242 ± 0.003 | 0.218 ± 0.003 | 0.846 ± 0.002 | 0.607 ± 0.010 | 0.745 ± 0.004 | 55.2 | 3 |
| Caminito: cabezas de 16 canales | 0.242 ± 0.007 | 0.216 ± 0.006 | 0.844 ± 0.004 | 0.596 ± 0.024 | 0.747 ± 0.006 | 25.3 | 3 |
| Caminito, entrenamiento local | 0.246 ± 0.002 | 0.222 ± 0.002 | 0.842 ± 0.003 | 0.604 ± 0.008 | 0.738 ± 0.002 | 55.2 | 3 |

**Costo de entrenamiento e inferencia (LIDC-IDRI)**

Medido de forma aislada (un solo proceso en la GPU) en NVIDIA RTX PRO 6000 Blackwell Server Edition, precisión bfloat16. Entrenamiento = iteraciones ÷ it/s (sin validaciones).

| Método | GMACs 1a muestra | GMACs por muestra extra | ms/imagen (16) | ms/imagen (100) | Entrenamiento (min) | it/s | Memoria pico entren. (MB) | Activaciones (MB) |
|---|---|---|---|---|---|---|---|---|
| U-Net determinista | 5.47 | 0.00 | 0.30 | 0.30 | 17.6 | 37.9 | 5071 | 3548 |
| Prob. U-Net | 8.17 | 0.05 | 0.73 | 2.16 | 34.9 | 19.1 | 8182 | 6542 |
| SSN (rango 10) | 5.53 | 0.00 | 0.34 | 0.40 | 21.1 | 31.5 | 5769 | 4246 |
| Flow-SSN (T=50) | 43.8 | 38.3 | 150 | 933 | 31.3 | 21.3 | 6631 | 5105 |
| FM estándar (U-Net iterada, T=8) | 43.8 | 43.8 | 49.8 | 308 | 17.7 | 37.7 | 5087 | 3564 |
| Caminito (nuestro): decoder | 5.96 | 0.50 | 1.23 | 6.13 | 20.4 | 32.7 | 5341 | 3814 |
| Caminito, entrenamiento local | 5.96 | 0.50 | 1.23 | 6.12 | 20.3 | 32.8 | 3223 | 1696 |
| Caminito: cabezas de 16 canales | 5.66 | 0.20 | 0.88 | 3.95 | 19.8 | 33.6 | 5061 | 3554 |

## LIDC-IDRI (recortes HPU)

| Método | GED 16 ↓ | GED 100 ↓ | HM-IoU rect. ↑ | HM-IoU repl. ↑ | Dice ↑ | Dice esp. ↑ | NCC ↑ | ECE ↓ | Diversidad | GMACs (16) | GMACs (100) | ms (100) | Parámetros | Semillas |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| U-Net determinista | 0.665 ± 0.003▲ | 0.665 ± 0.003▲ | 0.715 ± 0.001▲ | 0.471 ± 0.001▲ | **0.589 ± 0.006** | **0.524 ± 0.002**▼ | 0.713 ± 0.006▼ | **0.002 ± 0.000** | 0.000 ± 0.000 | 5.47 | 5.47 | 0.30 | 4.7M | 3 |
| Prob. U-Net | 0.324 ± 0.048▲ | 0.290 ± 0.047▲ | 0.829 ± 0.003▼ | 0.488 ± 0.054▲ | 0.452 ± 0.141▲ | 0.370 ± 0.039▲ | 0.531 ± 0.086▲ | 0.027 ± 0.001 | 0.673 ± 0.034 | 8.98 | 13.5 | 2.16 | 11.8M | 3 |
| SSN (rango 10) | 0.301 ± 0.009 | 0.267 ± 0.007 | **0.855 ± 0.005**▼ | 0.509 ± 0.008▲ | 0.396 ± 0.003▲ | 0.422 ± 0.006▲ | 0.679 ± 0.010▲ | 0.031 ± 0.000 | 0.619 ± 0.005 | 5.53 | 5.56 | 0.40 | 4.7M | 3 |
| Flow-SSN (T=10) | 0.273 ± 0.011▼ | 0.243 ± 0.011▼ | 0.828 ± 0.003▼ | 0.536 ± 0.011▼ | 0.549 ± 0.018▲ | 0.462 ± 0.008▲ | 0.698 ± 0.004▼ | 0.080 ± 0.004 | 0.560 ± 0.008 | 128 | 771 | 187 | 4.9M | 3 |
| Flow-SSN (T=50) | 0.258 ± 0.009▼ | 0.228 ± 0.010▼ | 0.834 ± 0.002▼ | 0.550 ± 0.009▼ | 0.555 ± 0.018▲ | 0.462 ± 0.007▲ | 0.703 ± 0.005▼ | 0.051 ± 0.003 | 0.572 ± 0.006 | 618 | 3836 | 932 | 4.9M | 3 |
| FM estándar, T=1 | 0.526 ± 0.010▲ | – | – | 0.470 ± 0.010▲ | 0.544 ± 0.015▲ | 0.490 ± 0.011▼ | 0.324 ± 0.017▲ | 0.293 ± 0.003 | – | 87.6 | – | – | 4.7M | 3 |
| FM estándar, T=2 | 0.401 ± 0.013▲ | – | – | 0.449 ± 0.013▲ | 0.504 ± 0.016▲ | 0.441 ± 0.011▲ | 0.585 ± 0.002▲ | 0.213 ± 0.006 | – | 175 | – | – | 4.7M | 3 |
| FM estándar, T=4 | 0.321 ± 0.012▲ | – | – | 0.497 ± 0.015▲ | 0.516 ± 0.020▲ | 0.450 ± 0.011▲ | 0.641 ± 0.001▲ | 0.162 ± 0.005 | – | 350 | – | – | 4.7M | 3 |
| FM estándar (U-Net iterada, T=8) | 0.284 ± 0.008▼ | 0.254 ± 0.009▼ | 0.818 ± 0.001▼ | 0.524 ± 0.012 | 0.536 ± 0.021▲ | 0.453 ± 0.009▲ | 0.696 ± 0.003▼ | 0.083 ± 0.004 | 0.572 ± 0.010 | 701 | 4381 | 308 | 4.7M | 3 |
| FM estándar, T=16 | 0.269 ± 0.007▼ | – | – | 0.537 ± 0.012▼ | 0.536 ± 0.025▲ | 0.453 ± 0.009▲ | 0.663 ± 0.002▲ | 0.091 ± 0.004 | – | 1402 | – | – | 4.7M | 3 |
| Caminito (nuestro): decoder | 0.297 ± 0.003 | 0.270 ± 0.002 | 0.791 ± 0.003 | 0.521 ± 0.004 | 0.573 ± 0.010 | 0.467 ± 0.002 | 0.693 ± 0.003 | 0.128 ± 0.010 | 0.532 ± 0.005 | 13.4 | 55.2 | 6.13 | 4.9M | 3 |
| Caminito, 2 subpasos por cabeza | 0.267 ± 0.001▼ | 0.239 ± 0.001▼ | 0.826 ± 0.002▼ | 0.547 ± 0.001▼ | 0.576 ± 0.005 | 0.475 ± 0.000▼ | 0.709 ± 0.003▼ | 0.097 ± 0.008 | 0.544 ± 0.002 | 21.4 | 105 | 11.8 | 4.9M | 3 |
| Caminito, 4 subpasos por cabeza | 0.255 ± 0.001▼ | 0.226 ± 0.000▼ | 0.835 ± 0.001▼ | 0.560 ± 0.001▼ | 0.580 ± 0.002▼ | 0.478 ± 0.001▼ | 0.715 ± 0.003▼ | 0.080 ± 0.006 | 0.547 ± 0.002 | 37.3 | 204 | 23.2 | 4.9M | 3 |
| Caminito, 8 subpasos por cabeza | **0.250 ± 0.001**▼ | **0.220 ± 0.001**▼ | 0.838 ± 0.001▼ | **0.565 ± 0.001**▼ | 0.589 ± 0.004 | 0.477 ± 0.001▼ | **0.717 ± 0.004**▼ | 0.070 ± 0.006 | 0.548 ± 0.002 | 69.1 | 403 | 45.8 | 4.9M | 3 |
| Caminito, entrenamiento local | 0.299 ± 0.005▲ | 0.271 ± 0.003▲ | 0.789 ± 0.003▲ | 0.517 ± 0.007▲ | 0.570 ± 0.005▲ | 0.462 ± 0.005▲ | 0.690 ± 0.003▲ | 0.131 ± 0.001 | 0.539 ± 0.003 | 13.4 | 55.2 | 6.13 | 4.9M | 3 |

**Ablaciones del caminito (LIDC-IDRI (recortes HPU))**

| Variante | GED 16 ↓ | GED 100 ↓ | HM-IoU rect. ↑ | Dice ↑ | NCC ↑ | GMACs (100) | Semillas |
|---|---|---|---|---|---|---|---|
| Caminito (nuestro): decoder | 0.297 ± 0.003 | 0.270 ± 0.002 | 0.791 ± 0.003 | 0.573 ± 0.010 | 0.693 ± 0.003 | 55.2 | 3 |
| Caminito: una cabeza por bloque | 0.279 | 0.249 | 0.823 | 0.560 | 0.711 | 105 | 1 |
| Caminito: encoder tardío + decoder | 0.306 | 0.275 | 0.803 | 0.558 | 0.677 | 59.9 | 1 |
| Caminito: uniones skip+decoder | 0.310 | 0.283 | 0.781 | 0.544 | 0.701 | 81.6 | 1 |
| Caminito: encoder + decoder | 0.323 | 0.290 | 0.781 | 0.566 | 0.596 | 103 | 1 |
| Caminito: solo encoder | 0.398 | 0.368 | 0.699 | 0.529 | 0.453 | 52.3 | 1 |
| Caminito: cabezas de 16 canales | 0.289 | 0.258 | 0.805 | 0.552 | 0.707 | 25.3 | 1 |
| Caminito: cabezas de 64 canales | 0.305 | 0.276 | 0.793 | 0.562 | 0.691 | 145 | 1 |
| Caminito, entrenamiento local | 0.299 ± 0.005 | 0.271 ± 0.003 | 0.789 ± 0.003 | 0.570 ± 0.005 | 0.690 ± 0.003 | 55.2 | 3 |

**Costo de entrenamiento e inferencia (LIDC-IDRI (recortes HPU))**

Medido de forma aislada (un solo proceso en la GPU) en NVIDIA RTX PRO 6000 Blackwell Server Edition, precisión bfloat16. Entrenamiento = iteraciones ÷ it/s (sin validaciones).

| Método | GMACs 1a muestra | GMACs por muestra extra | ms/imagen (16) | ms/imagen (100) | Entrenamiento (min) | it/s | Memoria pico entren. (MB) | Activaciones (MB) |
|---|---|---|---|---|---|---|---|---|
| U-Net determinista | 5.47 | 0.00 | 0.30 | 0.30 | 17.7 | 37.6 | 4857 | 3548 |
| Prob. U-Net | 8.17 | 0.05 | 0.73 | 2.16 | 35.0 | 19.0 | 7969 | 6542 |
| SSN (rango 10) | 5.53 | 0.00 | 0.34 | 0.40 | 21.3 | 31.3 | 5555 | 4246 |
| Flow-SSN (T=50) | 43.8 | 38.3 | 151 | 932 | 31.5 | 21.2 | 6417 | 5105 |
| FM estándar (U-Net iterada, T=8) | 43.8 | 43.8 | 49.8 | 308 | 17.8 | 37.5 | 4873 | 3564 |
| Caminito (nuestro): decoder | 5.96 | 0.50 | 1.23 | 6.13 | 20.5 | 32.5 | 5127 | 3814 |
| Caminito, entrenamiento local | 5.96 | 0.50 | 1.23 | 6.13 | 20.6 | 32.4 | 3009 | 1696 |
| Caminito: una cabeza por bloque | 6.46 | 0.99 | 2.17 | 11.9 | 23.8 | 28.1 | 5687 | 4371 |
| Caminito: encoder tardío + decoder | 6.01 | 0.54 | 1.29 | 6.52 | 21.0 | 31.8 | 5166 | 3852 |
| Caminito: uniones skip+decoder | 6.23 | 0.76 | 1.48 | 7.64 | 21.1 | 31.6 | 5240 | 3926 |
| Caminito: encoder + decoder | 6.44 | 0.97 | 2.13 | 11.7 | 23.2 | 28.7 | 5669 | 4355 |
| Caminito: solo encoder | 3.14 | 0.50 | 1.08 | 5.98 | 11.7 | 57.1 | 3333 | 2044 |
| Caminito: cabezas de 16 canales | 5.66 | 0.20 | 0.88 | 3.96 | 19.7 | 33.8 | 4865 | 3554 |
| Caminito: cabezas de 64 canales | 6.86 | 1.39 | 2.01 | 11.0 | 22.9 | 29.1 | 5652 | 4335 |

## REFUGE-MultiRater

| Método | GED 16 ↓ | GED 100 ↓ | HM-IoU rect. ↑ | HM-IoU repl. ↑ | Dice ↑ | Dice esp. ↑ | NCC ↑ | ECE ↓ | Diversidad | GMACs (16) | GMACs (100) | ms (100) | Parámetros | Semillas |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| U-Net determinista | 0.292 ± 0.004▲ | 0.292 ± 0.004▲ | 0.847 ± 0.002▼ | 0.669 ± 0.002▲ | **0.903 ± 0.002**▼ | **0.791 ± 0.002**▼ | **0.880 ± 0.003**▼ | **0.003 ± 0.002** | 0.000 ± 0.000 | 5.48 | 5.48 | 0.30 | 4.7M | 3 |
| Prob. U-Net | 0.187 ± 0.017▲ | 0.152 ± 0.015▲ | 0.811 ± 0.029▼ | 0.576 ± 0.028▲ | 0.834 ± 0.004▲ | 0.558 ± 0.029▲ | 0.750 ± 0.005▲ | 0.040 ± 0.006 | 0.608 ± 0.045 | 9.00 | 13.5 | 2.12 | 11.8M | 3 |
| SSN (rango 10) | 0.095 ± 0.003▼ | **0.075 ± 0.001**▼ | **0.860 ± 0.002**▼ | **0.741 ± 0.004**▼ | 0.888 ± 0.004 | 0.720 ± 0.005▲ | 0.867 ± 0.001▼ | 0.040 ± 0.003 | 0.385 ± 0.010 | 5.54 | 5.57 | 0.40 | 4.7M | 3 |
| Flow-SSN (T=10) | 0.103 ± 0.005▼ | 0.085 ± 0.005▼ | 0.849 ± 0.003▼ | 0.723 ± 0.001▼ | 0.891 ± 0.005 | 0.743 ± 0.004▼ | 0.840 ± 0.010▼ | 0.060 ± 0.008 | 0.328 ± 0.013 | 128 | 771 | 187 | 4.9M | 3 |
| Flow-SSN (T=50) | 0.095 ± 0.004▼ | 0.075 ± 0.004▼ | 0.856 ± 0.003▼ | 0.721 ± 0.002▼ | 0.893 ± 0.004 | 0.729 ± 0.004▲ | 0.861 ± 0.006▼ | 0.039 ± 0.007 | 0.369 ± 0.012 | 618 | 3836 | 932 | 4.9M | 3 |
| FM estándar, T=1 | 0.187 ± 0.007▲ | – | – | 0.703 ± 0.003▼ | 0.893 ± 0.007 | 0.781 ± 0.005▼ | 0.561 ± 0.026▲ | 0.163 ± 0.005 | – | 87.8 | – | – | 4.7M | 3 |
| FM estándar, T=2 | 0.147 ± 0.002▲ | – | – | 0.710 ± 0.004▼ | 0.890 ± 0.007 | 0.771 ± 0.006▼ | 0.680 ± 0.009▲ | 0.135 ± 0.003 | – | 176 | – | – | 4.7M | 3 |
| FM estándar, T=4 | 0.118 ± 0.003▲ | – | – | 0.719 ± 0.006▼ | 0.888 ± 0.006 | 0.758 ± 0.005▼ | 0.759 ± 0.005▲ | 0.105 ± 0.005 | – | 351 | – | – | 4.7M | 3 |
| FM estándar (U-Net iterada, T=8) | 0.100 ± 0.002▼ | 0.081 ± 0.003▼ | 0.849 ± 0.003▼ | 0.718 ± 0.006▼ | 0.893 ± 0.004 | 0.740 ± 0.005▲ | 0.848 ± 0.002▼ | 0.055 ± 0.007 | 0.341 ± 0.014 | 702 | 4388 | 308 | 4.7M | 3 |
| FM estándar, T=16 | **0.093 ± 0.003**▼ | – | – | 0.717 ± 0.007▼ | 0.885 ± 0.006▲ | 0.728 ± 0.005▲ | 0.825 ± 0.002▲ | 0.054 ± 0.008 | – | 1404 | – | – | 4.7M | 3 |
| Caminito (nuestro): decoder | 0.108 ± 0.001 | 0.089 ± 0.001 | 0.803 ± 0.003 | 0.692 ± 0.000 | 0.892 ± 0.004 | 0.741 ± 0.004 | 0.834 ± 0.005 | 0.058 ± 0.003 | 0.335 ± 0.010 | 13.4 | 55.2 | 6.14 | 4.9M | 3 |
| Caminito, 2 subpasos por cabeza | 0.103 ± 0.002▼ | 0.082 ± 0.002▼ | 0.824 ± 0.002▼ | 0.698 ± 0.001▼ | 0.892 ± 0.004 | 0.731 ± 0.005▲ | 0.849 ± 0.002▼ | 0.045 ± 0.002 | 0.362 ± 0.007 | 21.4 | 105 | 11.8 | 4.9M | 3 |
| Caminito, 4 subpasos por cabeza | 0.101 ± 0.003▼ | 0.079 ± 0.002▼ | 0.832 ± 0.001▼ | 0.697 ± 0.002▼ | 0.891 ± 0.005 | 0.721 ± 0.004▲ | 0.857 ± 0.001▼ | 0.036 ± 0.003 | 0.384 ± 0.006 | 37.3 | 204 | 23.2 | 4.9M | 3 |
| Caminito, 8 subpasos por cabeza | 0.101 ± 0.003▼ | 0.080 ± 0.003▼ | 0.836 ± 0.001▼ | 0.696 ± 0.002▼ | 0.890 ± 0.005 | 0.713 ± 0.004▲ | 0.859 ± 0.001▼ | 0.031 ± 0.004 | 0.398 ± 0.006 | 69.1 | 403 | 45.8 | 4.9M | 3 |
| Caminito, entrenamiento local | 0.111 ± 0.004▲ | 0.094 ± 0.003▲ | 0.804 ± 0.002▼ | 0.703 ± 0.001▼ | 0.899 ± 0.002▼ | 0.754 ± 0.002▼ | 0.818 ± 0.005▲ | 0.076 ± 0.003 | 0.296 ± 0.007 | 13.4 | 55.2 | 6.14 | 4.9M | 3 |

**Costo de entrenamiento e inferencia (REFUGE-MultiRater)**

Medido de forma aislada (un solo proceso en la GPU) en NVIDIA RTX PRO 6000 Blackwell Server Edition, precisión bfloat16. Entrenamiento = iteraciones ÷ it/s (sin validaciones).

| Método | GMACs 1a muestra | GMACs por muestra extra | ms/imagen (16) | ms/imagen (100) | Entrenamiento (min) | it/s | Memoria pico entren. (MB) | Activaciones (MB) |
|---|---|---|---|---|---|---|---|---|
| U-Net determinista | 5.48 | 0.00 | 0.30 | 0.30 | 6.64 | 37.7 | 3907 | 3556 |
| Prob. U-Net | 8.19 | 0.05 | 0.71 | 2.12 | 12.8 | 19.6 | 7039 | 6553 |
| SSN (rango 10) | 5.54 | 0.00 | 0.35 | 0.40 | 7.98 | 31.3 | 4605 | 4254 |
| Flow-SSN (T=50) | 43.8 | 38.3 | 150 | 932 | 11.5 | 21.8 | 5467 | 5112 |
| FM estándar (U-Net iterada, T=8) | 43.9 | 43.9 | 49.9 | 308 | 6.67 | 37.5 | 3927 | 3576 |
| Caminito (nuestro): decoder | 5.97 | 0.50 | 1.23 | 6.14 | 7.70 | 32.5 | 4177 | 3822 |
| Caminito, entrenamiento local | 5.97 | 0.50 | 1.23 | 6.14 | 7.69 | 32.5 | 2057 | 1702 |

## IMA++ (ISIC)

| Método | GED 16 ↓ | GED 100 ↓ | HM-IoU rect. ↑ | HM-IoU repl. ↑ | Dice ↑ | Dice esp. ↑ | NCC ↑ | ECE ↓ | Diversidad | GMACs (16) | GMACs (100) | ms (100) | Parámetros | Semillas |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| U-Net determinista | 0.303 ± 0.002▲ | 0.303 ± 0.002▲ | 0.840 ± 0.002▲ | **0.770 ± 0.001** | **0.866 ± 0.002**▼ | **0.851 ± 0.001**▼ | **0.510 ± 0.001**▼ | **0.008 ± 0.002** | 0.000 ± 0.000 | 5.48 | 5.48 | 0.30 | 4.7M | 3 |
| Prob. U-Net | 0.485 ± 0.017▲ | 0.444 ± 0.021▲ | 0.882 ± 0.005▼ | 0.390 ± 0.023▲ | 0.713 ± 0.081▲ | 0.430 ± 0.026▲ | 0.216 ± 0.040▲ | 0.151 ± 0.029 | 0.701 ± 0.026 | 9.00 | 13.5 | 2.08 | 11.8M | 3 |
| SSN (rango 10) | 0.202 ± 0.006▲ | 0.181 ± 0.005▲ | **0.897 ± 0.001**▼ | 0.691 ± 0.008▲ | 0.813 ± 0.010▲ | 0.736 ± 0.007▲ | 0.364 ± 0.017▲ | 0.057 ± 0.008 | 0.393 ± 0.013 | 5.54 | 5.57 | 0.40 | 4.7M | 3 |
| Flow-SSN (T=10) | 0.181 ± 0.002 | 0.169 ± 0.003▼ | 0.857 ± 0.004▼ | 0.756 ± 0.002▲ | 0.860 ± 0.001 | 0.819 ± 0.002▲ | 0.482 ± 0.007 | 0.065 ± 0.006 | 0.224 ± 0.002 | 128 | 771 | 187 | 4.9M | 3 |
| Flow-SSN (T=50) | 0.174 ± 0.002▼ | 0.161 ± 0.003▼ | 0.865 ± 0.003▼ | 0.750 ± 0.000▲ | 0.861 ± 0.002 | 0.809 ± 0.001▲ | 0.493 ± 0.006▼ | 0.034 ± 0.008 | 0.256 ± 0.003 | 618 | 3836 | 933 | 4.9M | 3 |
| FM estándar, T=1 | 0.232 ± 0.008▲ | – | – | 0.770 ± 0.004▼ | 0.856 ± 0.003 | 0.836 ± 0.003▼ | 0.333 ± 0.014▲ | 0.146 ± 0.009 | – | 87.8 | – | – | 4.7M | 3 |
| FM estándar, T=2 | 0.200 ± 0.008▲ | – | – | 0.756 ± 0.005▲ | 0.855 ± 0.003 | 0.826 ± 0.004 | 0.418 ± 0.012▲ | 0.114 ± 0.013 | – | 176 | – | – | 4.7M | 3 |
| FM estándar, T=4 | 0.189 ± 0.007 | – | – | 0.754 ± 0.003▲ | 0.856 ± 0.002 | 0.822 ± 0.002▲ | 0.439 ± 0.010▲ | 0.102 ± 0.011 | – | 351 | – | – | 4.7M | 3 |
| FM estándar (U-Net iterada, T=8) | 0.180 ± 0.003 | 0.168 ± 0.004▼ | 0.854 ± 0.004▲ | 0.750 ± 0.002▲ | 0.859 ± 0.002 | 0.816 ± 0.002▲ | 0.484 ± 0.006 | 0.068 ± 0.005 | 0.234 ± 0.006 | 702 | 4388 | 308 | 4.7M | 3 |
| FM estándar, T=16 | 0.175 ± 0.005▼ | – | – | 0.745 ± 0.003▲ | 0.859 ± 0.003 | 0.809 ± 0.002▲ | 0.457 ± 0.007▲ | 0.069 ± 0.007 | – | 1404 | – | – | 4.7M | 3 |
| Caminito (nuestro): decoder | 0.185 ± 0.004 | 0.174 ± 0.004 | 0.856 ± 0.002 | 0.765 ± 0.001 | 0.858 ± 0.005 | 0.828 ± 0.000 | 0.475 ± 0.005 | 0.081 ± 0.003 | 0.195 ± 0.003 | 13.4 | 55.2 | 6.14 | 4.9M | 3 |
| Caminito, 2 subpasos por cabeza | 0.177 ± 0.003▼ | 0.164 ± 0.003▼ | 0.866 ± 0.002▼ | 0.762 ± 0.001▲ | 0.859 ± 0.005▼ | 0.822 ± 0.000▲ | 0.493 ± 0.004▼ | 0.064 ± 0.002 | 0.218 ± 0.002 | 21.4 | 105 | 11.8 | 4.9M | 3 |
| Caminito, 4 subpasos por cabeza | 0.172 ± 0.002▼ | 0.158 ± 0.002▼ | 0.870 ± 0.001▼ | 0.758 ± 0.001▲ | 0.861 ± 0.004▼ | 0.816 ± 0.000▲ | 0.503 ± 0.003▼ | 0.046 ± 0.001 | 0.239 ± 0.003 | 37.3 | 204 | 23.2 | 4.9M | 3 |
| Caminito, 8 subpasos por cabeza | **0.168 ± 0.002**▼ | **0.154 ± 0.002**▼ | 0.872 ± 0.001▼ | 0.757 ± 0.001▲ | 0.861 ± 0.003▼ | 0.814 ± 0.001▲ | 0.507 ± 0.003▼ | 0.036 ± 0.001 | 0.250 ± 0.003 | 69.1 | 403 | 45.8 | 4.9M | 3 |
| Caminito, entrenamiento local | 0.185 ± 0.001 | 0.174 ± 0.002 | 0.856 ± 0.001▲ | 0.765 ± 0.002 | 0.859 ± 0.005 | 0.828 ± 0.002 | 0.476 ± 0.003 | 0.081 ± 0.004 | 0.194 ± 0.006 | 13.4 | 55.2 | 6.14 | 4.9M | 3 |

**Costo de entrenamiento e inferencia (IMA++ (ISIC))**

Medido de forma aislada (un solo proceso en la GPU) en NVIDIA RTX PRO 6000 Blackwell Server Edition, precisión bfloat16. Entrenamiento = iteraciones ÷ it/s (sin validaciones).

| Método | GMACs 1a muestra | GMACs por muestra extra | ms/imagen (16) | ms/imagen (100) | Entrenamiento (min) | it/s | Memoria pico entren. (MB) | Activaciones (MB) |
|---|---|---|---|---|---|---|---|---|
| U-Net determinista | 5.48 | 0.00 | 0.30 | 0.30 | 8.95 | 37.2 | 4074 | 3555 |
| Prob. U-Net | 8.19 | 0.05 | 0.71 | 2.08 | 17.1 | 19.5 | 7206 | 6552 |
| SSN (rango 10) | 5.54 | 0.00 | 0.34 | 0.40 | 10.8 | 31.0 | 4772 | 4253 |
| Flow-SSN (T=50) | 43.8 | 38.3 | 150 | 933 | 15.4 | 21.6 | 5634 | 5111 |
| FM estándar (U-Net iterada, T=8) | 43.9 | 43.9 | 49.9 | 308 | 9.01 | 37.0 | 4094 | 3575 |
| Caminito (nuestro): decoder | 5.97 | 0.50 | 1.23 | 6.14 | 10.4 | 32.2 | 4343 | 3821 |
| Caminito, entrenamiento local | 5.97 | 0.50 | 1.23 | 6.14 | 10.4 | 32.1 | 2223 | 1701 |

### Resultados publicados (referencia, NO re-corridos aquí)

**LIDC-IDRI 128×128** (tabla 1 y tabla 7 de Flow-SSN, ICCV 2025; los valores de otros métodos vienen de sus artículos):

| Método | GED (16) ↓ | GED (≤100) ↓ | HM-IoU ↑ | Dice ↑ | Parámetros |
|---|---|---|---|---|---|
| U-Net | – | 0.676 | 0.463 | 0.519 | 9M |
| Prob. U-Net | 0.287 | 0.252 | 0.500 | 0.390 | 18M |
| PHiSeg | – | 0.225 | 0.595 | 0.486 | 63M |
| SSN | – | 0.225 | 0.555 | 0.436 | 41M |
| cFlow | – | 0.225 | 0.584 | 0.449 | – |
| CIMD (difusión) | 0.234 | – | 0.587 | – | 24M |
| CCDM (difusión categórica, 250 pasos) | 0.212 | 0.183† | 0.623 | – | 9M |
| P²SAM | 0.218 | 0.216 | 0.679 | – | – |
| MoSE | 0.218 | 0.189 | 0.624 | – | 42M |
| JProbUNet | – | 0.206 | 0.647 | 0.511 | – |
| GMM_NF (VAE con mezcla gaussiana + flujo normalizante)† | 0.196 | 0.184 | 0.641 | – | – |
| Flow-SSN continuo (Euler, T=50) | 0.210 | 0.182 | 0.873* | 0.611 | 14M |
| Flow-SSN continuo (Euler, T=250) | 0.207 | 0.181 | 0.873* | 0.611 | 14M |
| NADS (preprint, jun. 2026, sin revisión por pares) | 0.172 | 0.164 | 0.658 | – | 26M activos |

\* El HM-IoU de Flow-SSN empareja 100 muestras con 4 anotadores (rectangular) y por eso es mucho más alto; aquí
se reporta como `HM-IoU (100, rectangular)`. El de los demás replica las anotaciones (`HM-IoU (16, replicado)`).
Los splits publicados varían entre artículos (PHiSeg no fijó semilla); por eso la comparación **justa** es la de
nuestras tablas, donde todos los métodos se entrenan y evalúan igual.

† Según la tabla 1 de NADS (arXiv 2606.21061), que toma esos valores del artículo de GMM_NF y sigue su protocolo;
verifícalos en los artículos originales antes de citarlos. NADS reporta 3 semillas y su "26M" son los parámetros
activos de la subred muestreada (la superred guarda 387M).

**REFUGE-MultiRater 256×256** (Flow-SSN, tabla 2 y fig. 9): Flow-SSN continuo GED 0.112 (16 muestras) y 0.089
(100), HM-IoU 0.751 / 0.832, Dice 0.869; Flow-SSN discreto (IAF) GED 0.116 / 0.089 / 0.081 (16/100/512 muestras),
Dice 0.872. Dice de otros (Zhu et al.): U-Net 0.689, TransUNet 0.808, Prob. U-Net 0.689, MRNet 0.806, SAM 0.826,
MedSAM 0.821, MSA 0.831, SPA 0.854. Su recorte y resolución difieren de los nuestros (aquí 128×128 centrado en el disco).

**IMA++**: es un dataset nuevo (2025) sin resultados publicados de segmentación estocástica: los de este estudio
serían los primeros.

Costo publicado (Flow-SSN, tabla 6, "FLOPS" por muestra): Flow-SSN 51 G (T=50) y 207 G (T=250); CCDM 365 G
(50 pasos) y 1.83 T (250 pasos). Aquí reportamos MACs (1 MAC = 2 FLOPs). Medidos con el código oficial de Flow-SSN
(commit 2ee24fe; detalle en `costo_flowssn.md`), sus 51 G y 207 G coinciden con MACs, no con FLOPs: se comparan
directamente con nuestros GMACs. La unidad de los de CCDM (tomados de su figura 5) no está verificada.

