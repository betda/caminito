# Controles del mecanismo

Cada fila es una configuración evaluada con el mismo entrenamiento y k subpasos por cabeza (4·k pasos de Euler en total). Δ = nuestro (caminito, mismo k) − control en GED(100), por imagen y promediando semillas comunes; IC 95% por bootstrap; p de Wilcoxon con Holm por dataset.

- **Una cabeza compartida sobre d0 (tipo DDP):** la misma cabeza del caminito, pero una sola, leyendo las features finales del decoder en todos los tramos (condicionada en t).
- **4 cabezas por tramo, todas sobre d0:** separa 'tener varias cabezas especializadas' de 'leer profundidades distintas'.
- **Orden inverso:** los mismos 4 sitios del caminito, pero el primer tramo (puro ruido) lee las features más finas y el último las del cuello.
- **Cabezas de 16 canales:** variante más barata del caminito (3 semillas en la v2.4).
- **(v2.5) La cabeza tipo DDP en los recortes HPU e IMA++** es una extensión decidida después de ver LIDC y REFUGE: la lectura la reporta aparte.


## LIDC-IDRI

k elegido en validación para el caminito: **8**.

| Configuración | k | GED 16 ↓ | GED 100 ↓ | HM-IoU rect. ↑ | HM-IoU repl. ↑ | Dice ↑ | ECE ↓ | GMACs (100) | GMACs por muestra extra | ms (100) | Parámetros | Semillas | Δ GED100 vs nuestro (mismo k) | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Caminito (nuestro): decoder | 1 | 0.242 ± 0.003 | 0.218 ± 0.003 | 0.846 ± 0.002 | 0.574 ± 0.008 | 0.607 ± 0.010 | 0.096 ± 0.015 | 55.2 | 0.50 | 6.13 | 4.91M (178k en cabezas) | 3 | – | – |
| Caminito (nuestro): decoder | 2 | 0.220 ± 0.001 | 0.195 ± 0.001 | 0.865 ± 0.000 | 0.598 ± 0.006 | 0.617 ± 0.008 | 0.073 ± 0.013 | 105 | 0.99 | 11.8 | 4.91M (178k en cabezas) | 3 | – | – |
| Caminito (nuestro): decoder | 4 | 0.212 ± 0.001 | 0.187 ± 0.001 | 0.870 ± 0.000 | 0.608 ± 0.006 | 0.624 ± 0.010 | 0.061 ± 0.013 | 204 | 1.99 | 23.2 | 4.91M (178k en cabezas) | 3 | – | – |
| Caminito (nuestro): decoder ← k elegido | 8 | 0.209 ± 0.001 | 0.183 ± 0.001 | 0.871 ± 0.000 | 0.613 ± 0.005 | 0.627 ± 0.010 | 0.054 ± 0.012 | 403 | 3.98 | 46.4 | 4.91M (178k en cabezas) | 3 | – | – |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 1 | 0.236 ± 0.001 | 0.209 ± 0.001 | 0.847 ± 0.001 | 0.553 ± 0.005 | 0.586 ± 0.005 | 0.091 ± 0.008 | 130 | 1.25 | 16.1 | 4.76M (19k en cabezas) | 3 | +0.0089 [+0.0062, +0.0116] | 6.4e-17 |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 2 | 0.217 ± 0.003 | 0.188 ± 0.003 | 0.856 ± 0.004 | 0.569 ± 0.008 | 0.592 ± 0.004 | 0.066 ± 0.006 | 255 | 2.50 | 31.8 | 4.76M (19k en cabezas) | 3 | +0.0065 [+0.0040, +0.0092] | 6.7e-07 |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 4 | 0.210 ± 0.004 | 0.181 ± 0.004 | 0.858 ± 0.004 | 0.577 ± 0.009 | 0.600 ± 0.005 | 0.054 ± 0.005 | 505 | 4.99 | 63.3 | 4.76M (19k en cabezas) | 3 | +0.0063 [+0.0038, +0.0089] | 0.00097 |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 8 | 0.207 ± 0.005 | 0.177 ± 0.004 | 0.860 ± 0.004 | 0.581 ± 0.009 | 0.606 ± 0.005 | 0.047 ± 0.005 | 1004 | 9.98 | 126 | 4.76M (19k en cabezas) | 3 | +0.0059 [+0.0034, +0.0086] | 0.019 |
| Control: 4 cabezas por tramo, todas sobre d0 | 1 | 0.252 ± 0.010 | 0.224 ± 0.010 | 0.834 ± 0.013 | 0.539 ± 0.009 | 0.576 ± 0.008 | 0.095 ± 0.000 | 130 | 1.25 | 16.2 | 4.81M (77k en cabezas) | 3 | -0.0069 [-0.0097, -0.0039] | 0.03 |
| Control: 4 cabezas por tramo, todas sobre d0 | 2 | 0.217 ± 0.006 | 0.190 ± 0.005 | 0.856 ± 0.003 | 0.575 ± 0.009 | 0.593 ± 0.000 | 0.072 ± 0.001 | 255 | 2.50 | 31.9 | 4.81M (77k en cabezas) | 3 | +0.0050 [+0.0027, +0.0073] | 3.3e-07 |
| Control: 4 cabezas por tramo, todas sobre d0 | 4 | 0.206 ± 0.004 | 0.178 ± 0.004 | 0.861 ± 0.002 | 0.590 ± 0.008 | 0.606 ± 0.004 | 0.059 ± 0.002 | 505 | 4.99 | 63.3 | 4.81M (77k en cabezas) | 3 | +0.0085 [+0.0063, +0.0107] | 8.8e-13 |
| Control: 4 cabezas por tramo, todas sobre d0 | 8 | 0.202 ± 0.003 | 0.174 ± 0.003 | 0.863 ± 0.001 | 0.596 ± 0.007 | 0.612 ± 0.008 | 0.052 ± 0.002 | 1004 | 9.98 | 126 | 4.81M (77k en cabezas) | 3 | +0.0093 [+0.0070, +0.0115] | 4.7e-13 |
| Control: mismos sitios en orden inverso (fino→grueso) | 1 | 0.296 ± 0.001 | 0.273 ± 0.001 | 0.768 ± 0.003 | 0.546 ± 0.004 | 0.585 ± 0.009 | 0.124 ± 0.010 | 55.2 | 0.50 | 6.14 | 4.91M (178k en cabezas) | 3 | -0.0555 [-0.0599, -0.0512] | 1.3e-153 |
| Control: mismos sitios en orden inverso (fino→grueso) | 2 | 0.273 ± 0.001 | 0.250 ± 0.000 | 0.782 ± 0.004 | 0.570 ± 0.004 | 0.607 ± 0.007 | 0.103 ± 0.009 | 105 | 0.99 | 11.8 | 4.91M (178k en cabezas) | 3 | -0.0555 [-0.0596, -0.0515] | 9.3e-174 |
| Control: mismos sitios en orden inverso (fino→grueso) | 4 | 0.268 ± 0.001 | 0.245 ± 0.000 | 0.786 ± 0.004 | 0.579 ± 0.005 | 0.620 ± 0.010 | 0.092 ± 0.007 | 204 | 1.99 | 23.2 | 4.91M (178k en cabezas) | 3 | -0.0580 [-0.0621, -0.0540] | 7.3e-182 |
| Control: mismos sitios en orden inverso (fino→grueso) | 8 | 0.268 ± 0.001 | 0.245 ± 0.000 | 0.786 ± 0.005 | 0.583 ± 0.005 | 0.628 ± 0.010 | 0.087 ± 0.007 | 403 | 3.98 | 45.9 | 4.91M (178k en cabezas) | 3 | -0.0620 [-0.0662, -0.0579] | 9.4e-193 |
| Caminito: cabezas de 16 canales | 1 | 0.242 ± 0.007 | 0.216 ± 0.006 | 0.844 ± 0.004 | 0.566 ± 0.016 | 0.596 ± 0.024 | 0.089 ± 0.019 | 25.3 | 0.20 | 3.95 | 4.82M (80k en cabezas) | 3 | +0.0013 [-0.0001, +0.0025] | 1 |
| Caminito: cabezas de 16 canales | 2 | 0.221 ± 0.004 | 0.195 ± 0.002 | 0.863 ± 0.001 | 0.592 ± 0.011 | 0.614 ± 0.015 | 0.071 ± 0.015 | 45.1 | 0.40 | 7.44 | 4.82M (80k en cabezas) | 3 | -0.0002 [-0.0015, +0.0009] | 1 |
| Caminito: cabezas de 16 canales | 4 | 0.213 ± 0.002 | 0.187 ± 0.001 | 0.868 ± 0.001 | 0.604 ± 0.008 | 0.623 ± 0.014 | 0.062 ± 0.013 | 84.8 | 0.79 | 14.4 | 4.82M (80k en cabezas) | 3 | -0.0004 [-0.0017, +0.0007] | 1 |
| Caminito: cabezas de 16 canales | 8 | 0.210 ± 0.001 | 0.184 ± 0.000 | 0.869 ± 0.001 | 0.610 ± 0.007 | 0.627 ± 0.012 | 0.057 ± 0.012 | 164 | 1.59 | 28.4 | 4.82M (80k en cabezas) | 3 | -0.0007 [-0.0020, +0.0005] | 1 |

**A igual cómputo** (el k del control cuyo costo con 100 muestras se parece más al del caminito con k=8):

- vs Control: UNA cabeza compartida sobre d0 (tipo DDP) con k=4 (403 vs 505 GMACs): ΔGED(100) = +0.0029 [+0.0003, +0.0056], p(Holm) = 0.78.
- vs Control: 4 cabezas por tramo, todas sobre d0 con k=4 (403 vs 505 GMACs): ΔGED(100) = +0.0052 [+0.0029, +0.0074], p(Holm) = 1.2e-05.

## LIDC-IDRI (recortes HPU)

k elegido en validación para el caminito: **4**.

| Configuración | k | GED 16 ↓ | GED 100 ↓ | HM-IoU rect. ↑ | HM-IoU repl. ↑ | Dice ↑ | ECE ↓ | GMACs (100) | GMACs por muestra extra | ms (100) | Parámetros | Semillas | Δ GED100 vs nuestro (mismo k) | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Caminito (nuestro): decoder | 1 | 0.297 ± 0.003 | 0.270 ± 0.002 | 0.791 ± 0.003 | 0.521 ± 0.004 | 0.573 ± 0.010 | 0.128 ± 0.010 | 55.2 | 0.50 | 6.13 | 4.91M (178k en cabezas) | 3 | – | – |
| Caminito (nuestro): decoder | 2 | 0.267 ± 0.001 | 0.239 ± 0.001 | 0.826 ± 0.002 | 0.547 ± 0.001 | 0.576 ± 0.005 | 0.097 ± 0.008 | 105 | 0.99 | 11.8 | 4.91M (178k en cabezas) | 3 | – | – |
| Caminito (nuestro): decoder ← k elegido | 4 | 0.255 ± 0.001 | 0.226 ± 0.000 | 0.835 ± 0.001 | 0.560 ± 0.001 | 0.580 ± 0.002 | 0.080 ± 0.006 | 204 | 1.99 | 23.2 | 4.91M (178k en cabezas) | 3 | – | – |
| Caminito (nuestro): decoder | 8 | 0.250 ± 0.001 | 0.220 ± 0.001 | 0.838 ± 0.001 | 0.565 ± 0.001 | 0.589 ± 0.004 | 0.070 ± 0.006 | 403 | 3.98 | 45.8 | 4.91M (178k en cabezas) | 3 | – | – |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 1 | 0.292 ± 0.004 | 0.260 ± 0.004 | 0.800 ± 0.006 | 0.498 ± 0.005 | 0.554 ± 0.008 | 0.118 ± 0.011 | 130 | 1.25 | 16.3 | 4.76M (19k en cabezas) | 3 | +0.0099 [+0.0057, +0.0141] | 8.5e-11 |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 2 | 0.269 ± 0.004 | 0.237 ± 0.004 | 0.814 ± 0.005 | 0.515 ± 0.009 | 0.563 ± 0.001 | 0.090 ± 0.008 | 255 | 2.50 | 32.2 | 4.76M (19k en cabezas) | 3 | +0.0015 [-0.0027, +0.0055] | 0.13 |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 4 | 0.260 ± 0.004 | 0.228 ± 0.004 | 0.819 ± 0.004 | 0.525 ± 0.010 | 0.572 ± 0.003 | 0.075 ± 0.007 | 505 | 4.99 | 63.8 | 4.76M (19k en cabezas) | 3 | -0.0015 [-0.0057, +0.0025] | 0.78 |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 8 | 0.255 ± 0.004 | 0.223 ± 0.003 | 0.821 ± 0.004 | 0.530 ± 0.011 | 0.579 ± 0.004 | 0.068 ± 0.006 | 1004 | 9.98 | 127 | 4.76M (19k en cabezas) | 3 | -0.0029 [-0.0066, +0.0007] | 0.55 |
| Caminito: cabezas de 16 canales | 1 | 0.289 | 0.258 | 0.805 | 0.515 | 0.552 | 0.096 | 25.3 | 0.20 | 3.96 | 4.82M (80k en cabezas) | 1 | +0.0124 [+0.0082, +0.0162] | 1.5e-12 |
| Caminito: cabezas de 16 canales | 2 | 0.265 | 0.235 | 0.827 | 0.540 | 0.564 | 0.078 | 45.1 | 0.40 | 7.45 | 4.82M (80k en cabezas) | 1 | +0.0041 [+0.0003, +0.0077] | 0.021 |
| Caminito: cabezas de 16 canales | 4 | 0.255 | 0.224 | 0.834 | 0.553 | 0.578 | 0.069 | 84.8 | 0.79 | 14.4 | 4.82M (80k en cabezas) | 1 | +0.0021 [-0.0015, +0.0057] | 0.55 |

**A igual cómputo** (el k del control cuyo costo con 100 muestras se parece más al del caminito con k=4):

- vs Control: UNA cabeza compartida sobre d0 (tipo DDP) con k=2 (204 vs 255 GMACs): ΔGED(100) = -0.0113 [-0.0155, -0.0072], p(Holm) = 1.7e-07.

## REFUGE-MultiRater

k elegido en validación para el caminito: **2**.

| Configuración | k | GED 16 ↓ | GED 100 ↓ | HM-IoU rect. ↑ | HM-IoU repl. ↑ | Dice ↑ | ECE ↓ | GMACs (100) | GMACs por muestra extra | ms (100) | Parámetros | Semillas | Δ GED100 vs nuestro (mismo k) | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Caminito (nuestro): decoder | 1 | 0.108 ± 0.001 | 0.089 ± 0.001 | 0.803 ± 0.003 | 0.692 ± 0.000 | 0.892 ± 0.004 | 0.058 ± 0.003 | 55.2 | 0.50 | 6.14 | 4.92M (178k en cabezas) | 3 | – | – |
| Caminito (nuestro): decoder ← k elegido | 2 | 0.103 ± 0.002 | 0.082 ± 0.002 | 0.824 ± 0.002 | 0.698 ± 0.001 | 0.892 ± 0.004 | 0.045 ± 0.002 | 105 | 0.99 | 11.8 | 4.92M (178k en cabezas) | 3 | – | – |
| Caminito (nuestro): decoder | 4 | 0.101 ± 0.003 | 0.079 ± 0.002 | 0.832 ± 0.001 | 0.697 ± 0.002 | 0.891 ± 0.005 | 0.036 ± 0.003 | 204 | 1.99 | 23.2 | 4.92M (178k en cabezas) | 3 | – | – |
| Caminito (nuestro): decoder | 8 | 0.101 ± 0.003 | 0.080 ± 0.003 | 0.836 ± 0.001 | 0.696 ± 0.002 | 0.890 ± 0.005 | 0.031 ± 0.004 | 403 | 3.98 | 45.8 | 4.92M (178k en cabezas) | 3 | – | – |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 1 | 0.108 ± 0.001 | 0.092 ± 0.002 | 0.732 ± 0.042 | 0.669 ± 0.034 | 0.902 ± 0.001 | 0.073 ± 0.012 | 130 | 1.25 | 16.1 | 4.76M (19k en cabezas) | 3 | -0.0028 [-0.0054, +0.0001] | 0.00031 |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 2 | 0.102 ± 0.005 | 0.085 ± 0.004 | 0.735 ± 0.045 | 0.666 ± 0.038 | 0.902 ± 0.001 | 0.057 ± 0.009 | 255 | 2.50 | 31.9 | 4.76M (19k en cabezas) | 3 | -0.0022 [-0.0048, +0.0004] | 0.0013 |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 4 | 0.100 ± 0.007 | 0.081 ± 0.006 | 0.736 ± 0.046 | 0.664 ± 0.041 | 0.902 ± 0.002 | 0.048 ± 0.007 | 505 | 4.99 | 63.3 | 4.76M (19k en cabezas) | 3 | -0.0020 [-0.0046, +0.0006] | 0.0015 |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 8 | 0.099 ± 0.008 | 0.080 ± 0.007 | 0.736 ± 0.047 | 0.662 ± 0.042 | 0.902 ± 0.002 | 0.044 ± 0.005 | 1004 | 9.98 | 126 | 4.76M (19k en cabezas) | 3 | -0.0004 [-0.0031, +0.0024] | 0.023 |
| Control: 4 cabezas por tramo, todas sobre d0 | 1 | 0.110 ± 0.000 | 0.095 ± 0.001 | 0.744 ± 0.032 | 0.678 ± 0.024 | 0.901 ± 0.004 | 0.078 ± 0.007 | 130 | 1.25 | 16.1 | 4.81M (77k en cabezas) | 3 | -0.0056 [-0.0085, -0.0026] | 1.5e-07 |
| Control: 4 cabezas por tramo, todas sobre d0 | 2 | 0.102 ± 0.003 | 0.086 ± 0.003 | 0.753 ± 0.033 | 0.680 ± 0.026 | 0.902 ± 0.003 | 0.066 ± 0.005 | 255 | 2.50 | 31.9 | 4.81M (77k en cabezas) | 3 | -0.0037 [-0.0065, -0.0008] | 0.00031 |
| Control: 4 cabezas por tramo, todas sobre d0 | 4 | 0.099 ± 0.005 | 0.082 ± 0.005 | 0.757 ± 0.033 | 0.681 ± 0.028 | 0.902 ± 0.003 | 0.058 ± 0.008 | 505 | 4.99 | 63.3 | 4.81M (77k en cabezas) | 3 | -0.0029 [-0.0057, +0.0000] | 0.0019 |
| Control: 4 cabezas por tramo, todas sobre d0 | 8 | 0.098 ± 0.006 | 0.081 ± 0.006 | 0.758 ± 0.034 | 0.681 ± 0.028 | 0.902 ± 0.003 | 0.054 ± 0.010 | 1004 | 9.98 | 126 | 4.81M (77k en cabezas) | 3 | -0.0009 [-0.0039, +0.0021] | 0.026 |
| Control: mismos sitios en orden inverso (fino→grueso) | 1 | 0.124 ± 0.005 | 0.112 ± 0.006 | 0.815 ± 0.004 | 0.727 ± 0.003 | 0.900 ± 0.001 | 0.109 ± 0.007 | 55.2 | 0.50 | 6.13 | 4.92M (178k en cabezas) | 3 | -0.0227 [-0.0263, -0.0191] | 2.8e-33 |
| Control: mismos sitios en orden inverso (fino→grueso) | 2 | 0.110 ± 0.004 | 0.096 ± 0.005 | 0.831 ± 0.003 | 0.734 ± 0.003 | 0.901 ± 0.002 | 0.089 ± 0.007 | 105 | 0.99 | 11.8 | 4.92M (178k en cabezas) | 3 | -0.0141 [-0.0176, -0.0107] | 3.5e-19 |
| Control: mismos sitios en orden inverso (fino→grueso) | 4 | 0.104 ± 0.003 | 0.089 ± 0.004 | 0.838 ± 0.002 | 0.738 ± 0.002 | 0.901 ± 0.002 | 0.077 ± 0.007 | 204 | 1.99 | 23.1 | 4.92M (178k en cabezas) | 3 | -0.0099 [-0.0135, -0.0063] | 4.1e-11 |
| Control: mismos sitios en orden inverso (fino→grueso) | 8 | 0.101 ± 0.002 | 0.086 ± 0.004 | 0.841 ± 0.002 | 0.739 ± 0.002 | 0.901 ± 0.002 | 0.070 ± 0.008 | 403 | 3.98 | 45.9 | 4.92M (178k en cabezas) | 3 | -0.0064 [-0.0099, -0.0029] | 1.4e-06 |

**A igual cómputo** (el k del control cuyo costo con 100 muestras se parece más al del caminito con k=2):

- vs Control: UNA cabeza compartida sobre d0 (tipo DDP) con k=1 (105 vs 130 GMACs): ΔGED(100) = -0.0098 [-0.0125, -0.0071], p(Holm) = 4e-17.
- vs Control: 4 cabezas por tramo, todas sobre d0 con k=1 (105 vs 130 GMACs): ΔGED(100) = -0.0127 [-0.0156, -0.0096], p(Holm) = 9.7e-20.

## IMA++ (ISIC)

k elegido en validación para el caminito: **8**.

| Configuración | k | GED 16 ↓ | GED 100 ↓ | HM-IoU rect. ↑ | HM-IoU repl. ↑ | Dice ↑ | ECE ↓ | GMACs (100) | GMACs por muestra extra | ms (100) | Parámetros | Semillas | Δ GED100 vs nuestro (mismo k) | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Caminito (nuestro): decoder | 1 | 0.185 ± 0.004 | 0.174 ± 0.004 | 0.856 ± 0.002 | 0.765 ± 0.001 | 0.858 ± 0.005 | 0.081 ± 0.003 | 55.2 | 0.50 | 6.14 | 4.92M (178k en cabezas) | 3 | – | – |
| Caminito (nuestro): decoder | 2 | 0.177 ± 0.003 | 0.164 ± 0.003 | 0.866 ± 0.002 | 0.762 ± 0.001 | 0.859 ± 0.005 | 0.064 ± 0.002 | 105 | 0.99 | 11.8 | 4.92M (178k en cabezas) | 3 | – | – |
| Caminito (nuestro): decoder | 4 | 0.172 ± 0.002 | 0.158 ± 0.002 | 0.870 ± 0.001 | 0.758 ± 0.001 | 0.861 ± 0.004 | 0.046 ± 0.001 | 204 | 1.99 | 23.2 | 4.92M (178k en cabezas) | 3 | – | – |
| Caminito (nuestro): decoder ← k elegido | 8 | 0.168 ± 0.002 | 0.154 ± 0.002 | 0.872 ± 0.001 | 0.757 ± 0.001 | 0.861 ± 0.003 | 0.036 ± 0.001 | 403 | 3.98 | 45.8 | 4.92M (178k en cabezas) | 3 | – | – |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 1 | 0.177 ± 0.004 | 0.165 ± 0.004 | 0.842 ± 0.005 | 0.764 ± 0.004 | 0.862 ± 0.004 | 0.077 ± 0.004 | 130 | 1.25 | 16.2 | 4.76M (19k en cabezas) | 3 | +0.0080 [+0.0047, +0.0113] | 3.4e-08 |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 2 | 0.173 ± 0.004 | 0.160 ± 0.004 | 0.847 ± 0.004 | 0.763 ± 0.004 | 0.863 ± 0.004 | 0.067 ± 0.002 | 255 | 2.50 | 32.0 | 4.76M (19k en cabezas) | 3 | +0.0048 [+0.0016, +0.0079] | 0.0011 |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 4 | 0.168 ± 0.003 | 0.154 ± 0.003 | 0.850 ± 0.003 | 0.762 ± 0.003 | 0.866 ± 0.002 | 0.053 ± 0.002 | 505 | 4.99 | 63.6 | 4.76M (19k en cabezas) | 3 | +0.0039 [+0.0008, +0.0069] | 0.0022 |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 8 | 0.165 ± 0.003 | 0.150 ± 0.002 | 0.852 ± 0.003 | 0.761 ± 0.003 | 0.868 ± 0.001 | 0.042 ± 0.002 | 1004 | 9.98 | 127 | 4.76M (19k en cabezas) | 3 | +0.0039 [+0.0009, +0.0068] | 0.0059 |

**A igual cómputo** (el k del control cuyo costo con 100 muestras se parece más al del caminito con k=8):

- vs Control: UNA cabeza compartida sobre d0 (tipo DDP) con k=4 (403 vs 505 GMACs): ΔGED(100) = +0.0006 [-0.0025, +0.0036], p(Holm) = 0.31.

# Lectura

Regla fijada antes de ver estos resultados: Δ = nuestro − control en GED(100), con el k elegido en validación para el caminito y el MISMO k para el control. *Misma calidad* si todo el IC 95% cae dentro de ±0.005; *mejor/peor* si el IC no cruza 0 y p(Holm) < 0.05; si no, *no concluyente*.


**LIDC-IDRI** (caminito con k=8, elegido en validación):

- **Control: UNA cabeza compartida sobre d0 (tipo DDP)** (k=8): ΔGED(100) = +0.0059 [+0.0034, +0.0086], p(Holm) = 0.019 → ❌ UNA cabeza iterada sobre las features finales es MEJOR: el beneficio viene de iterar una cabeza ligera sobre features ya calculadas, no de la profundidad.
- **Control: 4 cabezas por tramo, todas sobre d0** (k=8): ΔGED(100) = +0.0093 [+0.0070, +0.0115], p(Holm) = 4.7e-13 → ❌ 4 cabezas por tramo todas al final son MEJORES: la profundidad no ayuda en calidad.
- **Control: mismos sitios en orden inverso (fino→grueso)** (k=8): ΔGED(100) = -0.0620 [-0.0662, -0.0579], p(Holm) = 9.4e-193 → ✅ El orden importa: grueso→fino (el nuestro) es MEJOR que fino→grueso.
- **Caminito: cabezas de 16 canales** (k=8): ΔGED(100) = -0.0007 [-0.0020, +0.0005], p(Holm) = 1 → Las cabezas de 16 canales dan la misma calidad con 0.40× del costo por muestra: se pueden reportar como variante ligera.

**LIDC-IDRI (recortes HPU)** (caminito con k=4, elegido en validación):

- **Control: UNA cabeza compartida sobre d0 (tipo DDP)** (k=4): ΔGED(100) = -0.0015 [-0.0057, +0.0025], p(Holm) = 0.78 → ➖ No concluyente frente a una sola cabeza sobre d0 (ni mejor, ni peor, ni equivalente dentro de ±0.005).
- **Caminito: cabezas de 16 canales** (k=4): ΔGED(100) = +0.0021 [-0.0015, +0.0057], p(Holm) = 0.55 → Cabezas de 16 vs 32 canales: no concluyente. ⚠️ solo 1 semilla(s): preliminar.

**REFUGE-MultiRater** (caminito con k=2, elegido en validación):

- **Control: UNA cabeza compartida sobre d0 (tipo DDP)** (k=2): ΔGED(100) = -0.0022 [-0.0048, +0.0004], p(Holm) = 0.0013 → ➖ Misma calidad que UNA cabeza iterada sobre las features finales (tipo DDP). El aporte del caminito sería de costo: sus cabezas cuestan 0.40× lo de esa cabeza por muestra.
- **Control: 4 cabezas por tramo, todas sobre d0** (k=2): ΔGED(100) = -0.0037 [-0.0065, -0.0008], p(Holm) = 0.00031 → ✅ Con el mismo número de cabezas especializadas por tramo, ponerlas a distintas profundidades es MEJOR que ponerlas todas al final: lo que ayuda es la profundidad, no solo tener varias cabezas.
- **Control: mismos sitios en orden inverso (fino→grueso)** (k=2): ΔGED(100) = -0.0141 [-0.0176, -0.0107], p(Holm) = 3.5e-19 → ✅ El orden importa: grueso→fino (el nuestro) es MEJOR que fino→grueso.

**IMA++ (ISIC)** (caminito con k=8, elegido en validación):

- **Control: UNA cabeza compartida sobre d0 (tipo DDP)** (k=8): ΔGED(100) = +0.0039 [+0.0009, +0.0068], p(Holm) = 0.0059 → ❌ UNA cabeza iterada sobre las features finales es MEJOR: el beneficio viene de iterar una cabeza ligera sobre features ya calculadas, no de la profundidad.

**Qué se puede afirmar en el paper** (regla fijada antes; se aplica donde corrieron los controles: LIDC-IDRI, REFUGE-MultiRater; solo lo que se cumple en todos ellos):

- ❌ **Reencuadrar:** al menos en un dataset, poner las cabezas al final es mejor. El aporte defendible es 'tronco una vez + cabezas ligeras iteradas', con su análisis de costo; no afirmar 'tiempo = profundidad' como mecanismo.
  - Mixto entre datasets. Control: UNA cabeza compartida sobre d0 (tipo DDP): LIDC-IDRI → gana el control, REFUGE-MultiRater → misma calidad; Control: 4 cabezas por tramo, todas sobre d0: LIDC-IDRI → gana el control, REFUGE-MultiRater → gana el caminito.
- ✅ **Orden:** grueso→fino es mejor que fino→grueso en todos los datasets con controles (LIDC-IDRI, REFUGE-MultiRater).
  - ⚠️ Este control confunde dos cosas: la última actualización de Euler deja la máscara final igual a la predicción de la última cabeza (s ← x̂1 en el último paso), y en el orden inverso esa cabeza lee el cuello, la resolución más baja. Lo que permite afirmar es que la cabeza que da la salida debe leer features finas, no que el orden grueso→fino sea necesario en sí.

**Extensión (v2.5; decidida después de ver los datasets de arriba, así que se reporta aparte y no cambia la lectura):**

- **Control: UNA cabeza compartida sobre d0 (tipo DDP)** en LIDC-IDRI (recortes HPU), IMA++ (ISIC): ❌ en algún dataset gana una cabeza compartida sobre d0 (tipo DDP) (IMA++ (ISIC) → gana el control, LIDC-IDRI (recortes HPU) → no concluyente): acotar cualquier claim frente a ese control a LIDC-IDRI, REFUGE-MultiRater.
