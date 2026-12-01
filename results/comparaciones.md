# Comparaciones pareadas contra el caminito (`cam_dec`)

Δ = nuestro − otro, promediando semillas comunes por imagen; IC 95% por bootstrap de imágenes; p de Wilcoxon pareado y p corregido por Holm (por dataset y métrica). En GED y Brier, Δ < 0 favorece al nuestro; en el resto, Δ > 0.


## LIDC-IDRI

| Contra | Métrica | Nuestro | Otro | Δ | IC 95% | p | p (Holm) | Semillas | Imágenes |
|---|---|---|---|---|---|---|---|---|---|
| U-Net determinista | GED (100 muestras) | 0.2175 | 0.5956 | -0.3781 | [-0.3896, -0.3665] | 0 | 0 | 3 | 2988 |
| Prob. U-Net | GED (100 muestras) | 0.2175 | 0.2342 | -0.0167 | [-0.0243, -0.0094] | 1.4e-16 | 5.5e-16 | 3 | 2988 |
| SSN (rango 10) | GED (100 muestras) | 0.2175 | 0.2154 | +0.0021 | [-0.0029, +0.0075] | 0.32 | 0.65 | 3 | 2988 |
| Flow-SSN (T=10) | GED (100 muestras) | 0.2175 | 0.1988 | +0.0187 | [+0.0149, +0.0224] | 2.1e-17 | 1.1e-16 | 3 | 2988 |
| Flow-SSN (T=50) | GED (100 muestras) | 0.2175 | 0.1891 | +0.0285 | [+0.0241, +0.0325] | 4.6e-31 | 3.3e-30 | 3 | 2988 |
| FM estándar (U-Net iterada, T=8) | GED (100 muestras) | 0.2175 | 0.2014 | +0.0162 | [+0.0126, +0.0198] | 1.2e-20 | 7.2e-20 | 3 | 2988 |
| Caminito, 2 subpasos por cabeza | GED (100 muestras) | 0.2175 | 0.1949 | +0.0226 | [+0.0211, +0.0243] | 1.8e-165 | 1.8e-164 | 3 | 2988 |
| Caminito, 4 subpasos por cabeza | GED (100 muestras) | 0.2175 | 0.1868 | +0.0307 | [+0.0285, +0.0332] | 2.7e-134 | 2.4e-133 | 3 | 2988 |
| Caminito, 8 subpasos por cabeza | GED (100 muestras) | 0.2175 | 0.1834 | +0.0341 | [+0.0314, +0.0370] | 5.7e-117 | 4.5e-116 | 3 | 2988 |
| Caminito: cabezas de 16 canales | GED (100 muestras) | 0.2175 | 0.2162 | +0.0013 | [-0.0001, +0.0025] | 0.49 | 0.65 | 3 | 2988 |
| Caminito, entrenamiento local | GED (100 muestras) | 0.2175 | 0.2221 | -0.0045 | [-0.0063, -0.0030] | 2.4e-13 | 7.1e-13 | 3 | 2988 |
| U-Net determinista | GED (16 muestras) | 0.2421 | 0.5956 | -0.3535 | [-0.3650, -0.3418] | 0 | 0 | 3 | 2988 |
| Prob. U-Net | GED (16 muestras) | 0.2421 | 0.2698 | -0.0277 | [-0.0360, -0.0195] | 1.5e-25 | 1.3e-24 | 3 | 2988 |
| SSN (rango 10) | GED (16 muestras) | 0.2421 | 0.2468 | -0.0046 | [-0.0105, +0.0018] | 0.0015 | 0.0031 | 3 | 2988 |
| Flow-SSN (T=10) | GED (16 muestras) | 0.2421 | 0.2306 | +0.0115 | [+0.0063, +0.0167] | 0.00011 | 0.00032 | 3 | 2988 |
| Flow-SSN (T=50) | GED (16 muestras) | 0.2421 | 0.2216 | +0.0205 | [+0.0152, +0.0261] | 4.6e-11 | 2.8e-10 | 3 | 2988 |
| FM estándar, T=1 | GED (16 muestras) | 0.2421 | 0.4865 | -0.2443 | [-0.2526, -0.2356] | 0 | 0 | 3 | 2988 |
| FM estándar, T=2 | GED (16 muestras) | 0.2421 | 0.3321 | -0.0900 | [-0.0959, -0.0841] | 4.7e-228 | 6.1e-227 | 3 | 2988 |
| FM estándar, T=4 | GED (16 muestras) | 0.2421 | 0.2599 | -0.0177 | [-0.0225, -0.0127] | 3e-15 | 2.4e-14 | 3 | 2988 |
| FM estándar (U-Net iterada, T=8) | GED (16 muestras) | 0.2421 | 0.2273 | +0.0149 | [+0.0107, +0.0189] | 1.2e-12 | 8.7e-12 | 3 | 2988 |
| FM estándar, T=16 | GED (16 muestras) | 0.2421 | 0.2265 | +0.0157 | [+0.0103, +0.0215] | 1.3e-08 | 5.3e-08 | 3 | 2988 |
| Caminito, 2 subpasos por cabeza | GED (16 muestras) | 0.2421 | 0.2204 | +0.0218 | [+0.0199, +0.0237] | 4.3e-137 | 5.2e-136 | 3 | 2988 |
| Caminito, 4 subpasos por cabeza | GED (16 muestras) | 0.2421 | 0.2122 | +0.0299 | [+0.0274, +0.0326] | 1e-118 | 1.2e-117 | 3 | 2988 |
| Caminito, 8 subpasos por cabeza | GED (16 muestras) | 0.2421 | 0.2088 | +0.0333 | [+0.0305, +0.0365] | 3.2e-104 | 3.2e-103 | 3 | 2988 |
| Caminito: cabezas de 16 canales | GED (16 muestras) | 0.2421 | 0.2421 | +0.0001 | [-0.0015, +0.0015] | 0.077 | 0.077 | 3 | 2988 |
| Caminito, entrenamiento local | GED (16 muestras) | 0.2421 | 0.2462 | -0.0041 | [-0.0059, -0.0024] | 2.8e-10 | 1.4e-09 | 3 | 2988 |
| U-Net determinista | HM-IoU (100, rectangular) | 0.8459 | 0.7710 | +0.0749 | [+0.0667, +0.0831] | 3.3e-37 | 2.3e-36 | 3 | 2988 |
| Prob. U-Net | HM-IoU (100, rectangular) | 0.8459 | 0.8716 | -0.0257 | [-0.0295, -0.0221] | 1.2e-29 | 7.1e-29 | 3 | 2988 |
| SSN (rango 10) | HM-IoU (100, rectangular) | 0.8459 | 0.8911 | -0.0452 | [-0.0488, -0.0419] | 5.5e-292 | 6.1e-291 | 3 | 2988 |
| Flow-SSN (T=10) | HM-IoU (100, rectangular) | 0.8459 | 0.8583 | -0.0124 | [-0.0156, -0.0093] | 0.00059 | 0.0012 | 3 | 2988 |
| Flow-SSN (T=50) | HM-IoU (100, rectangular) | 0.8459 | 0.8620 | -0.0161 | [-0.0195, -0.0128] | 0.16 | 0.16 | 3 | 2988 |
| FM estándar (U-Net iterada, T=8) | HM-IoU (100, rectangular) | 0.8459 | 0.8513 | -0.0054 | [-0.0080, -0.0028] | 3.8e-23 | 1.5e-22 | 3 | 2988 |
| Caminito, 2 subpasos por cabeza | HM-IoU (100, rectangular) | 0.8459 | 0.8650 | -0.0192 | [-0.0216, -0.0170] | 4.7e-123 | 4.7e-122 | 3 | 2988 |
| Caminito, 4 subpasos por cabeza | HM-IoU (100, rectangular) | 0.8459 | 0.8695 | -0.0236 | [-0.0264, -0.0210] | 6.4e-117 | 5.8e-116 | 3 | 2988 |
| Caminito, 8 subpasos por cabeza | HM-IoU (100, rectangular) | 0.8459 | 0.8710 | -0.0251 | [-0.0280, -0.0224] | 9.3e-110 | 7.5e-109 | 3 | 2988 |
| Caminito: cabezas de 16 canales | HM-IoU (100, rectangular) | 0.8459 | 0.8445 | +0.0014 | [+0.0001, +0.0028] | 5.6e-13 | 1.7e-12 | 3 | 2988 |
| Caminito, entrenamiento local | HM-IoU (100, rectangular) | 0.8459 | 0.8417 | +0.0042 | [+0.0027, +0.0057] | 2.7e-24 | 1.3e-23 | 3 | 2988 |
| U-Net determinista | HM-IoU (16, replicado) | 0.5743 | 0.5017 | +0.0726 | [+0.0664, +0.0787] | 6.2e-93 | 6.2e-92 | 3 | 2988 |
| Prob. U-Net | HM-IoU (16, replicado) | 0.5743 | 0.5325 | +0.0418 | [+0.0348, +0.0493] | 2.1e-29 | 1.7e-28 | 3 | 2988 |
| SSN (rango 10) | HM-IoU (16, replicado) | 0.5743 | 0.5664 | +0.0079 | [+0.0022, +0.0132] | 0.025 | 0.1 | 3 | 2988 |
| Flow-SSN (T=10) | HM-IoU (16, replicado) | 0.5743 | 0.5819 | -0.0076 | [-0.0119, -0.0032] | 0.012 | 0.058 | 3 | 2988 |
| Flow-SSN (T=50) | HM-IoU (16, replicado) | 0.5743 | 0.5904 | -0.0161 | [-0.0208, -0.0113] | 2e-07 | 1.2e-06 | 3 | 2988 |
| FM estándar, T=1 | HM-IoU (16, replicado) | 0.5743 | 0.5007 | +0.0736 | [+0.0680, +0.0790] | 2.4e-127 | 3.1e-126 | 3 | 2988 |
| FM estándar, T=2 | HM-IoU (16, replicado) | 0.5743 | 0.5090 | +0.0653 | [+0.0608, +0.0698] | 1.7e-154 | 2.6e-153 | 3 | 2988 |
| FM estándar, T=4 | HM-IoU (16, replicado) | 0.5743 | 0.5540 | +0.0203 | [+0.0163, +0.0242] | 1.5e-23 | 1.1e-22 | 3 | 2988 |
| FM estándar (U-Net iterada, T=8) | HM-IoU (16, replicado) | 0.5743 | 0.5803 | -0.0059 | [-0.0093, -0.0026] | 0.15 | 0.15 | 3 | 2988 |
| FM estándar, T=16 | HM-IoU (16, replicado) | 0.5743 | 0.5825 | -0.0082 | [-0.0130, -0.0038] | 0.036 | 0.11 | 3 | 2988 |
| Caminito, 2 subpasos por cabeza | HM-IoU (16, replicado) | 0.5743 | 0.5980 | -0.0237 | [-0.0254, -0.0219] | 2.1e-126 | 2.5e-125 | 3 | 2988 |
| Caminito, 4 subpasos por cabeza | HM-IoU (16, replicado) | 0.5743 | 0.6084 | -0.0341 | [-0.0366, -0.0317] | 1.8e-129 | 2.6e-128 | 3 | 2988 |
| Caminito, 8 subpasos por cabeza | HM-IoU (16, replicado) | 0.5743 | 0.6135 | -0.0392 | [-0.0420, -0.0364] | 1.8e-124 | 2e-123 | 3 | 2988 |
| Caminito: cabezas de 16 canales | HM-IoU (16, replicado) | 0.5743 | 0.5658 | +0.0085 | [+0.0072, +0.0099] | 1.9e-42 | 1.7e-41 | 3 | 2988 |
| Caminito, entrenamiento local | HM-IoU (16, replicado) | 0.5743 | 0.5733 | +0.0011 | [-0.0004, +0.0025] | 0.04 | 0.11 | 3 | 2988 |
| U-Net determinista | Dice (protocolo Flow-SSN) | 0.6068 | 0.6248 | -0.0180 | [-0.0273, -0.0086] | 6.3e-05 | 0.00038 | 3 | 2988 |
| Prob. U-Net | Dice (protocolo Flow-SSN) | 0.6068 | 0.5002 | +0.1066 | [+0.0927, +0.1208] | 5.5e-63 | 8.2e-62 | 3 | 2988 |
| SSN (rango 10) | Dice (protocolo Flow-SSN) | 0.6068 | 0.4482 | +0.1586 | [+0.1433, +0.1743] | 1.3e-42 | 1.9e-41 | 3 | 2988 |
| Flow-SSN (T=10) | Dice (protocolo Flow-SSN) | 0.6068 | 0.5846 | +0.0222 | [+0.0137, +0.0309] | 1.1e-16 | 9.8e-16 | 3 | 2988 |
| Flow-SSN (T=50) | Dice (protocolo Flow-SSN) | 0.6068 | 0.5873 | +0.0195 | [+0.0108, +0.0282] | 6.8e-17 | 6.8e-16 | 3 | 2988 |
| FM estándar, T=1 | Dice (protocolo Flow-SSN) | 0.6068 | 0.5874 | +0.0194 | [+0.0102, +0.0280] | 6.5e-16 | 5.2e-15 | 3 | 2988 |
| FM estándar, T=2 | Dice (protocolo Flow-SSN) | 0.6068 | 0.5543 | +0.0525 | [+0.0431, +0.0620] | 8.9e-37 | 1.2e-35 | 3 | 2988 |
| FM estándar, T=4 | Dice (protocolo Flow-SSN) | 0.6068 | 0.5657 | +0.0411 | [+0.0310, +0.0513] | 6.6e-29 | 7.9e-28 | 3 | 2988 |
| FM estándar (U-Net iterada, T=8) | Dice (protocolo Flow-SSN) | 0.6068 | 0.5912 | +0.0156 | [+0.0066, +0.0246] | 1.8e-10 | 1.2e-09 | 3 | 2988 |
| FM estándar, T=16 | Dice (protocolo Flow-SSN) | 0.6068 | 0.5835 | +0.0233 | [+0.0118, +0.0345] | 1.8e-25 | 2e-24 | 3 | 2988 |
| Caminito, 2 subpasos por cabeza | Dice (protocolo Flow-SSN) | 0.6068 | 0.6174 | -0.0106 | [-0.0139, -0.0077] | 0.74 | 1 | 3 | 2988 |
| Caminito, 4 subpasos por cabeza | Dice (protocolo Flow-SSN) | 0.6068 | 0.6245 | -0.0177 | [-0.0218, -0.0138] | 0.63 | 1 | 3 | 2988 |
| Caminito, 8 subpasos por cabeza | Dice (protocolo Flow-SSN) | 0.6068 | 0.6274 | -0.0206 | [-0.0249, -0.0164] | 0.64 | 1 | 3 | 2988 |
| Caminito: cabezas de 16 canales | Dice (protocolo Flow-SSN) | 0.6068 | 0.5963 | +0.0105 | [+0.0052, +0.0155] | 0.011 | 0.045 | 3 | 2988 |
| Caminito, entrenamiento local | Dice (protocolo Flow-SSN) | 0.6068 | 0.6039 | +0.0029 | [-0.0024, +0.0084] | 0.0058 | 0.029 | 3 | 2988 |
| U-Net determinista | Dice esperado (muestra vs. anotador) | 0.4948 | 0.5515 | -0.0567 | [-0.0618, -0.0517] | 2.1e-116 | 2.9e-115 | 3 | 2988 |
| Prob. U-Net | Dice esperado (muestra vs. anotador) | 0.4948 | 0.3957 | +0.0991 | [+0.0931, +0.1050] | 2.9e-168 | 4.4e-167 | 3 | 2988 |
| SSN (rango 10) | Dice esperado (muestra vs. anotador) | 0.4948 | 0.4502 | +0.0446 | [+0.0405, +0.0485] | 3.9e-87 | 5.1e-86 | 3 | 2988 |
| Flow-SSN (T=10) | Dice esperado (muestra vs. anotador) | 0.4948 | 0.4857 | +0.0091 | [+0.0060, +0.0122] | 3.7e-08 | 7.4e-08 | 3 | 2988 |
| Flow-SSN (T=50) | Dice esperado (muestra vs. anotador) | 0.4948 | 0.4849 | +0.0098 | [+0.0064, +0.0132] | 2e-08 | 5.9e-08 | 3 | 2988 |
| FM estándar, T=1 | Dice esperado (muestra vs. anotador) | 0.4948 | 0.5156 | -0.0209 | [-0.0257, -0.0161] | 2.8e-22 | 2.2e-21 | 3 | 2988 |
| FM estándar, T=2 | Dice esperado (muestra vs. anotador) | 0.4948 | 0.4797 | +0.0150 | [+0.0115, +0.0186] | 1.7e-13 | 8.5e-13 | 3 | 2988 |
| FM estándar, T=4 | Dice esperado (muestra vs. anotador) | 0.4948 | 0.4817 | +0.0131 | [+0.0100, +0.0162] | 3.4e-16 | 2.4e-15 | 3 | 2988 |
| FM estándar (U-Net iterada, T=8) | Dice esperado (muestra vs. anotador) | 0.4948 | 0.4856 | +0.0092 | [+0.0066, +0.0117] | 4.2e-14 | 2.5e-13 | 3 | 2988 |
| FM estándar, T=16 | Dice esperado (muestra vs. anotador) | 0.4948 | 0.4813 | +0.0135 | [+0.0099, +0.0170] | 2.3e-13 | 9.3e-13 | 3 | 2988 |
| Caminito, 2 subpasos por cabeza | Dice esperado (muestra vs. anotador) | 0.4948 | 0.5023 | -0.0075 | [-0.0086, -0.0064] | 3.7e-34 | 3.3e-33 | 3 | 2988 |
| Caminito, 4 subpasos por cabeza | Dice esperado (muestra vs. anotador) | 0.4948 | 0.5050 | -0.0103 | [-0.0118, -0.0087] | 5.2e-39 | 5.7e-38 | 3 | 2988 |
| Caminito, 8 subpasos por cabeza | Dice esperado (muestra vs. anotador) | 0.4948 | 0.5062 | -0.0114 | [-0.0133, -0.0096] | 9e-37 | 9e-36 | 3 | 2988 |
| Caminito: cabezas de 16 canales | Dice esperado (muestra vs. anotador) | 0.4948 | 0.4859 | +0.0089 | [+0.0079, +0.0099] | 7.8e-77 | 9.4e-76 | 3 | 2988 |
| Caminito, entrenamiento local | Dice esperado (muestra vs. anotador) | 0.4948 | 0.4964 | -0.0016 | [-0.0028, -0.0004] | 0.00089 | 0.00089 | 3 | 2988 |
| U-Net determinista | NCC incertidumbre vs. desacuerdo | 0.7450 | 0.7670 | -0.0221 | [-0.0251, -0.0189] | 1.3e-52 | 9.4e-52 | 3 | 2988 |
| Prob. U-Net | NCC incertidumbre vs. desacuerdo | 0.7450 | 0.5855 | +0.1595 | [+0.1535, +0.1654] | 0 | 0 | 3 | 2988 |
| SSN (rango 10) | NCC incertidumbre vs. desacuerdo | 0.7450 | 0.7303 | +0.0147 | [+0.0094, +0.0197] | 8.7e-10 | 4.4e-09 | 3 | 2988 |
| Flow-SSN (T=10) | NCC incertidumbre vs. desacuerdo | 0.7450 | 0.7389 | +0.0061 | [+0.0027, +0.0093] | 0.052 | 0.16 | 3 | 2988 |
| Flow-SSN (T=50) | NCC incertidumbre vs. desacuerdo | 0.7450 | 0.7424 | +0.0026 | [-0.0009, +0.0060] | 0.98 | 1 | 3 | 2988 |
| FM estándar, T=1 | NCC incertidumbre vs. desacuerdo | 0.7450 | 0.3273 | +0.4177 | [+0.4100, +0.4251] | 0 | 0 | 3 | 2988 |
| FM estándar, T=2 | NCC incertidumbre vs. desacuerdo | 0.7450 | 0.6266 | +0.1184 | [+0.1133, +0.1236] | 0 | 0 | 3 | 2988 |
| FM estándar, T=4 | NCC incertidumbre vs. desacuerdo | 0.7450 | 0.6879 | +0.0571 | [+0.0528, +0.0613] | 8.4e-170 | 1e-168 | 3 | 2988 |
| FM estándar (U-Net iterada, T=8) | NCC incertidumbre vs. desacuerdo | 0.7450 | 0.7429 | +0.0021 | [-0.0013, +0.0053] | 0.63 | 1 | 3 | 2988 |
| FM estándar, T=16 | NCC incertidumbre vs. desacuerdo | 0.7450 | 0.7019 | +0.0430 | [+0.0384, +0.0473] | 5.8e-87 | 5.2e-86 | 3 | 2988 |
| Caminito, 2 subpasos por cabeza | NCC incertidumbre vs. desacuerdo | 0.7450 | 0.7544 | -0.0095 | [-0.0103, -0.0087] | 4.9e-125 | 5.4e-124 | 3 | 2988 |
| Caminito, 4 subpasos por cabeza | NCC incertidumbre vs. desacuerdo | 0.7450 | 0.7574 | -0.0125 | [-0.0136, -0.0113] | 6.7e-99 | 6.7e-98 | 3 | 2988 |
| Caminito, 8 subpasos por cabeza | NCC incertidumbre vs. desacuerdo | 0.7450 | 0.7585 | -0.0135 | [-0.0149, -0.0122] | 6.1e-84 | 4.9e-83 | 3 | 2988 |
| Caminito: cabezas de 16 canales | NCC incertidumbre vs. desacuerdo | 0.7450 | 0.7465 | -0.0015 | [-0.0028, -0.0003] | 0.001 | 0.0041 | 3 | 2988 |
| Caminito, entrenamiento local | NCC incertidumbre vs. desacuerdo | 0.7450 | 0.7383 | +0.0067 | [+0.0052, +0.0083] | 7.7e-19 | 4.6e-18 | 3 | 2988 |
| U-Net determinista | Brier vs. etiqueta suave | 0.0008 | 0.0007 | +0.0001 | [+0.0001, +0.0001] | 1.7e-36 | 1.2e-35 | 3 | 2988 |
| Prob. U-Net | Brier vs. etiqueta suave | 0.0008 | 0.0018 | -0.0010 | [-0.0010, -0.0009] | 7.5e-269 | 1.1e-267 | 3 | 2988 |
| SSN (rango 10) | Brier vs. etiqueta suave | 0.0008 | 0.0008 | +0.0000 | [+0.0000, +0.0001] | 2e-12 | 1e-11 | 3 | 2988 |
| Flow-SSN (T=10) | Brier vs. etiqueta suave | 0.0008 | 0.0008 | +0.0000 | [+0.0000, +0.0000] | 0.23 | 0.69 | 3 | 2988 |
| Flow-SSN (T=50) | Brier vs. etiqueta suave | 0.0008 | 0.0008 | +0.0001 | [+0.0000, +0.0001] | 0.23 | 0.69 | 3 | 2988 |
| FM estándar, T=1 | Brier vs. etiqueta suave | 0.0008 | 0.0014 | -0.0006 | [-0.0006, -0.0005] | 0 | 0 | 3 | 2988 |
| FM estándar, T=2 | Brier vs. etiqueta suave | 0.0008 | 0.0011 | -0.0003 | [-0.0003, -0.0002] | 1.8e-218 | 2.4e-217 | 3 | 2988 |
| FM estándar, T=4 | Brier vs. etiqueta suave | 0.0008 | 0.0010 | -0.0002 | [-0.0002, -0.0001] | 1.1e-86 | 9.5e-86 | 3 | 2988 |
| FM estándar (U-Net iterada, T=8) | Brier vs. etiqueta suave | 0.0008 | 0.0008 | -0.0000 | [-0.0000, +0.0000] | 0.94 | 0.94 | 3 | 2988 |
| FM estándar, T=16 | Brier vs. etiqueta suave | 0.0008 | 0.0009 | -0.0001 | [-0.0001, -0.0000] | 2.6e-37 | 2.1e-36 | 3 | 2988 |
| Caminito, 2 subpasos por cabeza | Brier vs. etiqueta suave | 0.0008 | 0.0008 | +0.0001 | [+0.0000, +0.0001] | 5.5e-142 | 6.7e-141 | 3 | 2988 |
| Caminito, 4 subpasos por cabeza | Brier vs. etiqueta suave | 0.0008 | 0.0007 | +0.0001 | [+0.0001, +0.0001] | 1.2e-121 | 1.3e-120 | 3 | 2988 |
| Caminito, 8 subpasos por cabeza | Brier vs. etiqueta suave | 0.0008 | 0.0007 | +0.0001 | [+0.0001, +0.0001] | 4.8e-108 | 4.8e-107 | 3 | 2988 |
| Caminito: cabezas de 16 canales | Brier vs. etiqueta suave | 0.0008 | 0.0008 | +0.0000 | [-0.0000, +0.0000] | 0.017 | 0.069 | 3 | 2988 |
| Caminito, entrenamiento local | Brier vs. etiqueta suave | 0.0008 | 0.0009 | -0.0000 | [-0.0000, -0.0000] | 6.8e-16 | 4.1e-15 | 3 | 2988 |
| U-Net determinista | Dice suave (mapa de probabilidad) | 0.4449 | 0.4431 | +0.0018 | [-0.0001, +0.0038] | 0.0041 | 0.012 | 3 | 2988 |
| Prob. U-Net | Dice suave (mapa de probabilidad) | 0.4449 | 0.1983 | +0.2465 | [+0.2406, +0.2529] | 0 | 0 | 3 | 2988 |
| SSN (rango 10) | Dice suave (mapa de probabilidad) | 0.4449 | 0.4491 | -0.0042 | [-0.0071, -0.0012] | 0.72 | 0.72 | 3 | 2988 |
| Flow-SSN (T=10) | Dice suave (mapa de probabilidad) | 0.4449 | 0.4344 | +0.0105 | [+0.0086, +0.0123] | 5.7e-41 | 4e-40 | 3 | 2988 |
| Flow-SSN (T=50) | Dice suave (mapa de probabilidad) | 0.4449 | 0.4301 | +0.0148 | [+0.0129, +0.0167] | 2.5e-67 | 2.2e-66 | 3 | 2988 |
| FM estándar, T=1 | Dice suave (mapa de probabilidad) | 0.4449 | 0.3965 | +0.0484 | [+0.0436, +0.0528] | 1.3e-51 | 1.1e-50 | 3 | 2988 |
| FM estándar, T=2 | Dice suave (mapa de probabilidad) | 0.4449 | 0.4404 | +0.0044 | [+0.0015, +0.0072] | 0.067 | 0.13 | 3 | 2988 |
| FM estándar, T=4 | Dice suave (mapa de probabilidad) | 0.4449 | 0.4346 | +0.0103 | [+0.0078, +0.0126] | 5.9e-14 | 2.9e-13 | 3 | 2988 |
| FM estándar (U-Net iterada, T=8) | Dice suave (mapa de probabilidad) | 0.4449 | 0.4277 | +0.0171 | [+0.0151, +0.0191] | 3.4e-80 | 3.8e-79 | 3 | 2988 |
| FM estándar, T=16 | Dice suave (mapa de probabilidad) | 0.4449 | 0.4192 | +0.0257 | [+0.0231, +0.0281] | 3.8e-97 | 4.5e-96 | 3 | 2988 |
| Caminito, 2 subpasos por cabeza | Dice suave (mapa de probabilidad) | 0.4449 | 0.4416 | +0.0033 | [+0.0029, +0.0036] | 7.4e-72 | 7.4e-71 | 3 | 2988 |
| Caminito, 4 subpasos por cabeza | Dice suave (mapa de probabilidad) | 0.4449 | 0.4389 | +0.0060 | [+0.0054, +0.0065] | 2e-97 | 2.6e-96 | 3 | 2988 |
| Caminito, 8 subpasos por cabeza | Dice suave (mapa de probabilidad) | 0.4449 | 0.4369 | +0.0079 | [+0.0073, +0.0086] | 3.2e-115 | 4.4e-114 | 3 | 2988 |
| Caminito: cabezas de 16 canales | Dice suave (mapa de probabilidad) | 0.4449 | 0.4417 | +0.0032 | [+0.0024, +0.0040] | 1.4e-24 | 8.2e-24 | 3 | 2988 |
| Caminito, entrenamiento local | Dice suave (mapa de probabilidad) | 0.4449 | 0.4416 | +0.0033 | [+0.0024, +0.0042] | 1.3e-08 | 5e-08 | 3 | 2988 |

## LIDC-IDRI (recortes HPU)

| Contra | Métrica | Nuestro | Otro | Δ | IC 95% | p | p (Holm) | Semillas | Imágenes |
|---|---|---|---|---|---|---|---|---|---|
| U-Net determinista | GED (100 muestras) | 0.2702 | 0.6646 | -0.3943 | [-0.4104, -0.3784] | 1.8e-295 | 3.1e-294 | 3 | 1980 |
| Prob. U-Net | GED (100 muestras) | 0.2702 | 0.2900 | -0.0197 | [-0.0304, -0.0086] | 1.2e-11 | 8.1e-11 | 3 | 1980 |
| SSN (rango 10) | GED (100 muestras) | 0.2702 | 0.2666 | +0.0037 | [-0.0034, +0.0109] | 0.44 | 0.44 | 3 | 1980 |
| Flow-SSN (T=10) | GED (100 muestras) | 0.2702 | 0.2434 | +0.0269 | [+0.0217, +0.0320] | 9.1e-29 | 1e-27 | 3 | 1980 |
| Flow-SSN (T=50) | GED (100 muestras) | 0.2702 | 0.2279 | +0.0424 | [+0.0364, +0.0481] | 7.3e-44 | 8.7e-43 | 3 | 1980 |
| FM estándar (U-Net iterada, T=8) | GED (100 muestras) | 0.2702 | 0.2542 | +0.0160 | [+0.0102, +0.0217] | 2.1e-15 | 1.9e-14 | 3 | 1980 |
| Caminito, 2 subpasos por cabeza | GED (100 muestras) | 0.2702 | 0.2389 | +0.0314 | [+0.0290, +0.0338] | 1.8e-150 | 3e-149 | 3 | 1980 |
| Caminito, 4 subpasos por cabeza | GED (100 muestras) | 0.2702 | 0.2261 | +0.0441 | [+0.0406, +0.0478] | 7.7e-121 | 1.2e-119 | 3 | 1980 |
| Caminito, 8 subpasos por cabeza | GED (100 muestras) | 0.2702 | 0.2203 | +0.0499 | [+0.0455, +0.0545] | 2.8e-100 | 3.9e-99 | 3 | 1980 |
| Caminito: una cabeza por bloque | GED (100 muestras) | 0.2704 | 0.2491 | +0.0214 | [+0.0163, +0.0264] | 7.5e-28 | 7.5e-27 | 1 | 1980 |
| Caminito: encoder tardío + decoder | GED (100 muestras) | 0.2704 | 0.2753 | -0.0048 | [-0.0102, +0.0004] | 0.005 | 0.02 | 1 | 1980 |
| Caminito: uniones skip+decoder | GED (100 muestras) | 0.2704 | 0.2828 | -0.0123 | [-0.0171, -0.0076] | 2.4e-06 | 1.4e-05 | 1 | 1980 |
| Caminito: encoder + decoder | GED (100 muestras) | 0.2704 | 0.2903 | -0.0199 | [-0.0312, -0.0088] | 0.00057 | 0.0028 | 1 | 1980 |
| Caminito: solo encoder | GED (100 muestras) | 0.2704 | 0.3683 | -0.0979 | [-0.1104, -0.0852] | 2.5e-60 | 3.2e-59 | 1 | 1980 |
| Caminito: cabezas de 16 canales | GED (100 muestras) | 0.2704 | 0.2580 | +0.0124 | [+0.0082, +0.0162] | 1.9e-13 | 1.5e-12 | 1 | 1980 |
| Caminito: cabezas de 64 canales | GED (100 muestras) | 0.2704 | 0.2765 | -0.0060 | [-0.0105, -0.0016] | 0.0085 | 0.024 | 1 | 1980 |
| Caminito, entrenamiento local | GED (100 muestras) | 0.2702 | 0.2712 | -0.0010 | [-0.0034, +0.0014] | 0.0079 | 0.024 | 3 | 1980 |
| U-Net determinista | GED (16 muestras) | 0.2972 | 0.6646 | -0.3673 | [-0.3834, -0.3518] | 9.6e-282 | 2e-280 | 3 | 1980 |
| Prob. U-Net | GED (16 muestras) | 0.2972 | 0.3240 | -0.0268 | [-0.0383, -0.0153] | 5e-14 | 6e-13 | 3 | 1980 |
| SSN (rango 10) | GED (16 muestras) | 0.2972 | 0.3006 | -0.0034 | [-0.0112, +0.0045] | 0.27 | 0.27 | 3 | 1980 |
| Flow-SSN (T=10) | GED (16 muestras) | 0.2972 | 0.2734 | +0.0238 | [+0.0178, +0.0298] | 8.4e-14 | 9.3e-13 | 3 | 1980 |
| Flow-SSN (T=50) | GED (16 muestras) | 0.2972 | 0.2585 | +0.0387 | [+0.0320, +0.0455] | 4e-24 | 5.5e-23 | 3 | 1980 |
| FM estándar, T=1 | GED (16 muestras) | 0.2972 | 0.5259 | -0.2286 | [-0.2393, -0.2181] | 4e-261 | 7.9e-260 | 3 | 1980 |
| FM estándar, T=2 | GED (16 muestras) | 0.2972 | 0.4012 | -0.1039 | [-0.1121, -0.0958] | 3.8e-159 | 7.3e-158 | 3 | 1980 |
| FM estándar, T=4 | GED (16 muestras) | 0.2972 | 0.3213 | -0.0240 | [-0.0306, -0.0174] | 5.5e-12 | 5.5e-11 | 3 | 1980 |
| FM estándar (U-Net iterada, T=8) | GED (16 muestras) | 0.2972 | 0.2838 | +0.0134 | [+0.0073, +0.0193] | 2.1e-11 | 1.9e-10 | 3 | 1980 |
| FM estándar, T=16 | GED (16 muestras) | 0.2972 | 0.2688 | +0.0284 | [+0.0214, +0.0354] | 5.5e-19 | 7.1e-18 | 3 | 1980 |
| Caminito, 2 subpasos por cabeza | GED (16 muestras) | 0.2972 | 0.2669 | +0.0303 | [+0.0277, +0.0329] | 2.2e-118 | 4e-117 | 3 | 1980 |
| Caminito, 4 subpasos por cabeza | GED (16 muestras) | 0.2972 | 0.2548 | +0.0424 | [+0.0385, +0.0462] | 1.5e-99 | 2.5e-98 | 3 | 1980 |
| Caminito, 8 subpasos por cabeza | GED (16 muestras) | 0.2972 | 0.2497 | +0.0475 | [+0.0417, +0.0532] | 2.7e-62 | 4.3e-61 | 3 | 1980 |
| Caminito: una cabeza por bloque | GED (16 muestras) | 0.2966 | 0.2794 | +0.0172 | [+0.0108, +0.0236] | 2e-09 | 1.6e-08 | 1 | 1980 |
| Caminito: encoder tardío + decoder | GED (16 muestras) | 0.2966 | 0.3062 | -0.0096 | [-0.0166, -0.0027] | 2.6e-05 | 0.00016 | 1 | 1980 |
| Caminito: uniones skip+decoder | GED (16 muestras) | 0.2966 | 0.3105 | -0.0139 | [-0.0205, -0.0073] | 8.8e-05 | 0.00044 | 1 | 1980 |
| Caminito: encoder + decoder | GED (16 muestras) | 0.2966 | 0.3226 | -0.0261 | [-0.0383, -0.0146] | 2.5e-07 | 1.7e-06 | 1 | 1980 |
| Caminito: solo encoder | GED (16 muestras) | 0.2966 | 0.3983 | -0.1017 | [-0.1146, -0.0886] | 3.7e-60 | 5.5e-59 | 1 | 1980 |
| Caminito: cabezas de 16 canales | GED (16 muestras) | 0.2966 | 0.2888 | +0.0078 | [+0.0021, +0.0136] | 0.0065 | 0.018 | 1 | 1980 |
| Caminito: cabezas de 64 canales | GED (16 muestras) | 0.2966 | 0.3048 | -0.0082 | [-0.0144, -0.0019] | 0.0059 | 0.018 | 1 | 1980 |
| Caminito, entrenamiento local | GED (16 muestras) | 0.2972 | 0.2992 | -0.0020 | [-0.0045, +0.0006] | 0.001 | 0.0042 | 3 | 1980 |
| U-Net determinista | HM-IoU (100, rectangular) | 0.7912 | 0.7149 | +0.0764 | [+0.0648, +0.0884] | 9e-18 | 7.2e-17 | 3 | 1980 |
| Prob. U-Net | HM-IoU (100, rectangular) | 0.7912 | 0.8290 | -0.0378 | [-0.0438, -0.0321] | 1.3e-05 | 5.2e-05 | 3 | 1980 |
| SSN (rango 10) | HM-IoU (100, rectangular) | 0.7912 | 0.8545 | -0.0633 | [-0.0691, -0.0577] | 4.2e-162 | 7.1e-161 | 3 | 1980 |
| Flow-SSN (T=10) | HM-IoU (100, rectangular) | 0.7912 | 0.8279 | -0.0367 | [-0.0419, -0.0315] | 1.9e-20 | 1.8e-19 | 3 | 1980 |
| Flow-SSN (T=50) | HM-IoU (100, rectangular) | 0.7912 | 0.8339 | -0.0427 | [-0.0483, -0.0372] | 6.2e-23 | 6.2e-22 | 3 | 1980 |
| FM estándar (U-Net iterada, T=8) | HM-IoU (100, rectangular) | 0.7912 | 0.8180 | -0.0268 | [-0.0318, -0.0219] | 1.6e-07 | 7.8e-07 | 3 | 1980 |
| Caminito, 2 subpasos por cabeza | HM-IoU (100, rectangular) | 0.7912 | 0.8264 | -0.0352 | [-0.0393, -0.0313] | 3.4e-141 | 5.2e-140 | 3 | 1980 |
| Caminito, 4 subpasos por cabeza | HM-IoU (100, rectangular) | 0.7912 | 0.8353 | -0.0441 | [-0.0489, -0.0396] | 2.2e-133 | 3.1e-132 | 3 | 1980 |
| Caminito, 8 subpasos por cabeza | HM-IoU (100, rectangular) | 0.7912 | 0.8380 | -0.0468 | [-0.0521, -0.0419] | 1.4e-86 | 1.8e-85 | 3 | 1980 |
| Caminito: una cabeza por bloque | HM-IoU (100, rectangular) | 0.7909 | 0.8226 | -0.0316 | [-0.0373, -0.0265] | 9.3e-33 | 1e-31 | 1 | 1980 |
| Caminito: encoder tardío + decoder | HM-IoU (100, rectangular) | 0.7909 | 0.8034 | -0.0124 | [-0.0182, -0.0070] | 0.33 | 0.33 | 1 | 1980 |
| Caminito: uniones skip+decoder | HM-IoU (100, rectangular) | 0.7909 | 0.7811 | +0.0098 | [+0.0050, +0.0149] | 0.016 | 0.048 | 1 | 1980 |
| Caminito: encoder + decoder | HM-IoU (100, rectangular) | 0.7909 | 0.7806 | +0.0104 | [+0.0023, +0.0182] | 3.9e-46 | 4.6e-45 | 1 | 1980 |
| Caminito: solo encoder | HM-IoU (100, rectangular) | 0.7909 | 0.6992 | +0.0917 | [+0.0822, +0.1007] | 1.1e-142 | 1.8e-141 | 1 | 1980 |
| Caminito: cabezas de 16 canales | HM-IoU (100, rectangular) | 0.7909 | 0.8051 | -0.0142 | [-0.0191, -0.0096] | 5e-08 | 3e-07 | 1 | 1980 |
| Caminito: cabezas de 64 canales | HM-IoU (100, rectangular) | 0.7909 | 0.7934 | -0.0025 | [-0.0073, +0.0023] | 0.026 | 0.052 | 1 | 1980 |
| Caminito, entrenamiento local | HM-IoU (100, rectangular) | 0.7912 | 0.7892 | +0.0020 | [-0.0001, +0.0041] | 1e-10 | 7.2e-10 | 3 | 1980 |
| U-Net determinista | HM-IoU (16, replicado) | 0.5212 | 0.4711 | +0.0501 | [+0.0427, +0.0578] | 6.2e-36 | 9.3e-35 | 3 | 1980 |
| Prob. U-Net | HM-IoU (16, replicado) | 0.5212 | 0.4885 | +0.0327 | [+0.0231, +0.0426] | 7.5e-12 | 8.3e-11 | 3 | 1980 |
| SSN (rango 10) | HM-IoU (16, replicado) | 0.5212 | 0.5092 | +0.0120 | [+0.0049, +0.0187] | 0.0058 | 0.023 | 3 | 1980 |
| Flow-SSN (T=10) | HM-IoU (16, replicado) | 0.5212 | 0.5365 | -0.0153 | [-0.0203, -0.0103] | 3.7e-07 | 3e-06 | 3 | 1980 |
| Flow-SSN (T=50) | HM-IoU (16, replicado) | 0.5212 | 0.5496 | -0.0284 | [-0.0341, -0.0227] | 4e-16 | 4.8e-15 | 3 | 1980 |
| FM estándar, T=1 | HM-IoU (16, replicado) | 0.5212 | 0.4695 | +0.0517 | [+0.0453, +0.0582] | 3.3e-53 | 5.3e-52 | 3 | 1980 |
| FM estándar, T=2 | HM-IoU (16, replicado) | 0.5212 | 0.4492 | +0.0720 | [+0.0661, +0.0780] | 6.7e-112 | 1.4e-110 | 3 | 1980 |
| FM estándar, T=4 | HM-IoU (16, replicado) | 0.5212 | 0.4971 | +0.0241 | [+0.0195, +0.0288] | 3.4e-27 | 4.7e-26 | 3 | 1980 |
| FM estándar (U-Net iterada, T=8) | HM-IoU (16, replicado) | 0.5212 | 0.5241 | -0.0030 | [-0.0076, +0.0014] | 0.46 | 0.46 | 3 | 1980 |
| FM estándar, T=16 | HM-IoU (16, replicado) | 0.5212 | 0.5369 | -0.0157 | [-0.0212, -0.0103] | 1.3e-05 | 8.8e-05 | 3 | 1980 |
| Caminito, 2 subpasos por cabeza | HM-IoU (16, replicado) | 0.5212 | 0.5471 | -0.0259 | [-0.0281, -0.0237] | 8.1e-82 | 1.5e-80 | 3 | 1980 |
| Caminito, 4 subpasos por cabeza | HM-IoU (16, replicado) | 0.5212 | 0.5598 | -0.0386 | [-0.0419, -0.0354] | 5.4e-85 | 1.1e-83 | 3 | 1980 |
| Caminito, 8 subpasos por cabeza | HM-IoU (16, replicado) | 0.5212 | 0.5649 | -0.0437 | [-0.0486, -0.0389] | 2e-53 | 3.4e-52 | 3 | 1980 |
| Caminito: una cabeza por bloque | HM-IoU (16, replicado) | 0.5193 | 0.5285 | -0.0092 | [-0.0146, -0.0039] | 0.00053 | 0.0027 | 1 | 1980 |
| Caminito: encoder tardío + decoder | HM-IoU (16, replicado) | 0.5193 | 0.5114 | +0.0079 | [+0.0029, +0.0130] | 7.8e-05 | 0.00047 | 1 | 1980 |
| Caminito: uniones skip+decoder | HM-IoU (16, replicado) | 0.5193 | 0.5010 | +0.0182 | [+0.0132, +0.0233] | 7.7e-09 | 7.7e-08 | 1 | 1980 |
| Caminito: encoder + decoder | HM-IoU (16, replicado) | 0.5193 | 0.4742 | +0.0451 | [+0.0362, +0.0543] | 4.1e-23 | 5.4e-22 | 1 | 1980 |
| Caminito: solo encoder | HM-IoU (16, replicado) | 0.5193 | 0.4362 | +0.0831 | [+0.0736, +0.0930] | 1.3e-62 | 2.3e-61 | 1 | 1980 |
| Caminito: cabezas de 16 canales | HM-IoU (16, replicado) | 0.5193 | 0.5150 | +0.0043 | [-0.0005, +0.0091] | 0.062 | 0.19 | 1 | 1980 |
| Caminito: cabezas de 64 canales | HM-IoU (16, replicado) | 0.5193 | 0.5196 | -0.0003 | [-0.0057, +0.0046] | 0.21 | 0.43 | 1 | 1980 |
| Caminito, entrenamiento local | HM-IoU (16, replicado) | 0.5212 | 0.5173 | +0.0039 | [+0.0018, +0.0060] | 3.1e-07 | 2.8e-06 | 3 | 1980 |
| U-Net determinista | Dice (protocolo Flow-SSN) | 0.5730 | 0.5895 | -0.0165 | [-0.0268, -0.0056] | 0.27 | 1 | 3 | 1980 |
| Prob. U-Net | Dice (protocolo Flow-SSN) | 0.5730 | 0.4520 | +0.1210 | [+0.1045, +0.1366] | 3.6e-62 | 7.5e-61 | 3 | 1980 |
| SSN (rango 10) | Dice (protocolo Flow-SSN) | 0.5730 | 0.3963 | +0.1767 | [+0.1579, +0.1953] | 5.1e-36 | 1e-34 | 3 | 1980 |
| Flow-SSN (T=10) | Dice (protocolo Flow-SSN) | 0.5730 | 0.5492 | +0.0238 | [+0.0131, +0.0346] | 2.5e-11 | 3.3e-10 | 3 | 1980 |
| Flow-SSN (T=50) | Dice (protocolo Flow-SSN) | 0.5730 | 0.5549 | +0.0181 | [+0.0074, +0.0288] | 4.1e-11 | 4.9e-10 | 3 | 1980 |
| FM estándar, T=1 | Dice (protocolo Flow-SSN) | 0.5730 | 0.5436 | +0.0294 | [+0.0185, +0.0410] | 2.2e-11 | 3e-10 | 3 | 1980 |
| FM estándar, T=2 | Dice (protocolo Flow-SSN) | 0.5730 | 0.5041 | +0.0689 | [+0.0564, +0.0808] | 1e-28 | 1.9e-27 | 3 | 1980 |
| FM estándar, T=4 | Dice (protocolo Flow-SSN) | 0.5730 | 0.5163 | +0.0567 | [+0.0448, +0.0689] | 2.5e-23 | 4.6e-22 | 3 | 1980 |
| FM estándar (U-Net iterada, T=8) | Dice (protocolo Flow-SSN) | 0.5730 | 0.5359 | +0.0371 | [+0.0260, +0.0481] | 4.7e-19 | 7.5e-18 | 3 | 1980 |
| FM estándar, T=16 | Dice (protocolo Flow-SSN) | 0.5730 | 0.5363 | +0.0367 | [+0.0237, +0.0493] | 4.8e-20 | 8.1e-19 | 3 | 1980 |
| Caminito, 2 subpasos por cabeza | Dice (protocolo Flow-SSN) | 0.5730 | 0.5761 | -0.0031 | [-0.0072, +0.0007] | 0.046 | 0.33 | 3 | 1980 |
| Caminito, 4 subpasos por cabeza | Dice (protocolo Flow-SSN) | 0.5730 | 0.5803 | -0.0073 | [-0.0122, -0.0026] | 0.0027 | 0.024 | 3 | 1980 |
| Caminito, 8 subpasos por cabeza | Dice (protocolo Flow-SSN) | 0.5730 | 0.5892 | -0.0162 | [-0.0237, -0.0090] | 0.49 | 1 | 3 | 1980 |
| Caminito: una cabeza por bloque | Dice (protocolo Flow-SSN) | 0.5637 | 0.5601 | +0.0036 | [-0.0095, +0.0174] | 0.25 | 1 | 1 | 1980 |
| Caminito: encoder tardío + decoder | Dice (protocolo Flow-SSN) | 0.5637 | 0.5581 | +0.0056 | [-0.0078, +0.0185] | 1.3e-06 | 1.5e-05 | 1 | 1980 |
| Caminito: uniones skip+decoder | Dice (protocolo Flow-SSN) | 0.5637 | 0.5437 | +0.0199 | [+0.0084, +0.0324] | 0.048 | 0.33 | 1 | 1980 |
| Caminito: encoder + decoder | Dice (protocolo Flow-SSN) | 0.5637 | 0.5661 | -0.0024 | [-0.0227, +0.0178] | 4.2e-06 | 4.2e-05 | 1 | 1980 |
| Caminito: solo encoder | Dice (protocolo Flow-SSN) | 0.5637 | 0.5291 | +0.0346 | [+0.0126, +0.0563] | 6.2e-17 | 9.3e-16 | 1 | 1980 |
| Caminito: cabezas de 16 canales | Dice (protocolo Flow-SSN) | 0.5637 | 0.5518 | +0.0119 | [-0.0001, +0.0236] | 0.9 | 1 | 1 | 1980 |
| Caminito: cabezas de 64 canales | Dice (protocolo Flow-SSN) | 0.5637 | 0.5617 | +0.0019 | [-0.0097, +0.0134] | 0.56 | 1 | 1 | 1980 |
| Caminito, entrenamiento local | Dice (protocolo Flow-SSN) | 0.5730 | 0.5697 | +0.0033 | [-0.0029, +0.0095] | 0.0044 | 0.035 | 3 | 1980 |
| U-Net determinista | Dice esperado (muestra vs. anotador) | 0.4672 | 0.5242 | -0.0570 | [-0.0641, -0.0496] | 1.7e-65 | 3.3e-64 | 3 | 1980 |
| Prob. U-Net | Dice esperado (muestra vs. anotador) | 0.4672 | 0.3702 | +0.0970 | [+0.0889, +0.1056] | 2.2e-90 | 4.6e-89 | 3 | 1980 |
| SSN (rango 10) | Dice esperado (muestra vs. anotador) | 0.4672 | 0.4219 | +0.0453 | [+0.0404, +0.0501] | 2.6e-62 | 4.9e-61 | 3 | 1980 |
| Flow-SSN (T=10) | Dice esperado (muestra vs. anotador) | 0.4672 | 0.4622 | +0.0050 | [+0.0011, +0.0090] | 0.0007 | 0.0035 | 3 | 1980 |
| Flow-SSN (T=50) | Dice esperado (muestra vs. anotador) | 0.4672 | 0.4624 | +0.0048 | [+0.0004, +0.0093] | 0.0016 | 0.0048 | 3 | 1980 |
| FM estándar, T=1 | Dice esperado (muestra vs. anotador) | 0.4672 | 0.4900 | -0.0228 | [-0.0291, -0.0163] | 3.5e-14 | 4.2e-13 | 3 | 1980 |
| FM estándar, T=2 | Dice esperado (muestra vs. anotador) | 0.4672 | 0.4411 | +0.0261 | [+0.0214, +0.0310] | 5.9e-25 | 9.4e-24 | 3 | 1980 |
| FM estándar, T=4 | Dice esperado (muestra vs. anotador) | 0.4672 | 0.4498 | +0.0174 | [+0.0138, +0.0213] | 1.7e-23 | 2.6e-22 | 3 | 1980 |
| FM estándar (U-Net iterada, T=8) | Dice esperado (muestra vs. anotador) | 0.4672 | 0.4534 | +0.0138 | [+0.0103, +0.0173] | 5.9e-15 | 8.3e-14 | 3 | 1980 |
| FM estándar, T=16 | Dice esperado (muestra vs. anotador) | 0.4672 | 0.4533 | +0.0139 | [+0.0096, +0.0184] | 9.9e-11 | 9.9e-10 | 3 | 1980 |
| Caminito, 2 subpasos por cabeza | Dice esperado (muestra vs. anotador) | 0.4672 | 0.4745 | -0.0073 | [-0.0089, -0.0057] | 7.1e-09 | 5.7e-08 | 3 | 1980 |
| Caminito, 4 subpasos por cabeza | Dice esperado (muestra vs. anotador) | 0.4672 | 0.4776 | -0.0104 | [-0.0126, -0.0080] | 2.3e-11 | 2.5e-10 | 3 | 1980 |
| Caminito, 8 subpasos por cabeza | Dice esperado (muestra vs. anotador) | 0.4672 | 0.4773 | -0.0101 | [-0.0137, -0.0063] | 1.3e-06 | 9.2e-06 | 3 | 1980 |
| Caminito: una cabeza por bloque | Dice esperado (muestra vs. anotador) | 0.4662 | 0.4609 | +0.0054 | [+0.0014, +0.0094] | 0.047 | 0.094 | 1 | 1980 |
| Caminito: encoder tardío + decoder | Dice esperado (muestra vs. anotador) | 0.4662 | 0.4626 | +0.0036 | [-0.0004, +0.0079] | 0.00089 | 0.0036 | 1 | 1980 |
| Caminito: uniones skip+decoder | Dice esperado (muestra vs. anotador) | 0.4662 | 0.4565 | +0.0097 | [+0.0058, +0.0138] | 4.2e-06 | 2.5e-05 | 1 | 1980 |
| Caminito: encoder + decoder | Dice esperado (muestra vs. anotador) | 0.4662 | 0.3984 | +0.0679 | [+0.0597, +0.0761] | 4.9e-57 | 8.8e-56 | 1 | 1980 |
| Caminito: solo encoder | Dice esperado (muestra vs. anotador) | 0.4662 | 0.3873 | +0.0789 | [+0.0698, +0.0885] | 1.3e-56 | 2.1e-55 | 1 | 1980 |
| Caminito: cabezas de 16 canales | Dice esperado (muestra vs. anotador) | 0.4662 | 0.4555 | +0.0108 | [+0.0070, +0.0146] | 5.6e-09 | 5e-08 | 1 | 1980 |
| Caminito: cabezas de 64 canales | Dice esperado (muestra vs. anotador) | 0.4662 | 0.4650 | +0.0012 | [-0.0027, +0.0052] | 0.49 | 0.49 | 1 | 1980 |
| Caminito, entrenamiento local | Dice esperado (muestra vs. anotador) | 0.4672 | 0.4624 | +0.0048 | [+0.0031, +0.0065] | 2.6e-14 | 3.4e-13 | 3 | 1980 |
| U-Net determinista | NCC incertidumbre vs. desacuerdo | 0.6934 | 0.7135 | -0.0201 | [-0.0241, -0.0161] | 2.9e-25 | 3.2e-24 | 3 | 1980 |
| Prob. U-Net | NCC incertidumbre vs. desacuerdo | 0.6934 | 0.5307 | +0.1626 | [+0.1544, +0.1710] | 1.7e-196 | 3.1e-195 | 3 | 1980 |
| SSN (rango 10) | NCC incertidumbre vs. desacuerdo | 0.6934 | 0.6790 | +0.0143 | [+0.0073, +0.0211] | 1e-05 | 6.2e-05 | 3 | 1980 |
| Flow-SSN (T=10) | NCC incertidumbre vs. desacuerdo | 0.6934 | 0.6981 | -0.0047 | [-0.0086, -0.0007] | 0.00088 | 0.003 | 3 | 1980 |
| Flow-SSN (T=50) | NCC incertidumbre vs. desacuerdo | 0.6934 | 0.7026 | -0.0093 | [-0.0136, -0.0048] | 2.7e-06 | 1.9e-05 | 3 | 1980 |
| FM estándar, T=1 | NCC incertidumbre vs. desacuerdo | 0.6934 | 0.3238 | +0.3695 | [+0.3603, +0.3789] | 0 | 0 | 3 | 1980 |
| FM estándar, T=2 | NCC incertidumbre vs. desacuerdo | 0.6934 | 0.5849 | +0.1084 | [+0.1028, +0.1138] | 1.7e-225 | 3.4e-224 | 3 | 1980 |
| FM estándar, T=4 | NCC incertidumbre vs. desacuerdo | 0.6934 | 0.6412 | +0.0522 | [+0.0474, +0.0569] | 4.6e-98 | 7.3e-97 | 3 | 1980 |
| FM estándar (U-Net iterada, T=8) | NCC incertidumbre vs. desacuerdo | 0.6934 | 0.6964 | -0.0031 | [-0.0075, +0.0013] | 0.043 | 0.043 | 3 | 1980 |
| FM estándar, T=16 | NCC incertidumbre vs. desacuerdo | 0.6934 | 0.6629 | +0.0305 | [+0.0253, +0.0357] | 3.7e-35 | 4.5e-34 | 3 | 1980 |
| Caminito, 2 subpasos por cabeza | NCC incertidumbre vs. desacuerdo | 0.6934 | 0.7093 | -0.0160 | [-0.0172, -0.0148] | 2.2e-121 | 3.7e-120 | 3 | 1980 |
| Caminito, 4 subpasos por cabeza | NCC incertidumbre vs. desacuerdo | 0.6934 | 0.7145 | -0.0212 | [-0.0230, -0.0194] | 6.5e-97 | 9.7e-96 | 3 | 1980 |
| Caminito, 8 subpasos por cabeza | NCC incertidumbre vs. desacuerdo | 0.6934 | 0.7169 | -0.0235 | [-0.0259, -0.0210] | 1.3e-68 | 1.7e-67 | 3 | 1980 |
| Caminito: una cabeza por bloque | NCC incertidumbre vs. desacuerdo | 0.6938 | 0.7109 | -0.0171 | [-0.0204, -0.0140] | 2.4e-24 | 2.4e-23 | 1 | 1980 |
| Caminito: encoder tardío + decoder | NCC incertidumbre vs. desacuerdo | 0.6938 | 0.6765 | +0.0172 | [+0.0122, +0.0224] | 1.1e-11 | 8.5e-11 | 1 | 1980 |
| Caminito: uniones skip+decoder | NCC incertidumbre vs. desacuerdo | 0.6938 | 0.7005 | -0.0068 | [-0.0101, -0.0032] | 0.00075 | 0.003 | 1 | 1980 |
| Caminito: encoder + decoder | NCC incertidumbre vs. desacuerdo | 0.6938 | 0.5957 | +0.0980 | [+0.0883, +0.1076] | 3.8e-90 | 5.3e-89 | 1 | 1980 |
| Caminito: solo encoder | NCC incertidumbre vs. desacuerdo | 0.6938 | 0.4526 | +0.2411 | [+0.2291, +0.2538] | 3e-218 | 5.6e-217 | 1 | 1980 |
| Caminito: cabezas de 16 canales | NCC incertidumbre vs. desacuerdo | 0.6938 | 0.7073 | -0.0135 | [-0.0167, -0.0104] | 4.6e-16 | 4.1e-15 | 1 | 1980 |
| Caminito: cabezas de 64 canales | NCC incertidumbre vs. desacuerdo | 0.6938 | 0.6910 | +0.0027 | [-0.0007, +0.0061] | 0.017 | 0.035 | 1 | 1980 |
| Caminito, entrenamiento local | NCC incertidumbre vs. desacuerdo | 0.6934 | 0.6902 | +0.0032 | [+0.0013, +0.0051] | 0.00037 | 0.0018 | 3 | 1980 |
| U-Net determinista | Brier vs. etiqueta suave | 0.0022 | 0.0021 | +0.0001 | [+0.0000, +0.0002] | 4.8e-15 | 5.3e-14 | 3 | 1980 |
| Prob. U-Net | Brier vs. etiqueta suave | 0.0022 | 0.0040 | -0.0018 | [-0.0020, -0.0016] | 5e-199 | 1e-197 | 3 | 1980 |
| SSN (rango 10) | Brier vs. etiqueta suave | 0.0022 | 0.0021 | +0.0002 | [+0.0001, +0.0003] | 5e-07 | 4e-06 | 3 | 1980 |
| Flow-SSN (T=10) | Brier vs. etiqueta suave | 0.0022 | 0.0021 | +0.0001 | [+0.0000, +0.0002] | 0.078 | 0.23 | 3 | 1980 |
| Flow-SSN (T=50) | Brier vs. etiqueta suave | 0.0022 | 0.0020 | +0.0002 | [+0.0001, +0.0003] | 9.6e-05 | 0.00057 | 3 | 1980 |
| FM estándar, T=1 | Brier vs. etiqueta suave | 0.0022 | 0.0033 | -0.0011 | [-0.0012, -0.0010] | 3e-243 | 6.3e-242 | 3 | 1980 |
| FM estándar, T=2 | Brier vs. etiqueta suave | 0.0022 | 0.0028 | -0.0006 | [-0.0007, -0.0005] | 9.4e-124 | 1.8e-122 | 3 | 1980 |
| FM estándar, T=4 | Brier vs. etiqueta suave | 0.0022 | 0.0026 | -0.0004 | [-0.0005, -0.0003] | 1.6e-52 | 2.2e-51 | 3 | 1980 |
| FM estándar (U-Net iterada, T=8) | Brier vs. etiqueta suave | 0.0022 | 0.0023 | -0.0001 | [-0.0002, -0.0000] | 0.39 | 0.79 | 3 | 1980 |
| FM estándar, T=16 | Brier vs. etiqueta suave | 0.0022 | 0.0024 | -0.0001 | [-0.0002, -0.0001] | 2.6e-21 | 3.1e-20 | 3 | 1980 |
| Caminito, 2 subpasos por cabeza | Brier vs. etiqueta suave | 0.0022 | 0.0021 | +0.0001 | [+0.0001, +0.0001] | 2e-121 | 3.5e-120 | 3 | 1980 |
| Caminito, 4 subpasos por cabeza | Brier vs. etiqueta suave | 0.0022 | 0.0020 | +0.0002 | [+0.0002, +0.0002] | 1.1e-99 | 1.8e-98 | 3 | 1980 |
| Caminito, 8 subpasos por cabeza | Brier vs. etiqueta suave | 0.0022 | 0.0020 | +0.0002 | [+0.0002, +0.0003] | 1.6e-63 | 2.3e-62 | 3 | 1980 |
| Caminito: una cabeza por bloque | Brier vs. etiqueta suave | 0.0021 | 0.0022 | -0.0000 | [-0.0001, +0.0000] | 3.9e-05 | 0.00028 | 1 | 1980 |
| Caminito: encoder tardío + decoder | Brier vs. etiqueta suave | 0.0021 | 0.0022 | -0.0000 | [-0.0001, +0.0001] | 1e-08 | 1e-07 | 1 | 1980 |
| Caminito: uniones skip+decoder | Brier vs. etiqueta suave | 0.0021 | 0.0021 | -0.0000 | [-0.0001, +0.0001] | 0.96 | 0.96 | 1 | 1980 |
| Caminito: encoder + decoder | Brier vs. etiqueta suave | 0.0021 | 0.0036 | -0.0015 | [-0.0018, -0.0011] | 1.7e-44 | 2.2e-43 | 1 | 1980 |
| Caminito: solo encoder | Brier vs. etiqueta suave | 0.0021 | 0.0043 | -0.0021 | [-0.0025, -0.0018] | 2.2e-123 | 3.9e-122 | 1 | 1980 |
| Caminito: cabezas de 16 canales | Brier vs. etiqueta suave | 0.0021 | 0.0021 | +0.0001 | [+0.0000, +0.0001] | 9.7e-08 | 8.7e-07 | 1 | 1980 |
| Caminito: cabezas de 64 canales | Brier vs. etiqueta suave | 0.0021 | 0.0022 | -0.0001 | [-0.0001, +0.0000] | 9.7e-05 | 0.00057 | 1 | 1980 |
| Caminito, entrenamiento local | Brier vs. etiqueta suave | 0.0022 | 0.0023 | -0.0000 | [-0.0001, -0.0000] | 0.045 | 0.18 | 3 | 1980 |
| U-Net determinista | Dice suave (mapa de probabilidad) | 0.4232 | 0.4118 | +0.0115 | [+0.0088, +0.0144] | 2.1e-24 | 1.9e-23 | 3 | 1980 |
| Prob. U-Net | Dice suave (mapa de probabilidad) | 0.4232 | 0.1862 | +0.2370 | [+0.2298, +0.2444] | 0 | 0 | 3 | 1980 |
| SSN (rango 10) | Dice suave (mapa de probabilidad) | 0.4232 | 0.4173 | +0.0060 | [+0.0023, +0.0097] | 1.1e-13 | 6.8e-13 | 3 | 1980 |
| Flow-SSN (T=10) | Dice suave (mapa de probabilidad) | 0.4232 | 0.4123 | +0.0110 | [+0.0086, +0.0133] | 3.7e-33 | 4.1e-32 | 3 | 1980 |
| Flow-SSN (T=50) | Dice suave (mapa de probabilidad) | 0.4232 | 0.4050 | +0.0183 | [+0.0156, +0.0207] | 1.1e-60 | 1.7e-59 | 3 | 1980 |
| FM estándar, T=1 | Dice suave (mapa de probabilidad) | 0.4232 | 0.3806 | +0.0427 | [+0.0376, +0.0481] | 5.5e-32 | 5.5e-31 | 3 | 1980 |
| FM estándar, T=2 | Dice suave (mapa de probabilidad) | 0.4232 | 0.4212 | +0.0020 | [-0.0014, +0.0055] | 0.041 | 0.041 | 3 | 1980 |
| FM estándar, T=4 | Dice suave (mapa de probabilidad) | 0.4232 | 0.4143 | +0.0089 | [+0.0059, +0.0121] | 3.9e-09 | 1.2e-08 | 3 | 1980 |
| FM estándar (U-Net iterada, T=8) | Dice suave (mapa de probabilidad) | 0.4232 | 0.4050 | +0.0183 | [+0.0154, +0.0212] | 5.3e-45 | 7.5e-44 | 3 | 1980 |
| FM estándar, T=16 | Dice suave (mapa de probabilidad) | 0.4232 | 0.3962 | +0.0271 | [+0.0241, +0.0302] | 6.9e-75 | 1.2e-73 | 3 | 1980 |
| Caminito, 2 subpasos por cabeza | Dice suave (mapa de probabilidad) | 0.4232 | 0.4194 | +0.0039 | [+0.0032, +0.0045] | 2.8e-35 | 3.4e-34 | 3 | 1980 |
| Caminito, 4 subpasos por cabeza | Dice suave (mapa de probabilidad) | 0.4232 | 0.4150 | +0.0083 | [+0.0073, +0.0093] | 2.7e-62 | 4.3e-61 | 3 | 1980 |
| Caminito, 8 subpasos por cabeza | Dice suave (mapa de probabilidad) | 0.4232 | 0.4120 | +0.0112 | [+0.0099, +0.0126] | 6.1e-65 | 1e-63 | 3 | 1980 |
| Caminito: una cabeza por bloque | Dice suave (mapa de probabilidad) | 0.4261 | 0.4195 | +0.0065 | [+0.0041, +0.0088] | 2.8e-12 | 1.4e-11 | 1 | 1980 |
| Caminito: encoder tardío + decoder | Dice suave (mapa de probabilidad) | 0.4261 | 0.4127 | +0.0134 | [+0.0102, +0.0164] | 4.1e-40 | 5.4e-39 | 1 | 1980 |
| Caminito: uniones skip+decoder | Dice suave (mapa de probabilidad) | 0.4261 | 0.4347 | -0.0086 | [-0.0108, -0.0063] | 2.6e-16 | 1.9e-15 | 1 | 1980 |
| Caminito: encoder + decoder | Dice suave (mapa de probabilidad) | 0.4261 | 0.3067 | +0.1193 | [+0.1129, +0.1258] | 2.5e-253 | 4.7e-252 | 1 | 1980 |
| Caminito: solo encoder | Dice suave (mapa de probabilidad) | 0.4261 | 0.2569 | +0.1691 | [+0.1620, +0.1765] | 1.9e-289 | 3.8e-288 | 1 | 1980 |
| Caminito: cabezas de 16 canales | Dice suave (mapa de probabilidad) | 0.4261 | 0.4221 | +0.0040 | [+0.0017, +0.0062] | 2.6e-09 | 1e-08 | 1 | 1980 |
| Caminito: cabezas de 64 canales | Dice suave (mapa de probabilidad) | 0.4261 | 0.4267 | -0.0007 | [-0.0032, +0.0016] | 0.00044 | 0.00088 | 1 | 1980 |
| Caminito, entrenamiento local | Dice suave (mapa de probabilidad) | 0.4232 | 0.4176 | +0.0056 | [+0.0042, +0.0070] | 4.4e-19 | 3.5e-18 | 3 | 1980 |

## REFUGE-MultiRater

| Contra | Métrica | Nuestro | Otro | Δ | IC 95% | p | p (Holm) | Semillas | Imágenes |
|---|---|---|---|---|---|---|---|---|---|
| U-Net determinista | GED (100 muestras) | 0.0894 | 0.2920 | -0.2026 | [-0.2082, -0.1971] | 2.7e-67 | 2.7e-66 | 3 | 400 |
| Prob. U-Net | GED (100 muestras) | 0.0894 | 0.1519 | -0.0625 | [-0.0670, -0.0579] | 4.7e-62 | 4.2e-61 | 3 | 400 |
| SSN (rango 10) | GED (100 muestras) | 0.0894 | 0.0749 | +0.0145 | [+0.0118, +0.0172] | 7.6e-25 | 3e-24 | 3 | 400 |
| Flow-SSN (T=10) | GED (100 muestras) | 0.0894 | 0.0852 | +0.0042 | [+0.0018, +0.0067] | 2.3e-05 | 2.3e-05 | 3 | 400 |
| Flow-SSN (T=50) | GED (100 muestras) | 0.0894 | 0.0751 | +0.0143 | [+0.0119, +0.0167] | 9e-33 | 4.5e-32 | 3 | 400 |
| FM estándar (U-Net iterada, T=8) | GED (100 muestras) | 0.0894 | 0.0811 | +0.0083 | [+0.0059, +0.0109] | 5.3e-11 | 1.1e-10 | 3 | 400 |
| Caminito, 2 subpasos por cabeza | GED (100 muestras) | 0.0894 | 0.0823 | +0.0071 | [+0.0065, +0.0076] | 5.5e-62 | 4.4e-61 | 3 | 400 |
| Caminito, 4 subpasos por cabeza | GED (100 muestras) | 0.0894 | 0.0793 | +0.0101 | [+0.0090, +0.0111] | 4.6e-53 | 3.3e-52 | 3 | 400 |
| Caminito, 8 subpasos por cabeza | GED (100 muestras) | 0.0894 | 0.0796 | +0.0098 | [+0.0081, +0.0115] | 2e-36 | 1.2e-35 | 3 | 400 |
| Caminito, entrenamiento local | GED (100 muestras) | 0.0894 | 0.0936 | -0.0042 | [-0.0059, -0.0026] | 3.4e-11 | 1e-10 | 3 | 400 |
| U-Net determinista | GED (16 muestras) | 0.1081 | 0.2920 | -0.1839 | [-0.1895, -0.1784] | 2.8e-67 | 3.9e-66 | 3 | 400 |
| Prob. U-Net | GED (16 muestras) | 0.1081 | 0.1866 | -0.0784 | [-0.0843, -0.0728] | 2e-62 | 2.4e-61 | 3 | 400 |
| SSN (rango 10) | GED (16 muestras) | 0.1081 | 0.0947 | +0.0134 | [+0.0102, +0.0166] | 6.1e-16 | 3.6e-15 | 3 | 400 |
| Flow-SSN (T=10) | GED (16 muestras) | 0.1081 | 0.1032 | +0.0049 | [+0.0018, +0.0077] | 0.00018 | 0.00035 | 3 | 400 |
| Flow-SSN (T=50) | GED (16 muestras) | 0.1081 | 0.0954 | +0.0127 | [+0.0098, +0.0155] | 7.2e-18 | 5e-17 | 3 | 400 |
| FM estándar, T=1 | GED (16 muestras) | 0.1081 | 0.1872 | -0.0791 | [-0.0836, -0.0748] | 2.7e-63 | 3.5e-62 | 3 | 400 |
| FM estándar, T=2 | GED (16 muestras) | 0.1081 | 0.1465 | -0.0384 | [-0.0422, -0.0348] | 5.3e-51 | 5.8e-50 | 3 | 400 |
| FM estándar, T=4 | GED (16 muestras) | 0.1081 | 0.1175 | -0.0094 | [-0.0128, -0.0061] | 7.9e-13 | 3.9e-12 | 3 | 400 |
| FM estándar (U-Net iterada, T=8) | GED (16 muestras) | 0.1081 | 0.1001 | +0.0080 | [+0.0052, +0.0110] | 1.2e-07 | 3.5e-07 | 3 | 400 |
| FM estándar, T=16 | GED (16 muestras) | 0.1081 | 0.0928 | +0.0153 | [+0.0123, +0.0185] | 3.8e-22 | 3e-21 | 3 | 400 |
| Caminito, 2 subpasos por cabeza | GED (16 muestras) | 0.1081 | 0.1027 | +0.0054 | [+0.0047, +0.0061] | 5.5e-46 | 5.5e-45 | 3 | 400 |
| Caminito, 4 subpasos por cabeza | GED (16 muestras) | 0.1081 | 0.1010 | +0.0071 | [+0.0058, +0.0083] | 9.4e-36 | 8.4e-35 | 3 | 400 |
| Caminito, 8 subpasos por cabeza | GED (16 muestras) | 0.1081 | 0.1010 | +0.0071 | [+0.0042, +0.0100] | 6.8e-10 | 2.7e-09 | 3 | 400 |
| Caminito, entrenamiento local | GED (16 muestras) | 0.1081 | 0.1105 | -0.0024 | [-0.0042, -0.0006] | 0.00022 | 0.00035 | 3 | 400 |
| U-Net determinista | HM-IoU (100, rectangular) | 0.8028 | 0.8474 | -0.0445 | [-0.0494, -0.0395] | 4.4e-42 | 1.3e-41 | 3 | 400 |
| Prob. U-Net | HM-IoU (100, rectangular) | 0.8028 | 0.8110 | -0.0082 | [-0.0110, -0.0052] | 7.3e-08 | 1.5e-07 | 3 | 400 |
| SSN (rango 10) | HM-IoU (100, rectangular) | 0.8028 | 0.8603 | -0.0575 | [-0.0600, -0.0549] | 6.9e-67 | 3e-66 | 3 | 400 |
| Flow-SSN (T=10) | HM-IoU (100, rectangular) | 0.8028 | 0.8488 | -0.0459 | [-0.0476, -0.0442] | 3e-67 | 2.8e-66 | 3 | 400 |
| Flow-SSN (T=50) | HM-IoU (100, rectangular) | 0.8028 | 0.8561 | -0.0533 | [-0.0552, -0.0514] | 2.8e-67 | 2.8e-66 | 3 | 400 |
| FM estándar (U-Net iterada, T=8) | HM-IoU (100, rectangular) | 0.8028 | 0.8491 | -0.0463 | [-0.0479, -0.0446] | 2.8e-67 | 2.8e-66 | 3 | 400 |
| Caminito, 2 subpasos por cabeza | HM-IoU (100, rectangular) | 0.8028 | 0.8244 | -0.0216 | [-0.0225, -0.0207] | 3e-67 | 2.8e-66 | 3 | 400 |
| Caminito, 4 subpasos por cabeza | HM-IoU (100, rectangular) | 0.8028 | 0.8322 | -0.0294 | [-0.0307, -0.0282] | 5e-67 | 3e-66 | 3 | 400 |
| Caminito, 8 subpasos por cabeza | HM-IoU (100, rectangular) | 0.8028 | 0.8361 | -0.0333 | [-0.0351, -0.0317] | 5.5e-67 | 3e-66 | 3 | 400 |
| Caminito, entrenamiento local | HM-IoU (100, rectangular) | 0.8028 | 0.8044 | -0.0016 | [-0.0026, -0.0005] | 0.0091 | 0.0091 | 3 | 400 |
| U-Net determinista | HM-IoU (16, replicado) | 0.6919 | 0.6691 | +0.0227 | [+0.0196, +0.0257] | 4.4e-37 | 2.2e-36 | 3 | 400 |
| Prob. U-Net | HM-IoU (16, replicado) | 0.6919 | 0.5761 | +0.1158 | [+0.1100, +0.1217] | 7.5e-67 | 1e-65 | 3 | 400 |
| SSN (rango 10) | HM-IoU (16, replicado) | 0.6919 | 0.7405 | -0.0487 | [-0.0517, -0.0458] | 2.4e-64 | 3.1e-63 | 3 | 400 |
| Flow-SSN (T=10) | HM-IoU (16, replicado) | 0.6919 | 0.7234 | -0.0316 | [-0.0339, -0.0291] | 5e-58 | 6e-57 | 3 | 400 |
| Flow-SSN (T=50) | HM-IoU (16, replicado) | 0.6919 | 0.7206 | -0.0287 | [-0.0312, -0.0262] | 1.3e-54 | 1.2e-53 | 3 | 400 |
| FM estándar, T=1 | HM-IoU (16, replicado) | 0.6919 | 0.7030 | -0.0112 | [-0.0141, -0.0083] | 1.2e-12 | 2.3e-12 | 3 | 400 |
| FM estándar, T=2 | HM-IoU (16, replicado) | 0.6919 | 0.7097 | -0.0179 | [-0.0206, -0.0151] | 2.7e-34 | 1.1e-33 | 3 | 400 |
| FM estándar, T=4 | HM-IoU (16, replicado) | 0.6919 | 0.7195 | -0.0276 | [-0.0302, -0.0251] | 1.5e-56 | 1.5e-55 | 3 | 400 |
| FM estándar (U-Net iterada, T=8) | HM-IoU (16, replicado) | 0.6919 | 0.7180 | -0.0261 | [-0.0283, -0.0241] | 1.8e-57 | 2e-56 | 3 | 400 |
| FM estándar, T=16 | HM-IoU (16, replicado) | 0.6919 | 0.7174 | -0.0255 | [-0.0280, -0.0230] | 5.1e-52 | 4.1e-51 | 3 | 400 |
| Caminito, 2 subpasos por cabeza | HM-IoU (16, replicado) | 0.6919 | 0.6985 | -0.0066 | [-0.0074, -0.0058] | 5.7e-44 | 4e-43 | 3 | 400 |
| Caminito, 4 subpasos por cabeza | HM-IoU (16, replicado) | 0.6919 | 0.6972 | -0.0053 | [-0.0068, -0.0038] | 5.6e-22 | 1.7e-21 | 3 | 400 |
| Caminito, 8 subpasos por cabeza | HM-IoU (16, replicado) | 0.6919 | 0.6964 | -0.0045 | [-0.0077, -0.0012] | 1.5e-07 | 1.5e-07 | 3 | 400 |
| Caminito, entrenamiento local | HM-IoU (16, replicado) | 0.6919 | 0.7027 | -0.0108 | [-0.0123, -0.0093] | 4.6e-39 | 2.8e-38 | 3 | 400 |
| U-Net determinista | Dice (protocolo Flow-SSN) | 0.8918 | 0.9029 | -0.0111 | [-0.0139, -0.0084] | 3.2e-16 | 4.1e-15 | 3 | 400 |
| Prob. U-Net | Dice (protocolo Flow-SSN) | 0.8918 | 0.8339 | +0.0579 | [+0.0522, +0.0638] | 3e-56 | 4.3e-55 | 3 | 400 |
| SSN (rango 10) | Dice (protocolo Flow-SSN) | 0.8918 | 0.8879 | +0.0039 | [+0.0007, +0.0072] | 0.016 | 0.14 | 3 | 400 |
| Flow-SSN (T=10) | Dice (protocolo Flow-SSN) | 0.8918 | 0.8913 | +0.0005 | [-0.0021, +0.0033] | 0.69 | 1 | 3 | 400 |
| Flow-SSN (T=50) | Dice (protocolo Flow-SSN) | 0.8918 | 0.8934 | -0.0015 | [-0.0041, +0.0013] | 0.21 | 1 | 3 | 400 |
| FM estándar, T=1 | Dice (protocolo Flow-SSN) | 0.8918 | 0.8930 | -0.0012 | [-0.0043, +0.0018] | 0.37 | 1 | 3 | 400 |
| FM estándar, T=2 | Dice (protocolo Flow-SSN) | 0.8918 | 0.8904 | +0.0015 | [-0.0016, +0.0044] | 0.28 | 1 | 3 | 400 |
| FM estándar, T=4 | Dice (protocolo Flow-SSN) | 0.8918 | 0.8878 | +0.0040 | [+0.0009, +0.0070] | 0.0074 | 0.074 | 3 | 400 |
| FM estándar (U-Net iterada, T=8) | Dice (protocolo Flow-SSN) | 0.8918 | 0.8933 | -0.0015 | [-0.0043, +0.0012] | 0.4 | 1 | 3 | 400 |
| FM estándar, T=16 | Dice (protocolo Flow-SSN) | 0.8918 | 0.8847 | +0.0072 | [+0.0035, +0.0110] | 0.00017 | 0.0019 | 3 | 400 |
| Caminito, 2 subpasos por cabeza | Dice (protocolo Flow-SSN) | 0.8918 | 0.8916 | +0.0003 | [-0.0002, +0.0008] | 0.41 | 1 | 3 | 400 |
| Caminito, 4 subpasos por cabeza | Dice (protocolo Flow-SSN) | 0.8918 | 0.8914 | +0.0004 | [-0.0004, +0.0012] | 0.62 | 1 | 3 | 400 |
| Caminito, 8 subpasos por cabeza | Dice (protocolo Flow-SSN) | 0.8918 | 0.8897 | +0.0022 | [+0.0006, +0.0040] | 0.072 | 0.58 | 3 | 400 |
| Caminito, entrenamiento local | Dice (protocolo Flow-SSN) | 0.8918 | 0.8990 | -0.0072 | [-0.0090, -0.0054] | 8.4e-14 | 1e-12 | 3 | 400 |
| U-Net determinista | Dice esperado (muestra vs. anotador) | 0.7406 | 0.7910 | -0.0504 | [-0.0529, -0.0480] | 1.4e-66 | 1.4e-65 | 3 | 400 |
| Prob. U-Net | Dice esperado (muestra vs. anotador) | 0.7406 | 0.5582 | +0.1824 | [+0.1782, +0.1870] | 2.7e-67 | 3.8e-66 | 3 | 400 |
| SSN (rango 10) | Dice esperado (muestra vs. anotador) | 0.7406 | 0.7202 | +0.0204 | [+0.0184, +0.0224] | 6.7e-51 | 3.4e-50 | 3 | 400 |
| Flow-SSN (T=10) | Dice esperado (muestra vs. anotador) | 0.7406 | 0.7427 | -0.0021 | [-0.0037, -0.0004] | 0.017 | 0.017 | 3 | 400 |
| Flow-SSN (T=50) | Dice esperado (muestra vs. anotador) | 0.7406 | 0.7292 | +0.0114 | [+0.0097, +0.0132] | 1.7e-33 | 5.2e-33 | 3 | 400 |
| FM estándar, T=1 | Dice esperado (muestra vs. anotador) | 0.7406 | 0.7805 | -0.0399 | [-0.0422, -0.0379] | 9.9e-67 | 1.1e-65 | 3 | 400 |
| FM estándar, T=2 | Dice esperado (muestra vs. anotador) | 0.7406 | 0.7715 | -0.0308 | [-0.0328, -0.0290] | 2.3e-66 | 2e-65 | 3 | 400 |
| FM estándar, T=4 | Dice esperado (muestra vs. anotador) | 0.7406 | 0.7581 | -0.0175 | [-0.0193, -0.0159] | 1.2e-57 | 7e-57 | 3 | 400 |
| FM estándar (U-Net iterada, T=8) | Dice esperado (muestra vs. anotador) | 0.7406 | 0.7395 | +0.0011 | [-0.0003, +0.0024] | 0.007 | 0.014 | 3 | 400 |
| FM estándar, T=16 | Dice esperado (muestra vs. anotador) | 0.7406 | 0.7281 | +0.0126 | [+0.0108, +0.0144] | 3.1e-39 | 1.2e-38 | 3 | 400 |
| Caminito, 2 subpasos por cabeza | Dice esperado (muestra vs. anotador) | 0.7406 | 0.7308 | +0.0098 | [+0.0090, +0.0106] | 3.2e-67 | 3.9e-66 | 3 | 400 |
| Caminito, 4 subpasos por cabeza | Dice esperado (muestra vs. anotador) | 0.7406 | 0.7210 | +0.0196 | [+0.0180, +0.0213] | 3e-67 | 3.9e-66 | 3 | 400 |
| Caminito, 8 subpasos por cabeza | Dice esperado (muestra vs. anotador) | 0.7406 | 0.7128 | +0.0278 | [+0.0244, +0.0313] | 1.7e-58 | 1.2e-57 | 3 | 400 |
| Caminito, entrenamiento local | Dice esperado (muestra vs. anotador) | 0.7406 | 0.7543 | -0.0137 | [-0.0146, -0.0127] | 2.1e-65 | 1.6e-64 | 3 | 400 |
| U-Net determinista | NCC incertidumbre vs. desacuerdo | 0.8345 | 0.8802 | -0.0457 | [-0.0503, -0.0413] | 2.3e-51 | 1.8e-50 | 3 | 400 |
| Prob. U-Net | NCC incertidumbre vs. desacuerdo | 0.8345 | 0.7496 | +0.0848 | [+0.0772, +0.0921] | 1.9e-52 | 1.8e-51 | 3 | 400 |
| SSN (rango 10) | NCC incertidumbre vs. desacuerdo | 0.8345 | 0.8665 | -0.0320 | [-0.0373, -0.0269] | 4e-29 | 1.6e-28 | 3 | 400 |
| Flow-SSN (T=10) | NCC incertidumbre vs. desacuerdo | 0.8345 | 0.8405 | -0.0060 | [-0.0099, -0.0022] | 0.0001 | 0.0001 | 3 | 400 |
| Flow-SSN (T=50) | NCC incertidumbre vs. desacuerdo | 0.8345 | 0.8613 | -0.0268 | [-0.0307, -0.0231] | 6.6e-40 | 3.9e-39 | 3 | 400 |
| FM estándar, T=1 | NCC incertidumbre vs. desacuerdo | 0.8345 | 0.5611 | +0.2734 | [+0.2664, +0.2808] | 6e-67 | 8.5e-66 | 3 | 400 |
| FM estándar, T=2 | NCC incertidumbre vs. desacuerdo | 0.8345 | 0.6796 | +0.1549 | [+0.1488, +0.1611] | 1.5e-65 | 2e-64 | 3 | 400 |
| FM estándar, T=4 | NCC incertidumbre vs. desacuerdo | 0.8345 | 0.7594 | +0.0751 | [+0.0696, +0.0807] | 3e-57 | 3e-56 | 3 | 400 |
| FM estándar (U-Net iterada, T=8) | NCC incertidumbre vs. desacuerdo | 0.8345 | 0.8482 | -0.0138 | [-0.0182, -0.0096] | 6.9e-12 | 2.1e-11 | 3 | 400 |
| FM estándar, T=16 | NCC incertidumbre vs. desacuerdo | 0.8345 | 0.8248 | +0.0097 | [+0.0049, +0.0145] | 9.9e-07 | 2e-06 | 3 | 400 |
| Caminito, 2 subpasos por cabeza | NCC incertidumbre vs. desacuerdo | 0.8345 | 0.8492 | -0.0147 | [-0.0156, -0.0139] | 5.6e-64 | 6.8e-63 | 3 | 400 |
| Caminito, 4 subpasos por cabeza | NCC incertidumbre vs. desacuerdo | 0.8345 | 0.8571 | -0.0226 | [-0.0241, -0.0210] | 4.3e-61 | 4.7e-60 | 3 | 400 |
| Caminito, 8 subpasos por cabeza | NCC incertidumbre vs. desacuerdo | 0.8345 | 0.8593 | -0.0248 | [-0.0270, -0.0225] | 1.4e-50 | 9.7e-50 | 3 | 400 |
| Caminito, entrenamiento local | NCC incertidumbre vs. desacuerdo | 0.8345 | 0.8182 | +0.0163 | [+0.0134, +0.0191] | 2.7e-30 | 1.4e-29 | 3 | 400 |
| U-Net determinista | Brier vs. etiqueta suave | 0.0020 | 0.0015 | +0.0005 | [+0.0004, +0.0005] | 3.9e-39 | 3.1e-38 | 3 | 400 |
| Prob. U-Net | Brier vs. etiqueta suave | 0.0020 | 0.0053 | -0.0033 | [-0.0035, -0.0031] | 1.3e-66 | 1.8e-65 | 3 | 400 |
| SSN (rango 10) | Brier vs. etiqueta suave | 0.0020 | 0.0018 | +0.0002 | [+0.0001, +0.0003] | 0.0003 | 0.0012 | 3 | 400 |
| Flow-SSN (T=10) | Brier vs. etiqueta suave | 0.0020 | 0.0020 | -0.0000 | [-0.0001, +0.0001] | 0.42 | 0.42 | 3 | 400 |
| Flow-SSN (T=50) | Brier vs. etiqueta suave | 0.0020 | 0.0018 | +0.0002 | [+0.0001, +0.0003] | 1.1e-15 | 6.4e-15 | 3 | 400 |
| FM estándar, T=1 | Brier vs. etiqueta suave | 0.0020 | 0.0038 | -0.0018 | [-0.0019, -0.0017] | 1.7e-60 | 2.2e-59 | 3 | 400 |
| FM estándar, T=2 | Brier vs. etiqueta suave | 0.0020 | 0.0031 | -0.0011 | [-0.0012, -0.0010] | 2.9e-53 | 3.5e-52 | 3 | 400 |
| FM estándar, T=4 | Brier vs. etiqueta suave | 0.0020 | 0.0026 | -0.0006 | [-0.0007, -0.0005] | 1.8e-39 | 1.6e-38 | 3 | 400 |
| FM estándar (U-Net iterada, T=8) | Brier vs. etiqueta suave | 0.0020 | 0.0018 | +0.0001 | [+0.0001, +0.0002] | 0.00058 | 0.0017 | 3 | 400 |
| FM estándar, T=16 | Brier vs. etiqueta suave | 0.0020 | 0.0021 | -0.0001 | [-0.0002, -0.0000] | 7.9e-06 | 3.9e-05 | 3 | 400 |
| Caminito, 2 subpasos por cabeza | Brier vs. etiqueta suave | 0.0020 | 0.0019 | +0.0001 | [+0.0001, +0.0001] | 3.3e-53 | 3.6e-52 | 3 | 400 |
| Caminito, 4 subpasos por cabeza | Brier vs. etiqueta suave | 0.0020 | 0.0018 | +0.0002 | [+0.0002, +0.0002] | 2.7e-47 | 2.7e-46 | 3 | 400 |
| Caminito, 8 subpasos por cabeza | Brier vs. etiqueta suave | 0.0020 | 0.0018 | +0.0002 | [+0.0002, +0.0002] | 1.5e-27 | 1.1e-26 | 3 | 400 |
| Caminito, entrenamiento local | Brier vs. etiqueta suave | 0.0020 | 0.0020 | -0.0000 | [-0.0001, +0.0000] | 0.00084 | 0.0017 | 3 | 400 |
| U-Net determinista | Dice suave (mapa de probabilidad) | 0.7430 | 0.6886 | +0.0544 | [+0.0526, +0.0562] | 3.2e-67 | 3.8e-66 | 3 | 400 |
| Prob. U-Net | Dice suave (mapa de probabilidad) | 0.7430 | 0.5188 | +0.2242 | [+0.2204, +0.2279] | 2.7e-67 | 3.8e-66 | 3 | 400 |
| SSN (rango 10) | Dice suave (mapa de probabilidad) | 0.7430 | 0.7212 | +0.0217 | [+0.0201, +0.0234] | 5.2e-58 | 2.6e-57 | 3 | 400 |
| Flow-SSN (T=10) | Dice suave (mapa de probabilidad) | 0.7430 | 0.7448 | -0.0018 | [-0.0030, -0.0006] | 0.0077 | 0.0077 | 3 | 400 |
| Flow-SSN (T=50) | Dice suave (mapa de probabilidad) | 0.7430 | 0.7314 | +0.0116 | [+0.0103, +0.0128] | 8.6e-49 | 3.5e-48 | 3 | 400 |
| FM estándar, T=1 | Dice suave (mapa de probabilidad) | 0.7430 | 0.7788 | -0.0358 | [-0.0377, -0.0341] | 1.8e-66 | 1.5e-65 | 3 | 400 |
| FM estándar, T=2 | Dice suave (mapa de probabilidad) | 0.7430 | 0.7716 | -0.0286 | [-0.0302, -0.0271] | 1.7e-66 | 1.5e-65 | 3 | 400 |
| FM estándar, T=4 | Dice suave (mapa de probabilidad) | 0.7430 | 0.7590 | -0.0160 | [-0.0175, -0.0147] | 1.6e-59 | 9.4e-59 | 3 | 400 |
| FM estándar (U-Net iterada, T=8) | Dice suave (mapa de probabilidad) | 0.7430 | 0.7411 | +0.0019 | [+0.0007, +0.0030] | 4.5e-07 | 9e-07 | 3 | 400 |
| FM estándar, T=16 | Dice suave (mapa de probabilidad) | 0.7430 | 0.7292 | +0.0138 | [+0.0122, +0.0154] | 5.4e-47 | 1.6e-46 | 3 | 400 |
| Caminito, 2 subpasos por cabeza | Dice suave (mapa de probabilidad) | 0.7430 | 0.7343 | +0.0086 | [+0.0082, +0.0091] | 2.9e-67 | 3.8e-66 | 3 | 400 |
| Caminito, 4 subpasos por cabeza | Dice suave (mapa de probabilidad) | 0.7430 | 0.7262 | +0.0168 | [+0.0158, +0.0178] | 2.9e-67 | 3.8e-66 | 3 | 400 |
| Caminito, 8 subpasos por cabeza | Dice suave (mapa de probabilidad) | 0.7430 | 0.7204 | +0.0226 | [+0.0211, +0.0241] | 3.8e-67 | 3.8e-66 | 3 | 400 |
| Caminito, entrenamiento local | Dice suave (mapa de probabilidad) | 0.7430 | 0.7558 | -0.0128 | [-0.0135, -0.0120] | 2.7e-66 | 1.9e-65 | 3 | 400 |

## IMA++ (ISIC)

| Contra | Métrica | Nuestro | Otro | Δ | IC 95% | p | p (Holm) | Semillas | Imágenes |
|---|---|---|---|---|---|---|---|---|---|
| U-Net determinista | GED (100 muestras) | 0.1735 | 0.3030 | -0.1294 | [-0.1418, -0.1177] | 1e-72 | 9.1e-72 | 3 | 479 |
| Prob. U-Net | GED (100 muestras) | 0.1735 | 0.4435 | -0.2700 | [-0.2842, -0.2555] | 4.4e-74 | 4.4e-73 | 3 | 479 |
| SSN (rango 10) | GED (100 muestras) | 0.1735 | 0.1809 | -0.0074 | [-0.0158, +0.0008] | 0.0016 | 0.0049 | 3 | 479 |
| Flow-SSN (T=10) | GED (100 muestras) | 0.1735 | 0.1689 | +0.0046 | [-0.0009, +0.0099] | 8.6e-05 | 0.00034 | 3 | 479 |
| Flow-SSN (T=50) | GED (100 muestras) | 0.1735 | 0.1611 | +0.0124 | [+0.0068, +0.0176] | 7.7e-12 | 3.8e-11 | 3 | 479 |
| FM estándar (U-Net iterada, T=8) | GED (100 muestras) | 0.1735 | 0.1678 | +0.0057 | [+0.0003, +0.0114] | 0.0054 | 0.011 | 3 | 479 |
| Caminito, 2 subpasos por cabeza | GED (100 muestras) | 0.1735 | 0.1644 | +0.0092 | [+0.0081, +0.0102] | 1.1e-54 | 8.7e-54 | 3 | 479 |
| Caminito, 4 subpasos por cabeza | GED (100 muestras) | 0.1735 | 0.1576 | +0.0160 | [+0.0140, +0.0179] | 8.9e-50 | 6.2e-49 | 3 | 479 |
| Caminito, 8 subpasos por cabeza | GED (100 muestras) | 0.1735 | 0.1542 | +0.0193 | [+0.0166, +0.0220] | 1e-42 | 6.1e-42 | 3 | 479 |
| Caminito, entrenamiento local | GED (100 muestras) | 0.1735 | 0.1740 | -0.0005 | [-0.0023, +0.0015] | 0.17 | 0.17 | 3 | 479 |
| U-Net determinista | GED (16 muestras) | 0.1848 | 0.3030 | -0.1182 | [-0.1305, -0.1068] | 2.5e-69 | 3.2e-68 | 3 | 479 |
| Prob. U-Net | GED (16 muestras) | 0.1848 | 0.4846 | -0.2999 | [-0.3154, -0.2833] | 1.9e-74 | 2.7e-73 | 3 | 479 |
| SSN (rango 10) | GED (16 muestras) | 0.1848 | 0.2024 | -0.0176 | [-0.0264, -0.0091] | 1.2e-06 | 7e-06 | 3 | 479 |
| Flow-SSN (T=10) | GED (16 muestras) | 0.1848 | 0.1810 | +0.0038 | [-0.0017, +0.0094] | 0.021 | 0.083 | 3 | 479 |
| Flow-SSN (T=50) | GED (16 muestras) | 0.1848 | 0.1745 | +0.0103 | [+0.0046, +0.0158] | 9.7e-07 | 6.8e-06 | 3 | 479 |
| FM estándar, T=1 | GED (16 muestras) | 0.1848 | 0.2320 | -0.0473 | [-0.0546, -0.0403] | 5.8e-45 | 6.9e-44 | 3 | 479 |
| FM estándar, T=2 | GED (16 muestras) | 0.1848 | 0.1996 | -0.0149 | [-0.0206, -0.0093] | 4.3e-11 | 3.5e-10 | 3 | 479 |
| FM estándar, T=4 | GED (16 muestras) | 0.1848 | 0.1891 | -0.0043 | [-0.0098, +0.0010] | 0.041 | 0.12 | 3 | 479 |
| FM estándar (U-Net iterada, T=8) | GED (16 muestras) | 0.1848 | 0.1803 | +0.0045 | [-0.0009, +0.0101] | 0.094 | 0.19 | 3 | 479 |
| FM estándar, T=16 | GED (16 muestras) | 0.1848 | 0.1748 | +0.0100 | [+0.0043, +0.0160] | 0.00024 | 0.0012 | 3 | 479 |
| Caminito, 2 subpasos por cabeza | GED (16 muestras) | 0.1848 | 0.1772 | +0.0076 | [+0.0065, +0.0087] | 1.7e-38 | 1.9e-37 | 3 | 479 |
| Caminito, 4 subpasos por cabeza | GED (16 muestras) | 0.1848 | 0.1717 | +0.0131 | [+0.0111, +0.0150] | 4.1e-34 | 4.1e-33 | 3 | 479 |
| Caminito, 8 subpasos por cabeza | GED (16 muestras) | 0.1848 | 0.1684 | +0.0163 | [+0.0130, +0.0196] | 2.6e-19 | 2.3e-18 | 3 | 479 |
| Caminito, entrenamiento local | GED (16 muestras) | 0.1848 | 0.1851 | -0.0003 | [-0.0021, +0.0017] | 0.47 | 0.47 | 3 | 479 |
| U-Net determinista | HM-IoU (100, rectangular) | 0.8562 | 0.8400 | +0.0161 | [+0.0078, +0.0239] | 9.9e-07 | 4e-06 | 3 | 479 |
| Prob. U-Net | HM-IoU (100, rectangular) | 0.8562 | 0.8817 | -0.0256 | [-0.0311, -0.0204] | 3.9e-44 | 2.7e-43 | 3 | 479 |
| SSN (rango 10) | HM-IoU (100, rectangular) | 0.8562 | 0.8967 | -0.0405 | [-0.0462, -0.0357] | 3.1e-73 | 3.1e-72 | 3 | 479 |
| Flow-SSN (T=10) | HM-IoU (100, rectangular) | 0.8562 | 0.8570 | -0.0008 | [-0.0037, +0.0019] | 0.0088 | 0.018 | 3 | 479 |
| Flow-SSN (T=50) | HM-IoU (100, rectangular) | 0.8562 | 0.8646 | -0.0085 | [-0.0116, -0.0056] | 0.002 | 0.0059 | 3 | 479 |
| FM estándar (U-Net iterada, T=8) | HM-IoU (100, rectangular) | 0.8562 | 0.8536 | +0.0026 | [-0.0015, +0.0059] | 6.4e-14 | 3.2e-13 | 3 | 479 |
| Caminito, 2 subpasos por cabeza | HM-IoU (100, rectangular) | 0.8562 | 0.8655 | -0.0094 | [-0.0107, -0.0082] | 1.8e-56 | 1.6e-55 | 3 | 479 |
| Caminito, 4 subpasos por cabeza | HM-IoU (100, rectangular) | 0.8562 | 0.8702 | -0.0141 | [-0.0161, -0.0122] | 9.9e-50 | 7.9e-49 | 3 | 479 |
| Caminito, 8 subpasos por cabeza | HM-IoU (100, rectangular) | 0.8562 | 0.8724 | -0.0162 | [-0.0189, -0.0136] | 2.2e-37 | 1.3e-36 | 3 | 479 |
| Caminito, entrenamiento local | HM-IoU (100, rectangular) | 0.8562 | 0.8556 | +0.0005 | [-0.0005, +0.0015] | 0.021 | 0.021 | 3 | 479 |
| U-Net determinista | HM-IoU (16, replicado) | 0.7647 | 0.7704 | -0.0058 | [-0.0112, -0.0005] | 0.075 | 0.15 | 3 | 479 |
| Prob. U-Net | HM-IoU (16, replicado) | 0.7647 | 0.3898 | +0.3749 | [+0.3617, +0.3874] | 7e-80 | 9.8e-79 | 3 | 479 |
| SSN (rango 10) | HM-IoU (16, replicado) | 0.7647 | 0.6908 | +0.0738 | [+0.0659, +0.0818] | 1.6e-47 | 2e-46 | 3 | 479 |
| Flow-SSN (T=10) | HM-IoU (16, replicado) | 0.7647 | 0.7563 | +0.0083 | [+0.0047, +0.0121] | 2.8e-11 | 1.4e-10 | 3 | 479 |
| Flow-SSN (T=50) | HM-IoU (16, replicado) | 0.7647 | 0.7501 | +0.0146 | [+0.0106, +0.0185] | 2.1e-20 | 1.9e-19 | 3 | 479 |
| FM estándar, T=1 | HM-IoU (16, replicado) | 0.7647 | 0.7704 | -0.0057 | [-0.0101, -0.0010] | 2.7e-05 | 8e-05 | 3 | 479 |
| FM estándar, T=2 | HM-IoU (16, replicado) | 0.7647 | 0.7557 | +0.0090 | [+0.0049, +0.0132] | 1.2e-09 | 4.7e-09 | 3 | 479 |
| FM estándar, T=4 | HM-IoU (16, replicado) | 0.7647 | 0.7536 | +0.0111 | [+0.0069, +0.0152] | 5.7e-16 | 4.6e-15 | 3 | 479 |
| FM estándar (U-Net iterada, T=8) | HM-IoU (16, replicado) | 0.7647 | 0.7501 | +0.0146 | [+0.0106, +0.0187] | 3.4e-26 | 3.7e-25 | 3 | 479 |
| FM estándar, T=16 | HM-IoU (16, replicado) | 0.7647 | 0.7451 | +0.0196 | [+0.0150, +0.0243] | 1.3e-31 | 1.6e-30 | 3 | 479 |
| Caminito, 2 subpasos por cabeza | HM-IoU (16, replicado) | 0.7647 | 0.7621 | +0.0026 | [+0.0019, +0.0033] | 6.8e-14 | 4.8e-13 | 3 | 479 |
| Caminito, 4 subpasos por cabeza | HM-IoU (16, replicado) | 0.7647 | 0.7583 | +0.0063 | [+0.0050, +0.0077] | 1.8e-22 | 1.8e-21 | 3 | 479 |
| Caminito, 8 subpasos por cabeza | HM-IoU (16, replicado) | 0.7647 | 0.7571 | +0.0075 | [+0.0053, +0.0098] | 2.6e-13 | 1.5e-12 | 3 | 479 |
| Caminito, entrenamiento local | HM-IoU (16, replicado) | 0.7647 | 0.7647 | -0.0001 | [-0.0016, +0.0014] | 0.98 | 0.98 | 3 | 479 |
| U-Net determinista | Dice (protocolo Flow-SSN) | 0.8581 | 0.8660 | -0.0079 | [-0.0134, -0.0032] | 7.5e-05 | 0.00075 | 3 | 479 |
| Prob. U-Net | Dice (protocolo Flow-SSN) | 0.8581 | 0.7126 | +0.1455 | [+0.1331, +0.1577] | 3.2e-64 | 4.4e-63 | 3 | 479 |
| SSN (rango 10) | Dice (protocolo Flow-SSN) | 0.8581 | 0.8132 | +0.0449 | [+0.0378, +0.0517] | 1.7e-42 | 2.2e-41 | 3 | 479 |
| Flow-SSN (T=10) | Dice (protocolo Flow-SSN) | 0.8581 | 0.8597 | -0.0016 | [-0.0067, +0.0034] | 0.25 | 0.99 | 3 | 479 |
| Flow-SSN (T=50) | Dice (protocolo Flow-SSN) | 0.8581 | 0.8606 | -0.0025 | [-0.0076, +0.0024] | 0.05 | 0.4 | 3 | 479 |
| FM estándar, T=1 | Dice (protocolo Flow-SSN) | 0.8581 | 0.8557 | +0.0024 | [-0.0035, +0.0083] | 0.91 | 1 | 3 | 479 |
| FM estándar, T=2 | Dice (protocolo Flow-SSN) | 0.8581 | 0.8546 | +0.0035 | [-0.0021, +0.0095] | 0.2 | 0.99 | 3 | 479 |
| FM estándar, T=4 | Dice (protocolo Flow-SSN) | 0.8581 | 0.8559 | +0.0022 | [-0.0038, +0.0082] | 0.69 | 1 | 3 | 479 |
| FM estándar (U-Net iterada, T=8) | Dice (protocolo Flow-SSN) | 0.8581 | 0.8593 | -0.0012 | [-0.0070, +0.0045] | 0.13 | 0.88 | 3 | 479 |
| FM estándar, T=16 | Dice (protocolo Flow-SSN) | 0.8581 | 0.8591 | -0.0010 | [-0.0072, +0.0049] | 0.32 | 0.99 | 3 | 479 |
| Caminito, 2 subpasos por cabeza | Dice (protocolo Flow-SSN) | 0.8581 | 0.8589 | -0.0008 | [-0.0014, -0.0003] | 0.00014 | 0.0013 | 3 | 479 |
| Caminito, 4 subpasos por cabeza | Dice (protocolo Flow-SSN) | 0.8581 | 0.8606 | -0.0025 | [-0.0036, -0.0015] | 4.4e-08 | 5.2e-07 | 3 | 479 |
| Caminito, 8 subpasos por cabeza | Dice (protocolo Flow-SSN) | 0.8581 | 0.8609 | -0.0028 | [-0.0050, -0.0006] | 8.1e-06 | 8.9e-05 | 3 | 479 |
| Caminito, entrenamiento local | Dice (protocolo Flow-SSN) | 0.8581 | 0.8590 | -0.0009 | [-0.0030, +0.0012] | 0.14 | 0.88 | 3 | 479 |
| U-Net determinista | Dice esperado (muestra vs. anotador) | 0.8276 | 0.8513 | -0.0237 | [-0.0280, -0.0196] | 2e-56 | 2e-55 | 3 | 479 |
| Prob. U-Net | Dice esperado (muestra vs. anotador) | 0.8276 | 0.4304 | +0.3971 | [+0.3866, +0.4066] | 3.7e-80 | 5.2e-79 | 3 | 479 |
| SSN (rango 10) | Dice esperado (muestra vs. anotador) | 0.8276 | 0.7358 | +0.0918 | [+0.0856, +0.0980] | 3e-72 | 3.6e-71 | 3 | 479 |
| Flow-SSN (T=10) | Dice esperado (muestra vs. anotador) | 0.8276 | 0.8185 | +0.0090 | [+0.0055, +0.0123] | 8.3e-21 | 4.2e-20 | 3 | 479 |
| Flow-SSN (T=50) | Dice esperado (muestra vs. anotador) | 0.8276 | 0.8085 | +0.0190 | [+0.0153, +0.0226] | 7.9e-46 | 5.5e-45 | 3 | 479 |
| FM estándar, T=1 | Dice esperado (muestra vs. anotador) | 0.8276 | 0.8357 | -0.0081 | [-0.0120, -0.0042] | 5.2e-20 | 2.1e-19 | 3 | 479 |
| FM estándar, T=2 | Dice esperado (muestra vs. anotador) | 0.8276 | 0.8263 | +0.0013 | [-0.0024, +0.0049] | 0.39 | 0.78 | 3 | 479 |
| FM estándar, T=4 | Dice esperado (muestra vs. anotador) | 0.8276 | 0.8220 | +0.0056 | [+0.0019, +0.0093] | 6.9e-07 | 2.1e-06 | 3 | 479 |
| FM estándar (U-Net iterada, T=8) | Dice esperado (muestra vs. anotador) | 0.8276 | 0.8158 | +0.0117 | [+0.0080, +0.0154] | 8e-30 | 4.8e-29 | 3 | 479 |
| FM estándar, T=16 | Dice esperado (muestra vs. anotador) | 0.8276 | 0.8086 | +0.0190 | [+0.0147, +0.0231] | 1.9e-48 | 1.5e-47 | 3 | 479 |
| Caminito, 2 subpasos por cabeza | Dice esperado (muestra vs. anotador) | 0.8276 | 0.8221 | +0.0055 | [+0.0049, +0.0060] | 4.4e-71 | 4.9e-70 | 3 | 479 |
| Caminito, 4 subpasos por cabeza | Dice esperado (muestra vs. anotador) | 0.8276 | 0.8162 | +0.0113 | [+0.0103, +0.0124] | 1.2e-73 | 1.6e-72 | 3 | 479 |
| Caminito, 8 subpasos por cabeza | Dice esperado (muestra vs. anotador) | 0.8276 | 0.8136 | +0.0140 | [+0.0123, +0.0158] | 1.9e-52 | 1.7e-51 | 3 | 479 |
| Caminito, entrenamiento local | Dice esperado (muestra vs. anotador) | 0.8276 | 0.8278 | -0.0002 | [-0.0016, +0.0010] | 0.84 | 0.84 | 3 | 479 |
| U-Net determinista | NCC incertidumbre vs. desacuerdo | 0.4753 | 0.5100 | -0.0347 | [-0.0444, -0.0247] | 1.3e-10 | 8e-10 | 3 | 479 |
| Prob. U-Net | NCC incertidumbre vs. desacuerdo | 0.4753 | 0.2155 | +0.2598 | [+0.2413, +0.2771] | 3.9e-69 | 5.5e-68 | 3 | 479 |
| SSN (rango 10) | NCC incertidumbre vs. desacuerdo | 0.4753 | 0.3645 | +0.1108 | [+0.0931, +0.1294] | 1.2e-25 | 9.8e-25 | 3 | 479 |
| Flow-SSN (T=10) | NCC incertidumbre vs. desacuerdo | 0.4753 | 0.4818 | -0.0065 | [-0.0148, +0.0019] | 0.044 | 0.13 | 3 | 479 |
| Flow-SSN (T=50) | NCC incertidumbre vs. desacuerdo | 0.4753 | 0.4926 | -0.0173 | [-0.0260, -0.0085] | 2.7e-05 | 0.00013 | 3 | 479 |
| FM estándar, T=1 | NCC incertidumbre vs. desacuerdo | 0.4753 | 0.3332 | +0.1421 | [+0.1300, +0.1549] | 2.1e-61 | 2.7e-60 | 3 | 479 |
| FM estándar, T=2 | NCC incertidumbre vs. desacuerdo | 0.4753 | 0.4178 | +0.0575 | [+0.0477, +0.0678] | 7.4e-29 | 6.6e-28 | 3 | 479 |
| FM estándar, T=4 | NCC incertidumbre vs. desacuerdo | 0.4753 | 0.4385 | +0.0368 | [+0.0273, +0.0468] | 1.1e-15 | 7.4e-15 | 3 | 479 |
| FM estándar (U-Net iterada, T=8) | NCC incertidumbre vs. desacuerdo | 0.4753 | 0.4836 | -0.0083 | [-0.0180, +0.0012] | 0.067 | 0.13 | 3 | 479 |
| FM estándar, T=16 | NCC incertidumbre vs. desacuerdo | 0.4753 | 0.4570 | +0.0183 | [+0.0086, +0.0287] | 2.5e-05 | 0.00013 | 3 | 479 |
| Caminito, 2 subpasos por cabeza | NCC incertidumbre vs. desacuerdo | 0.4753 | 0.4933 | -0.0180 | [-0.0199, -0.0159] | 1.9e-44 | 2.2e-43 | 3 | 479 |
| Caminito, 4 subpasos por cabeza | NCC incertidumbre vs. desacuerdo | 0.4753 | 0.5031 | -0.0278 | [-0.0312, -0.0244] | 1.8e-40 | 2e-39 | 3 | 479 |
| Caminito, 8 subpasos por cabeza | NCC incertidumbre vs. desacuerdo | 0.4753 | 0.5074 | -0.0321 | [-0.0370, -0.0273] | 2.2e-29 | 2.2e-28 | 3 | 479 |
| Caminito, entrenamiento local | NCC incertidumbre vs. desacuerdo | 0.4753 | 0.4760 | -0.0007 | [-0.0044, +0.0030] | 0.71 | 0.71 | 3 | 479 |
| U-Net determinista | Brier vs. etiqueta suave | 0.0228 | 0.0196 | +0.0032 | [+0.0015, +0.0051] | 1.4e-08 | 8.2e-08 | 3 | 479 |
| Prob. U-Net | Brier vs. etiqueta suave | 0.0228 | 0.0751 | -0.0523 | [-0.0560, -0.0486] | 1e-70 | 1.4e-69 | 3 | 479 |
| SSN (rango 10) | Brier vs. etiqueta suave | 0.0228 | 0.0266 | -0.0038 | [-0.0061, -0.0015] | 1.8e-20 | 1.7e-19 | 3 | 479 |
| Flow-SSN (T=10) | Brier vs. etiqueta suave | 0.0228 | 0.0228 | +0.0000 | [-0.0017, +0.0015] | 0.0068 | 0.027 | 3 | 479 |
| Flow-SSN (T=50) | Brier vs. etiqueta suave | 0.0228 | 0.0213 | +0.0015 | [-0.0001, +0.0031] | 6e-07 | 3e-06 | 3 | 479 |
| FM estándar, T=1 | Brier vs. etiqueta suave | 0.0228 | 0.0294 | -0.0066 | [-0.0087, -0.0047] | 1.5e-40 | 2e-39 | 3 | 479 |
| FM estándar, T=2 | Brier vs. etiqueta suave | 0.0228 | 0.0272 | -0.0044 | [-0.0063, -0.0027] | 3.9e-20 | 3.1e-19 | 3 | 479 |
| FM estándar, T=4 | Brier vs. etiqueta suave | 0.0228 | 0.0263 | -0.0035 | [-0.0053, -0.0020] | 2.2e-12 | 1.5e-11 | 3 | 479 |
| FM estándar (U-Net iterada, T=8) | Brier vs. etiqueta suave | 0.0228 | 0.0238 | -0.0010 | [-0.0026, +0.0004] | 0.16 | 0.32 | 3 | 479 |
| FM estándar, T=16 | Brier vs. etiqueta suave | 0.0228 | 0.0246 | -0.0018 | [-0.0035, -0.0003] | 0.03 | 0.089 | 3 | 479 |
| Caminito, 2 subpasos por cabeza | Brier vs. etiqueta suave | 0.0228 | 0.0219 | +0.0010 | [+0.0008, +0.0012] | 3.1e-33 | 3.4e-32 | 3 | 479 |
| Caminito, 4 subpasos por cabeza | Brier vs. etiqueta suave | 0.0228 | 0.0208 | +0.0020 | [+0.0016, +0.0025] | 6.6e-37 | 7.9e-36 | 3 | 479 |
| Caminito, 8 subpasos por cabeza | Brier vs. etiqueta suave | 0.0228 | 0.0203 | +0.0025 | [+0.0019, +0.0031] | 3.1e-26 | 3.1e-25 | 3 | 479 |
| Caminito, entrenamiento local | Brier vs. etiqueta suave | 0.0228 | 0.0233 | -0.0004 | [-0.0010, +0.0000] | 0.26 | 0.32 | 3 | 479 |
| U-Net determinista | Dice suave (mapa de probabilidad) | 0.8248 | 0.7957 | +0.0292 | [+0.0251, +0.0331] | 1.6e-57 | 1.3e-56 | 3 | 479 |
| Prob. U-Net | Dice suave (mapa de probabilidad) | 0.8248 | 0.3797 | +0.4451 | [+0.4274, +0.4628] | 6.6e-80 | 9.2e-79 | 3 | 479 |
| SSN (rango 10) | Dice suave (mapa de probabilidad) | 0.8248 | 0.6054 | +0.2194 | [+0.2019, +0.2364] | 1.2e-73 | 1.4e-72 | 3 | 479 |
| Flow-SSN (T=10) | Dice suave (mapa de probabilidad) | 0.8248 | 0.8138 | +0.0110 | [+0.0074, +0.0142] | 1.6e-31 | 8.2e-31 | 3 | 479 |
| Flow-SSN (T=50) | Dice suave (mapa de probabilidad) | 0.8248 | 0.8021 | +0.0227 | [+0.0190, +0.0264] | 4.8e-58 | 4.3e-57 | 3 | 479 |
| FM estándar, T=1 | Dice suave (mapa de probabilidad) | 0.8248 | 0.8302 | -0.0054 | [-0.0094, -0.0013] | 3.9e-14 | 1.6e-13 | 3 | 479 |
| FM estándar, T=2 | Dice suave (mapa de probabilidad) | 0.8248 | 0.8215 | +0.0033 | [-0.0005, +0.0073] | 0.84 | 1 | 3 | 479 |
| FM estándar, T=4 | Dice suave (mapa de probabilidad) | 0.8248 | 0.8172 | +0.0076 | [+0.0038, +0.0115] | 2.1e-09 | 6.2e-09 | 3 | 479 |
| FM estándar (U-Net iterada, T=8) | Dice suave (mapa de probabilidad) | 0.8248 | 0.8104 | +0.0144 | [+0.0105, +0.0182] | 9.4e-37 | 5.7e-36 | 3 | 479 |
| FM estándar, T=16 | Dice suave (mapa de probabilidad) | 0.8248 | 0.8026 | +0.0222 | [+0.0175, +0.0268] | 1.5e-55 | 1e-54 | 3 | 479 |
| Caminito, 2 subpasos por cabeza | Dice suave (mapa de probabilidad) | 0.8248 | 0.8190 | +0.0058 | [+0.0052, +0.0065] | 1.9e-69 | 1.9e-68 | 3 | 479 |
| Caminito, 4 subpasos por cabeza | Dice suave (mapa de probabilidad) | 0.8248 | 0.8129 | +0.0119 | [+0.0107, +0.0132] | 2.4e-74 | 3.1e-73 | 3 | 479 |
| Caminito, 8 subpasos por cabeza | Dice suave (mapa de probabilidad) | 0.8248 | 0.8093 | +0.0156 | [+0.0140, +0.0172] | 4.4e-71 | 4.8e-70 | 3 | 479 |
| Caminito, entrenamiento local | Dice suave (mapa de probabilidad) | 0.8248 | 0.8252 | -0.0004 | [-0.0019, +0.0010] | 0.73 | 1 | 3 | 479 |
