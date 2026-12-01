# Robustez: imágenes del mismo paciente o serie no son independientes (v2.5)

Los IC de `claims.md` remuestrean imágenes como si fueran independientes, pero varios cortes o recortes salen del mismo paciente. Aquí se remuestrean **grupos enteros** (paciente o serie de TC; para REFUGE no tenemos identificadores de paciente y cada imagen es su propio grupo). La p es de Wilcoxon sobre la media de Δ en cada grupo, con Holm sobre las mismas familias que `claims.md` (por dataset y métrica) y `mecanismo.md` (por dataset). El **IC jerárquico** además remuestrea, por separado, las semillas de cada método: suma la variación del entrenamiento (con 3 semillas es una aproximación gruesa). Los veredictos usan las mismas reglas que `claims.md` y `mecanismo.md`.


## LIDC-IDRI · grupos: serie de TC · 175 grupos en 2988 imágenes de prueba

Fuente: pickle de Knegt: series_uid de cada corte de prueba.

| Caminito contra | Métrica | Δ | IC 95% por imagen → veredicto | IC 95% por grupo | p(Holm) por grupo | Veredicto por grupo | IC jerárquico (grupos + semillas) |
|---|---|---|---|---|---|---|---|
| Flow-SSN (T=50) | GED 100 | -0.0056 | [-0.0087, -0.0026] → ✅ mejor (significativo) | [-0.0109, -0.0009] | 0.029 | ✅ mejor (significativo) | [-0.0122, +0.0006] |
| Flow-SSN (T=50) | GED 16 | -0.0128 | [-0.0177, -0.0081] → ✅ mejor (significativo) | [-0.0180, -0.0075] | 0.00042 | ✅ mejor (significativo) | [-0.0200, -0.0060] |
| FM estándar (U-Net iterada, T=8) | GED 100 | -0.0179 | [-0.0210, -0.0148] → ✅ mejor (significativo) | [-0.0252, -0.0103] | 0.00054 | ✅ mejor (significativo) | [-0.0256, -0.0100] |
| FM estándar (U-Net iterada, T=8) | GED 16 | -0.0185 | [-0.0225, -0.0147] → ✅ mejor (significativo) | [-0.0257, -0.0109] | 0.0016 | ✅ mejor (significativo) | [-0.0265, -0.0105] |
| SSN (rango 10) | GED 100 | -0.0320 | [-0.0372, -0.0265] → ✅ mejor (significativo) | [-0.0427, -0.0215] | 3.3e-06 | ✅ mejor (significativo) | [-0.0436, -0.0210] |
| SSN (rango 10) | GED 16 | -0.0380 | [-0.0442, -0.0314] → ✅ mejor (significativo) | [-0.0492, -0.0268] | 4.1e-08 | ✅ mejor (significativo) | [-0.0500, -0.0259] |
| Prob. U-Net | GED 100 | -0.0508 | [-0.0568, -0.0450] → ✅ mejor (significativo) | [-0.0665, -0.0354] | 7.7e-14 | ✅ mejor (significativo) | [-0.0675, -0.0352] |
| Prob. U-Net | GED 16 | -0.0610 | [-0.0677, -0.0541] → ✅ mejor (significativo) | [-0.0771, -0.0450] | 8.5e-15 | ✅ mejor (significativo) | [-0.0777, -0.0448] |
| U-Net determinista | GED 100 | -0.4122 | [-0.4244, -0.4003] → ✅ mejor (significativo) | [-0.4369, -0.3876] | 2.3e-29 | ✅ mejor (significativo) | [-0.4422, -0.3841] |
| U-Net determinista | GED 16 | -0.3868 | [-0.3992, -0.3747] → ✅ mejor (significativo) | [-0.4116, -0.3629] | 3.5e-29 | ✅ mejor (significativo) | [-0.4168, -0.3595] |
| FM estándar, T=16 | GED 16 | -0.0177 | [-0.0226, -0.0125] → ✅ mejor (significativo) | [-0.0249, -0.0104] | 8.6e-05 | ✅ mejor (significativo) | [-0.0251, -0.0102] |

**Controles del mecanismo** (Δ = caminito − control en GED 100):

| Control | k (control) | Comparación | Δ | Clase por imagen | IC 95% por grupo | p(Holm) por grupo | Clase por grupo | IC jerárquico |
|---|---|---|---|---|---|---|---|---|
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 1 | mismos pasos | +0.0089 | gana el control | [+0.0037, +0.0138] | 0.0012 | gana el control | [+0.0026, +0.0152] |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 2 | mismos pasos | +0.0065 | gana el control | [+0.0018, +0.0112] | 0.0031 | gana el control | [+0.0006, +0.0123] |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 4 | mismos pasos | +0.0063 | gana el control | [+0.0015, +0.0111] | 0.0065 | gana el control | [+0.0001, +0.0123] |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 8 ★ | mismos pasos | +0.0059 | gana el control | [+0.0011, +0.0110] | 0.0099 | gana el control | [-0.0004, +0.0122] |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 4 | mismo cómputo | +0.0029 | no concluyente | [-0.0025, +0.0085] | 0.083 | no concluyente | [-0.0039, +0.0096] |
| Control: 4 cabezas por tramo, todas sobre d0 | 1 | mismos pasos | -0.0069 | gana el caminito | [-0.0121, -0.0017] | 0.66 | no concluyente | [-0.0188, +0.0030] |
| Control: 4 cabezas por tramo, todas sobre d0 | 2 | mismos pasos | +0.0050 | gana el control | [+0.0005, +0.0094] | 0.0042 | gana el control | [-0.0028, +0.0116] |
| Control: 4 cabezas por tramo, todas sobre d0 | 4 | mismos pasos | +0.0085 | gana el control | [+0.0043, +0.0126] | 4.4e-05 | gana el control | [+0.0027, +0.0140] |
| Control: 4 cabezas por tramo, todas sobre d0 | 8 ★ | mismos pasos | +0.0093 | gana el control | [+0.0051, +0.0133] | 5.7e-05 | gana el control | [+0.0039, +0.0144] |
| Control: 4 cabezas por tramo, todas sobre d0 | 4 | mismo cómputo | +0.0052 | gana el control | [+0.0002, +0.0101] | 0.0042 | gana el control | [-0.0015, +0.0112] |
| Control: mismos sitios en orden inverso (fino→grueso) | 1 | mismos pasos | -0.0555 | gana el caminito | [-0.0673, -0.0440] | 4.3e-19 | gana el caminito | [-0.0677, -0.0433] |
| Control: mismos sitios en orden inverso (fino→grueso) | 2 | mismos pasos | -0.0555 | gana el caminito | [-0.0661, -0.0455] | 7.7e-21 | gana el caminito | [-0.0663, -0.0450] |
| Control: mismos sitios en orden inverso (fino→grueso) | 4 | mismos pasos | -0.0580 | gana el caminito | [-0.0688, -0.0479] | 9.9e-22 | gana el caminito | [-0.0688, -0.0477] |
| Control: mismos sitios en orden inverso (fino→grueso) | 8 ★ | mismos pasos | -0.0620 | gana el caminito | [-0.0730, -0.0518] | 8.8e-23 | gana el caminito | [-0.0732, -0.0513] |
| Caminito: cabezas de 16 canales | 1 | mismos pasos | +0.0013 | misma calidad | [-0.0006, +0.0032] | 0.74 | misma calidad | [-0.0054, +0.0080] |
| Caminito: cabezas de 16 canales | 2 | mismos pasos | -0.0002 | misma calidad | [-0.0020, +0.0014] | 1 | misma calidad | [-0.0038, +0.0037] |
| Caminito: cabezas de 16 canales | 4 | mismos pasos | -0.0004 | misma calidad | [-0.0022, +0.0012] | 1 | misma calidad | [-0.0033, +0.0025] |
| Caminito: cabezas de 16 canales | 8 ★ | mismos pasos | -0.0007 | misma calidad | [-0.0025, +0.0010] | 1 | misma calidad | [-0.0035, +0.0021] |

★ = el k elegido en validación para el caminito (k=8); la regla del mecanismo se aplica a esas filas.

## LIDC-IDRI (recortes HPU) · grupos: paciente · 103 grupos en 1980 imágenes de prueba

Fuente: carpeta de paciente de cada recorte de prueba (lidc_crops de DeepMind).

| Caminito contra | Métrica | Δ | IC 95% por imagen → veredicto | IC 95% por grupo | p(Holm) por grupo | Veredicto por grupo | IC jerárquico (grupos + semillas) |
|---|---|---|---|---|---|---|---|
| Flow-SSN (T=50) | GED 100 | -0.0018 | [-0.0061, +0.0025] → ✅ no inferior | [-0.0131, +0.0075] | 0.5 | ✅ no inferior | [-0.0166, +0.0115] |
| Flow-SSN (T=50) | GED 16 | -0.0037 | [-0.0094, +0.0020] → ✅ no inferior | [-0.0148, +0.0062] | 0.13 | ✅ no inferior | [-0.0186, +0.0102] |
| FM estándar (U-Net iterada, T=8) | GED 100 | -0.0281 | [-0.0336, -0.0229] → ✅ mejor (significativo) | [-0.0424, -0.0140] | 0.0023 | ✅ mejor (significativo) | [-0.0453, -0.0128] |
| FM estándar (U-Net iterada, T=8) | GED 16 | -0.0290 | [-0.0348, -0.0234] → ✅ mejor (significativo) | [-0.0427, -0.0150] | 0.00099 | ✅ mejor (significativo) | [-0.0459, -0.0139] |
| SSN (rango 10) | GED 100 | -0.0405 | [-0.0473, -0.0337] → ✅ mejor (significativo) | [-0.0593, -0.0199] | 9.4e-06 | ✅ mejor (significativo) | [-0.0605, -0.0192] |
| SSN (rango 10) | GED 16 | -0.0458 | [-0.0535, -0.0382] → ✅ mejor (significativo) | [-0.0640, -0.0255] | 1.5e-06 | ✅ mejor (significativo) | [-0.0660, -0.0245] |
| Prob. U-Net | GED 100 | -0.0639 | [-0.0729, -0.0553] → ✅ mejor (significativo) | [-0.0912, -0.0369] | 1.3e-08 | ✅ mejor (significativo) | [-0.1172, -0.0189] |
| Prob. U-Net | GED 16 | -0.0692 | [-0.0789, -0.0600] → ✅ mejor (significativo) | [-0.0984, -0.0404] | 4.6e-09 | ✅ mejor (significativo) | [-0.1250, -0.0224] |
| U-Net determinista | GED 100 | -0.4385 | [-0.4550, -0.4223] → ✅ mejor (significativo) | [-0.4757, -0.4015] | 2.1e-17 | ✅ mejor (significativo) | [-0.4775, -0.4018] |
| U-Net determinista | GED 16 | -0.4097 | [-0.4261, -0.3938] → ✅ mejor (significativo) | [-0.4458, -0.3740] | 2.6e-17 | ✅ mejor (significativo) | [-0.4484, -0.3742] |
| FM estándar, T=16 | GED 16 | -0.0140 | [-0.0203, -0.0077] → ✅ mejor (significativo) | [-0.0265, -0.0020] | 0.13 | ✅ no inferior | [-0.0301, -0.0001] |

**Controles del mecanismo** (Δ = caminito − control en GED 100):

| Control | k (control) | Comparación | Δ | Clase por imagen | IC 95% por grupo | p(Holm) por grupo | Clase por grupo | IC jerárquico |
|---|---|---|---|---|---|---|---|---|
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 1 | mismos pasos | +0.0099 | gana el control | [-0.0023, +0.0211] | 0.032 | no concluyente | [-0.0043, +0.0220] |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 2 | mismos pasos | +0.0015 | no concluyente | [-0.0102, +0.0106] | 0.61 | no concluyente | [-0.0116, +0.0116] |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 4 ★ | mismos pasos | -0.0015 | no concluyente | [-0.0133, +0.0074] | 0.69 | no concluyente | [-0.0148, +0.0081] |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 8 | mismos pasos | -0.0029 | no concluyente | [-0.0144, +0.0058] | 0.69 | no concluyente | [-0.0153, +0.0065] |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 2 | mismo cómputo | -0.0113 | gana el caminito | [-0.0236, -0.0017] | 0.084 | no concluyente | [-0.0249, -0.0009] |
| Caminito: cabezas de 16 canales | 1 | mismos pasos | +0.0124 | gana el control | [+0.0065, +0.0182] | 0.00011 | gana el control | [+0.0065, +0.0182] |
| Caminito: cabezas de 16 canales | 2 | mismos pasos | +0.0041 | gana el control | [-0.0007, +0.0091] | 0.028 | no concluyente | [-0.0007, +0.0091] |
| Caminito: cabezas de 16 canales | 4 ★ | mismos pasos | +0.0021 | no concluyente | [-0.0028, +0.0073] | 0.057 | no concluyente | [-0.0028, +0.0073] |

★ = el k elegido en validación para el caminito (k=4); la regla del mecanismo se aplica a esas filas.

## REFUGE-MultiRater · grupos: imagen (sin grupos) · 400 grupos en 400 imágenes de prueba

| Caminito contra | Métrica | Δ | IC 95% por imagen → veredicto | IC 95% por grupo | p(Holm) por grupo | Veredicto por grupo | IC jerárquico (grupos + semillas) |
|---|---|---|---|---|---|---|---|
| Flow-SSN (T=50) | GED 100 | +0.0072 | [+0.0050, +0.0094] → ❌ peor (significativo) | [+0.0050, +0.0094] | 1.2e-12 | ❌ peor (significativo) | [+0.0028, +0.0117] |
| Flow-SSN (T=50) | GED 16 | +0.0073 | [+0.0044, +0.0101] → ❌ peor (significativo) | [+0.0044, +0.0101] | 1.2e-06 | ❌ peor (significativo) | [+0.0023, +0.0122] |
| FM estándar (U-Net iterada, T=8) | GED 100 | +0.0012 | [-0.0012, +0.0038] → ✅ no inferior | [-0.0013, +0.0036] | 0.93 | ✅ no inferior | [-0.0028, +0.0053] |
| FM estándar (U-Net iterada, T=8) | GED 16 | +0.0026 | [-0.0002, +0.0056] → ✅ no inferior | [-0.0003, +0.0054] | 0.65 | ✅ no inferior | [-0.0015, +0.0069] |
| SSN (rango 10) | GED 100 | +0.0074 | [+0.0049, +0.0101] → ❌ peor (significativo) | [+0.0049, +0.0100] | 4.2e-08 | ❌ peor (significativo) | [+0.0041, +0.0108] |
| SSN (rango 10) | GED 16 | +0.0080 | [+0.0048, +0.0110] → ❌ peor (significativo) | [+0.0049, +0.0112] | 5.9e-06 | ❌ peor (significativo) | [+0.0033, +0.0128] |
| Prob. U-Net | GED 100 | -0.0696 | [-0.0738, -0.0653] → ✅ mejor (significativo) | [-0.0737, -0.0653] | 2.4e-64 | ✅ mejor (significativo) | [-0.0851, -0.0557] |
| Prob. U-Net | GED 16 | -0.0838 | [-0.0896, -0.0783] → ✅ mejor (significativo) | [-0.0892, -0.0782] | 2.1e-63 | ✅ mejor (significativo) | [-0.1002, -0.0673] |
| U-Net determinista | GED 100 | -0.2097 | [-0.2156, -0.2041] → ✅ mejor (significativo) | [-0.2155, -0.2041] | 2.7e-66 | ✅ mejor (significativo) | [-0.2169, -0.2023] |
| U-Net determinista | GED 16 | -0.1893 | [-0.1951, -0.1837] → ✅ mejor (significativo) | [-0.1949, -0.1839] | 3.9e-66 | ✅ mejor (significativo) | [-0.1965, -0.1821] |
| FM estándar, T=16 | GED 16 | +0.0099 | [+0.0070, +0.0131] → ❌ peor (significativo) | [+0.0069, +0.0130] | 7.8e-10 | ❌ peor (significativo) | [+0.0052, +0.0148] |

**Controles del mecanismo** (Δ = caminito − control en GED 100):

| Control | k (control) | Comparación | Δ | Clase por imagen | IC 95% por grupo | p(Holm) por grupo | Clase por grupo | IC jerárquico |
|---|---|---|---|---|---|---|---|---|
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 1 | mismos pasos | -0.0028 | no concluyente | [-0.0055, -0.0000] | 0.00031 | gana el caminito | [-0.0065, +0.0011] |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 2 ★ | mismos pasos | -0.0022 | misma calidad | [-0.0048, +0.0004] | 0.0013 | misma calidad | [-0.0069, +0.0026] |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 4 | mismos pasos | -0.0020 | misma calidad | [-0.0046, +0.0006] | 0.0015 | misma calidad | [-0.0082, +0.0049] |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 8 | mismos pasos | -0.0004 | misma calidad | [-0.0031, +0.0023] | 0.023 | misma calidad | [-0.0072, +0.0077] |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 1 | mismo cómputo | -0.0098 | gana el caminito | [-0.0126, -0.0071] | 4e-17 | gana el caminito | [-0.0138, -0.0058] |
| Control: 4 cabezas por tramo, todas sobre d0 | 1 | mismos pasos | -0.0056 | gana el caminito | [-0.0086, -0.0026] | 1.5e-07 | gana el caminito | [-0.0092, -0.0021] |
| Control: 4 cabezas por tramo, todas sobre d0 | 2 ★ | mismos pasos | -0.0037 | gana el caminito | [-0.0066, -0.0009] | 0.00031 | gana el caminito | [-0.0081, +0.0010] |
| Control: 4 cabezas por tramo, todas sobre d0 | 4 | mismos pasos | -0.0029 | no concluyente | [-0.0056, -0.0001] | 0.0019 | gana el caminito | [-0.0087, +0.0034] |
| Control: 4 cabezas por tramo, todas sobre d0 | 8 | mismos pasos | -0.0009 | misma calidad | [-0.0039, +0.0021] | 0.026 | misma calidad | [-0.0073, +0.0059] |
| Control: 4 cabezas por tramo, todas sobre d0 | 1 | mismo cómputo | -0.0127 | gana el caminito | [-0.0157, -0.0097] | 9.7e-20 | gana el caminito | [-0.0165, -0.0091] |
| Control: mismos sitios en orden inverso (fino→grueso) | 1 | mismos pasos | -0.0227 | gana el caminito | [-0.0264, -0.0188] | 2.8e-33 | gana el caminito | [-0.0288, -0.0157] |
| Control: mismos sitios en orden inverso (fino→grueso) | 2 ★ | mismos pasos | -0.0141 | gana el caminito | [-0.0177, -0.0104] | 3.5e-19 | gana el caminito | [-0.0197, -0.0080] |
| Control: mismos sitios en orden inverso (fino→grueso) | 4 | mismos pasos | -0.0099 | gana el caminito | [-0.0134, -0.0061] | 4.1e-11 | gana el caminito | [-0.0154, -0.0038] |
| Control: mismos sitios en orden inverso (fino→grueso) | 8 | mismos pasos | -0.0064 | gana el caminito | [-0.0100, -0.0028] | 1.4e-06 | gana el caminito | [-0.0117, -0.0010] |

★ = el k elegido en validación para el caminito (k=2); la regla del mecanismo se aplica a esas filas.

## IMA++ (ISIC) · grupos: paciente · 469 grupos en 479 imágenes de prueba

Fuente: metadatos de IMA++ (Zenodo) y del ISIC Archive: patient_id y lesion_id (sin patient_id, la imagen cuenta por su lesión o por sí sola). 314 imágenes sin paciente cuentan por su lesión o solas.

**Partición:** 51 de 479 imágenes de prueba comparten paciente con entrenamiento o validación (31 comparten lesión); 314 no traen paciente y no se pudieron revisar. Es una propiedad de la partición usada, no de este análisis: decirlo en Limitaciones.

| Caminito contra | Métrica | Δ | IC 95% por imagen → veredicto | IC 95% por grupo | p(Holm) por grupo | Veredicto por grupo | IC jerárquico (grupos + semillas) |
|---|---|---|---|---|---|---|---|
| Flow-SSN (T=50) | GED 100 | -0.0069 | [-0.0117, -0.0023] → ✅ mejor (significativo) | [-0.0116, -0.0026] | 0.00017 | ✅ mejor (significativo) | [-0.0134, -0.0012] |
| Flow-SSN (T=50) | GED 16 | -0.0060 | [-0.0115, -0.0003] → ✅ mejor (significativo) | [-0.0115, -0.0009] | 0.041 | ✅ mejor (significativo) | [-0.0129, +0.0003] |
| FM estándar (U-Net iterada, T=8) | GED 100 | -0.0136 | [-0.0190, -0.0080] → ✅ mejor (significativo) | [-0.0193, -0.0082] | 3.5e-10 | ✅ mejor (significativo) | [-0.0206, -0.0064] |
| FM estándar (U-Net iterada, T=8) | GED 16 | -0.0118 | [-0.0178, -0.0053] → ✅ mejor (significativo) | [-0.0180, -0.0057] | 3e-05 | ✅ mejor (significativo) | [-0.0195, -0.0046] |
| SSN (rango 10) | GED 100 | -0.0268 | [-0.0338, -0.0198] → ✅ mejor (significativo) | [-0.0337, -0.0198] | 8.1e-15 | ✅ mejor (significativo) | [-0.0360, -0.0182] |
| SSN (rango 10) | GED 16 | -0.0339 | [-0.0419, -0.0260] → ✅ mejor (significativo) | [-0.0419, -0.0258] | 5.1e-16 | ✅ mejor (significativo) | [-0.0446, -0.0238] |
| Prob. U-Net | GED 100 | -0.2894 | [-0.3021, -0.2766] → ✅ mejor (significativo) | [-0.3015, -0.2767] | 8.2e-75 | ✅ mejor (significativo) | [-0.3115, -0.2644] |
| Prob. U-Net | GED 16 | -0.3162 | [-0.3306, -0.3006] → ✅ mejor (significativo) | [-0.3309, -0.3015] | 1.1e-74 | ✅ mejor (significativo) | [-0.3382, -0.2924] |
| U-Net determinista | GED 100 | -0.1488 | [-0.1623, -0.1355] → ✅ mejor (significativo) | [-0.1624, -0.1351] | 1.6e-74 | ✅ mejor (significativo) | [-0.1629, -0.1349] |
| U-Net determinista | GED 16 | -0.1345 | [-0.1480, -0.1218] → ✅ mejor (significativo) | [-0.1486, -0.1211] | 1.2e-69 | ✅ mejor (significativo) | [-0.1491, -0.1207] |
| FM estándar, T=16 | GED 16 | -0.0063 | [-0.0122, +0.0001] → ✅ no inferior | [-0.0127, -0.0004] | 0.0099 | ✅ mejor (significativo) | [-0.0146, +0.0021] |

**Controles del mecanismo** (Δ = caminito − control en GED 100):

| Control | k (control) | Comparación | Δ | Clase por imagen | IC 95% por grupo | p(Holm) por grupo | Clase por grupo | IC jerárquico |
|---|---|---|---|---|---|---|---|---|
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 1 | mismos pasos | +0.0080 | gana el control | [+0.0047, +0.0115] | 4e-08 | gana el control | [+0.0020, +0.0141] |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 2 | mismos pasos | +0.0048 | gana el control | [+0.0015, +0.0081] | 0.0012 | gana el control | [-0.0008, +0.0104] |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 4 | mismos pasos | +0.0039 | gana el control | [+0.0009, +0.0070] | 0.0023 | gana el control | [-0.0011, +0.0089] |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 8 ★ | mismos pasos | +0.0039 | gana el control | [+0.0009, +0.0070] | 0.006 | gana el control | [-0.0006, +0.0085] |
| Control: UNA cabeza compartida sobre d0 (tipo DDP) | 4 | mismo cómputo | +0.0006 | misma calidad | [-0.0026, +0.0037] | 0.32 | misma calidad | [-0.0042, +0.0055] |

★ = el k elegido en validación para el caminito (k=8); la regla del mecanismo se aplica a esas filas.

## Resumen

- Grupos: LIDC-IDRI 175 (serie de TC) en 2988 imágenes; LIDC-IDRI (recortes HPU) 103 (paciente) en 1980 imágenes; IMA++ (ISIC) 469 (paciente) en 479 imágenes.
- Cambia al agrupar: LIDC-IDRI (recortes HPU), vs FM estándar, T=16, GED 16: ✅ mejor (significativo) → ✅ no inferior al agrupar.
- Cambia al agrupar: IMA++ (ISIC), vs FM estándar, T=16, GED 16: ✅ no inferior → ✅ mejor (significativo) al agrupar.
- Diferencias que dejan de ser claras al sumar la variación entre semillas (el IC jerárquico cruza 0): LIDC-IDRI, vs Flow-SSN (T=50), GED 100; IMA++ (ISIC), vs Flow-SSN (T=50), GED 16; IMA++ (ISIC), vs FM estándar, T=16, GED 16.
- REFUGE-MultiRater: sin grupos (no tenemos identificadores de paciente); el IC por grupo es el mismo bootstrap por imagen y solo el jerárquico agrega la variación entre semillas.
- IMA++ (ISIC): 51 de 479 imágenes de prueba comparten paciente con entrenamiento o validación (propiedad de la partición; va en Limitaciones).
