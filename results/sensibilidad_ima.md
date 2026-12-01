# IMA++: ¿cambian los resultados sin las imágenes de prueba de pacientes que también están en entrenamiento? (v2.5.1)

La partición oficial de IMA++ se estratificó por número de anotadores y acuerdo entre ellos, no por paciente. Aquí se repiten las comparaciones de `claims.md`, `estadistica_grupos.md` y `mecanismo.md` para IMA++ quitando imágenes de prueba. Mismas pruebas (bootstrap por imagen y Wilcoxon; bootstrap por paciente y Wilcoxon sobre las medias por paciente; IC jerárquico con semillas), mismas familias de Holm y mismas reglas: solo cambia qué imágenes de prueba entran. Caminito con su k elegido en validación (k = 8). No se reentrena ni se re-evalúa nada.

**Traslape** (la partición oficial (test.csv); los IDs de prueba son los de `grupos_ima.npz`, y los de entrenamiento y validación salen de los CSV de IMA++):

- 51 de 479 imágenes de prueba comparten paciente con alguna de las 1915 de entrenamiento o validación; 31 comparten lesión; 53 alguno de los dos.
- 314 imágenes de prueba no traen paciente y no se pueden revisar; de entrenamiento y validación, 605 de 1915 traen paciente.
- Coincide con el conteo de la v2.5.

**Regla fijada antes de correr (19 de noviembre de 2026):** La ventaja del caminito sobre Flow-SSN en GED(100) en IMA++ se considera robusta al traslape conocido de pacientes si, sin las imágenes de prueba que comparten paciente con entrenamiento o validación, el veredicto por paciente sigue siendo «mejor (significativo)»: IC 95% por paciente por debajo de 0 y p(Holm) < 0.05, la misma regla de claims.md. El IC con semillas se reporta aparte, como en la v2.5. Los otros subconjuntos son descriptivos; el de imágenes verificadas tiene poca potencia y no decide.

✅ «Todas» reproduce exactamente las 29 pruebas de IMA++ de estadistica_grupos.md (v2.5): mismas corridas, mismos grupos y mismos remuestreos.

## Subconjuntos

| Subconjunto | Imágenes | Pacientes (grupos) | Qué quita |
|---|---|---|---|
| Todas | 479 | 469 | nada: reproduce estadistica_grupos.md |
| Sin paciente compartido | 428 | 424 | las que comparten paciente con entrenamiento o validación |
| Sin paciente ni lesión compartidos | 426 | 422 | además, las que comparten lesión |
| Solo verificadas sin traslape | 114 | 110 | además, las que no traen paciente (no se pueden revisar) |

## Caminito contra cada rival, por subconjunto

Δ = caminito − rival (negativo favorece al caminito). Veredictos con las reglas de `claims.md`.

| Rival | Subconjunto | Δ | IC 95% por imagen | p(Holm) por imagen → veredicto | IC 95% por paciente | p(Holm) por paciente → veredicto | IC paciente + semillas |
|---|---|---|---|---|---|---|---|
| Flow-SSN (T=50) | Todas | -0.0069 | [-0.0117, -0.0023] | 0.00023 → ✅ mejor (significativo) | [-0.0116, -0.0026] | 0.00017 → ✅ mejor (significativo) | [-0.0134, -0.0012] |
| Flow-SSN (T=50) | Sin paciente compartido | -0.0074 | [-0.0129, -0.0024] | 0.00043 → ✅ mejor (significativo) | [-0.0126, -0.0024] | 0.00042 → ✅ mejor (significativo) | [-0.0149, -0.0009] |
| Flow-SSN (T=50) | Sin paciente ni lesión compartidos | -0.0073 | [-0.0125, -0.0023] | 0.0006 → ✅ mejor (significativo) | [-0.0125, -0.0024] | 0.00059 → ✅ mejor (significativo) | [-0.0143, -0.0007] |
| Flow-SSN (T=50) | Solo verificadas sin traslape | -0.0045 | [-0.0127, +0.0026] | 0.22 → ✅ no inferior | [-0.0121, +0.0030] | 0.2 → ✅ no inferior | [-0.0139, +0.0039] |
| FM estándar (U-Net iterada, T=8) | Todas | -0.0136 | [-0.0190, -0.0080] | 5.5e-10 → ✅ mejor (significativo) | [-0.0193, -0.0082] | 3.5e-10 → ✅ mejor (significativo) | [-0.0206, -0.0064] |
| FM estándar (U-Net iterada, T=8) | Sin paciente compartido | -0.0141 | [-0.0202, -0.0080] | 1.2e-08 → ✅ mejor (significativo) | [-0.0203, -0.0075] | 1e-08 → ✅ mejor (significativo) | [-0.0214, -0.0057] |
| FM estándar (U-Net iterada, T=8) | Sin paciente ni lesión compartidos | -0.0138 | [-0.0200, -0.0076] | 2.3e-08 → ✅ mejor (significativo) | [-0.0200, -0.0075] | 2e-08 → ✅ mejor (significativo) | [-0.0217, -0.0059] |
| FM estándar (U-Net iterada, T=8) | Solo verificadas sin traslape | -0.0126 | [-0.0210, -0.0047] | 0.0032 → ✅ mejor (significativo) | [-0.0210, -0.0049] | 0.0025 → ✅ mejor (significativo) | [-0.0225, -0.0040] |
| SSN (rango 10) | Todas | -0.0268 | [-0.0338, -0.0198] | 2.2e-15 → ✅ mejor (significativo) | [-0.0337, -0.0198] | 8.1e-15 → ✅ mejor (significativo) | [-0.0360, -0.0182] |
| SSN (rango 10) | Sin paciente compartido | -0.0270 | [-0.0345, -0.0191] | 2.6e-13 → ✅ mejor (significativo) | [-0.0343, -0.0191] | 3.5e-13 → ✅ mejor (significativo) | [-0.0365, -0.0174] |
| SSN (rango 10) | Sin paciente ni lesión compartidos | -0.0275 | [-0.0349, -0.0199] | 8.7e-14 → ✅ mejor (significativo) | [-0.0351, -0.0197] | 1.2e-13 → ✅ mejor (significativo) | [-0.0372, -0.0183] |
| SSN (rango 10) | Solo verificadas sin traslape | -0.0205 | [-0.0356, -0.0054] | 0.0061 → ✅ mejor (significativo) | [-0.0352, -0.0051] | 0.0082 → ✅ mejor (significativo) | [-0.0365, -0.0046] |
| Prob. U-Net | Todas | -0.2894 | [-0.3021, -0.2766] | 1.8e-76 → ✅ mejor (significativo) | [-0.3015, -0.2767] | 8.2e-75 → ✅ mejor (significativo) | [-0.3115, -0.2644] |
| Prob. U-Net | Sin paciente compartido | -0.2861 | [-0.2992, -0.2728] | 3.9e-68 → ✅ mejor (significativo) | [-0.2993, -0.2725] | 1.8e-67 → ✅ mejor (significativo) | [-0.3067, -0.2636] |
| Prob. U-Net | Sin paciente ni lesión compartidos | -0.2876 | [-0.3003, -0.2740] | 5.4e-68 → ✅ mejor (significativo) | [-0.3001, -0.2738] | 2.5e-67 → ✅ mejor (significativo) | [-0.3084, -0.2649] |
| Prob. U-Net | Solo verificadas sin traslape | -0.2876 | [-0.3142, -0.2610] | 8.6e-19 → ✅ mejor (significativo) | [-0.3151, -0.2602] | 4.1e-18 → ✅ mejor (significativo) | [-0.3423, -0.2279] |
| U-Net determinista | Todas | -0.1488 | [-0.1623, -0.1355] | 8.1e-76 → ✅ mejor (significativo) | [-0.1624, -0.1351] | 1.6e-74 → ✅ mejor (significativo) | [-0.1629, -0.1349] |
| U-Net determinista | Sin paciente compartido | -0.1542 | [-0.1695, -0.1403] | 7.1e-68 → ✅ mejor (significativo) | [-0.1698, -0.1401] | 1.8e-67 → ✅ mejor (significativo) | [-0.1709, -0.1398] |
| U-Net determinista | Sin paciente ni lesión compartidos | -0.1532 | [-0.1677, -0.1392] | 1.6e-67 → ✅ mejor (significativo) | [-0.1678, -0.1395] | 3.7e-67 → ✅ mejor (significativo) | [-0.1685, -0.1385] |
| U-Net determinista | Solo verificadas sin traslape | -0.1333 | [-0.1625, -0.1069] | 6e-18 → ✅ mejor (significativo) | [-0.1623, -0.1065] | 1e-17 → ✅ mejor (significativo) | [-0.1645, -0.1048] |
| FM estándar, T=16, GED(16) | Todas | -0.0063 | [-0.0122, +0.0001] | 0.0098 → ✅ no inferior | [-0.0127, -0.0004] | 0.0099 → ✅ mejor (significativo) | [-0.0146, +0.0021] |
| FM estándar, T=16, GED(16) | Sin paciente compartido | -0.0072 | [-0.0140, -0.0004] | 0.012 → ✅ mejor (significativo) | [-0.0142, +0.0001] | 0.013 → ✅ no inferior | [-0.0156, +0.0023] |
| FM estándar, T=16, GED(16) | Sin paciente ni lesión compartidos | -0.0073 | [-0.0140, -0.0002] | 0.0095 → ✅ mejor (significativo) | [-0.0144, -0.0002] | 0.011 → ✅ mejor (significativo) | [-0.0162, +0.0014] |
| FM estándar, T=16, GED(16) | Solo verificadas sin traslape | -0.0077 | [-0.0168, +0.0014] | 0.22 → ✅ no inferior | [-0.0170, +0.0017] | 0.23 → ✅ no inferior | [-0.0197, +0.0036] |

## Controles del mecanismo (cabeza compartida sobre d0, tipo DDP)

Δ = caminito − control (negativo favorece al caminito). Clases con la regla de `mecanismo.md` (misma calidad si todo el IC cae en ±0.005).

| Comparación | Subconjunto | Δ | IC 95% por imagen | p(Holm) por imagen → clase | IC 95% por paciente | p(Holm) por paciente → clase | IC paciente + semillas |
|---|---|---|---|---|---|---|---|
| Control: UNA cabeza compartida sobre d0 (tipo DDP), mismos pasos (k = 8) | Todas | +0.0039 | [+0.0009, +0.0068] | 0.0059 → gana el control | [+0.0009, +0.0070] | 0.006 → gana el control | [-0.0006, +0.0085] |
| Control: UNA cabeza compartida sobre d0 (tipo DDP), mismos pasos (k = 8) | Sin paciente compartido | +0.0042 | [+0.0011, +0.0076] | 0.015 → gana el control | [+0.0009, +0.0076] | 0.018 → gana el control | [-0.0008, +0.0095] |
| Control: UNA cabeza compartida sobre d0 (tipo DDP), mismos pasos (k = 8) | Sin paciente ni lesión compartidos | +0.0043 | [+0.0009, +0.0077] | 0.011 → gana el control | [+0.0011, +0.0075] | 0.013 → gana el control | [-0.0009, +0.0096] |
| Control: UNA cabeza compartida sobre d0 (tipo DDP), mismos pasos (k = 8) | Solo verificadas sin traslape | +0.0066 | [+0.0007, +0.0124] | 0.039 → gana el control | [+0.0008, +0.0127] | 0.054 → no concluyente | [-0.0001, +0.0141] |
| Control: UNA cabeza compartida sobre d0 (tipo DDP), mismo cómputo (k = 4) | Todas | +0.0006 | [-0.0025, +0.0036] | 0.31 → misma calidad | [-0.0026, +0.0037] | 0.32 → misma calidad | [-0.0042, +0.0055] |
| Control: UNA cabeza compartida sobre d0 (tipo DDP), mismo cómputo (k = 4) | Sin paciente compartido | +0.0009 | [-0.0024, +0.0044] | 0.41 → misma calidad | [-0.0026, +0.0043] | 0.43 → misma calidad | [-0.0044, +0.0064] |
| Control: UNA cabeza compartida sobre d0 (tipo DDP), mismo cómputo (k = 4) | Sin paciente ni lesión compartidos | +0.0010 | [-0.0025, +0.0046] | 0.34 → misma calidad | [-0.0023, +0.0044] | 0.36 → misma calidad | [-0.0043, +0.0065] |
| Control: UNA cabeza compartida sobre d0 (tipo DDP), mismo cómputo (k = 4) | Solo verificadas sin traslape | +0.0013 | [-0.0051, +0.0070] | 0.3 → no concluyente | [-0.0050, +0.0072] | 0.34 → no concluyente | [-0.0054, +0.0082] |

## Lectura

- ✅ **La ventaja sobre Flow-SSN se mantiene** según la regla: sin las 51 imágenes que comparten paciente (428 imágenes, 424 pacientes), Δ (caminito − Flow-SSN) en GED(100) = -0.0074, IC por paciente [-0.0126, -0.0024], p(Holm) = 0.00042 → ✅ mejor (significativo) (con todas: -0.0069, IC por paciente [-0.0116, -0.0026]).
  - Con semillas: [-0.0149, -0.0009] → también por debajo de 0.
- Solo con las 114 imágenes verificadas sin traslape (110 pacientes): Δ = -0.0045, IC por paciente [-0.0121, +0.0030], con semillas [-0.0139, +0.0039]. Descriptivo: con menos imágenes el IC es más ancho y no decide.
- Cambios de veredicto por paciente frente a todas las imágenes: FM estándar, T=16, GED(16) (sin paciente compartido): ✅ mejor (significativo) → ✅ no inferior.
