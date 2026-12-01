# ¿Qué claims sostienen los datos?

Generado automáticamente. Margen de no inferioridad en GED: 0.01. Un claim se marca ✅ solo si se cumple en el dataset correspondiente con la prueba indicada.


## LIDC-IDRI (semillas del caminito: 3)

- GED(100) de Caminito (nuestro): decoder: **0.2175 ± 0.0031**, con 55.2 GMACs por imagen para 100 muestras (0.50 por muestra extra).
- Posición por GED entre 7 métodos entrenados: **4**. Mejor: Flow-SSN (T=50) (0.1891).
- vs FM estándar (U-Net iterada, T=8): ΔGED = +0.0162 [+0.0126, +0.0198], p(Holm) = 7.2e-20 → ❌ peor (significativo); el otro cuesta **79.4×** lo nuestro.
- vs Flow-SSN (T=50): ΔGED = +0.0285 [+0.0241, +0.0325], p(Holm) = 3.3e-30 → ❌ peor (significativo); el otro cuesta **69.5×** lo nuestro.
- vs SSN (rango 10): ΔGED = +0.0021 [-0.0029, +0.0075], p(Holm) = 0.65 → ✅ no inferior (solo con el margen de 0.01); el otro cuesta 0.10× (más barato).
- vs Prob. U-Net: ΔGED = -0.0167 [-0.0243, -0.0094], p(Holm) = 5.5e-16 → ✅ mejor (significativo); el otro cuesta 0.25× (más barato).
- vs U-Net determinista: ΔGED = -0.3781 [-0.3896, -0.3665], p(Holm) = 0 → ✅ mejor (significativo); el otro cuesta 0.10× (más barato).
- Frente de Pareto (GED vs. costo con 100 muestras, contra los rivales): Flow-SSN (T=50), SSN (rango 10), U-Net determinista → ❌ NO está en el frente.
- Entrenamiento local: ΔGED (global − local) = -0.0045 [-0.0063, -0.0030]; memoria de activaciones por paso 1696 MB vs 3814 MB (56% menos; pico total 3223 vs 5341 MB).
- Anytime (Dice de la máscara estimada tras cada cabeza): 0.704, 0.690, 0.681, 0.679.

**Contra lo publicado** (protocolos no idénticos; sirve de orientación, no como prueba):

- Publicado, GED(16): NADS (preprint) 0.172, GMM_NF† 0.196, Flow-SSN T=250 0.207, Flow-SSN T=50 0.210, CCDM 0.212, MoSE 0.218, P²SAM 0.218, CIMD 0.234, Prob. U-Net 0.287. Aquí: Caminito (nuestro): decoder 0.242, Flow-SSN (T=50) 0.222, FM estándar (U-Net iterada, T=8) 0.227.
- Publicado, GED(100): NADS (preprint) 0.164, Flow-SSN T=50 0.182, CCDM† 0.183, GMM_NF† 0.184, MoSE 0.189, JProbUNet 0.206, P²SAM 0.216, PHiSeg 0.225, SSN 0.225, Prob. U-Net 0.252, U-Net 0.676. Aquí: Caminito (nuestro): decoder 0.218, Flow-SSN (T=50) 0.189, FM estándar (U-Net iterada, T=8) 0.201.
- Control de la reimplementación: nuestro Flow-SSN da GED(100) 0.189 vs 0.182 publicado (diferencia +0.007). Están cerca: el protocolo es comparable.

**Con el número de subpasos elegido en validación** (Caminito, 8 subpasos por cabeza; se elige con el GED de validación, sin mirar la prueba):

- GED(100) de Caminito, 8 subpasos por cabeza: **0.1834 ± 0.0006**, con 403 GMACs por imagen para 100 muestras (3.98 por muestra extra).
- Posición por GED entre 8 métodos entrenados: **1**. Mejor: Caminito, 8 subpasos por cabeza (0.1834).
- vs FM estándar (U-Net iterada, T=8): ΔGED = -0.0179 [-0.0210, -0.0148], p(Holm) = 4.7e-36 → ✅ mejor (significativo); el otro cuesta **10.9×** lo nuestro.
- vs Flow-SSN (T=50): ΔGED = -0.0056 [-0.0087, -0.0026], p(Holm) = 3.9e-10 → ✅ mejor (significativo); el otro cuesta **9.5×** lo nuestro.
- vs SSN (rango 10): ΔGED = -0.0320 [-0.0372, -0.0265], p(Holm) = 1e-40 → ✅ mejor (significativo); el otro cuesta 0.01× (más barato).
- vs Prob. U-Net: ΔGED = -0.0508 [-0.0568, -0.0450], p(Holm) = 1.8e-78 → ✅ mejor (significativo); el otro cuesta 0.03× (más barato).
- vs U-Net determinista: ΔGED = -0.4122 [-0.4244, -0.4003], p(Holm) = 0 → ✅ mejor (significativo); el otro cuesta 0.01× (más barato).
- Frente de Pareto (GED vs. costo con 100 muestras, contra los rivales): SSN (rango 10), U-Net determinista, Caminito, 8 subpasos por cabeza → ✅ está en el frente.

## LIDC-IDRI (recortes HPU) (semillas del caminito: 3)

- GED(100) de Caminito (nuestro): decoder: **0.2702 ± 0.0019**, con 55.2 GMACs por imagen para 100 muestras (0.50 por muestra extra).
- Posición por GED entre 7 métodos entrenados: **4**. Mejor: Flow-SSN (T=50) (0.2279).
- vs FM estándar (U-Net iterada, T=8): ΔGED = +0.0160 [+0.0102, +0.0217], p(Holm) = 1.9e-14 → ❌ peor (significativo); el otro cuesta **79.4×** lo nuestro.
- vs Flow-SSN (T=50): ΔGED = +0.0424 [+0.0364, +0.0481], p(Holm) = 8.7e-43 → ❌ peor (significativo); el otro cuesta **69.5×** lo nuestro.
- vs SSN (rango 10): ΔGED = +0.0037 [-0.0034, +0.0109], p(Holm) = 0.44 → ➖ no concluyente; el otro cuesta 0.10× (más barato).
- vs Prob. U-Net: ΔGED = -0.0197 [-0.0304, -0.0086], p(Holm) = 8.1e-11 → ✅ mejor (significativo); el otro cuesta 0.25× (más barato).
- vs U-Net determinista: ΔGED = -0.3943 [-0.4104, -0.3784], p(Holm) = 3.1e-294 → ✅ mejor (significativo); el otro cuesta 0.10× (más barato).
- Frente de Pareto (GED vs. costo con 100 muestras, contra los rivales): Flow-SSN (T=50), SSN (rango 10), U-Net determinista → ❌ NO está en el frente.
- Entrenamiento local: ΔGED (global − local) = -0.0010 [-0.0034, +0.0014]; memoria de activaciones por paso 1696 MB vs 3814 MB (56% menos; pico total 3009 vs 5127 MB).
- Anytime (Dice de la máscara estimada tras cada cabeza): 0.695, 0.670, 0.662, 0.662.

**Contra lo publicado** (protocolos no idénticos; sirve de orientación, no como prueba):

- Publicado, GED(16): NADS (preprint) 0.172, GMM_NF† 0.196, Flow-SSN T=250 0.207, Flow-SSN T=50 0.210, CCDM 0.212, MoSE 0.218, P²SAM 0.218, CIMD 0.234, Prob. U-Net 0.287. Aquí: Caminito (nuestro): decoder 0.297, Flow-SSN (T=50) 0.258, FM estándar (U-Net iterada, T=8) 0.284.
- Publicado, GED(100): NADS (preprint) 0.164, Flow-SSN T=50 0.182, CCDM† 0.183, GMM_NF† 0.184, MoSE 0.189, JProbUNet 0.206, P²SAM 0.216, PHiSeg 0.225, SSN 0.225, Prob. U-Net 0.252, U-Net 0.676. Aquí: Caminito (nuestro): decoder 0.270, Flow-SSN (T=50) 0.228, FM estándar (U-Net iterada, T=8) 0.254.
- Control de la reimplementación: nuestro Flow-SSN da GED(100) 0.228 vs 0.182 publicado (diferencia +0.046). La brecha viene sobre todo del presupuesto: aquí todos entrenan las mismas iteraciones (el artículo entrena ≈1000 épocas) y con otro tronco/recorte; afecta a todos los métodos por igual, así que la comparación justa es la interna.
- Ojo: `lidc_hpu` es otra versión de LIDC; los números publicados no son comparables.

**Con el número de subpasos elegido en validación** (Caminito, 4 subpasos por cabeza; se elige con el GED de validación, sin mirar la prueba):

- GED(100) de Caminito, 4 subpasos por cabeza: **0.2261 ± 0.0005**, con 204 GMACs por imagen para 100 muestras (1.99 por muestra extra).
- Posición por GED entre 8 métodos entrenados: **1**. Mejor: Caminito, 4 subpasos por cabeza (0.2261).
- vs FM estándar (U-Net iterada, T=8): ΔGED = -0.0281 [-0.0336, -0.0229], p(Holm) = 1.6e-29 → ✅ mejor (significativo); el otro cuesta **21.5×** lo nuestro.
- vs Flow-SSN (T=50): ΔGED = -0.0018 [-0.0061, +0.0025], p(Holm) = 0.074 → ✅ no inferior (también con margen 0.005 y 0.003); el otro cuesta **18.8×** lo nuestro.
- vs SSN (rango 10): ΔGED = -0.0405 [-0.0473, -0.0337], p(Holm) = 2.6e-31 → ✅ mejor (significativo); el otro cuesta 0.03× (más barato).
- vs Prob. U-Net: ΔGED = -0.0639 [-0.0729, -0.0553], p(Holm) = 7.3e-59 → ✅ mejor (significativo); el otro cuesta 0.07× (más barato).
- vs U-Net determinista: ΔGED = -0.4385 [-0.4550, -0.4223], p(Holm) = 0 → ✅ mejor (significativo); el otro cuesta 0.03× (más barato).
- Frente de Pareto (GED vs. costo con 100 muestras, contra los rivales): SSN (rango 10), U-Net determinista, Caminito, 4 subpasos por cabeza → ✅ está en el frente.

## REFUGE-MultiRater (semillas del caminito: 3)

- GED(100) de Caminito (nuestro): decoder: **0.0894 ± 0.0008**, con 55.2 GMACs por imagen para 100 muestras (0.50 por muestra extra).
- Posición por GED entre 7 métodos entrenados: **4**. Mejor: SSN (rango 10) (0.0749).
- vs FM estándar (U-Net iterada, T=8): ΔGED = +0.0083 [+0.0059, +0.0109], p(Holm) = 1.1e-10 → ❌ peor (significativo); el otro cuesta **79.5×** lo nuestro.
- vs Flow-SSN (T=50): ΔGED = +0.0143 [+0.0119, +0.0167], p(Holm) = 4.5e-32 → ❌ peor (significativo); el otro cuesta **69.5×** lo nuestro.
- vs SSN (rango 10): ΔGED = +0.0145 [+0.0118, +0.0172], p(Holm) = 3e-24 → ❌ peor (significativo); el otro cuesta 0.10× (más barato).
- vs Prob. U-Net: ΔGED = -0.0625 [-0.0670, -0.0579], p(Holm) = 4.2e-61 → ✅ mejor (significativo); el otro cuesta 0.25× (más barato).
- vs U-Net determinista: ΔGED = -0.2026 [-0.2082, -0.1971], p(Holm) = 2.7e-66 → ✅ mejor (significativo); el otro cuesta 0.10× (más barato).
- Frente de Pareto (GED vs. costo con 100 muestras, contra los rivales): SSN (rango 10), U-Net determinista → ❌ NO está en el frente.
- Entrenamiento local: ΔGED (global − local) = -0.0042 [-0.0059, -0.0026]; memoria de activaciones por paso 1702 MB vs 3822 MB (55% menos; pico total 2057 vs 4177 MB).
- Anytime (Dice de la máscara estimada tras cada cabeza): 0.868, 0.829, 0.825, 0.824.

**Contra lo publicado** (protocolos no idénticos; sirve de orientación, no como prueba):

- Publicado, GED(16): Flow-SSN continuo 0.112, Flow-SSN IAF 0.116. Aquí: Caminito (nuestro): decoder 0.108, Flow-SSN (T=50) 0.095, FM estándar (U-Net iterada, T=8) 0.100.
- Publicado, GED(100): Flow-SSN continuo 0.089, Flow-SSN IAF 0.089. Aquí: Caminito (nuestro): decoder 0.089, Flow-SSN (T=50) 0.075, FM estándar (U-Net iterada, T=8) 0.081.
- Control de la reimplementación: nuestro Flow-SSN da GED(100) 0.075 vs 0.089 publicado (diferencia -0.014). Están cerca: el protocolo es comparable.

**Con el número de subpasos elegido en validación** (Caminito, 2 subpasos por cabeza; se elige con el GED de validación, sin mirar la prueba):

- GED(100) de Caminito, 2 subpasos por cabeza: **0.0823 ± 0.0016**, con 105 GMACs por imagen para 100 muestras (0.99 por muestra extra).
- Posición por GED entre 8 métodos entrenados: **4**. Mejor: SSN (rango 10) (0.0749).
- vs FM estándar (U-Net iterada, T=8): ΔGED = +0.0012 [-0.0012, +0.0038], p(Holm) = 0.93 → ✅ no inferior (también con margen 0.005); el otro cuesta **41.9×** lo nuestro.
- vs Flow-SSN (T=50): ΔGED = +0.0072 [+0.0050, +0.0094], p(Holm) = 1.2e-12 → ❌ peor (significativo); el otro cuesta **36.6×** lo nuestro.
- vs SSN (rango 10): ΔGED = +0.0074 [+0.0049, +0.0101], p(Holm) = 4.2e-08 → ❌ peor (significativo); el otro cuesta 0.05× (más barato).
- vs Prob. U-Net: ΔGED = -0.0696 [-0.0738, -0.0653], p(Holm) = 2.4e-64 → ✅ mejor (significativo); el otro cuesta 0.13× (más barato).
- vs U-Net determinista: ΔGED = -0.2097 [-0.2156, -0.2041], p(Holm) = 2.7e-66 → ✅ mejor (significativo); el otro cuesta 0.05× (más barato).
- Frente de Pareto (GED vs. costo con 100 muestras, contra los rivales): SSN (rango 10), U-Net determinista → ❌ NO está en el frente.

## IMA++ (ISIC) (semillas del caminito: 3)

- GED(100) de Caminito (nuestro): decoder: **0.1735 ± 0.0036**, con 55.2 GMACs por imagen para 100 muestras (0.50 por muestra extra).
- Posición por GED entre 7 métodos entrenados: **3**. Mejor: Flow-SSN (T=50) (0.1611).
- vs FM estándar (U-Net iterada, T=8): ΔGED = +0.0057 [+0.0003, +0.0114], p(Holm) = 0.011 → ❌ peor (significativo); el otro cuesta **79.5×** lo nuestro.
- vs Flow-SSN (T=50): ΔGED = +0.0124 [+0.0068, +0.0176], p(Holm) = 3.8e-11 → ❌ peor (significativo); el otro cuesta **69.5×** lo nuestro.
- vs SSN (rango 10): ΔGED = -0.0074 [-0.0158, +0.0008], p(Holm) = 0.0049 → ✅ no inferior (también con margen 0.005 y 0.003); el otro cuesta 0.10× (más barato).
- vs Prob. U-Net: ΔGED = -0.2700 [-0.2842, -0.2555], p(Holm) = 4.4e-73 → ✅ mejor (significativo); el otro cuesta 0.25× (más barato).
- vs U-Net determinista: ΔGED = -0.1294 [-0.1418, -0.1177], p(Holm) = 9.1e-72 → ✅ mejor (significativo); el otro cuesta 0.10× (más barato).
- Frente de Pareto (GED vs. costo con 100 muestras, contra los rivales): Flow-SSN (T=50), SSN (rango 10), U-Net determinista, Caminito (nuestro): decoder → ✅ está en el frente.
- Entrenamiento local: ΔGED (global − local) = -0.0005 [-0.0023, +0.0015]; memoria de activaciones por paso 1701 MB vs 3821 MB (55% menos; pico total 2223 vs 4343 MB).
- Anytime (Dice de la máscara estimada tras cada cabeza): 0.863, 0.858, 0.857, 0.856.

**Contra lo publicado** (protocolos no idénticos; sirve de orientación, no como prueba):

- Sin resultados publicados de segmentación estocástica para IMA++ (ISIC): estos serían los primeros.

**Con el número de subpasos elegido en validación** (Caminito, 8 subpasos por cabeza; se elige con el GED de validación, sin mirar la prueba):

- GED(100) de Caminito, 8 subpasos por cabeza: **0.1542 ± 0.0021**, con 403 GMACs por imagen para 100 muestras (3.98 por muestra extra).
- Posición por GED entre 8 métodos entrenados: **1**. Mejor: Caminito, 8 subpasos por cabeza (0.1542).
- vs FM estándar (U-Net iterada, T=8): ΔGED = -0.0136 [-0.0190, -0.0080], p(Holm) = 5.5e-10 → ✅ mejor (significativo); el otro cuesta **10.9×** lo nuestro.
- vs Flow-SSN (T=50): ΔGED = -0.0069 [-0.0117, -0.0023], p(Holm) = 0.00023 → ✅ mejor (significativo); el otro cuesta **9.5×** lo nuestro.
- vs SSN (rango 10): ΔGED = -0.0268 [-0.0338, -0.0198], p(Holm) = 2.2e-15 → ✅ mejor (significativo); el otro cuesta 0.01× (más barato).
- vs Prob. U-Net: ΔGED = -0.2894 [-0.3021, -0.2766], p(Holm) = 1.8e-76 → ✅ mejor (significativo); el otro cuesta 0.03× (más barato).
- vs U-Net determinista: ΔGED = -0.1488 [-0.1623, -0.1355], p(Holm) = 8.1e-76 → ✅ mejor (significativo); el otro cuesta 0.01× (más barato).
- Frente de Pareto (GED vs. costo con 100 muestras, contra los rivales): SSN (rango 10), U-Net determinista, Caminito, 8 subpasos por cabeza → ✅ está en el frente.

**Cómo usar esto en el paper:** solo afirma lo que aparece con ✅ en todos los datasets (o acota el claim al dataset donde se cumple). Los ➖ necesitan más semillas o no son una diferencia real.

# Rivales con su número de pasos elegido en validación (v2.5)

FM y Flow-SSN con el T de menor GED de validación (la misma regla que la k del caminito), contra el caminito con su k elegido:

- **LIDC-IDRI:** FM estándar elige T=16: GED(16) 0.2265; Δ (caminito − FM estándar) = -0.0177 [-0.0226, -0.0125], p(Holm) = 3.2e-14 → ✅ mejor (significativo); Flow-SSN elige T=50 (el mismo de las tablas): GED(100) 0.1891; Δ (caminito − Flow-SSN) = -0.0056 [-0.0087, -0.0026], p(Holm) = 3.9e-10 → ✅ mejor (significativo).
- **LIDC-IDRI (recortes HPU):** FM estándar elige T=16: GED(16) 0.2688; Δ (caminito − FM estándar) = -0.0140 [-0.0203, -0.0077], p(Holm) = 3.2e-05 → ✅ mejor (significativo); Flow-SSN elige T=50 (el mismo de las tablas): GED(100) 0.2279; Δ (caminito − Flow-SSN) = -0.0018 [-0.0061, +0.0025], p(Holm) = 0.074 → ✅ no inferior.
- **REFUGE-MultiRater:** FM estándar elige T=16: GED(16) 0.0928; Δ (caminito − FM estándar) = +0.0099 [+0.0070, +0.0131], p(Holm) = 7.8e-10 → ❌ peor (significativo); Flow-SSN elige T=50 (el mismo de las tablas): GED(100) 0.0751; Δ (caminito − Flow-SSN) = +0.0072 [+0.0050, +0.0094], p(Holm) = 1.2e-12 → ❌ peor (significativo).
- **IMA++ (ISIC):** FM estándar elige T=16: GED(16) 0.1748; Δ (caminito − FM estándar) = -0.0063 [-0.0122, +0.0001], p(Holm) = 0.0098 → ✅ no inferior; Flow-SSN elige T=50 (el mismo de las tablas): GED(100) 0.1611; Δ (caminito − Flow-SSN) = -0.0069 [-0.0117, -0.0023], p(Holm) = 0.00023 → ✅ mejor (significativo).

Tablas de validación por T y todas las pruebas: `pasos_baselines.md`.

# Robustez: bootstrap por paciente o serie (v2.5)

- Grupos: LIDC-IDRI 175 (serie de TC) en 2988 imágenes; LIDC-IDRI (recortes HPU) 103 (paciente) en 1980 imágenes; IMA++ (ISIC) 469 (paciente) en 479 imágenes.
- Cambia al agrupar: LIDC-IDRI (recortes HPU), vs FM estándar, T=16, GED 16: ✅ mejor (significativo) → ✅ no inferior al agrupar.
- Cambia al agrupar: IMA++ (ISIC), vs FM estándar, T=16, GED 16: ✅ no inferior → ✅ mejor (significativo) al agrupar.
- Diferencias que dejan de ser claras al sumar la variación entre semillas (el IC jerárquico cruza 0): LIDC-IDRI, vs Flow-SSN (T=50), GED 100; IMA++ (ISIC), vs Flow-SSN (T=50), GED 16; IMA++ (ISIC), vs FM estándar, T=16, GED 16.
- REFUGE-MultiRater: sin grupos (no tenemos identificadores de paciente); el IC por grupo es el mismo bootstrap por imagen y solo el jerárquico agrega la variación entre semillas.
- IMA++ (ISIC): 51 de 479 imágenes de prueba comparten paciente con entrenamiento o validación (propiedad de la partición; va en Limitaciones).

Detalle (IC por imagen, por grupo y jerárquico): `estadistica_grupos.md`.

# Controles del mecanismo (¿importa que el tiempo vaya con la profundidad?)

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

Detalle completo (todas las k, a igual cómputo, tablas): `mecanismo.md`.

# Análisis secundario, no pre-registrado: entrenamiento (global o local) elegido con validación

- **LIDC-IDRI:** elegida Caminito, 8 subpasos por cabeza, GED(100) 0.1834 ± 0.0006; vs Flow-SSN (T=50) ✅ mejor (significativo) (Δ -0.0056 [-0.0087, -0.0026]); vs SSN (rango 10) ✅ mejor (significativo) (Δ -0.0320 [-0.0372, -0.0265]).
- **LIDC-IDRI (recortes HPU):** elegida Caminito, 4 subpasos por cabeza, GED(100) 0.2261 ± 0.0005; vs Flow-SSN (T=50) ✅ no inferior (Δ -0.0018 [-0.0061, +0.0025]); vs SSN (rango 10) ✅ mejor (significativo) (Δ -0.0405 [-0.0473, -0.0337]).
- **REFUGE-MultiRater:** elegida Caminito local, 4 subpasos, GED(100) 0.0742 ± 0.0013; vs Flow-SSN (T=50) ✅ no inferior (Δ -0.0010 [-0.0033, +0.0013]); vs SSN (rango 10) ✅ no inferior (Δ -0.0008 [-0.0029, +0.0014]).
- **IMA++ (ISIC):** elegida Caminito, 8 subpasos por cabeza, GED(100) 0.1542 ± 0.0021; vs Flow-SSN (T=50) ✅ mejor (significativo) (Δ -0.0069 [-0.0117, -0.0023]); vs SSN (rango 10) ✅ mejor (significativo) (Δ -0.0268 [-0.0338, -0.0198]).

Regla y tablas de validación: `secundario_entrenamiento.md`.
