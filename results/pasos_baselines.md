# Pasos de FM y Flow-SSN elegidos con validación (v2.5)

**Regla (la misma que elige la k del caminito):** en cada dataset, para FM y para Flow-SSN, se elige el T de inferencia con menor GED(16) de validación promedio entre semillas (las mismas imágenes de validación que para k; empate: el T menor). Compiten los T que también se evaluaron en la prueba: FM T ∈ {1, 2, 4, 8, 16} y Flow-SSN T ∈ {10, 50}. No se reentrena nada: cada corrida usa su best.pt.

FM con un T distinto de 8 solo se evaluó en la prueba con 16 muestras: contra ella la comparación es en GED(16).


## LIDC-IDRI (caminito: Caminito, 8 subpasos por cabeza)

**FM estándar**, GED(16) de validación (media ± desviación entre semillas; ★ = elegido):

| T=1 | T=2 | T=4 | T=8 | T=16 | Semillas |
|---|---|---|---|---|---|
| 0.4785 ± 0.0301 | 0.3455 ± 0.0212 | 0.2705 ± 0.0165 | 0.2348 ± 0.0118 | **0.2254 ± 0.0108** ★ | 3 |

Elegido: **T = 16**.
- GED(16) 0.2265; Δ (caminito − FM estándar) = -0.0177 [-0.0226, -0.0125], p(Holm) = 3.2e-14 → ✅ mejor (significativo)

**Flow-SSN**, GED(16) de validación (media ± desviación entre semillas; ★ = elegido):

| T=10 | T=50 | Semillas |
|---|---|---|
| 0.2345 ± 0.0033 | **0.2225 ± 0.0038** ★ | 3 |

Elegido: **T = 50** (el mismo de las tablas principales).
- GED(100) 0.1891; Δ (caminito − Flow-SSN) = -0.0056 [-0.0087, -0.0026], p(Holm) = 3.9e-10 → ✅ mejor (significativo)
- GED(16) 0.2216; Δ (caminito − Flow-SSN) = -0.0128 [-0.0177, -0.0081], p(Holm) = 3.4e-11 → ✅ mejor (significativo)


## LIDC-IDRI (recortes HPU) (caminito: Caminito, 4 subpasos por cabeza)

**FM estándar**, GED(16) de validación (media ± desviación entre semillas; ★ = elegido):

| T=1 | T=2 | T=4 | T=8 | T=16 | Semillas |
|---|---|---|---|---|---|
| 0.5239 ± 0.0073 | 0.3885 ± 0.0037 | 0.3168 ± 0.0025 | 0.2838 ± 0.0024 | **0.2681 ± 0.0015** ★ | 3 |

Elegido: **T = 16**.
- GED(16) 0.2688; Δ (caminito − FM estándar) = -0.0140 [-0.0203, -0.0077], p(Holm) = 3.2e-05 → ✅ mejor (significativo)

**Flow-SSN**, GED(16) de validación (media ± desviación entre semillas; ★ = elegido):

| T=10 | T=50 | Semillas |
|---|---|---|
| 0.2775 ± 0.0039 | **0.2612 ± 0.0033** ★ | 3 |

Elegido: **T = 50** (el mismo de las tablas principales).
- GED(100) 0.2279; Δ (caminito − Flow-SSN) = -0.0018 [-0.0061, +0.0025], p(Holm) = 0.074 → ✅ no inferior
- GED(16) 0.2585; Δ (caminito − Flow-SSN) = -0.0037 [-0.0094, +0.0020], p(Holm) = 0.012 → ✅ no inferior


## REFUGE-MultiRater (caminito: Caminito, 2 subpasos por cabeza)

**FM estándar**, GED(16) de validación (media ± desviación entre semillas; ★ = elegido):

| T=1 | T=2 | T=4 | T=8 | T=16 | Semillas |
|---|---|---|---|---|---|
| 0.1711 ± 0.0038 | 0.1311 ± 0.0009 | 0.1068 ± 0.0021 | 0.0937 ± 0.0025 | **0.0918 ± 0.0026** ★ | 3 |

Elegido: **T = 16**.
- GED(16) 0.0928; Δ (caminito − FM estándar) = +0.0099 [+0.0070, +0.0131], p(Holm) = 7.8e-10 → ❌ peor (significativo)

**Flow-SSN**, GED(16) de validación (media ± desviación entre semillas; ★ = elegido):

| T=10 | T=50 | Semillas |
|---|---|---|
| 0.0943 ± 0.0039 | **0.0906 ± 0.0035** ★ | 3 |

Elegido: **T = 50** (el mismo de las tablas principales).
- GED(100) 0.0751; Δ (caminito − Flow-SSN) = +0.0072 [+0.0050, +0.0094], p(Holm) = 1.2e-12 → ❌ peor (significativo)
- GED(16) 0.0954; Δ (caminito − Flow-SSN) = +0.0073 [+0.0044, +0.0101], p(Holm) = 1.2e-06 → ❌ peor (significativo)


## IMA++ (ISIC) (caminito: Caminito, 8 subpasos por cabeza)

**FM estándar**, GED(16) de validación (media ± desviación entre semillas; ★ = elegido):

| T=1 | T=2 | T=4 | T=8 | T=16 | Semillas |
|---|---|---|---|---|---|
| 0.2179 ± 0.0101 | 0.1842 ± 0.0083 | 0.1747 ± 0.0065 | 0.1672 ± 0.0041 | **0.1629 ± 0.0036** ★ | 3 |

Elegido: **T = 16**.
- GED(16) 0.1748; Δ (caminito − FM estándar) = -0.0063 [-0.0122, +0.0001], p(Holm) = 0.0098 → ✅ no inferior

**Flow-SSN**, GED(16) de validación (media ± desviación entre semillas; ★ = elegido):

| T=10 | T=50 | Semillas |
|---|---|---|
| 0.1667 ± 0.0025 | **0.1612 ± 0.0021** ★ | 3 |

Elegido: **T = 50** (el mismo de las tablas principales).
- GED(100) 0.1611; Δ (caminito − Flow-SSN) = -0.0069 [-0.0117, -0.0023], p(Holm) = 0.00023 → ✅ mejor (significativo)
- GED(16) 0.1745; Δ (caminito − Flow-SSN) = -0.0060 [-0.0115, -0.0003], p(Holm) = 0.039 → ✅ mejor (significativo)


## Resumen

- **LIDC-IDRI:** FM estándar elige T=16: GED(16) 0.2265; Δ (caminito − FM estándar) = -0.0177 [-0.0226, -0.0125], p(Holm) = 3.2e-14 → ✅ mejor (significativo); Flow-SSN elige T=50 (el mismo de las tablas): GED(100) 0.1891; Δ (caminito − Flow-SSN) = -0.0056 [-0.0087, -0.0026], p(Holm) = 3.9e-10 → ✅ mejor (significativo).
- **LIDC-IDRI (recortes HPU):** FM estándar elige T=16: GED(16) 0.2688; Δ (caminito − FM estándar) = -0.0140 [-0.0203, -0.0077], p(Holm) = 3.2e-05 → ✅ mejor (significativo); Flow-SSN elige T=50 (el mismo de las tablas): GED(100) 0.2279; Δ (caminito − Flow-SSN) = -0.0018 [-0.0061, +0.0025], p(Holm) = 0.074 → ✅ no inferior.
- **REFUGE-MultiRater:** FM estándar elige T=16: GED(16) 0.0928; Δ (caminito − FM estándar) = +0.0099 [+0.0070, +0.0131], p(Holm) = 7.8e-10 → ❌ peor (significativo); Flow-SSN elige T=50 (el mismo de las tablas): GED(100) 0.0751; Δ (caminito − Flow-SSN) = +0.0072 [+0.0050, +0.0094], p(Holm) = 1.2e-12 → ❌ peor (significativo).
- **IMA++ (ISIC):** FM estándar elige T=16: GED(16) 0.1748; Δ (caminito − FM estándar) = -0.0063 [-0.0122, +0.0001], p(Holm) = 0.0098 → ✅ no inferior; Flow-SSN elige T=50 (el mismo de las tablas): GED(100) 0.1611; Δ (caminito − Flow-SSN) = -0.0069 [-0.0117, -0.0023], p(Holm) = 0.00023 → ✅ mejor (significativo).
