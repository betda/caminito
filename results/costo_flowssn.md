# Costo de Flow-SSN: su código oficial contra su tabla 6

- **Código:** https://github.com/biomedia-mira/flow-ssn, commit `2ee24fe`; configuración de LIDC de `scripts/run_continuous_lidc.sh`.
  - Prior: U-Net de 32 canales, multiplicadores [1, 2, 4, 8], entrada (1, 128, 128). Se corre **una vez por imagen**.
  - Flujo: U-Net de 16 canales, multiplicadores [1, 1, 1], entrada (2, 128, 128). Se corre **una vez por paso y por muestra** (Euler).
- **Contador:** `torch.utils.flop_counter` de PyTorch, que cuenta 2 FLOPs por multiplicación-suma; aquí MACs = FLOPs / 2, la misma unidad de nuestras tablas.

| Parte | Parámetros | GMACs | GFLOPs |
|---|---|---|---|
| Prior | 14.29M (su tabla 4: 14.4M) | 12.28 | 24.56 |
| Flujo, por paso | 151K (su tabla 4: 150K) | 0.766 | 1.532 |

| Pasos | Prior + T × flujo, GMACs | En GFLOPs | Su tabla 6 ("FLOPS") | Tabla 6 / GMACs |
|---|---|---|---|---|
| T=50 | 50.6 | 101.2 | 51 G | 1.008 |
| T=250 | 203.8 | 407.6 | 207 G | 1.016 |

**Conclusión:** los números de su tabla 6 coinciden con **MACs** (diferencia < 5%), no con FLOPs (que serían el doble). Se comparan directamente con los GMACs de nuestras tablas.

**Nuestro contador** (el de las tablas) contra el de PyTorch, sobre nuestra reimplementación de Flow-SSN con T=50: 1.ª muestra 43.77 vs 43.77 GMACs; cada muestra extra 38.30 vs 38.30 GMACs → ✅ cuentan lo mismo.

**Flujo por paso:** el oficial 0.766 GMACs; el nuestro 0.766 GMACs (misma arquitectura).

**Con 100 muestras (LIDC-IDRI, T=50):** la configuración oficial costaría 3,842 GMACs (su prior es más grande que nuestro tronco); nuestra reimplementación, 3,836; el caminito (Caminito, 8 subpasos por cabeza), 403.
La ventaja del caminito es de 9.5× contra nuestra reimplementación y de 9.5× contra la configuración oficial.

**Split de LIDC en su código** (`datasets/lidc.py`): `train_test_split` con test_size=0.2 y luego 0.2 sobre el resto → 64/16/20 (entrenamiento/validación/prueba) por serie, **sin semilla fija** (cada corrida del script da otra partición). Su artículo dice 60/20/20. El nuestro es el mismo esquema por serie con semilla fija.

**Texto para Methods (inglés):**

> All costs are reported as multiply–accumulate operations (MACs) per image. Using the official Flow-SSN code (commit 2ee24fe) with its LIDC-IDRI configuration, the prior costs 12.3 GMACs and each flow step 0.77 GMACs, i.e. 50.6 GMACs per sample for T = 50, which matches the 51 G reported in Table 6 of the Flow-SSN paper; that table therefore reports MACs. Our re-implementation has the same per-step flow cost.
