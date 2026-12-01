# Análisis secundario: elegir también el entrenamiento (global o local) con validación

**Regla, fijada el 22 de octubre de 2026 antes de evaluar la variante local con k = 8 y antes de estas pruebas:** en cada dataset se elige, entre el caminito con entrenamiento global (el principal) y con entrenamiento local por tramos, cada uno con k = 1, 2, 4 u 8, la configuración con menor GED de validación promedio entre semillas (empate: el global y luego la k menor). Esa configuración se compara contra los demás métodos con las mismas pruebas y criterios de `claims.md`.

**Es un análisis secundario, no pre-registrado.** La idea salió de ver que en REFUGE la variante local con k = 4 quedaba por debajo de SSN y Flow-SSN en la prueba. El resultado principal del paper sigue siendo el del entrenamiento global con k elegida en validación; esto se reporta aparte y como tal.


## LIDC-IDRI

| Entrenamiento | k=1 | k=2 | k=4 | k=8 | Semillas |
|---|---|---|---|---|---|
| global (principal) | 0.2678 | 0.2394 | 0.2283 | **0.2240** ★ | 3 |
| local por tramos | 0.2767 | 0.2491 | 0.2388 | 0.2332 | 3 |

GED de **validación**, promedio entre semillas. ★ = la elegida: **Caminito, 8 subpasos por cabeza**.

Con la configuración elegida, en la **prueba**:

- GED(100) de Caminito, 8 subpasos por cabeza: **0.1834 ± 0.0006**, con 403 GMACs por imagen para 100 muestras (3.98 por muestra extra).
- Posición por GED entre 8 métodos entrenados: **1**. Mejor: Caminito, 8 subpasos por cabeza (0.1834).
- vs FM estándar (U-Net iterada, T=8): ΔGED = -0.0179 [-0.0210, -0.0148], p(Holm) = 4.7e-36 → ✅ mejor (significativo); el otro cuesta **10.9×** lo nuestro.
- vs Flow-SSN (T=50): ΔGED = -0.0056 [-0.0087, -0.0026], p(Holm) = 3.9e-10 → ✅ mejor (significativo); el otro cuesta **9.5×** lo nuestro.
- vs SSN (rango 10): ΔGED = -0.0320 [-0.0372, -0.0265], p(Holm) = 1e-40 → ✅ mejor (significativo); el otro cuesta 0.01× (más barato).
- vs Prob. U-Net: ΔGED = -0.0508 [-0.0568, -0.0450], p(Holm) = 1.8e-78 → ✅ mejor (significativo); el otro cuesta 0.03× (más barato).
- vs U-Net determinista: ΔGED = -0.4122 [-0.4244, -0.4003], p(Holm) = 0 → ✅ mejor (significativo); el otro cuesta 0.01× (más barato).
- Frente de Pareto (GED vs. costo con 100 muestras, contra los rivales): SSN (rango 10), U-Net determinista, Caminito, 8 subpasos por cabeza → ✅ está en el frente.

## LIDC-IDRI (recortes HPU)

| Entrenamiento | k=1 | k=2 | k=4 | k=8 | Semillas |
|---|---|---|---|---|---|
| global (principal) | 0.3021 | 0.2715 | **0.2587** ★ | 0.2593 | 3 |
| local por tramos | 0.3065 | 0.2763 | 0.2633 | 0.2601 | 3 |

GED de **validación**, promedio entre semillas. ★ = la elegida: **Caminito, 4 subpasos por cabeza**.

Con la configuración elegida, en la **prueba**:

- GED(100) de Caminito, 4 subpasos por cabeza: **0.2261 ± 0.0005**, con 204 GMACs por imagen para 100 muestras (1.99 por muestra extra).
- Posición por GED entre 8 métodos entrenados: **1**. Mejor: Caminito, 4 subpasos por cabeza (0.2261).
- vs FM estándar (U-Net iterada, T=8): ΔGED = -0.0281 [-0.0336, -0.0229], p(Holm) = 1.6e-29 → ✅ mejor (significativo); el otro cuesta **21.5×** lo nuestro.
- vs Flow-SSN (T=50): ΔGED = -0.0018 [-0.0061, +0.0025], p(Holm) = 0.074 → ✅ no inferior (también con margen 0.005 y 0.003); el otro cuesta **18.8×** lo nuestro.
- vs SSN (rango 10): ΔGED = -0.0405 [-0.0473, -0.0337], p(Holm) = 2.6e-31 → ✅ mejor (significativo); el otro cuesta 0.03× (más barato).
- vs Prob. U-Net: ΔGED = -0.0639 [-0.0729, -0.0553], p(Holm) = 7.3e-59 → ✅ mejor (significativo); el otro cuesta 0.07× (más barato).
- vs U-Net determinista: ΔGED = -0.4385 [-0.4550, -0.4223], p(Holm) = 0 → ✅ mejor (significativo); el otro cuesta 0.03× (más barato).
- Frente de Pareto (GED vs. costo con 100 muestras, contra los rivales): SSN (rango 10), U-Net determinista, Caminito, 4 subpasos por cabeza → ✅ está en el frente.

## REFUGE-MultiRater

| Entrenamiento | k=1 | k=2 | k=4 | k=8 | Semillas |
|---|---|---|---|---|---|
| global (principal) | 0.0985 | 0.0958 | 0.0961 | 0.0986 | 3 |
| local por tramos | 0.0952 | 0.0885 | **0.0875** ★ | 0.0879 | 3 |

GED de **validación**, promedio entre semillas. ★ = la elegida: **Caminito local, 4 subpasos**.

Con la configuración elegida, en la **prueba**:

- GED(100) de Caminito local, 4 subpasos: **0.0742 ± 0.0013**, con 204 GMACs por imagen para 100 muestras (1.99 por muestra extra).
- Posición por GED entre 8 métodos entrenados: **1**. Mejor: Caminito local, 4 subpasos (0.0742).
- vs FM estándar (U-Net iterada, T=8): ΔGED = -0.0070 [-0.0093, -0.0045], p(Holm) = 2e-11 → ✅ mejor (significativo); el otro cuesta **21.5×** lo nuestro.
- vs Flow-SSN (T=50): ΔGED = -0.0010 [-0.0033, +0.0013], p(Holm) = 0.88 → ✅ no inferior (también con margen 0.005 y 0.003); el otro cuesta **18.8×** lo nuestro.
- vs SSN (rango 10): ΔGED = -0.0008 [-0.0029, +0.0014], p(Holm) = 0.88 → ✅ no inferior (también con margen 0.005 y 0.003); el otro cuesta 0.03× (más barato).
- vs Prob. U-Net: ΔGED = -0.0777 [-0.0822, -0.0734], p(Holm) = 2.4e-65 → ✅ mejor (significativo); el otro cuesta 0.07× (más barato).
- vs U-Net determinista: ΔGED = -0.2179 [-0.2233, -0.2124], p(Holm) = 3e-66 → ✅ mejor (significativo); el otro cuesta 0.03× (más barato).
- Frente de Pareto (GED vs. costo con 100 muestras, contra los rivales): SSN (rango 10), U-Net determinista, Caminito local, 4 subpasos → ✅ está en el frente.

## IMA++ (ISIC)

| Entrenamiento | k=1 | k=2 | k=4 | k=8 | Semillas |
|---|---|---|---|---|---|
| global (principal) | 0.1647 | 0.1572 | 0.1531 | **0.1518** ★ | 3 |
| local por tramos | 0.1664 | 0.1587 | 0.1545 | 0.1530 | 3 |

GED de **validación**, promedio entre semillas. ★ = la elegida: **Caminito, 8 subpasos por cabeza**.

Con la configuración elegida, en la **prueba**:

- GED(100) de Caminito, 8 subpasos por cabeza: **0.1542 ± 0.0021**, con 403 GMACs por imagen para 100 muestras (3.98 por muestra extra).
- Posición por GED entre 8 métodos entrenados: **1**. Mejor: Caminito, 8 subpasos por cabeza (0.1542).
- vs FM estándar (U-Net iterada, T=8): ΔGED = -0.0136 [-0.0190, -0.0080], p(Holm) = 5.5e-10 → ✅ mejor (significativo); el otro cuesta **10.9×** lo nuestro.
- vs Flow-SSN (T=50): ΔGED = -0.0069 [-0.0117, -0.0023], p(Holm) = 0.00023 → ✅ mejor (significativo); el otro cuesta **9.5×** lo nuestro.
- vs SSN (rango 10): ΔGED = -0.0268 [-0.0338, -0.0198], p(Holm) = 2.2e-15 → ✅ mejor (significativo); el otro cuesta 0.01× (más barato).
- vs Prob. U-Net: ΔGED = -0.2894 [-0.3021, -0.2766], p(Holm) = 1.8e-76 → ✅ mejor (significativo); el otro cuesta 0.03× (más barato).
- vs U-Net determinista: ΔGED = -0.1488 [-0.1623, -0.1355], p(Holm) = 8.1e-76 → ✅ mejor (significativo); el otro cuesta 0.01× (más barato).
- Frente de Pareto (GED vs. costo con 100 muestras, contra los rivales): SSN (rango 10), U-Net determinista, Caminito, 8 subpasos por cabeza → ✅ está en el frente.

## Resumen

- **LIDC-IDRI:** elegida Caminito, 8 subpasos por cabeza, GED(100) 0.1834 ± 0.0006; vs Flow-SSN (T=50) ✅ mejor (significativo) (Δ -0.0056 [-0.0087, -0.0026]); vs SSN (rango 10) ✅ mejor (significativo) (Δ -0.0320 [-0.0372, -0.0265]).
- **LIDC-IDRI (recortes HPU):** elegida Caminito, 4 subpasos por cabeza, GED(100) 0.2261 ± 0.0005; vs Flow-SSN (T=50) ✅ no inferior (Δ -0.0018 [-0.0061, +0.0025]); vs SSN (rango 10) ✅ mejor (significativo) (Δ -0.0405 [-0.0473, -0.0337]).
- **REFUGE-MultiRater:** elegida Caminito local, 4 subpasos, GED(100) 0.0742 ± 0.0013; vs Flow-SSN (T=50) ✅ no inferior (Δ -0.0010 [-0.0033, +0.0013]); vs SSN (rango 10) ✅ no inferior (Δ -0.0008 [-0.0029, +0.0014]).
- **IMA++ (ISIC):** elegida Caminito, 8 subpasos por cabeza, GED(100) 0.1542 ± 0.0021; vs Flow-SSN (T=50) ✅ mejor (significativo) (Δ -0.0069 [-0.0117, -0.0023]); vs SSN (rango 10) ✅ mejor (significativo) (Δ -0.0268 [-0.0338, -0.0198]).

**Cómo usarlo:** solo como resultado secundario y diciendo que la regla se fijó después de ver la figura de REFUGE. Si en un dataset la elegida es la local, el claim es sobre esa configuración, no sobre el método principal.
