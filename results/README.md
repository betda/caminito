# Analysis outputs

These files were written by `flowseg.analyze` (library versions 2.5 and 2.5.1) from the stored results of the 118
training runs. Every number in the tables of the paper was checked against them.

## Files

| File | Content | Used for |
| --- | --- | --- |
| `agregado.csv` | One row per dataset and configuration (129 rows): mean and standard deviation over seeds of every test metric and cost. | Tables 2, S1, S5a and S5b |
| `pruebas_pareadas.json` | Paired per-image comparisons of Caminito against every other configuration: mean difference, 95% bootstrap CI, Wilcoxon p-value and Holm-adjusted p-value. `ref` is the Caminito configuration (k = 1, or the k chosen on validation). | Table 3 |
| `pruebas_mecanismo.json` | Mechanism controls, per dataset: tests at the same k and at matched compute, and the pre-specified decision. | Table 4 |
| `pruebas_grupos.json` | The same comparisons with a cluster bootstrap over CT series or patients (`lo`, `hi`) and a hierarchical bootstrap that also resamples seeds (`lo_h`, `hi_h`). `family` is `principal` (baselines) or `mecanismo` (controls). | Tables S3a and S3b |
| `sensibilidad_ima.json`, `sensibilidad_ima.md` | IMA++ comparisons without the test images that share a patient, or a patient or a lesion, with training or validation images. | Table S3c |
| `pruebas_secundario.json`, `secundario_entrenamiento.md` | Exploratory analysis in which the training mode (global or segment-wise) is also chosen on validation. | Supplementary S2 |
| `costo_flowssn.json`, `costo_flowssn.md` | Cost of the official Flow-SSN code, measured with that code, against our reimplementation. | Supplementary S4.2 |
| `tablas.md`, `comparaciones.md`, `claims.md`, `mecanismo.md`, `estadistica_grupos.md`, `pasos_baselines.md`, `protocolo.md`, `cualitativa.md` | Reports generated together with the files above (in Spanish): result tables, all paired comparisons, a reading of the main comparisons, the mechanism controls, the clustered statistics, the validation choice of T for FM and Flow-SSN, the experimental protocol and the images shown in the qualitative figure. | Reference |

In the JSON files, `diff` is Caminito minus the other configuration, `lo` and `hi` are the limits of the 95%
confidence interval, `p` is the Wilcoxon signed-rank p-value and `p_holm` its Holm adjustment within the dataset
and metric.

## Per-image results

`per_image/` holds, as zip files, the value of every metric on every test image and the configuration of each of
the 118 runs. `per_image/README.md` describes them and shows how to rebuild the files of this folder from them.

## Columns of `agregado.csv`

| Column | Meaning |
| --- | --- |
| `dataset`, `config`, `method` | Dataset and configuration (names in the main README) |
| `k`, `T` | Sub-steps per head (Caminito) and integration steps (FM, Flow-SSN) |
| `n` | Number of seeds |
| `ged100`, `ged16` | Generalised energy distance with 100 and 16 samples |
| `hm_rect100`, `hm_rect16` | Hungarian-matched IoU, S samples against the R annotators |
| `hm_rep100`, `hm_rep16` | Hungarian-matched IoU with the annotations replicated up to S |
| `dice_fssn` | Dice between the strict-majority masks of samples and annotators (Flow-SSN protocol) |
| `dice_exp` | Expected Dice between a sample and an annotator |
| `ncc` | Normalised cross-correlation between model uncertainty and annotator disagreement |
| `ece`, `brier` | Expected calibration error and Brier score against the mean annotator mask |
| `div100`, `div16` | Sample diversity |
| `gmacs100`, `gmacs16` | GMACs per image for 100 and 16 samples |
| `macs_first`, `macs_extra` | MACs of the first sample and of each extra sample |
| `ms100`, `ms16` | Latency per image, in ms, for 100 and 16 samples |
| `params` | Number of parameters |
| `it_per_s`, `peak_mb`, `act_mb` | Training throughput, peak memory and activation memory of a training step |
| `train_min`, `eval_min` | Training and evaluation time, in minutes |
| `cost_gpu`, `cost_amp` | GPU model and precision used for the cost measurements |
| `*_sd` | Standard deviation over seeds of the column with the same name |

The remaining columns are diagnostics; `flowseg.evaluate` defines them.

## Glossary for the Spanish reports

| Spanish | English |
| --- | --- |
| semilla | seed |
| prueba, validación | test, validation |
| mejor, peor | better, worse |
| no inferior | non-inferior |
| no concluyente | inconclusive |
| equivalentes, misma calidad | equivalent |
| gana el control (`control_mejor`) | the control is better |
| `nuestro_mejor` | Caminito is better |
| mismos pasos | same number of steps |
| cómputo parecido | matched compute |
| serie, paciente, imagen | CT series, patient, image |
| recortes | crops |
| cabeza | head |
| tramo | time segment |
| subpasos | sub-steps |
| entrenamiento global, local | global, segment-wise training |
| fuga | overlap of patients between the test set and the training or validation sets |
