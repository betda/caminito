# Per-image results of the 118 runs

These zip files hold, for every training run of the paper, the value of each metric on each test image, together
with the configuration and the results of the run. They are what `flowseg.analyze` reads: every table of our results,
confidence interval and test in the paper can be rebuilt from them without training anything.

No images, model weights or dataset files are included, and no patient, lesion, series or image identifiers.

## Files

| File | Runs | Test images |
| --- | --- | --- |
| `per_image_lidc_01.zip` to `per_image_lidc_04.zip` | 33 runs on LIDC-IDRI | 2,988 |
| `per_image_lidc_hpu_01.zip` to `per_image_lidc_hpu_03.zip` | 31 runs on the HPU crops | 1,980 |
| `per_image_refuge_01.zip` | 30 runs on REFUGE-MultiRater | 400 |
| `per_image_ima_01.zip` | 24 runs on IMA++ | 479 |
| `per_image_extra.zip` | Cost measurements, groups of test images and a manifest | |

All files unpack into the same tree (about 29 MB):

```
paper/runs/<dataset>/<configuration>_s<seed>/   one folder per run
    perimage<tag>.npz      one float32 vector per metric, with one value per test image
    results<tag>.json      metrics averaged over the test set, cost, full configuration and validation history
    config.json            configuration of the run and description of the data
    train_done.json        training time, best checkpoint and validation history
    val_k.json, val_T.json validation GED for each number of sub-steps k (Caminito) or steps T (FM, Flow-SSN)
    train_gpu.json         GPU on which training started, when it was recorded
paper/costos/<GPU>/<dataset>.json    latency, training throughput and memory, measured with one process on the GPU
data/grupos_<dataset>.npz            group of each test image: CT series (LIDC-IDRI) or patient (HPU crops, IMA++)
data/fuga_ima_flags.npz              IMA++: whether the patient or lesion of each test image is known, and whether
                                     it also appears in the training or validation set
MANIFEST.json                        list of all files with their size and SHA-256
```

`<tag>` is empty for the default setting of the run and `_k2`, `_k4`, `_k8`, `_T10` or `_T1` to `_T16` for the
other numbers of steps evaluated with the same weights. The images are in the order of the preprocessed test set
that `flowseg.prepare_all` builds.

In the group files the original identifiers were replaced by codes (`g000`, `g001`, …) that keep the grouping and
the order of the original labels, so the cluster bootstrap gives the same resamples.

## Metrics in `perimage<tag>.npz`

| Key | Meaning |
| --- | --- |
| `ged100`, `ged16` | Generalised energy distance with 100 and 16 samples |
| `div100`, `div16` | Sample diversity |
| `hm_rect100`, `hm_rect16` | Hungarian-matched IoU, S samples against the R annotators |
| `hm_rep100`, `hm_rep16` | Hungarian-matched IoU with the annotations replicated up to S |
| `dice_fssn` | Dice between the strict-majority masks of the samples and of the annotators |
| `dice_ne` | The same Dice, only where the majority mask of the annotators is not empty (NaN otherwise) |
| `dice_exp` | Expected Dice between a sample and an annotator |
| `ncc` | Normalised cross-correlation between model uncertainty and annotator disagreement |
| `brier` | Brier score against the mean annotator mask |
| `soft_dice` | Soft Dice between the mean of the samples and the mean annotator mask |
| `nr` | Number of annotators of the image |
| `cons_ne` | 1 if the majority mask of the annotators is not empty |

Flow matching with T other than 8 was evaluated with 16 samples only, so those 48 files have no `ged100`,
`div100`, `hm_rect100` or `hm_rep100`. The calibration error is pooled over pixels, not computed per image; it is
in `results<tag>.json`.

## Rebuilding the analysis

From the root of the repository, on a CPU (under a minute):

```bash
mkdir unpacked
for z in results/per_image/per_image_*.zip; do unzip -q -o "$z" -d unpacked; done
python - <<'EOF'
import json
import numpy as np
import flowseg as fs

fs.analyze("unpacked/paper", data_dir="unpacked/data")     # tables, tests and reports in unpacked/paper/analisis


def published_flags(data_dir, raw_dir=None, **kw):          # patient overlap in IMA++, as published here
    with np.load(f"{data_dir}/fuga_ima_flags.npz") as z:
        flags = {k: z[k] for k in z.files if k != "meta"}
        flags["meta"] = json.loads(str(z["meta"]))
    return flags


fs.ima_leak_flags = published_flags
fs.ima_sensitivity("unpacked/paper", "unpacked/data")      # sensibilidad_ima.md and sensibilidad_ima.json
EOF
```

This writes again the files of `results/`. In our check, 13 of them came out identical byte for byte, and
`pruebas_grupos.json` and `sensibilidad_ima.json` differed only in the last floating-point digit of a few numbers
(differences below 1e-16). `cualitativa.md` and `costo_flowssn.*` are not rebuilt: the first needs the images and
the trained models, the second the official Flow-SSN code. The figures that show images are skipped.

## Licence

These files are released under the MIT licence of the repository. They contain results of our models, not data
from the datasets.
