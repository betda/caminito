# Caminito: flow matching inside the U-Net decoder

Code, notebooks and analysis outputs for the manuscript

> **Caminito: fast stochastic segmentation of ambiguous medical images with flow matching inside the U-Net decoder**
> Daniela Alejandra Chávez Espino, Nelly Gordillo-Castillo, Boris Mederos and Alberto Davis Ortiz
> Universidad Autónoma de Ciudad Juárez, Mexico. Manuscript, 2026.

Stochastic segmentation models learn a distribution over masks, so that sampling reproduces the disagreement
between expert annotators. Diffusion and flow-matching samplers do this well but run a network at every
integration step. **Caminito** runs a U-Net trunk once per image; four light heads, on the bottleneck and the
three decoder levels, integrate a flow-matching ODE on the mask, each over one quarter of flow time, from coarse
to fine. Drawing another sample reruns only the heads.

## What is in this repository

| Path | Content |
| --- | --- |
| `flowseg.py` | The library, version 2.5.1, in one file: data preparation, models (Caminito and its controls, standard flow matching, Flow-SSN, SSN, Probabilistic U-Net, deterministic U-Net), training, evaluation, cost measurement, statistics and figures. |
| `notebooks/` | The Google Colab notebooks of the final versions of the library (2.5 and 2.5.1). |
| `results/` | The analysis outputs behind the tables of the paper: aggregated metrics, paired tests, mechanism controls, clustered and seed-level statistics, and the IMA++ sensitivity analysis. |
| `results/per_image/` | The value of every metric on every test image, and the configuration, for each of the 118 training runs (zip files, 26 MB). |
| `tests/` | Unit tests and an end-to-end test on synthetic data. They run on a CPU and need no downloads. |

Every table of our results, confidence interval and test in the paper can be rebuilt from `results/per_image/`
in under a minute on a CPU, without training anything; `results/per_image/README.md` shows how.

## Main result

Generalised energy distance with 100 samples, GED(100), mean ± standard deviation over three seeds (lower is
better). Cost is per 128 × 128 image for 100 samples on LIDC-IDRI: multiply–accumulate operations (GMACs) and
latency on one NVIDIA RTX PRO 6000 Blackwell GPU. All methods share the same U-Net trunk, data pipeline and
training budget; the baselines are our reimplementations.

| Method | GMACs | ms | LIDC-IDRI | HPU crops | REFUGE-MultiRater | IMA++ |
| --- | --- | --- | --- | --- | --- | --- |
| Deterministic U-Net | 5.5 | 0.30 | 0.596 ± 0.014 | 0.665 ± 0.003 | 0.292 ± 0.004 | 0.303 ± 0.002 |
| Probabilistic U-Net | 13.5 | 2.2 | 0.234 ± 0.004 | 0.290 ± 0.047 | 0.152 ± 0.015 | 0.444 ± 0.021 |
| SSN | 5.6 | 0.40 | 0.215 ± 0.003 | 0.267 ± 0.007 | **0.075 ± 0.001** | 0.181 ± 0.005 |
| Flow-SSN, T = 50 | 3,836 | 933 | 0.189 ± 0.004 | 0.228 ± 0.010 | **0.075 ± 0.004** | 0.161 ± 0.003 |
| Flow matching (FM), T = 8 | 4,381 | 308 | 0.201 ± 0.001 | 0.254 ± 0.009 | 0.081 ± 0.003 | 0.168 ± 0.004 |
| Caminito, k chosen on validation | 105–403 | 12–46 | **0.183 ± 0.001** (k = 8) | **0.226 ± 0.000** (k = 4) | 0.082 ± 0.002 (k = 2) | **0.154 ± 0.002** (k = 8) |

How to read it:

- The advantage is computational. Caminito matched or beat our Flow-SSN reimplementation with 5–11% of its
  multiply–accumulate operations on three of the four datasets.
- The differences in GED against Flow-SSN are small and partly depend on the training seed.
- On REFUGE-MultiRater, Caminito was worse than SSN and Flow-SSN.
- Controls that put the heads on the final decoder output reached a lower GED on LIDC-IDRI and IMA++ at a higher
  cost per sample. Reading a different depth in each time segment is therefore not what explains the quality.

The paper and `results/` give the confidence intervals, the tests and the secondary metrics.

## Quick check on a CPU

```bash
pip install -r requirements.txt
python tests/test_v25_unit.py      # unit tests, a few seconds
python tests/test_v25_e2e.py       # 22 tiny training runs on synthetic data, then the analysis and the figures
E2E_DIR=/tmp/v25_e2e_xxxx python tests/test_v251.py   # IMA++ sensitivity analysis, a few seconds
```

The end-to-end test takes about 55 minutes on two CPU cores. Its last line prints the folder it used
(`TMP=...`); pass that folder as `E2E_DIR` to the third test.

## Reproducing the paper

### In Google Colab, as we ran it

Open `notebooks/flowseg_paper_v2_5.ipynb` in Colab
([link](https://colab.research.google.com/github/betda/caminito/blob/main/notebooks/flowseg_paper_v2_5.ipynb)),
choose a GPU runtime and run all cells. The notebook mounts Google Drive, keeps data and results in one folder
(`flowseg_paper` by default), skips what is already finished and resumes what was interrupted.

Two things to know:

- By default the notebook stops unless the GPU is an NVIDIA RTX PRO 6000 (the "G4" runtime in Colab), because the
  latencies of the paper were measured on that model. Set `GPU_REQUERIDA = ""` in the configuration cell to accept
  any GPU.
- The notebooks were written step by step. Version 2.5 runs what earlier versions had not run, so on an empty
  folder it does not train every baseline. To train everything from scratch, use the Python recipe below.

`notebooks/flowseg_ima_sensibilidad_v2_5_1.ipynb` needs no GPU: it repeats the IMA++ comparisons without the
test images that share a patient or a lesion with training or validation images.

### From Python

```python
import flowseg as fs

DS = ["lidc", "lidc_hpu", "refuge", "ima"]
base = "flowseg_paper"
paths, errors = fs.prepare_all(DS, f"{base}/data", raw_dir=f"{base}/raw")   # downloads and preprocesses the data

queue = fs.default_queue(DS, seeds=(0, 1, 2), ablations=True, ablation_seeds=(0,), ablation_datasets=("lidc_hpu",))
queue += fs.missing_queue((0, 1, 2), mech=True, mech_datasets=("lidc", "refuge"), ch16=True, ch16_datasets=("lidc",),
                          k8=True, k8_datasets=DS, k8_methods=("cam_dec", "cam_dec_local"),
                          ddp=True, ddp_datasets=("lidc_hpu", "ima"), val_T=True, val_T_datasets=DS)
queue = list(dict.fromkeys(queue))                                           # the 118 training runs of the paper

root = f"{base}/paper"
fs.run_parallel(queue, root, paths, "paper", workers=2)                      # resumable
fs.prepare_groups(["lidc", "lidc_hpu", "ima"], f"{base}/data", raw_dir=f"{base}/raw", npz_paths=paths)
fs.fig_qualitative(root, data_paths=paths, data_dir=f"{base}/data")
fs.analyze(root, data_dir=f"{base}/data")                                    # tables, tests and figures in root/analisis
fs.ima_sensitivity(root, f"{base}/data", raw_dir=f"{base}/raw")
```

The recorded training times of the 118 runs add up to about 34 hours on one NVIDIA RTX PRO 6000 Blackwell GPU
(sum of the per-run training times in `results/agregado.csv`; evaluation, cost measurement and data preparation
are not included).

The training runs of the paper were made with versions 2.0 to 2.5 of the library, and the tables come from the
analysis code of versions 2.5 and 2.5.1. We compared the code of all versions and found no change, for the
configurations already trained, in data preparation, augmentation, models, loss, optimiser step, sampler or
per-image metrics. That comparison is static: it does not cover the versions of PyTorch and CUDA, which we did
not record for every run. Only the final versions are included in this repository; the earlier ones are
available from the authors on request.

## Names used in the code and in the result files

| Name | Meaning |
| --- | --- |
| `lidc`, `lidc_hpu`, `refuge`, `ima` | LIDC-IDRI (standard preprocessed release), LIDC-IDRI crops released with the Hierarchical Probabilistic U-Net, REFUGE-MultiRater, IMA++ |
| `cam_dec`, `cam_dec_k2`, `cam_dec_k4`, `cam_dec_k8` | Caminito with k = 1, 2, 4 and 8 sub-steps per head |
| `cam_dec_local` | Caminito trained segment-wise (features detached at each head site) |
| `cam_d0_shared`, `cam_d0x4`, `cam_dec_rev` | Mechanism controls: one shared head on the final decoder output (DDP-like), four heads on that output, and the Caminito sites in reverse order |
| `cam_dec_ch16`, `cam_dec_ch64` | Heads with 16 and 64 channels instead of 32 |
| `cam_dec_fine`, `cam_late`, `cam_junction`, `cam_encdec`, `cam_enc` | Other head placements, trained once on the HPU crops (Supplementary Table S5b of the paper) |
| `fm`, `fm_T1` … `fm_T16` | Standard conditional flow matching with T = 8, and with other step counts |
| `flowssn`, `flowssn_T10` | Flow-SSN with T = 50 and T = 10 |
| `ssn`, `prob_unet`, `unet` | Stochastic Segmentation Networks, Probabilistic U-Net, deterministic U-Net |

## Data

No dataset is redistributed here. `flowseg.prepare_all` downloads each one from its original source and
preprocesses it to 128 × 128. Please cite the datasets and follow their licences.

- **LIDC-IDRI** (Armato et al., 2011; data citation: Armato et al., 2015, https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX).
  The Cancer Imaging Archive distributes it under a CC BY 3.0 licence. We use the preprocessed 128 × 128 slices
  distributed with S. Knegt's PyTorch implementation of the Probabilistic U-Net
  (https://github.com/stefanknegt/Probabilistic-Unet-Pytorch), split by CT series with a fixed seed.
- **LIDC-IDRI, HPU crops**: the 2D crops released with the Hierarchical Probabilistic U-Net (Kohl et al., 2019),
  from `storage.googleapis.com/hpunet-data/lidc_crops`, with their released split.
- **REFUGE-MultiRater** (Orlando et al., 2020; Fang et al., 2022), from the Hugging Face dataset repository
  `realslimman/REFUGE-MultiRater`.
- **IMA++** (Abhishek et al., 2026), from Zenodo (https://doi.org/10.5281/zenodo.14201693, CC BY-NC-ND 4.0), with
  its images from the ISIC Archive, where every image carries its own licence.

## Language

The comments, log messages, notebook text and generated reports are in Spanish. `results/README.md` gives a short
glossary for reading the reports.

## Use of AI tools

The code of the library and of its analysis was written and tested with the help of Claude (Anthropic). The
authors reviewed it and are responsible for it.

## Licence and citation

The code is released under the MIT licence (see `LICENSE`). The licence covers the code and the result files in
this repository, not the datasets.

If you use this code, please cite the manuscript above. `CITATION.cff` will be updated with the full reference
when the article is published. Questions and problems: please open an issue in this repository.

## References

- Abhishek, K., Kawahara, J., Hamarneh, G., 2026. Descriptor: ISIC Archive Multi-Annotator Dermoscopic Skin Lesion Segmentation Dataset (IMA++). IEEE Data Descriptions 3, 367–378. https://doi.org/10.1109/IEEEDATA.2026.3689801
- Armato III, S.G., McLennan, G., Bidaut, L., McNitt-Gray, M.F., Meyer, C.R., Reeves, A.P., et al., 2011. The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): a completed reference database of lung nodules on CT scans. Medical Physics 38(2), 915–931. https://doi.org/10.1118/1.3528204
- Armato III, S.G., McLennan, G., Bidaut, L., McNitt-Gray, M.F., Meyer, C.R., Reeves, A.P., et al., 2015. Data from LIDC-IDRI [dataset]. The Cancer Imaging Archive. https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX
- De Sousa Ribeiro, F., Todd, O., Jones, C., Kori, A., Mehta, R., Glocker, B., 2025. Flow stochastic segmentation networks, in: Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), pp. 14754–14765. https://doi.org/10.1109/ICCV51701.2025.01369
- Fang, H., Li, F., Wu, J., Fu, H., Sun, X., Son, J., et al., 2022. REFUGE2 challenge: a treasure trove for multi-dimension analysis and evaluation in glaucoma screening. arXiv:2202.08994. https://doi.org/10.48550/arXiv.2202.08994
- Ji, Y., Chen, Z., Xie, E., Hong, L., Liu, X., Liu, Z., et al., 2023. DDP: diffusion model for dense visual prediction, in: Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), pp. 21684–21695. https://doi.org/10.1109/ICCV51070.2023.01987
- Kohl, S.A.A., Romera-Paredes, B., Meyer, C., De Fauw, J., Ledsam, J.R., Maier-Hein, K.H., et al., 2018. A probabilistic U-Net for segmentation of ambiguous images, in: Advances in Neural Information Processing Systems 31 (NeurIPS).
- Kohl, S.A.A., Romera-Paredes, B., Maier-Hein, K.H., Rezende, D.J., Eslami, S.M.A., Kohli, P., et al., 2019. A hierarchical probabilistic U-Net for modeling multi-scale ambiguities. arXiv:1905.13077. https://doi.org/10.48550/arXiv.1905.13077
- Monteiro, M., Le Folgoc, L., Coelho de Castro, D., Pawlowski, N., Marques, B., Kamnitsas, K., et al., 2020. Stochastic segmentation networks: modelling spatially correlated aleatoric uncertainty, in: Advances in Neural Information Processing Systems 33 (NeurIPS), pp. 12756–12767.
- Orlando, J.I., Fu, H., Barbosa Breda, J., van Keer, K., Bathula, D.R., Diaz-Pinto, A., et al., 2020. REFUGE Challenge: a unified framework for evaluating automated methods for glaucoma assessment from fundus photographs. Medical Image Analysis 59, 101570. https://doi.org/10.1016/j.media.2019.101570
