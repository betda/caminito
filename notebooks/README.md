# Notebooks

Each notebook is self-contained: one cell writes the whole library to `flowseg.py`, so nothing else has to be
installed or cloned. The text of the notebooks is in Spanish. They are the last two of a series of working
notebooks, and each one reuses the results that earlier versions left in the same Google Drive folder.

| Notebook | Library | What it does |
| --- | --- | --- |
| `flowseg_paper_v2_5.ipynb` | 2.5 | Chooses the step count of FM and Flow-SSN on validation, trains the shared-head control on the HPU crops and IMA++, builds the patient and CT-series groups for the clustered statistics, draws the qualitative figure and runs the whole analysis. Needs a GPU for the training part. |
| `flowseg_ima_sensibilidad_v2_5_1.ipynb` | 2.5.1 | Repeats the IMA++ comparisons without the test images that share a patient or a lesion with training or validation images. CPU only. |

The notebooks before version 2.5 are not included here. To reproduce the paper from an empty folder, use the
Python recipe in the main README.

## Cells of `flowseg_paper_v2_5.ipynb`

| Cell | What it does |
| --- | --- |
| ⚙️ Configuración | Options: Drive folder, preset, datasets, seeds, runs in parallel and required GPU |
| 📁 Conectar Google Drive | Mounts Drive, or uses a local folder outside Colab |
| 🖥️ Revisar la GPU | Stops if the GPU is not the required model |
| 📚 Librería completa | Writes `flowseg.py` |
| 📦 Cargar la librería | Imports it and stores a copy next to the results |
| 🗂️ Datos | Downloads and preprocesses the datasets that are missing |
| 📋 Cola de lo que falta | Lists the runs that are missing and estimates their time |
| 🚀 Correr | Trains and evaluates, several runs at a time on the GPU |
| 👥 Grupos | Patient or CT-series identifier of every test image |
| 🖼️ Figura cualitativa | Samples of Caminito and Flow-SSN for four test images per dataset |
| 📊 Análisis | Tables, tests and figures |
| 📏 Costo de Flow-SSN | Measures the cost of the official Flow-SSN code |
