# Automated Microscopic Stomata Detection Pipeline

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/Model-YOLOv8-purple.svg)](https://github.com/ultralytics/ultralytics)

An end-to-end computer vision pipeline and browser-based classroom studio (**Stomata Studio**) for detecting leaf stomata in brightfield/epidermal peel micrographs, calculating stomatal density ($\text{stomata/mm}^2$), and generating publication-ready Excel and CSV reports.

---

## Key Features

* **Pretrained YOLOv8 Stomata Detector (`models/best.pt`):** Ready-to-run weights (`conf = 0.55`, `imgsz = 640`) bundled with a 4-image `sample_data/Demo_Experiment/` dataset for immediate testing.
* **Stomata Studio GUI (`app.py`):** Zero-command-line web interface with native macOS/Windows folder pickers, drag-and-drop micrograph upload, live bounding-box inspection, treatment bar charts, and one-click `.xlsx`/`.csv` downloads.
* **One-Click Cross-Platform Launchers:** Double-clickable `launch_mac.command` and `launch_windows.bat` scripts that automatically create `.venv`, install dependencies, and open Stomata Studio.
* **Formatted Multi-Sheet Excel Reports (`stomata_density_report.xlsx`):** Live Excel formulas (`AVERAGE`, `STDEV`, `CV`, paired run comparisons), editable microscope field area (`B4`), and embedded treatment bar charts.
* **Student Dataset QC & Splitting (`dataset_tools.py`):** Validates YOLO `.txt` annotations, renders ground-truth bounding-box overlays (`visualized_labels/`), and builds reproducible 80/20 `train`/`val` splits with `data.yaml`.

---

## Repository Structure

    stomata-detection-pipeline/
    ├── app.py                   # Stomata Studio (Streamlit web application)
    ├── count_stomata.py         # Core batch detection, density calculation & Excel/CSV reporter
    ├── dataset_tools.py         # Student label verifier & 80/20 train/val splitter
    ├── data.yaml                # YOLOv8 dataset configuration template
    ├── requirements.txt         # Python dependencies
    ├── launch_mac.command       # One-click macOS launcher
    ├── launch_windows.bat       # One-click Windows launcher
    ├── CITATION.cff             # Standardized citation metadata (GitHub & Zenodo)
    ├── LICENSE                  # MIT License
    ├── models/
    │   └── best.pt              # Trained YOLOv8 stomata detection weights
    ├── docs/figures/            # Validation curves, confusion matrix & training metrics
    └── sample_data/
        └── Demo_Experiment/     # Sample Control & Drought_Stress leaf micrographs

---

## Quick Start

### Option A: Visual App — Stomata Studio (Recommended for Students & Labs)

1. **Clone or download** this repository:

       git clone [https://github.com/waleedsoil/stomata-detection-pipeline.git](https://github.com/waleedsoil/stomata-detection-pipeline.git)
       cd stomata-detection-pipeline

2. **Launch Stomata Studio:**
   * **macOS:** Double-click `launch_mac.command` (or run `bash launch_mac.command` in Terminal).
   * **Windows:** Double-click `launch_windows.bat`.
3. In your browser, select **Built-in Demo Experiment** (or browse to your own experiment folder) and click **Run Stomata Detection**.

### Option B: Command-Line Batch Processing

    python3 -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

    python count_stomata.py --input sample_data/Demo_Experiment

#### Common CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-i`, `--input` | *(required)* | Root directory of micrographs (`Experiment/Treatment/PlantXX_Rep.jpg`) |
| `-m`, `--model` | `models/best.pt` | Path to trained YOLOv8 `.pt` weights |
| `-o`, `--output` | `runs/detect/Batch_Run_<ts>` | Output folder for annotated micrographs, CSVs, and Excel report |
| `--area` | `0.48` | Physical microscope field-of-view area per micrograph ($\text{mm}^2$) |
| `--conf` | `0.55` | Minimum YOLOv8 detection confidence threshold |
| `--max-reps` | `2` | Number of replicate columns emitted per plant in wide/tidy tables |
| `--no-save` | `False` | Skip saving annotated micrograph images for faster runs |

---

## Experiment Folder Structure & Calibration

Organize micrographs into experiment and treatment/run folders:

    My_Experiment/
    ├── Control/
    │   ├── Plant01_1.jpg
    │   └── Plant01_2.jpg
    └── Drought_Stress/
        ├── Plant02_1.jpg
        └── Plant02_2.jpg

* **Plant ID & Replicates:** By default (`--id-index -2`), the pipeline extracts the second-to-last integer group from each filename (`Plant01_1.jpg` -> Plant `1`, replicate `1`) and averages all replicates for that plant.
* **Microscope Field Area ($\text{mm}^2$):** Measure your camera's field width and height with a stage micrometer slide ($\text{Area} = \text{Width} \times \text{Height}$). Pass `--area <value>` on the CLI, adjust **Microscope Field Area** in the Stomata Studio sidebar, or edit cell `B4` directly inside `stomata_density_report.xlsx` to rescale all densities dynamically.

---

## Classroom Workflow: Training on Custom Species

Students annotating new plant species (e.g., via makesense.ai, CVAT, or Roboflow in YOLO format) can verify labels and train a custom model in three commands:

    # 1. Verify YOLO .txt labels and render green box overlays in visualized_labels/
    python dataset_tools.py verify --images raw_images --labels raw_labels

    # 2. Split paired images and labels into an 80/20 train/val dataset
    python dataset_tools.py split --images raw_images --labels raw_labels --out student_dataset

    # 3. Fine-tune YOLOv8 starting from the pretrained stomata weights
    yolo detect train data=student_dataset/data.yaml model=models/best.pt epochs=40 imgsz=640

---

## Model Validation Benchmarks

Validation metrics and diagnostic curves from the primary training run (`train-6`) are archived in `docs/figures/`:

* **Training & Validation Curves:** `docs/figures/results.png`
* **Confusion Matrix:** `docs/figures/confusion_matrix.png`
* **Precision-Recall & F1 Curves:** `docs/figures/BoxPR_curve.png`, `docs/figures/BoxF1_curve.png`

---

## Authors, Contributors & Citation (CRediT)

* **Waleed Ramzan** — Lead Developer (*Conceptualization, Software, Methodology, Data Curation, Validation, Visualization*) — ORCID: [0009-0006-9274-645X](https://orcid.org/0009-0006-9274-645X)
* **Ahmad Tariq** — Supporting Developer (*Software, Initial Model Training*) — ORCID: [0009-0008-1066-5539](https://orcid.org/0009-0008-1066-5539)
* **Irsa Ejaz** — Principal Investigator (*Supervision, Resources, Review*) — ORCID: [0000-0002-7622-9309](https://orcid.org/0000-0002-7622-9309)

If you use this software, pretrained model, or classroom workflow in your research or teaching, please cite it using the **"Cite this repository"** button on GitHub (powered by `CITATION.cff`) or:

    @software{ramzan_2026_stomata_pipeline,
      author       = {Ramzan, Waleed and Tariq, Ahmad and Ejaz, Irsa},
      title        = {Automated Microscopic Stomata Detection Pipeline},
      year         = {2026},
      version      = {1.0.0},
      url          = {[https://github.com/waleedsoil/stomata-detection-pipeline](https://github.com/waleedsoil/stomata-detection-pipeline)}
    }
