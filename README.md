<div align="center">

# 🍃 Stomata Detection & Density Pipeline

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLO-v8-yellow.svg)](https://ultralytics.com/)
[![OpenPyXL](https://img.shields.io/badge/Report-OpenPyXL-green.svg)](https://openpyxl.readthedocs.io/)

*Automated stomata detection, density calculation, and comprehensive data reporting.*

</div>

## 📖 Project Context
This repository contains the computational backend originally developed to process established nail-polish impression techniques[cite: 1]. It serves as a methodological stepping stone toward **StomaSnap**, a handheld, battery-powered edge-AI imager[cite: 2]. By replacing slow, destructive physical sampling with rapid in-field optical phenotyping, this project eliminates the labor-intensive tissue-sampling bottleneck entirely[cite: 2].

<!-- DRAG AND DROP YOUR mermaid-diagram-guest-low.png IMAGE RIGHT BELOW THIS LINE -->


## ✨ Features
* **Batch Processing:** Runs a trained YOLOv8 model over an entire directory tree of leaf micrographs[cite: 1].
* **Automated Counting:** Detects and counts stomata per image safely, continuing the batch even if single images fail[cite: 1].
* **Density Calculation:** Aggregates replicates into per-plant and per-run stomatal densities (stomata per mm²)[cite: 1].
* **Comprehensive Export:** Generates raw, tidy, and wide-format CSV logs[cite: 1].
* **Formatted Excel Reports:** Automatically builds a multi-sheet Excel report with live formulas, ignoring missing replicates (no data is estimated)[cite: 1].

## ⚙️ Installation

### Requirements
The script requires `pandas`, `ultralytics`, and `openpyxl`[cite: 1]. 

### Windows Setup
```cmd
git clone [https://github.com/YourUsername/stomata-detection-pipeline.git](https://github.com/YourUsername/stomata-detection-pipeline.git)
cd stomata-detection-pipeline
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### macOS / Linux Setup
```bash
git clone [https://github.com/YourUsername/stomata-detection-pipeline.git](https://github.com/YourUsername/stomata-detection-pipeline.git)
cd stomata-detection-pipeline
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 🚀 Usage

Run the script via the command line[cite: 1]. Ensure your dataset and model weights are properly pathed.

```bash
python count_stomata.py \
    --model runs/detect/train-6/weights/best.pt \
    --input dataset/unlabel \
    --area 0.48 --conf 0.25 --imgsz 640
```

### Key Arguments
* `--model`: Path to YOLO weights (`best.pt`)[cite: 1].
* `--input`: Root folder of images to process[cite: 1].
* `--output`: Output folder (defaults to `./runs/detect/Batch_Run_<timestamp>`)[cite: 1].
* `--area`: Imaged area per photo in mm² (default: 0.48)[cite: 1].
* `--max-reps`: Replicate columns emitted per run (default: 2)[cite: 1].

## 📊 Output Examples

The pipeline mirrors your input folder hierarchy and produces multiple files[cite: 1]. 

### Excel Report Structure (`stomata_density_report.xlsx`)
Below is a visual representation of the generated Excel density sheet based on mock data. *Note: Actual reports feature conditional color-scale formatting and live Excel formulas[cite: 1].*

| Experiment | Plant ID | Run 1 <br> Rep 1 | Run 1 <br> Rep 2 | Mean | Density <br> (/mm2) | Run 2 <br> Rep 1 | Run 2 <br> Rep 2 | Mean | Density <br> (/mm2) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Mock_Exp | 101 | 18 | 20 | 19.00 | 39.58 | 15 | 17 | 16.00 | 33.33 |
| Mock_Exp | 102 | 22 |  | 22.00 | 45.83 | 19 | 18 | 18.50 | 38.54 |
| Mock_Exp | 103 | 18 | 18 | 18.00 | 37.50 | 16 | 17 | 16.50 | 34.38 |

### CSV Outputs
* `stomata_counts_raw.csv`: Flat list of every image and count[cite: 1].
* `density_by_run_tidy.csv`: Aggregated table (one row per experiment/plant/run)[cite: 1].
* `master_density_log_WIDE.csv`: Grouped spreadsheet with spacing columns[cite: 1].
