<div align="center">

# 🍃 Automated Microscopic Stomata Detection

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLO-v8-yellow.svg)](https://ultralytics.com/)
[![mAP50](https://img.shields.io/badge/mAP50-99.5%25-brightgreen.svg)]()

*Accelerating biological data extraction through deep learning and computer vision.*

</div>

## 📖 The Problem & Goal
Counting stomata manually under a microscope is tedious, time-consuming, and prone to human fatigue. 

**Our Goal:** Automate this process using Computer Vision to analyze batches of images in seconds. This repository contains a fully automated deep-learning pipeline that extracts stomatal counts, calculates density, and exports comprehensive Excel/CSV reports, eliminating the digital bottleneck of manual counting.

<img width="429" height="343" alt="mermaid-diagram-guest-low" src="https://github.com/user-attachments/assets/45fe5a1d-68e6-41e0-ae60-1bdd2954a206" />


---

## 🔬 Methodology: From Scratch to Inference

This guide outlines the complete workflow used to build and utilize this model, allowing anyone to replicate the process on their own datasets.

### 1. The Approach (Data & Labeling)
To teach the AI what to look for, a custom dataset was created:
* Used `labelImg` to manually draw bounding boxes around target stomata.
* Exported coordinates into the standard YOLO format (`.txt`).
* Split the data carefully into training and validation sets to avoid the AI training on empty background images.

### 2. Model Training & Tuning
* **Model used:** YOLOv8 Nano (Ultralytics).
* **Hardware:** Trained locally on an Apple M4 Neural Engine / CPU.
* **Performance:** While initial tests were fast but yielded low confidence, the final model was trained for 300 epochs, achieving a massive **Mean Average Precision (mAP50) of 99.5%**.

<img width="600" height="300" alt="results" src="https://github.com/user-attachments/assets/12135f7d-85e0-46a7-a262-89913e51e32d" />

---

## ⚙️ Installation & Setup

The inference script requires `pandas`, `ultralytics`, and `openpyxl`. 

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

---

## 🚀 Usage (Automation)

The model can now ingest unseen folders of images and instantly output formatted logs for data analysis. The confidence threshold is dialed to 25% by default to capture well-defined stomata.

Run the script via your command line, pointing it to your own dataset and model weights:

```bash
python count_stomata.py \
    --model path/to/your/best.pt \
    --input path/to/your/unlabeled/images \
    --area 0.48 \
    --conf 0.25 \
    --imgsz 640
```

### Key Arguments
* `--model`: Path to your trained YOLO weights (`best.pt`).
* `--input`: Root folder of the new images you want to process.
* `--output`: Output folder (defaults to `./runs/detect/Batch_Run_<timestamp>`).
* `--area`: Imaged area per photo in mm² (default: 0.48).
* `--max-reps`: Replicate columns emitted per run in the Excel report (default: 2).

---

## 📊 Output Examples
The script automatically generates raw, tidy, and wide-format CSV logs, alongside a multi-sheet Excel report with live formulas (no missing data is estimated). 

<img width="512" height="384" alt="392-2" src="https://github.com/user-attachments/assets/992b1b11-19d1-49aa-a11f-2b07abc5db3a" />
<img width="840" height="371" alt="Screenshot 2026-08-06 at 2 00 36 PM" src="https://github.com/user-attachments/assets/21c667f5-1507-42ba-87c4-f46e61f4cd62" />


---

## 🔮 Conclusion & Next Steps

This pipeline is fully operational for bounding-box object detection. 

**Future Pipeline Expansion:** Transition from Object Detection to Instance Segmentation.
* **Automated Morphometry:** Map the exact pixel boundaries of the stomata on maize leaves to automatically calculate physical dimensions (surface area, aperture width, etc.). This aligns with our ultimate goal of deploying **StomaSnap**, a handheld edge-AI imager for rapid, in-field optical phenotyping.
