Stomata Detection & Density Pipeline

This repository contains the computational backend for automated stomata detection, density calculation, and comprehensive data reporting. It replaces manual counting of nail-polish impressions by running a trained YOLOv8 model over a directory tree of leaf micrographs.

This software was developed as a methodological stepping stone toward StomaSnap, a handheld edge-AI imager designed for in-field optical phenotyping that eliminates destructive tissue sampling entirely.

Methodology

This pipeline automates the extraction of cellular trait data (stomatal density) from leaf images. The workflow is as follows:

Input: A hierarchical directory tree containing leaf micrographs (.jpg, .png, .tif), typically organized by Experiment/Run_Name/.

Inference: A trained YOLOv8 object detection model (best.pt) evaluates each image, identifying and counting individual stomata.

Aggregation: The script parses the image filenames to identify the Plant_ID and averages the stomata counts across biological replicates.

Calculation & Reporting: Replicate averages are divided by the defined imaging area (mm²) to calculate density. The system outputs raw data, tidy formats for R/Python analysis, and a fully styled, multi-sheet Excel report for human review.

Installation & Setup

It is highly recommended to run this project inside a Python virtual environment to prevent dependency conflicts.

🪟 Windows Setup

Open Command Prompt or PowerShell and run the following commands:

# 1. Navigate to the folder where you placed your files
cd path\to\stomata-detection-pipeline

# 2. Create a virtual environment named 'venv'
python -m venv venv

# 3. Activate the virtual environment
venv\Scripts\activate

# 4. Install the required dependencies
pip install -r requirements.txt


🍎 macOS & 🐧 Linux Setup

Open your Terminal and run the following commands:

# 1. Navigate to the folder where you placed your files
cd path/to/stomata-detection-pipeline

# 2. Create a virtual environment named 'venv'
python3 -m venv venv

# 3. Activate the virtual environment
source venv/bin/activate

# 4. Install the required dependencies
pip install -r requirements.txt


(Note: Ensure your trained YOLOv8 model weights, e.g., best.pt, and your dataset folder are placed within the repository folder before running).

Usage & Execution Codes

Activate your virtual environment (if not already active) and run the script via the command line. You must specify the path to your model weights and your input directory.

🪟 Windows Execution

python count_stomata.py --model runs\detect\train-6\weights\best.pt --input dataset\unlabel --area 0.48 --conf 0.25 --imgsz 640


🍎 macOS & 🐧 Linux Execution

python3 count_stomata.py --model runs/detect/train-6/weights/best.pt --input dataset/unlabel --area 0.48 --conf 0.25 --imgsz 640


Optional Arguments

You can append these flags to the commands above to customize the execution:

--output: Output folder (defaults to a timestamped folder in ./runs/detect/)

--max-reps: Replicate columns emitted per run (default: 2)

--no-save: Do not save YOLO annotated images (improves processing speed)

--no-excel: Skip the formatted Excel report generation

--help: Display the full list of available commands

Output Files

The pipeline generates several outputs mirroring the input folder hierarchy:

stomata_counts_raw.csv: Raw per-image counts.

density_by_run_tidy.csv: Aggregated density table.

master_density_log_WIDE.csv: Wide-format density report spaced for readability.

stomata_density_report.xlsx: Formatted Excel report with live formulas (requires openpyxl).

run.log: Console logging output detailing processed and skipped files.

Example Output: Excel Density Report

To illustrate the pipeline's automated reporting capabilities without sharing confidential data, here is a structural representation of the Density sheet generated within stomata_density_report.xlsx.

(Note: The actual Excel file features distinct color-coded run groups, a Summary sheet containing a bar chart, conditional color-scale formatting, and live dynamic formulas for Means, Densities, and Comparisons based on the designated editable Area cell).

Area imaged per photo (mm2): 0.48
