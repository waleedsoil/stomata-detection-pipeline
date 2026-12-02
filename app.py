#!/usr/bin/env python3
"""Stomata Studio -- Visual Streamlit interface for stomata detection & dataset QC.

Wraps `count_stomata.py` and `dataset_tools.py` into a zero-command-line web app
for students, agronomists, and plant phenotyping researchers.

Authors & Credits (CRediT)
--------------------------
- Waleed Ramzan (Lead Developer -- Conceptualization, Software, Methodology,
  Data Curation, Validation, Visualization)
- Ahmad Tariq (Supporting Developer -- Software, Initial Model Training)
- Irsa Ejaz (Principal Investigator -- Supervision, Resources, Review)
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import count_stomata as cs
import dataset_tools as dt

REPO_ROOT = Path(__file__).resolve().parent
DEMO_DIR = REPO_ROOT / "sample_data" / "Demo_Experiment"
FIGURES_DIR = REPO_ROOT / "docs" / "figures"

st.set_page_config(
    page_title="Stomata Studio",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


def browse_folder_native(prompt: str = "Select Folder") -> Optional[str]:
    """Open a native OS folder picker (Finder on macOS, Explorer on Windows)."""
    try:
        if sys.platform == "darwin":
            script = f'POSIX path of (choose folder with prompt "{prompt}")'
            proc = subprocess.run(
                ["osascript", "-e", script],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip().rstrip("/")
        elif os.name == "nt":
            ps_script = (
                "Add-Type -AssemblyName System.Windows.Forms; "
                "$f = New-Object System.Windows.Forms.FolderBrowserDialog; "
                f"$f.Description = '{prompt}'; "
                "$f.ShowNewFolderButton = $true; "
                "if ($f.ShowDialog() -eq 'OK') { Write-Output $f.SelectedPath }"
            )
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Sta", "-Command", ps_script],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
    except Exception:
        return None
    return None


@st.cache_resource(show_spinner="Loading YOLOv8 stomata detection weights...")
def get_cached_model(model_path_str: str):
    """Load and cache the YOLO model across runs."""
    return cs.load_model(Path(model_path_str))


def _save_uploaded_files(
    uploaded_files,
    experiment_name: str,
    run_name: str,
) -> Path:
    """Save browser-uploaded leaf micrographs into a structured batch folder."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_exp = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in experiment_name.strip()) or "Uploaded_Experiment"
    safe_run = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in run_name.strip()) or "Run_1"

    target_dir = REPO_ROOT / "runs" / "uploaded_inputs" / f"Batch_{stamp}" / safe_exp / safe_run
    target_dir.mkdir(parents=True, exist_ok=True)

    for uf in uploaded_files:
        out_path = target_dir / Path(uf.name).name
        out_path.write_bytes(uf.getbuffer())

    return target_dir.parent.parent


def render_sidebar() -> dict:
    """Render shared inference parameters in the sidebar."""
    st.sidebar.title("🔬 Stomata Studio")
    st.sidebar.caption("YOLOv8 Microscopic Stomata Detection & Density Pipeline")

    st.sidebar.subheader("Detection & Calibration")
    model_path = st.sidebar.text_input(
        "Model Weights (.pt)",
        value=str(cs.DEFAULT_MODEL_PATH),
        help="Path to trained YOLOv8 weights (default: models/best.pt).",
    )
    image_area_mm2 = st.sidebar.number_input(
        "Microscope Field Area (mm²)",
        min_value=0.001,
        max_value=100.0,
        value=float(cs.DEFAULT_IMAGE_AREA_MM2),
        step=0.01,
        format="%.4f",
        help="Physical leaf area captured in one micrograph (mm²). Used to compute stomata/mm².",
    )
    conf_thresh = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=0.95,
        value=float(cs.DEFAULT_CONF),
        step=0.05,
        help="Minimum YOLOv8 confidence score to count a bounding box as a stoma (default: 0.55).",
    )
    max_reps = st.sidebar.number_input(
        "Replicate Columns per Plant",
        min_value=1,
        max_value=20,
        value=int(cs.DEFAULT_MAX_REPS),
        step=1,
    )
    save_annotated = st.sidebar.checkbox(
        "Save & Preview Annotated Micrographs",
        value=True,
    )

    st.sidebar.divider()
    st.sidebar.markdown(
        "**Authors:** Waleed Ramzan, Ahmad Tariq, Irsa Ejaz  \n"
        "**License:** MIT"
    )

    return {
        "model_path": Path(model_path).expanduser(),
        "image_area_mm2": float(image_area_mm2),
        "conf": float(conf_thresh),
        "max_reps": int(max_reps),
        "save_annotated": bool(save_annotated),
    }


def tab_batch_counter(params: dict) -> None:
    """Main inference tab: run batch stomata counting and download Excel/CSV."""
    st.header("Batch Stomata Counter & Density Report")
    st.write(
        "Count stomata across leaf micrographs, calculate stomatal density (stomata/mm²), "
        "inspect bounding-box detections, and download a formatted multi-sheet Excel report."
    )

    if "batch_folder" not in st.session_state:
        st.session_state["batch_folder"] = str(DEMO_DIR)

    source_mode = st.radio(
        "Choose Input Source",
        options=[
            "Built-in Demo Experiment (4 leaf micrographs)",
            "Local Folder on Computer (Browse)",
            "Upload Leaf Micrographs (Drag & Drop)",
        ],
        horizontal=True,
    )

    input_dir: Optional[Path] = None
    uploaded_files = None
    exp_label = "My_Experiment"
    run_label = "Treatment_1"

    if source_mode.startswith("Built-in Demo"):
        input_dir = DEMO_DIR
        st.info(
            f"Using built-in demo folder: `{DEMO_DIR.relative_to(REPO_ROOT)}` "
            "(2 Control images + 2 Drought_Stress images)."
        )
    elif source_mode.startswith("Local Folder"):
        fc1, fc2 = st.columns([4, 1])
        with fc1:
            folder_str = st.text_input(
                "Folder Path Containing Leaf Micrographs",
                value=st.session_state["batch_folder"],
                help="Supports nested Experiment/Treatment subfolders or a flat folder of images.",
            )
            st.session_state["batch_folder"] = folder_str
        with fc2:
            st.write("")
            st.write("")
            if st.button("📂 Browse...", use_container_width=True):
                chosen = browse_folder_native("Select Folder of Leaf Micrographs")
                if chosen:
                    st.session_state["batch_folder"] = chosen
                    st.rerun()
        input_dir = Path(st.session_state["batch_folder"]).expanduser()
    else:
        col_a, col_b = st.columns(2)
        with col_a:
            exp_label = st.text_input("Experiment Name", value="Leaf_Assay_1")
        with col_b:
            run_label = st.text_input("Treatment / Run Name", value="Control")
        uploaded_files = st.file_uploader(
            "Drop leaf micrographs here (.jpg, .png, .tif)",
            type=["jpg", "jpeg", "png", "tif", "tiff", "bmp"],
            accept_multiple_files=True,
        )

    run_clicked = st.button("🚀 Run Stomata Detection", type="primary", use_container_width=True)

    if run_clicked:
        if not params["model_path"].is_file():
            st.error(f"Model weights not found at `{params['model_path']}`.")
            return

        if source_mode.startswith("Upload"):
            if not uploaded_files:
                st.warning("Please upload at least one leaf micrograph before running.")
                return
            input_dir = _save_uploaded_files(uploaded_files, exp_label, run_label)
        elif input_dir is None or not input_dir.is_dir():
            st.error(f"Input folder does not exist: `{input_dir}`")
            return

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = REPO_ROOT / "runs" / "detect" / f"Studio_Run_{stamp}"
        output_dir.mkdir(parents=True, exist_ok=True)

        config = cs.Config(
            model_path=params["model_path"],
            input_dir=input_dir,
            output_dir=output_dir,
            image_area_mm2=params["image_area_mm2"],
            conf=params["conf"],
            max_reps=params["max_reps"],
            save_annotated=params["save_annotated"],
            write_excel=True,
        )

        progress_bar = st.progress(0.0, text="Initializing YOLOv8 model...")
        status_text = st.empty()

        def on_progress(current: int, total: int, filename: str) -> None:
            frac = current / max(1, total)
            progress_bar.progress(frac, text=f"Processing {current}/{total}: {filename}")
            status_text.caption(f"Analyzing `{filename}`...")

        try:
            model = get_cached_model(str(config.model_path))
            cs.setup_logging(verbose=False)
            cs.attach_log_file(output_dir / cs.LOG_FILE_NAME)
            records = cs.process_images(config, model, progress_callback=on_progress)
            if not records:
                progress_bar.empty()
                st.warning("No readable images were found in the selected input.")
                return

            tidy_df = cs.calculate_density(records, config)
            cs.export_to_csv(records, tidy_df, config)
            excel_path = cs.export_to_excel(records, config)
            raw_df = cs.records_to_dataframe(records)

            progress_bar.progress(1.0, text="Detection complete!")
            status_text.empty()

            st.session_state["last_run"] = {
                "output_dir": str(output_dir),
                "tidy_df": tidy_df,
                "raw_df": raw_df,
                "excel_path": str(excel_path) if excel_path else "",
                "tidy_csv_path": str(output_dir / cs.TIDY_CSV_NAME),
                "raw_csv_path": str(output_dir / cs.RAW_CSV_NAME),
            }
        except Exception as exc:
            st.error(f"Detection failed: {exc}")
            return

    if "last_run" in st.session_state:
        res = st.session_state["last_run"]
        tidy_df: pd.DataFrame = res["tidy_df"]
        raw_df: pd.DataFrame = res["raw_df"]

        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Images Processed", len(raw_df))
        m2.metric("Total Stomata Detected", int(raw_df["Count"].sum()))
        m3.metric("Mean Density (/mm²)", f"{tidy_df['Density'].mean():.1f}")
        m4.metric("Treatments / Runs", tidy_df["Run_Name"].nunique())

        dl1, dl2, dl3 = st.columns(3)
        excel_file = Path(res["excel_path"]) if res["excel_path"] else None
        if excel_file and excel_file.is_file():
            dl1.download_button(
                "📥 Download Excel Report (.xlsx)",
                data=excel_file.read_bytes(),
                file_name=cs.EXCEL_NAME,
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        tidy_csv = Path(res["tidy_csv_path"])
        if tidy_csv.is_file():
            dl2.download_button(
                "📥 Download Tidy Density (.csv)",
                data=tidy_csv.read_bytes(),
                file_name=cs.TIDY_CSV_NAME,
                mime="text/csv",
                use_container_width=True,
            )
        raw_csv = Path(res["raw_csv_path"])
        if raw_csv.is_file():
            dl3.download_button(
                "📥 Download Per-Image Counts (.csv)",
                data=raw_csv.read_bytes(),
                file_name=cs.RAW_CSV_NAME,
                mime="text/csv",
                use_container_width=True,
            )

        st.subheader("Stomatal Density Summary Table")
        st.dataframe(tidy_df, use_container_width=True, hide_index=True)

        if tidy_df["Run_Name"].nunique() >= 1:
            st.subheader("Mean Stomatal Density by Treatment / Run")
            summary_plot = (
                tidy_df.groupby("Run_Name")["Density"]
                .agg(["mean", "std"])
                .reset_index()
            )
            fig, ax = plt.subplots(figsize=(7, 3.6))
            ax.bar(
                summary_plot["Run_Name"],
                summary_plot["mean"],
                yerr=summary_plot["std"].fillna(0.0),
                capsize=5,
                color="#2E7D32",
                alpha=0.88,
            )
            ax.set_ylabel("Stomatal Density (stomata / mm²)")
            ax.set_xlabel("Treatment / Run")
            ax.set_title("Mean Stomatal Density Across Runs")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            st.pyplot(fig)
            plt.close(fig)

        annotated_rows = raw_df[raw_df["Annotated_Path"] != ""]
        if not annotated_rows.empty:
            st.subheader("Annotated Micrograph Detections")
            cols = st.columns(2)
            for idx, row in enumerate(annotated_rows.itertuples()):
                img_file = Path(row.Annotated_Path)
                if img_file.is_file():
                    with cols[idx % 2]:
                        st.image(
                            str(img_file),
                            caption=f"{row.Experiment} | {row.Run_Name} | Plant {row.Plant_ID} — {row.Count} stomata",
                            use_container_width=True,
                        )


def tab_dataset_tools() -> None:
    """Student label verification and 80/20 train/val dataset splitter."""
    st.header("Student Dataset Tools: Label Checker & 80/20 Splitter")
    st.write(
        "Use these tools after annotating leaf micrographs in makesense.ai, LabelImg, or Roboflow "
        "to catch formatting mistakes and prepare an 80/20 train/validation dataset for YOLOv8."
    )

    if "lbl_images_dir" not in st.session_state:
        st.session_state["lbl_images_dir"] = str(REPO_ROOT / "raw_images")
    if "lbl_labels_dir" not in st.session_state:
        st.session_state["lbl_labels_dir"] = str(REPO_ROOT / "raw_labels")

    col1, col2 = st.columns(2)
    with col1:
        ic1, ic2 = st.columns([3, 1])
        with ic1:
            images_dir_str = st.text_input(
                "Annotated Images Folder",
                value=st.session_state["lbl_images_dir"],
            )
            st.session_state["lbl_images_dir"] = images_dir_str
        with ic2:
            st.write("")
            st.write("")
            if st.button("📂 Browse", key="btn_img_dir", use_container_width=True):
                chosen = browse_folder_native("Select Annotated Images Folder")
                if chosen:
                    st.session_state["lbl_images_dir"] = chosen
                    st.rerun()

    with col2:
        lc1, lc2 = st.columns([3, 1])
        with lc1:
            labels_dir_str = st.text_input(
                "YOLO Labels Folder (.txt)",
                value=st.session_state["lbl_labels_dir"],
            )
            st.session_state["lbl_labels_dir"] = labels_dir_str
        with lc2:
            st.write("")
            st.write("")
            if st.button("📂 Browse", key="btn_lbl_dir", use_container_width=True):
                chosen = browse_folder_native("Select YOLO Labels Folder")
                if chosen:
                    st.session_state["lbl_labels_dir"] = chosen
                    st.rerun()

    st.subheader("1. Verify YOLO Annotations & Preview Boxes")
    if st.button("🔍 Verify Labels & Render Overlays"):
        try:
            summary = dt.verify_labels(
                images_dir=Path(st.session_state["lbl_images_dir"]).expanduser(),
                labels_dir=Path(st.session_state["lbl_labels_dir"]).expanduser(),
                output_dir=REPO_ROOT / "visualized_labels",
                save_overlays=True,
            )
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Images Scanned", summary["total_images"])
            c2.metric("Matched Labels", summary["matched_labels"])
            c3.metric("Total Stomata Boxes", summary["total_boxes"])
            c4.metric("Malformed Files", len(summary["malformed_files"]))

            if summary["missing_labels"]:
                st.warning(f"Missing .txt labels for {len(summary['missing_labels'])} image(s): {summary['missing_labels'][:10]}")
            if summary["empty_labels"]:
                st.info(f"Empty label files (0 stomata): {summary['empty_labels'][:10]}")
            if summary["malformed_files"]:
                st.error(f"Malformed label files: {summary['malformed_files']}")

            overlays: List[str] = summary["overlay_paths"]
            if overlays:
                st.caption(f"Showing up to 4 ground-truth overlay previews from `{summary['output_dir']}`:")
                pcols = st.columns(2)
                for idx, p in enumerate(overlays[:4]):
                    with pcols[idx % 2]:
                        st.image(p, caption=Path(p).name, use_container_width=True)
        except Exception as exc:
            st.error(f"Verification failed: {exc}")

    st.divider()
    st.subheader("2. Split Dataset into 80/20 Train & Validation Sets")
    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        out_dataset_str = st.text_input("Output Dataset Folder", value=str(REPO_ROOT / "student_dataset"))
    with sc2:
        val_ratio = st.slider("Validation Split Fraction", min_value=0.10, max_value=0.40, value=0.20, step=0.05)
    with sc3:
        seed = st.number_input("Random Seed", min_value=0, max_value=99999, value=42, step=1)

    if st.button("✂️ Build Train/Val Dataset & data.yaml"):
        try:
            split_res = dt.split_dataset(
                images_dir=Path(st.session_state["lbl_images_dir"]).expanduser(),
                labels_dir=Path(st.session_state["lbl_labels_dir"]).expanduser(),
                output_dir=Path(out_dataset_str).expanduser(),
                val_ratio=float(val_ratio),
                seed=int(seed),
            )
            st.success(
                f"Created dataset with **{split_res['train_count']} training** and "
                f"**{split_res['val_count']} validation** images at `{split_res['output_dir']}`."
            )
            st.code(
                f"yolo detect train data={split_res['yaml_path']} model=models/best.pt epochs=40 imgsz=640",
                language="bash",
            )
        except Exception as exc:
            st.error(f"Dataset split failed: {exc}")


def tab_benchmarks() -> None:
    """Display pretrained YOLOv8 validation curves and final metrics."""
    st.header("Pretrained Model Benchmarks (`models/best.pt`)")
    st.write(
        "Validation curves and confusion matrix from the primary training run (`train-6`) "
        "included in `docs/figures/`."
    )

    csv_path = FIGURES_DIR / "results.csv"
    if csv_path.is_file():
        df = pd.read_csv(csv_path)
        df.columns = [c.strip() for c in df.columns]
        last = df.iloc[-1]
        m1, m2, m3, m4 = st.columns(4)
        if "metrics/precision(B)" in df.columns:
            m1.metric("Precision", f"{last['metrics/precision(B)']:.3f}")
        if "metrics/recall(B)" in df.columns:
            m2.metric("Recall", f"{last['metrics/recall(B)']:.3f}")
        if "metrics/mAP50(B)" in df.columns:
            m3.metric("mAP@50", f"{last['metrics/mAP50(B)']:.3f}")
        if "metrics/mAP50-95(B)" in df.columns:
            m4.metric("mAP@50-95", f"{last['metrics/mAP50-95(B)']:.3f}")

    fig_specs = [
        ("Training & Validation Curves", FIGURES_DIR / "results.png"),
        ("Confusion Matrix", FIGURES_DIR / "confusion_matrix.png"),
        ("Precision-Recall Curve", FIGURES_DIR / "BoxPR_curve.png"),
        ("F1-Confidence Curve", FIGURES_DIR / "BoxF1_curve.png"),
    ]
    cols = st.columns(2)
    for idx, (title, path) in enumerate(fig_specs):
        if path.is_file():
            with cols[idx % 2]:
                st.subheader(title)
                st.image(str(path), use_container_width=True)


def tab_guide() -> None:
    """Quick classroom guide and CRediT attribution."""
    st.header("Classroom Quick-Start Guide & Citation")
    st.subheader("1. Organizing Your Experiment Folder")
    st.write("Group your micrographs by experiment and treatment/run:")
    st.code(
        "My_Experiment/\n"
        "├── Control/\n"
        "│   ├── Plant01_1.jpg\n"
        "│   └── Plant01_2.jpg\n"
        "└── Drought_Stress/\n"
        "    ├── Plant02_1.jpg\n"
        "    └── Plant02_2.jpg",
        language="text",
    )
    st.markdown(
        r"""
* **Plant ID Extraction:** By default, the pipeline reads the second-to-last number group in each filename (`Plant01_1.jpg` → Plant `1`, replicate `1`) and averages all replicates per plant.

### 2. Calibrating Microscope Field Area ($\text{mm}^2$)
Measure the width and height of your microscope's field of view using a stage micrometer slide:
$$\text{Field Area (mm}^2\text{)} = \text{Width (mm)} \times \text{Height (mm)}$$
Enter that value in the sidebar (`Microscope Field Area (mm²)`) or edit cell `B4` in the generated Excel report (`stomata_density_report.xlsx`) to automatically rescale all density values.

### 3. Authors & Contributors (CRediT)
* **Waleed Ramzan** — Lead Developer (*Conceptualization, Software, Methodology, Data Curation, Validation, Visualization*) — ORCID: `0009-0006-9274-645X`
* **Ahmad Tariq** — Supporting Developer (*Software, Initial Model Training*) — ORCID: `0009-0008-1066-5539`
* **Irsa Ejaz** — Principal Investigator (*Supervision, Resources, Review*) — ORCID: `0000-0002-7622-9309`
"""
    )


def main() -> None:
    params = render_sidebar()
    t1, t2, t3, t4 = st.tabs(
        [
            "🔬 Batch Counter & Density",
            "🏷️ Label Checker & 80/20 Splitter",
            "📊 Model Benchmarks",
            "📖 Guide & Citation",
        ]
    )
    with t1:
        tab_batch_counter(params)
    with t2:
        tab_dataset_tools()
    with t3:
        tab_benchmarks()
    with t4:
        tab_guide()


if __name__ == "__main__":
    main()
