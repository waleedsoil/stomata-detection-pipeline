#!/usr/bin/env python3
"""Stomata Studio -- Visual Streamlit interface for stomata detection, labeling & training.

Wraps `count_stomata.py`, `dataset_tools.py`, LabelImg, and Ultralytics YOLOv8
into a clean web interface for students and researchers.

Authors & Credits (CRediT)
--------------------------
- Waleed Ramzan (Lead Developer -- Conceptualization, Software, Methodology,
  Data Curation, Validation, Visualization)
- Ahmad Tariq (Supporting Developer -- Software, Initial Model Training)
- Irsa Ejaz (Principal Investigator -- Supervision, Resources, Review)
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import torch

import count_stomata as cs
import dataset_tools as dt

REPO_ROOT = Path(__file__).resolve().parent
DEMO_DIR = REPO_ROOT / "sample_data" / "Demo_Experiment"
FIGURES_DIR = REPO_ROOT / "docs" / "figures"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

st.set_page_config(
    page_title="Stomata Studio",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


def detect_best_device() -> str:
    """Return the fastest available PyTorch compute device."""
    if torch.cuda.is_available():
        return "0"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def find_labelimg_executable() -> Optional[str]:
    """Locate labelimgpp / labelimgplusplus / labelImg in the active venv or PATH."""
    venv_bin = Path(sys.executable).resolve().parent
    for name in ("labelimgpp", "labelimgplusplus", "labelImg", "labelimg"):
        local_exe = venv_bin / name
        if local_exe.is_file():
            return str(local_exe)
        local_win = venv_bin / f"{name}.exe"
        if local_win.is_file():
            return str(local_win)
        found = shutil.which(name)
        if found:
            return found
    return None


def ensure_project_workspace(parent_dir: Path) -> Dict[str, Path]:
    """Create and return standardized project subfolders inside `parent_dir`."""
    paths = {
        "root": parent_dir,
        "images": parent_dir / "raw_images",
        "labels": parent_dir / "raw_labels",
        "classes": parent_dir / "raw_labels" / "classes.txt",
        "visualized": parent_dir / "visualized_labels",
        "dataset": parent_dir / "yolo_dataset",
        "models": parent_dir / "trained_models",
    }
    for key in ("root", "images", "labels", "visualized", "dataset", "models"):
        paths[key].mkdir(parents=True, exist_ok=True)
    if not paths["classes"].is_file():
        paths["classes"].write_text("stomata\n", encoding="utf-8")
    return paths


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
    safe_exp = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in experiment_name.strip()) or "Experiment"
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

    if "active_model_path" not in st.session_state:
        st.session_state["active_model_path"] = str(cs.DEFAULT_MODEL_PATH)

    st.sidebar.subheader("Detection & Calibration")
    model_path = st.sidebar.text_input(
        "Active Model Weights (.pt)",
        value=st.session_state["active_model_path"],
        help="Path to trained YOLOv8 weights (default: models/best.pt).",
    )
    st.session_state["active_model_path"] = model_path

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
        help="Uncheck for faster processing on large batches (e.g., 400+ photos).",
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
    """Main inference tab: run batch stomata counting and download Excel/CSV reports."""
    st.header("Batch Stomata Counter & Density Report")
    st.write(
        "Count stomata across leaf micrographs, average replicates per plant, compute stomatal density "
        "(stomata/mm²), and export the formatted Excel workbook (`stomata_density_report.xlsx`) and CSV logs."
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
    run_label = "1st_run"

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
                help="Supports nested Experiment/Run subfolders (e.g., Experiment/1st run/071-1.tif) or a single flat folder.",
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
            run_label = st.text_input("Run / Treatment Name", value="1st_run")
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
            wide_name = getattr(cs, "WIDE_CSV_NAME", "master_density_log_WIDE.csv")

            progress_bar.progress(1.0, text="Detection complete!")
            status_text.empty()

            st.session_state["last_run"] = {
                "output_dir": str(output_dir),
                "tidy_df": tidy_df,
                "raw_df": raw_df,
                "excel_path": str(excel_path) if excel_path else "",
                "tidy_csv_path": str(output_dir / cs.TIDY_CSV_NAME),
                "wide_csv_path": str(output_dir / wide_name),
                "raw_csv_path": str(output_dir / cs.RAW_CSV_NAME),
                "wide_name": wide_name,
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
        m2.metric("Plant / Run Rows", len(tidy_df))
        m3.metric("Mean Density (/mm²)", f"{tidy_df['Density'].mean():.2f}")
        m4.metric("Runs / Treatments", tidy_df["Run_Name"].nunique())

        dl1, dl2, dl3, dl4 = st.columns(4)
        excel_file = Path(res["excel_path"]) if res["excel_path"] else None
        if excel_file and excel_file.is_file():
            dl1.download_button(
                "📥 Excel Report (.xlsx)",
                data=excel_file.read_bytes(),
                file_name=cs.EXCEL_NAME,
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        tidy_csv = Path(res["tidy_csv_path"])
        if tidy_csv.is_file():
            dl2.download_button(
                "📥 Tidy Density (.csv)",
                data=tidy_csv.read_bytes(),
                file_name=cs.TIDY_CSV_NAME,
                mime="text/csv",
                use_container_width=True,
            )
        wide_csv = Path(res["wide_csv_path"])
        if wide_csv.is_file():
            dl3.download_button(
                "📥 Wide Master Log (.csv)",
                data=wide_csv.read_bytes(),
                file_name=res["wide_name"],
                mime="text/csv",
                use_container_width=True,
            )
        raw_csv = Path(res["raw_csv_path"])
        if raw_csv.is_file():
            dl4.download_button(
                "📥 Raw Image Counts (.csv)",
                data=raw_csv.read_bytes(),
                file_name=cs.RAW_CSV_NAME,
                mime="text/csv",
                use_container_width=True,
            )

        st.subheader("Run Summary Statistics")
        run_stats = (
            tidy_df.groupby("Run_Name", sort=False)["Density"]
            .agg(
                Plants="count",
                Mean="mean",
                SD="std",
                Median="median",
                Min="min",
                Max="max",
            )
            .reset_index()
        )
        run_stats["SD"] = run_stats["SD"].fillna(0.0)
        run_stats["CV (%)"] = (run_stats["SD"] / run_stats["Mean"] * 100.0).fillna(0.0)
        for col in ("Mean", "SD", "Median", "Min", "Max"):
            run_stats[col] = run_stats[col].round(2)
        run_stats["CV (%)"] = run_stats["CV (%)"].round(1)
        st.dataframe(run_stats, use_container_width=True, hide_index=True)

        st.subheader("Plant-Level Stomatal Density Table")
        st.dataframe(tidy_df, use_container_width=True, hide_index=True)

        if len(run_stats) >= 1:
            st.subheader("Mean Stomatal Density by Run / Treatment")
            fig, ax = plt.subplots(figsize=(7, 3.6))
            ax.bar(
                run_stats["Run_Name"],
                run_stats["Mean"],
                yerr=run_stats["SD"],
                capsize=5,
                color="#2E7D32",
                alpha=0.88,
            )
            ax.set_ylabel("Stomatal Density (stomata / mm²)")
            ax.set_xlabel("Run / Treatment")
            ax.set_title("Mean Stomatal Density (± SD)")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            st.pyplot(fig)
            plt.close(fig)

        annotated_rows = raw_df[raw_df["Annotated_Path"] != ""]
        if not annotated_rows.empty:
            st.subheader("Annotated Micrograph Detections (First 12 Previews)")
            cols = st.columns(2)
            for idx, row in enumerate(annotated_rows.head(12).itertuples()):
                img_file = Path(row.Annotated_Path)
                if img_file.is_file():
                    with cols[idx % 2]:
                        st.image(
                            str(img_file),
                            caption=f"{row.Experiment} | {row.Run_Name} | Plant {row.Plant_ID} — {row.Count} stomata",
                            use_container_width=True,
                        )


def tab_label_and_train_studio(params: dict) -> None:
    """Unified parent-folder workspace for LabelImg annotation, QC, splitting & training."""
    st.header("LabelImg & Custom Model Training Studio")
    st.write(
        "Set **one parent project directory** below. Stomata Studio creates and links "
        "`raw_images/`, `raw_labels/`, `classes.txt`, `visualized_labels/`, `yolo_dataset/`, and `trained_models/`."
    )

    with st.expander("Quick Notes: Labeling in LabelImg & Checking Model Fit", expanded=False):
        st.markdown(
            """
* **LabelImg Setup:** Ensure the left toolbar format button says **YOLO** (not PascalVOC), press **`W`** to draw tight boxes around guard cells, **`Ctrl/Cmd + S`** to save, and **`D`** for the next image.
* **Subsample Workflow (e.g., 100 new photos):** Label **30 representative photos** across treatments, split them into **20 train + 10 val** (`Validation Split = 0.35`), verify `mAP@50 > 0.90`, and run the remaining **70 unlabeled photos** in Tab 1.
* **Reading Fit Plots:** In `results.png`, both `train/box_loss` and `val/box_loss` should drop and flatten together. Use the peak of `BoxF1_curve.png` to pick your `Confidence Threshold`.
"""
        )

    if "project_parent_dir" not in st.session_state:
        st.session_state["project_parent_dir"] = str(Path.home() / "Desktop" / "Stomata_Training_Project")

    pc1, pc2 = st.columns([4, 1])
    with pc1:
        parent_str = st.text_input(
            "Parent Project Directory",
            value=st.session_state["project_parent_dir"],
            help="All raw images, LabelImg annotations, train/val splits, and trained models live inside this folder.",
        )
        st.session_state["project_parent_dir"] = parent_str
    with pc2:
        st.write("")
        st.write("")
        if st.button("📂 Browse...", key="btn_proj_parent", use_container_width=True):
            chosen = browse_folder_native("Select Parent Project Directory")
            if chosen:
                st.session_state["project_parent_dir"] = chosen
                st.rerun()

    parent_dir = Path(st.session_state["project_parent_dir"]).expanduser()
    ws = ensure_project_workspace(parent_dir)

    image_files = sorted(
        p for p in ws["images"].iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTS
    )
    label_files = sorted(
        p for p in ws["labels"].glob("*.txt")
        if p.name != "classes.txt" and not p.name.startswith(".")
    )

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Raw Images", len(image_files))
    s2.metric("YOLO Label Files", len(label_files))
    s3.metric("Classes File", "Ready" if ws["classes"].is_file() else "Missing")
    s4.metric("Compute Device", detect_best_device().upper())

    with st.expander("View Managed Folder Structure", expanded=False):
        st.code(
            f"{ws['root']}/\n"
            f"├── raw_images/          ({len(image_files)} images)\n"
            f"├── raw_labels/          ({len(label_files)} .txt files + classes.txt)\n"
            f"├── visualized_labels/   (verification box overlays)\n"
            f"├── yolo_dataset/        (train/val split + data.yaml)\n"
            f"└── trained_models/      (saved best.pt weights & fit plots)",
            language="text",
        )

    st.divider()
    st.subheader("Step 1: Add Images & Annotate in LabelImg")

    up_imgs = st.file_uploader(
        "Drop raw leaf micrographs here to copy them into `raw_images/` (or copy files directly into that folder)",
        type=["jpg", "jpeg", "png", "tif", "tiff", "bmp"],
        accept_multiple_files=True,
        key="studio_raw_uploader",
    )
    if up_imgs:
        if st.button("📥 Save Uploaded Images to Project `raw_images/`"):
            for uf in up_imgs:
                (ws["images"] / Path(uf.name).name).write_bytes(uf.getbuffer())
            st.success(f"Saved {len(up_imgs)} image(s) into `{ws['images']}`.")
            st.rerun()

    col_pre, col_lbl = st.columns(2)
    with col_pre:
        st.markdown("**Optional AI Pre-Labeling Shortcut**")
        st.caption(
            "Use your active `.pt` model (`conf=0.35`) to draft initial boxes in `raw_labels/` "
            "before opening LabelImg. Existing `.txt` files are never overwritten."
        )
        if st.button("✨ Auto-Draft Boxes with Current Model", use_container_width=True):
            if not image_files:
                st.warning("Add images to `raw_images/` first.")
            elif not params["model_path"].is_file():
                st.error(f"Model not found at `{params['model_path']}`.")
            else:
                with st.spinner("Drafting bounding boxes with YOLOv8..."):
                    model = get_cached_model(str(params["model_path"]))
                    drafted = 0
                    skipped = 0
                    for img_p in image_files:
                        out_txt = ws["labels"] / f"{img_p.stem}.txt"
                        if out_txt.is_file():
                            skipped += 1
                            continue
                        res_list = model.predict(source=str(img_p), conf=0.35, verbose=False)
                        lines: List[str] = []
                        if res_list and res_list[0].boxes is not None:
                            boxes = res_list[0].boxes
                            for cls_t, xywhn_t in zip(boxes.cls.tolist(), boxes.xywhn.tolist()):
                                lines.append(
                                    f"{int(cls_t)} {xywhn_t[0]:.6f} {xywhn_t[1]:.6f} {xywhn_t[2]:.6f} {xywhn_t[3]:.6f}"
                                )
                        out_txt.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                        drafted += 1
                st.success(f"Drafted labels for {drafted} image(s) (skipped {skipped} already-labeled image(s)).")
                st.rerun()

    with col_lbl:
        st.markdown("**Desktop Annotator (LabelImg / LabelImg++)**")
        labelimg_exe = find_labelimg_executable()
        if labelimg_exe:
            st.caption(f"Detected annotator: `{Path(labelimg_exe).name}` — pointed at `raw_images/` & `raw_labels/`.")
            if st.button("🏷️ Open LabelImg Now", type="primary", use_container_width=True):
                if not image_files:
                    st.warning("Add at least one image to `raw_images/` before launching LabelImg.")
                else:
                    try:
                        subprocess.Popen(
                            [labelimg_exe, str(ws["images"]), str(ws["classes"]), str(ws["labels"])],
                            start_new_session=True,
                        )
                        st.success(
                            "LabelImg launched! Check your Dock/Taskbar if the window opens behind your browser."
                        )
                    except Exception as exc:
                        st.error(f"Could not launch LabelImg: {exc}")
        else:
            st.warning("LabelImg is not installed in `.venv` yet.")
            if st.button("📦 Install LabelImg++ into Environment", type="primary", use_container_width=True):
                with st.spinner("Installing labelimgplusplus into .venv (~30 seconds)..."):
                    proc = subprocess.run(
                        [sys.executable, "-m", "pip", "install", "labelimgplusplus>=3.5.0"],
                        capture_output=True,
                        text=True,
                    )
                if proc.returncode == 0:
                    st.success("Installed LabelImg++! Click **Open LabelImg Now**.")
                    st.rerun()
                else:
                    st.error(f"Installation failed:\n{proc.stderr[-600:]}")

    st.divider()
    st.subheader("Step 2: Verify Labels & Build Train / Val Split")

    vc1, vc2, vc3 = st.columns([2, 1, 1])
    with vc1:
        val_ratio = st.slider("Validation Split Fraction", min_value=0.10, max_value=0.40, value=0.20, step=0.05)
    with vc2:
        seed = st.number_input("Random Seed", min_value=0, max_value=99999, value=42, step=1)
    with vc3:
        st.write("")
        st.write("")
        verify_split_clicked = st.button("🔍 Verify & Split Dataset", use_container_width=True)

    if verify_split_clicked:
        try:
            summary = dt.verify_labels(
                images_dir=ws["images"],
                labels_dir=ws["labels"],
                output_dir=ws["visualized"],
                save_overlays=True,
            )
            st.session_state["last_verify"] = summary

            if len(image_files) >= 2 and summary["matched_labels"] >= 2:
                split_res = dt.split_dataset(
                    images_dir=ws["images"],
                    labels_dir=ws["labels"],
                    output_dir=ws["dataset"],
                    val_ratio=float(val_ratio),
                    seed=int(seed),
                )
                st.session_state["last_split"] = split_res
            else:
                st.warning("Need at least 2 labeled images to create a train/val split.")
        except Exception as exc:
            st.error(f"Verification/split failed: {exc}")

    if "last_verify" in st.session_state:
        summary = st.session_state["last_verify"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Images Scanned", summary["total_images"])
        m2.metric("Matched Labels", summary["matched_labels"])
        m3.metric("Total Stomata Boxes", summary["total_boxes"])
        m4.metric("Malformed Files", len(summary["malformed_files"]))

        if summary["missing_labels"]:
            st.warning(f"Missing .txt labels for {len(summary['missing_labels'])} image(s): {summary['missing_labels'][:10]}")
        if summary["malformed_files"]:
            st.error(f"Malformed label files: {summary['malformed_files']}")

        overlays: List[str] = summary["overlay_paths"]
        if overlays:
            st.caption(f"Ground-truth label previews saved in `{ws['visualized']}`:")
            ocols = st.columns(2)
            for idx, p in enumerate(overlays[:4]):
                with ocols[idx % 2]:
                    st.image(p, caption=Path(p).name, use_container_width=True)

    if "last_split" in st.session_state:
        split_res = st.session_state["last_split"]
        st.success(
            f"Train/Val dataset ready at `{split_res['output_dir']}` "
            f"(**{split_res['train_count']} train** / **{split_res['val_count']} val** images)."
        )

    st.divider()
    st.subheader("Step 3: Train / Fine-Tune YOLOv8 & Inspect Model Fit")

    tc1, tc2, tc3, tc4 = st.columns(4)
    with tc1:
        base_choice = st.selectbox(
            "Starting Weights",
            options=[
                "Fine-tune current best.pt (Recommended)",
                "Train fresh yolov8n.pt",
            ],
        )
    with tc2:
        epochs = st.number_input("Epochs", min_value=5, max_value=500, value=50, step=5)
    with tc3:
        imgsz = st.selectbox("Image Size", options=[640, 800, 1024], index=0)
    with tc4:
        run_tag = st.text_input("Model Run Name", value=f"stomata_v_{datetime.now().strftime('%m%d_%H%M')}")

    if st.button("🚀 Train New Detection Model", type="primary", use_container_width=True):
        yaml_path = ws["dataset"] / "data.yaml"
        if not yaml_path.is_file():
            st.error("Run **Step 2: Verify & Split Dataset** first so `yolo_dataset/data.yaml` exists.")
        else:
            start_weights = (
                str(params["model_path"])
                if base_choice.startswith("Fine-tune") and params["model_path"].is_file()
                else "yolov8n.pt"
            )
            lr0 = 0.002 if base_choice.startswith("Fine-tune") else 0.01
            device = detect_best_device()
            safe_tag = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in run_tag.strip()) or "custom_run"

            with st.spinner(f"Training YOLOv8 for {epochs} epochs on `{device}`... (this may take 1–5 minutes)"):
                try:
                    from ultralytics import YOLO

                    yolo_model = YOLO(start_weights)
                    train_results = yolo_model.train(
                        data=str(yaml_path),
                        epochs=int(epochs),
                        imgsz=int(imgsz),
                        lr0=lr0,
                        device=device,
                        project=str(ws["models"]),
                        name=safe_tag,
                        exist_ok=True,
                        verbose=False,
                    )
                    run_dir = Path(train_results.save_dir)
                    best_pt = run_dir / "weights" / "best.pt"
                    st.session_state["last_trained_run"] = {
                        "run_dir": str(run_dir),
                        "best_pt": str(best_pt),
                    }
                    st.success(f"Training complete! Saved weights to `{best_pt}`.")
                except Exception as exc:
                    st.error(f"Training failed: {exc}")

    if "last_trained_run" in st.session_state:
        tr = st.session_state["last_trained_run"]
        run_dir = Path(tr["run_dir"])
        best_pt = Path(tr["best_pt"])

        if best_pt.is_file():
            if st.button("✅ Activate This Trained Model in Batch Counter", use_container_width=True):
                st.session_state["active_model_path"] = str(best_pt)
                st.success(f"Active model switched to `{best_pt}`!")
                st.rerun()

        res_csv = run_dir / "results.csv"
        if res_csv.is_file():
            df = pd.read_csv(res_csv)
            df.columns = [c.strip() for c in df.columns]
            last = df.iloc[-1]
            f1, f2, f3, f4 = st.columns(4)
            if "metrics/precision(B)" in df.columns:
                f1.metric("Precision", f"{last['metrics/precision(B)']:.3f}")
            if "metrics/recall(B)" in df.columns:
                f2.metric("Recall", f"{last['metrics/recall(B)']:.3f}")
            if "metrics/mAP50(B)" in df.columns:
                f3.metric("mAP@50", f"{last['metrics/mAP50(B)']:.3f}")
            if "metrics/mAP50-95(B)" in df.columns:
                f4.metric("mAP@50-95", f"{last['metrics/mAP50-95(B)']:.3f}")

        fit_figs = [
            ("Training & Validation Loss Curves", run_dir / "results.png"),
            ("Confusion Matrix", run_dir / "confusion_matrix.png"),
            ("F1-Confidence Curve", run_dir / "BoxF1_curve.png"),
            ("Validation Predictions", run_dir / "val_batch0_pred.jpg"),
        ]
        fcols = st.columns(2)
        for idx, (title, p) in enumerate(fit_figs):
            if p.is_file():
                with fcols[idx % 2]:
                    st.caption(title)
                    st.image(str(p), use_container_width=True)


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
    st.header("Quick-Start Guide & Citation")
    st.subheader("1. Organizing Your Experiment Folder")
    st.write("Group micrographs by experiment and run/treatment, with plant number and replicate in the filename:")
    st.code(
        "Kenyan Genotypes-SP2-Irsa/\n"
        "├── 1st run/\n"
        "│   ├── 071-1.tif\n"
        "│   └── 071-2.tif\n"
        "└── 2nd run/\n"
        "    ├── 071-1.tif\n"
        "    └── 071-2.tif",
        language="text",
    )
    st.markdown(
        r"""
* **Plant ID & Replicate Grouping:** By default, the second-to-last number in the filename (`071-1.tif` → Plant `71`, Replicate `1`) groups fields of view per plant and averages them in `density_by_run_tidy.csv`, `master_density_log_WIDE.csv`, and `stomata_density_report.xlsx`.

### 2. Calibrating Microscope Field Area ($\text{mm}^2$)
Measure the width and height of your microscope's field of view using a stage micrometer slide:
$$\text{Field Area (mm}^2\text{)} = \text{Width (mm)} \times \text{Height (mm)}$$
Enter that value in the sidebar (`Microscope Field Area (mm²)`) or edit cell `B4` in `stomata_density_report.xlsx` to rescale all densities automatically.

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
            "🏷️ LabelImg & Train Model",
            "📊 Model Benchmarks",
            "📖 Guide & Citation",
        ]
    )
    with t1:
        tab_batch_counter(params)
    with t2:
        tab_label_and_train_studio(params)
    with t3:
        tab_benchmarks()
    with t4:
        tab_guide()


if __name__ == "__main__":
    main()
