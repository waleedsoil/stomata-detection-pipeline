#!/usr/bin/env python3
"""Stomata Studio -- Visual Streamlit interface for stomata detection, factorial stats & training.

Wraps `count_stomata.py`, `dataset_tools.py`, `factorial_analysis.py`, LabelImg,
and Ultralytics YOLOv8 into a zero-command-line web app for students and researchers.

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
import factorial_analysis as fa

REPO_ROOT = Path(__file__).resolve().parent
DEMO_DIR = REPO_ROOT / "sample_data" / "Demo_Experiment"
FIGURES_DIR = REPO_ROOT / "docs" / "figures"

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
    candidates = ["labelimgpp", "labelimgplusplus", "labelImg", "labelimg"]
    for name in candidates:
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
    st.sidebar.caption("YOLOv8 Stomata Detection, Factorial Stats & Training")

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
    """Fast inference tab: count stomata across 1 folder or 500+ peels and export Excel/CSV."""
    st.header("Batch Stomata Counter & Density Report")
    st.write(
        "Fast density counting for large photo sets (e.g., 500 peels in one folder) or pre-grouped runs. "
        "Uncheck **Save & Preview Annotated Micrographs** in the sidebar for maximum speed on hundreds of photos."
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
                help="Supports a flat folder of 500 photos or nested Experiment/Treatment subfolders.",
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


def tab_factorial_studio(params: dict) -> None:
    """JASP-style 1-way & 2-way factorial folder mapper, naming-scheme parser & ANOVA studio."""
    st.header("Factorial Design & Statistical Analysis (JASP-Style)")
    st.write(
        "Map your treatment folders directly to experimental factors (no manual file renaming needed) "
        "or parse structured filenames, then run automated stomata counting, **Type III ANOVA**, "
        "**interaction plots**, and **biological trend interpretation**."
    )

    design_type = st.radio(
        "1. Select Experimental Design",
        options=[
            "2-Way Factorial Design (Factor A × Factor B — e.g., 2 × 2 = 4 folders)",
            "1-Way Design (Single Factor — e.g., 2 to 6 treatment folders)",
        ],
        horizontal=True,
    )
    is_two_way = design_type.startswith("2-Way")

    d1, d2 = st.columns(2)
    with d1:
        factor_a_name = st.text_input("Factor A Name", value="Nitrogen")
        levels_a_raw = st.text_input(
            "Factor A Levels (comma-separated)",
            value="Low_N, High_N",
            help="Enter 2 or more levels separated by commas.",
        )
    with d2:
        if is_two_way:
            factor_b_name = st.text_input("Factor B Name", value="Water")
            levels_b_raw = st.text_input(
                "Factor B Levels (comma-separated)",
                value="Control, Drought",
                help="Enter 2 or more levels separated by commas.",
            )
        else:
            factor_b_name = None
            levels_b_raw = ""

    levels_a = [x.strip() for x in levels_a_raw.split(",") if x.strip()] or ["Level_1", "Level_2"]
    levels_b = (
        ([x.strip() for x in levels_b_raw.split(",") if x.strip()] or ["Level_1", "Level_2"])
        if is_two_way
        else ["All"]
    )

    input_mode = st.radio(
        "2. How Are Your Photos Organized?",
        options=[
            "Point Each Factor Cell to Its Folder (JASP-Style — Recommended)",
            "Single Mixed Folder with Filename Naming Scheme (e.g., LowN_Drought_Plant01_1.jpg)",
        ],
        horizontal=True,
    )

    cell_specs: List[Dict[str, str]] = []
    if is_two_way:
        for fa_lvl in levels_a:
            for fb_lvl in levels_b:
                cell_specs.append({"fa": fa_lvl, "fb": fb_lvl})
    else:
        for fa_lvl in levels_a:
            cell_specs.append({"fa": fa_lvl, "fb": "All"})

    folder_mappings: List[Dict[str, Any]] = []
    naming_cfg: Dict[str, Any] = {}

    if input_mode.startswith("Point Each Factor"):
        st.caption(
            f"Your design has **{len(cell_specs)} treatment cells**. Point each cell to the folder carrying its peel photos "
            "(or use **Auto-Fill from Parent Folder** if all treatment folders sit inside one parent folder)."
        )

        if st.button("🪄 Auto-Fill Cell Folders from One Parent Directory"):
            parent_chosen = browse_folder_native("Select Parent Folder Containing Treatment Subfolders")
            if parent_chosen:
                subfolders = sorted(
                    p for p in Path(parent_chosen).iterdir()
                    if p.is_dir() and not p.name.startswith(".")
                )
                for idx, spec in enumerate(cell_specs):
                    key_name = f"fac_cell_dir_{idx}_{spec['fa']}_{spec['fb']}"
                    if idx < len(subfolders):
                        st.session_state[key_name] = str(subfolders[idx])
                st.rerun()

        for idx, spec in enumerate(cell_specs):
            key_name = f"fac_cell_dir_{idx}_{spec['fa']}_{spec['fb']}"
            if key_name not in st.session_state:
                st.session_state[key_name] = ""

            c_lbl, c_path, c_btn = st.columns([2.2, 4.3, 1.0])
            with c_lbl:
                if is_two_way:
                    st.markdown(f"**Cell {idx + 1}:** `{factor_a_name} = {spec['fa']}` × `{factor_b_name} = {spec['fb']}`")
                else:
                    st.markdown(f"**Group {idx + 1}:** `{factor_a_name} = {spec['fa']}`")
                cur_p = Path(st.session_state[key_name]).expanduser() if st.session_state[key_name].strip() else None
                n_imgs = len(fa.list_images_in_folder(cur_p)) if (cur_p and cur_p.is_dir()) else 0
                st.caption(f"{n_imgs} photo(s) detected" if n_imgs else "No folder selected yet")
            with c_path:
                val_str = st.text_input(
                    f"Folder for Cell {idx + 1}",
                    value=st.session_state[key_name],
                    label_visibility="collapsed",
                    placeholder="Paste folder path or click Browse...",
                    key=f"input_{key_name}",
                )
                st.session_state[key_name] = val_str
            with c_btn:
                if st.button("📂 Browse", key=f"btn_{key_name}", use_container_width=True):
                    chosen = browse_folder_native(
                        f"Select Photos for {spec['fa']}" + (f" x {spec['fb']}" if is_two_way else "")
                    )
                    if chosen:
                        st.session_state[key_name] = chosen
                        st.rerun()

            folder_mappings.append(
                {
                    "fa": spec["fa"],
                    "fb": spec["fb"],
                    "folder": Path(st.session_state[key_name]).expanduser() if st.session_state[key_name].strip() else None,
                }
            )
    else:
        st.info(
            "**Recommended Filename Naming Scheme:** `{FactorA}_{FactorB}_Plant{ID}_Rep{Rep}.jpg` "
            "(for example: `LowN_Control_Plant01_1.jpg`, `HighN_Drought_Plant08_2.jpg`). "
            "Multiple photos sharing the same `Plant ID` within a treatment are averaged automatically per plant."
        )
        if "mixed_factorial_folder" not in st.session_state:
            st.session_state["mixed_factorial_folder"] = ""

        mc1, mc2 = st.columns([4, 1])
        with mc1:
            m_str = st.text_input(
                "Folder Containing All Named Micrographs",
                value=st.session_state["mixed_factorial_folder"],
            )
            st.session_state["mixed_factorial_folder"] = m_str
        with mc2:
            st.write("")
            st.write("")
            if st.button("📂 Browse...", key="btn_mixed_fac", use_container_width=True):
                chosen = browse_folder_native("Select Folder of Named Micrographs")
                if chosen:
                    st.session_state["mixed_factorial_folder"] = chosen
                    st.rerun()

        t1, t2, t3, t4, t5 = st.columns(5)
        with t1:
            delim = st.text_input("Separator", value="_")
        with t2:
            fa_idx = st.number_input(f"{factor_a_name} Position (0-based)", min_value=0, max_value=10, value=0)
        with t3:
            fb_idx = (
                st.number_input(f"{factor_b_name} Position (0-based)", min_value=0, max_value=10, value=1)
                if is_two_way
                else None
            )
        with t4:
            plant_idx = st.number_input("Plant ID Position", min_value=0, max_value=10, value=2 if is_two_way else 1)
        with t5:
            rep_idx = st.number_input("Replicate Position", min_value=0, max_value=10, value=3 if is_two_way else 2)

        mixed_dir = Path(st.session_state["mixed_factorial_folder"]).expanduser() if st.session_state["mixed_factorial_folder"].strip() else None
        naming_cfg = {
            "folder": mixed_dir,
            "delim": delim,
            "fa_idx": int(fa_idx),
            "fb_idx": int(fb_idx) if fb_idx is not None else None,
            "plant_idx": int(plant_idx),
            "rep_idx": int(rep_idx),
        }

        if mixed_dir and mixed_dir.is_dir():
            sample_imgs = fa.list_images_in_folder(mixed_dir)[:6]
            if sample_imgs:
                preview_rows = []
                for p in sample_imgs:
                    parsed = fa.parse_filename_tokens(
                        p.name,
                        delimiter=delim,
                        factor_a_idx=int(fa_idx),
                        factor_b_idx=int(fb_idx) if fb_idx is not None else None,
                        plant_id_idx=int(plant_idx),
                        rep_idx=int(rep_idx),
                    )
                    row_p = {"Filename": p.name, factor_a_name: parsed["Factor_A"]}
                    if is_two_way and factor_b_name:
                        row_p[factor_b_name] = parsed["Factor_B"]
                    row_p["Plant_ID"] = parsed["Plant_ID"]
                    row_p["Replicate"] = parsed["Replicate"]
                    preview_rows.append(row_p)
                st.caption("Live Naming Scheme Preview (first 6 files):")
                st.dataframe(pd.DataFrame(preview_rows), use_container_width=True, hide_index=True)

    err_bar_choice = st.selectbox("Plot Error Bars", options=["SE (Standard Error — JASP Default)", "SD (Standard Deviation)"], index=0)
    err_mode = "SE" if err_bar_choice.startswith("SE") else "SD"

    if st.button("🚀 Run Factorial Detection & Statistical Analysis", type="primary", use_container_width=True):
        if not params["model_path"].is_file():
            st.error(f"Model weights not found at `{params['model_path']}`.")
            return

        work_items: List[Dict[str, Any]] = []
        if input_mode.startswith("Point Each Factor"):
            for m in folder_mappings:
                f_dir: Optional[Path] = m["folder"]
                if f_dir is None or not f_dir.is_dir():
                    st.error(f"Missing or invalid folder for `{m['fa']}`" + (f" × `{m['fb']}`" if is_two_way else "") + ".")
                    return
                imgs = fa.list_images_in_folder(f_dir)
                if not imgs:
                    st.error(f"No readable images found in `{f_dir}`.")
                    return
                for img_p in imgs:
                    nums = [int(x) for x in __import__("re").findall(r"\d+", img_p.stem)]
                    if len(nums) >= 2:
                        pid, rep_lbl = str(nums[-2]), str(nums[-1])
                    elif len(nums) == 1:
                        pid, rep_lbl = str(nums[0]), "1"
                    else:
                        pid, rep_lbl = img_p.stem, "1"
                    work_items.append(
                        {
                            "fa": m["fa"],
                            "fb": m["fb"],
                            "plant_id": pid,
                            "rep": rep_lbl,
                            "path": img_p,
                        }
                    )
        else:
            m_dir: Optional[Path] = naming_cfg.get("folder")
            if m_dir is None or not m_dir.is_dir():
                st.error("Please select a valid folder containing your named micrographs.")
                return
            imgs = fa.list_images_in_folder(m_dir)
            if not imgs:
                st.error(f"No readable images found in `{m_dir}`.")
                return
            for img_p in imgs:
                parsed = fa.parse_filename_tokens(
                    img_p.name,
                    delimiter=naming_cfg["delim"],
                    factor_a_idx=naming_cfg["fa_idx"],
                    factor_b_idx=naming_cfg["fb_idx"],
                    plant_id_idx=naming_cfg["plant_idx"],
                    rep_idx=naming_cfg["rep_idx"],
                )
                work_items.append(
                    {
                        "fa": parsed["Factor_A"],
                        "fb": parsed["Factor_B"],
                        "plant_id": parsed["Plant_ID"],
                        "rep": parsed["Replicate"],
                        "path": img_p,
                    }
                )

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = REPO_ROOT / "runs" / "factorial" / f"Factorial_{stamp}"
        out_dir.mkdir(parents=True, exist_ok=True)
        ann_dir = out_dir / "annotated"
        if params["save_annotated"]:
            ann_dir.mkdir(parents=True, exist_ok=True)

        model = get_cached_model(str(params["model_path"]))
        progress_bar = st.progress(0.0, text="Running YOLOv8 detection across experimental design...")
        records: List[fa.FactorialImageRecord] = []

        for idx, item in enumerate(work_items, start=1):
            img_p: Path = item["path"]
            progress_bar.progress(idx / len(work_items), text=f"Detecting {idx}/{len(work_items)}: {img_p.name}")
            res_list = model.predict(source=str(img_p), conf=params["conf"], verbose=False)
            count = 0
            ann_path_str = ""
            if res_list:
                r0 = res_list[0]
                count = int(len(r0.boxes)) if r0.boxes is not None else 0
                if params["save_annotated"]:
                    safe_name = f"{item['fa']}_{item['fb']}_{img_p.name}".replace(" ", "_")
                    ann_file = ann_dir / safe_name
                    r0.save(filename=str(ann_file))
                    ann_path_str = str(ann_file)
            records.append(
                fa.FactorialImageRecord(
                    factor_a=item["fa"],
                    factor_b=item["fb"],
                    plant_id=item["plant_id"],
                    replicate_label=item["rep"],
                    count=count,
                    image_path=str(img_p),
                    annotated_path=ann_path_str,
                )
            )

        progress_bar.empty()
        raw_df, plant_df = fa.aggregate_plant_level(
            records,
            image_area_mm2=params["image_area_mm2"],
            factor_a_order=levels_a,
            factor_b_order=levels_b if is_two_way else None,
        )
        desc = fa.compute_descriptives(plant_df, factor_a_name, factor_b_name if is_two_way else None)
        anova_df, anova_info = fa.compute_anova_type3(plant_df, factor_a_name, factor_b_name if is_two_way else None)
        interp_md = fa.generate_interpretation(
            anova_info,
            desc,
            plant_df,
            factor_a_name,
            factor_b_name if is_two_way else None,
        )
        fig = fa.build_factorial_plots(
            plant_df,
            desc["cells"],
            factor_a_name,
            factor_b_name if is_two_way else None,
            error_bar=err_mode,
        )
        excel_path = out_dir / "factorial_stomata_report.xlsx"
        fa.export_factorial_excel(
            output_path=excel_path,
            anova_df=anova_df,
            desc=desc,
            plant_df=plant_df,
            raw_df=raw_df,
            interpretation_md=interp_md,
            image_area_mm2=params["image_area_mm2"],
            fig=fig,
        )
        plt.close(fig)

        st.session_state["last_factorial"] = {
            "factor_a_name": factor_a_name,
            "factor_b_name": factor_b_name if is_two_way else None,
            "is_two_way": is_two_way,
            "err_mode": err_mode,
            "raw_df": raw_df,
            "plant_df": plant_df,
            "desc": desc,
            "anova_df": anova_df,
            "anova_info": anova_info,
            "interp_md": interp_md,
            "excel_path": str(excel_path),
        }

    if "last_factorial" in st.session_state:
        fres = st.session_state["last_factorial"]
        raw_df: pd.DataFrame = fres["raw_df"]
        plant_df: pd.DataFrame = fres["plant_df"]
        desc: Dict[str, pd.DataFrame] = fres["desc"]
        anova_df: pd.DataFrame = fres["anova_df"]

        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Photos", len(raw_df))
        m2.metric("Biological Replicates (Plants)", len(plant_df))
        m3.metric("Treatment Cells", len(desc["cells"]))
        m4.metric("Grand Mean Density (/mm²)", f"{plant_df['Density'].mean():.1f}")

        dl1, dl2 = st.columns(2)
        xl_f = Path(fres["excel_path"])
        if xl_f.is_file():
            dl1.download_button(
                "📥 Download JASP-Style Factorial Excel Report (.xlsx)",
                data=xl_f.read_bytes(),
                file_name="factorial_stomata_report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        dl2.download_button(
            "📥 Download Plant-Level Tidy Data for JASP / R (.csv)",
            data=plant_df.to_csv(index=False).encode("utf-8"),
            file_name="factorial_plant_level_data.csv",
            mime="text/csv",
            use_container_width=True,
        )

        st.subheader("ANOVA — Stomatal Density (Type III Sum of Squares)")
        if not anova_df.empty:
            st.dataframe(anova_df, use_container_width=True, hide_index=True)
        else:
            st.warning(fres["anova_info"].get("reason", "ANOVA could not be computed."))

        st.subheader("Descriptives — Treatment Combinations")
        st.dataframe(desc["cells"], use_container_width=True, hide_index=True)

        if fres["is_two_way"] and fres["factor_b_name"]:
            mc_a, mc_b = st.columns(2)
            with mc_a:
                st.caption(f"Marginal Means — {fres['factor_a_name']}")
                st.dataframe(desc["marginal_a"], use_container_width=True, hide_index=True)
            with mc_b:
                st.caption(f"Marginal Means — {fres['factor_b_name']}")
                st.dataframe(desc["marginal_b"], use_container_width=True, hide_index=True)

        st.subheader("Descriptives & Interaction Plots")
        fig_live = fa.build_factorial_plots(
            plant_df,
            desc["cells"],
            fres["factor_a_name"],
            fres["factor_b_name"],
            error_bar=fres["err_mode"],
        )
        st.pyplot(fig_live)
        plt.close(fig_live)

        st.subheader("Statistical & Biological Interpretation")
        st.info(fres["interp_md"])


def tab_label_and_train_studio(params: dict) -> None:
    """Unified parent-folder workspace for LabelImg annotation, QC, training & fit diagnosis."""
    st.header("LabelImg & Custom Model Training Studio")
    st.write(
        "Only needed if your species or microscope setup causes missed detections with `models/best.pt`. "
        "Choose **one parent project directory**—Stomata Studio builds every folder automatically."
    )

    with st.expander("🎓 Student Guide: When to Train, How to Label & How to Read Fit Charts", expanded=False):
        st.markdown(
            """
1. **How Many Images to Label (The 20% / 10% / 70% Rule):**
   * If you have **100 new micrographs**, you do **not** label all 100. Pick **30 representative photos** across all treatments, label them in LabelImg, and split them into **20 Training (20%) + 10 Validation (10%)**. After verifying model fit, run inference on the remaining **70 unlabeled photos (70%)** in Tab 1 or Tab 2.
2. **Golden Rules Inside LabelImg (Zero Mistakes):**
   * Ensure the left toolbar format button reads **YOLO** (not PascalVOC).
   * Draw tight boxes around the outer guard-cell complex (**shortcut: `W`**).
   * Follow one consistent rule for stomata cut off at image borders (e.g., box only stomata $>50\%$ inside the frame).
   * Save every image (**`Ctrl+S` / `Cmd+S`**) and advance with **`D`**.
3. **How to Read Your Model's Fit Charts:**
   * **`results.png` (Loss Curves):** Both `train/box_loss` and `val/box_loss` should drop smoothly and flatten together. If `train/box_loss` drops while `val/box_loss` climbs upward, the model is overfitting (rely on `best.pt`, which saves the lowest-validation-loss epoch).
   * **`mAP@50` vs. `mAP@50-95`:** Aim for **`mAP@50 > 0.90`** for accurate stomata counting. `mAP@50-95` measures box tightness.
   * **`confusion_matrix.png`:** High numbers in the **background row** = missed stomata (lower `Confidence Threshold`). High numbers in the **background column** = debris/cell corners flagged as stomata (raise `Confidence Threshold`).
   * **`BoxF1_curve.png`:** The peak of the F1 curve shows the optimal `Confidence Threshold` slider value for your new model.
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
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in getattr(cs, "IMAGE_EXTS", {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"})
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
            f"├── yolo_dataset/        (80/20 train/val split + data.yaml)\n"
            f"└── trained_models/      (saved best.pt weights & fit plots)",
            language="text",
        )

    st.divider()
    st.subheader("Step 1: Add Images & Annotate in LabelImg")

    up_imgs = st.file_uploader(
        "Drop raw leaf micrographs here to copy them straight into `raw_images/` (or copy files manually into that folder)",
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
            st.caption(f"Detected annotator: `{Path(labelimg_exe).name}` — pre-configured for `raw_images/` & `raw_labels/`.")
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
                            "LabelImg launched! Check your Dock/Taskbar if the window opens behind your browser. "
                            "Ensure the left toolbar format button says **YOLO**, press **W** to draw, **Ctrl/Cmd+S** to save, and **D** for next image."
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
    st.subheader("Step 2: Verify Labels & Build Train / Validation Split")

    vc1, vc2, vc3 = st.columns([2, 1, 1])
    with vc1:
        val_ratio = st.slider(
            "Validation Split Fraction (e.g., 0.20 = 80/20, 0.33 = 20 train / 10 val)",
            min_value=0.10,
            max_value=0.40,
            value=0.20,
            step=0.05,
        )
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
    st.subheader("Step 3: Train / Fine-Tune YOLOv8 & Diagnose Model Fit")

    tc1, tc2, tc3, tc4 = st.columns(4)
    with tc1:
        base_choice = st.selectbox(
            "Starting Weights",
            options=[
                "Fine-tune current best.pt (Recommended for 20–100 images)",
                "Train fresh yolov8n.pt (For 200+ images)",
            ],
        )
    with tc2:
        epochs = st.number_input("Epochs (passes over dataset)", min_value=5, max_value=500, value=50, step=5)
    with tc3:
        imgsz = st.selectbox("Image Size (px)", options=[640, 800, 1024], index=0)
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
            if st.button("✅ Activate This Trained Model Across Stomata Studio", use_container_width=True):
                st.session_state["active_model_path"] = str(best_pt)
                st.success(f"Active model switched to `{best_pt}`!")
                st.rerun()

        res_csv = run_dir / "results.csv"
        if res_csv.is_file():
            diag = fa.diagnose_training_fit(res_csv)
            f1, f2, f3, f4 = st.columns(4)
            f1.metric("Best Precision", f"{diag['precision']:.3f}")
            f2.metric("Best Recall", f"{diag['recall']:.3f}")
            f3.metric("Best mAP@50", f"{diag['map50']:.3f}")
            f4.metric("Best mAP@50-95", f"{diag['map50_95']:.3f}")

            st.subheader("Automated Fit & Diagnostic Readout")
            for note in diag["notes"]:
                st.markdown(note)

        fit_figs = [
            ("Training & Validation Loss Curves (results.png)", run_dir / "results.png"),
            ("Confusion Matrix (confusion_matrix.png)", run_dir / "confusion_matrix.png"),
            ("F1-Confidence Curve (BoxF1_curve.png)", run_dir / "BoxF1_curve.png"),
            ("Validation Predictions (val_batch0_pred.jpg)", run_dir / "val_batch0_pred.jpg"),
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
        diag = fa.diagnose_training_fit(csv_path)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Precision", f"{diag['precision']:.3f}")
        m2.metric("Recall", f"{diag['recall']:.3f}")
        m3.metric("mAP@50", f"{diag['map50']:.3f}")
        m4.metric("mAP@50-95", f"{diag['map50_95']:.3f}")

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
    st.header("Student Workflow Guide & Citation")
    st.markdown(
        r"""
### 1. Choosing the Right Tab for Your Experiment
* **📊 Factorial Design & Stats (JASP-Style):** Use when you have **1-way or 2-way treatments** (e.g., 4 folders for a $2 \times 2$ design) and want automated folder-to-factor mapping, plant-level averaging, **Type III ANOVA**, **interaction plots**, and plain-English interpretation.
* **🔬 Batch Counter & Density:** Use when you have a large folder of peels (e.g., **500 photos**) and simply need fast per-image and per-plant stomatal density ($\text{stomata/mm}^2$) tables.
* **🏷️ LabelImg & Training Studio:** Use only when working with a new plant species or microscope magnification where `models/best.pt` misses stomata. Label **20% training + 10% validation** images, train, verify fit, and apply the new weights to the remaining **70% unlabeled** images.

### 2. Calibrating Microscope Field Area ($\text{mm}^2$)
Measure the width and height of your microscope's field of view using a stage micrometer slide:
$$\text{Field Area (mm}^2\text{)} = \text{Width (mm)} \times \text{Height (mm)}$$
Enter that value in the sidebar (`Microscope Field Area (mm²)`) before running detection.

### 3. Authors & Contributors (CRediT)
* **Waleed Ramzan** — Lead Developer (*Conceptualization, Software, Methodology, Data Curation, Validation, Visualization*) — ORCID: `0009-0006-9274-645X`
* **Ahmad Tariq** — Supporting Developer (*Software, Initial Model Training*) — ORCID: `0009-0008-1066-5539`
* **Irsa Ejaz** — Principal Investigator (*Supervision, Resources, Review*) — ORCID: `0000-0002-7622-9309`
"""
    )


def main() -> None:
    params = render_sidebar()
    t1, t2, t3, t4, t5 = st.tabs(
        [
            "🔬 Batch Counter & Density",
            "📊 Factorial Design & Stats",
            "🏷️ LabelImg & Training Studio",
            "📈 Model Benchmarks",
            "📖 Student Guide & Citation",
        ]
    )
    with t1:
        tab_batch_counter(params)
    with t2:
        tab_factorial_studio(params)
    with t3:
        tab_label_and_train_studio(params)
    with t4:
        tab_benchmarks()
    with t5:
        tab_guide()


if __name__ == "__main__":
    main()
