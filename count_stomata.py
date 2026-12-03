#!/usr/bin/env python3
"""Batch stomata detection, density calculation, and reporting.

Runs a trained YOLOv8 model over a directory tree of leaf micrographs, counts
detected stomata per image, aggregates replicates into per-plant / per-run
densities (stomata per mm^2), and writes both CSV reports and a formatted,
multi-sheet Excel report that mirror the input experiment/run folder hierarchy.

Authors & Credits (CRediT)
--------------------------
- Waleed Ramzan (Lead Developer -- Conceptualization, Software, Methodology,
  Data Curation, Validation, Visualization)
- Ahmad Tariq (Supporting Developer -- Software, Initial Model Training)
- Irsa Ejaz (Principal Investigator -- Supervision, Resources, Review)
"""

from __future__ import annotations
import smart_parser as sp

import argparse
import logging
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Sequence, Tuple

try:
    import pandas as pd
except ImportError as exc:
    sys.stderr.write(
        "\n[Stomata Pipeline] Required Python packages are not available in this terminal.\n"
        "Please activate your virtual environment first:\n"
        "  - Windows (Command Prompt):  .venv\\Scripts\\activate\n"
        "  - macOS / Linux (Terminal):  source .venv/bin/activate\n"
        "Or double-click launch_windows.bat / launch_mac.command.\n\n"
    )
    raise SystemExit(1) from exc

if TYPE_CHECKING:
    from ultralytics import YOLO


LOGGER = logging.getLogger("stomata")
REPO_ROOT = Path(__file__).resolve().parent

# --- Defaults (edit here or override on the command line) ---------------------
DEFAULT_MODEL_PATH: Path = REPO_ROOT / "models" / "best.pt"
DEFAULT_IMAGE_AREA_MM2: float = 0.48
DEFAULT_CONF: float = 0.55
DEFAULT_IMGSZ: int = 640
DEFAULT_MAX_REPS: int = 2
DEFAULT_ID_INDEX: int = -2
DEFAULT_EXTENSIONS: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
SPACER_WIDTH: int = 4

RAW_CSV_NAME = "stomata_counts_raw.csv"
TIDY_CSV_NAME = "density_by_run_tidy.csv"
WIDE_CSV_NAME = "master_density_log_WIDE.csv"
EXCEL_NAME = "stomata_density_report.xlsx"
LOG_FILE_NAME = "run.log"


@dataclass
class Config:
    """Run configuration resolved from CLI or app."""

    model_path: Path
    input_dir: Path
    output_dir: Path
    image_area_mm2: float = DEFAULT_IMAGE_AREA_MM2
    conf: float = DEFAULT_CONF
    imgsz: int = DEFAULT_IMGSZ
    max_reps: int = DEFAULT_MAX_REPS
    extensions: Sequence[str] = DEFAULT_EXTENSIONS
    id_regex: Optional[str] = None
    id_index: int = DEFAULT_ID_INDEX
    save_annotated: bool = True
    write_excel: bool = True


@dataclass
class ImageRecord:
    """One processed image: which group it belongs to and its stomata count."""

    experiment: str
    plant_id: str
    run_name: str
    count: int
    image_path: str
    annotated_path: str = ""


def setup_logging(verbose: bool) -> None:
    """Configure console logging."""
    LOGGER.setLevel(logging.DEBUG if verbose else logging.INFO)
    LOGGER.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    LOGGER.addHandler(console)


def attach_log_file(log_file: Path) -> None:
    """Add a file handler once the output directory exists."""
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
    try:
        handler = logging.FileHandler(log_file, encoding="utf-8")
        handler.setFormatter(fmt)
        LOGGER.addHandler(handler)
    except OSError as exc:
        LOGGER.warning("Could not open log file %s: %s", log_file, exc)


def setup_directories(config: Config) -> None:
    """Create the output directory tree (idempotent)."""
    config.output_dir.mkdir(parents=True, exist_ok=True)


def load_model(model_path: Path) -> "YOLO":
    """Load the YOLO model, importing ultralytics lazily."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "ultralytics is not installed. Activate your virtual environment "
            "and run `pip install -r requirements.txt`."
        ) from exc
    LOGGER.info("Loading model: %s", model_path)
    return YOLO(str(model_path))


def _normalise_id(raw: str) -> str:
    raw = raw.strip()
    return str(int(raw)) if raw.isdigit() else raw


def extract_plant_id(
    filename: str,
    id_regex: Optional[str] = None,
    id_index: int = DEFAULT_ID_INDEX,
) -> str:
    """Derive a plant identifier from an image filename."""
    name = os.path.basename(filename)

    if id_regex:
        try:
            match = re.search(id_regex, name)
        except re.error as exc:
            LOGGER.warning("Invalid --id-regex %r (%s); using fallback.", id_regex, exc)
            match = None
        if match:
            if match.groupdict().get("plant_id") is not None:
                return _normalise_id(match.group("plant_id"))
            if match.groups():
                return _normalise_id(match.group(1))
            return _normalise_id(match.group(0))
        LOGGER.warning("--id-regex did not match %r; using fallback heuristic.", name)

    numbers = re.findall(r"\d+", name)
    if numbers:
        try:
            raw = numbers[id_index]
        except IndexError:
            raw = numbers[-1]
        return _normalise_id(raw)

    stem = os.path.splitext(name)[0]
    LOGGER.warning("No digits in %r; using stem %r as plant ID.", name, stem)
    return stem


def _resolve_group(
    root: str, input_dir: Path, output_dir: Path
) -> Tuple[str, str, Path]:
    relative_dir = os.path.relpath(root, input_dir)
    if relative_dir == os.curdir:
        return "Root_Images", "Base_Run", output_dir / "Root_Images"

    parts = relative_dir.split(os.sep)
    experiment = parts[0]
    run_name = parts[1] if len(parts) > 1 else "Base_Run"
    return experiment, run_name, output_dir / relative_dir


def _count_detections(results) -> int:
    boxes = results[0].boxes
    return 0 if boxes is None else len(boxes)


def discover_images(input_dir: Path, extensions: Sequence[str]) -> List[Tuple[str, str]]:
    """Collect sorted (root_dir, filename) pairs under input_dir."""
    exts = tuple(e.lower() for e in extensions)
    items: List[Tuple[str, str]] = []
    for root, dirs, files in os.walk(input_dir):
        dirs.sort()
        for fname in sorted(files):
            if fname.startswith("."):
                continue
            if fname.lower().endswith(exts):
                items.append((root, fname))
    return items


def process_images(
    config: Config,
    model,
    progress_callback=None,
) -> List[ImageRecord]:
    """Run YOLOv8 stomata detection across all micrographs resolved by smart_parser."""
    id_regex = getattr(config, "id_regex", None)
    raw_id_idx = getattr(config, "id_index", None)
    # Only pass id_index if user explicitly changed it from default (-2)
    id_index = raw_id_idx if (raw_id_idx is not None and raw_id_idx != -2) else None

    items = sp.discover_and_parse_images(
        config.input_dir,
        id_regex=id_regex,
        id_index=id_index,
    )
    if not items:
        return []

    annotated_dir = config.output_dir / "annotated"
    if config.save_annotated:
        annotated_dir.mkdir(parents=True, exist_ok=True)

    records: List[ImageRecord] = []
    skipped = 0
    total = len(items)

    for idx, item in enumerate(items, start=1):
        if progress_callback is not None:
            progress_callback(idx, total, item.path.name)
        try:
            res_list = model.predict(
                source=str(item.path),
                conf=config.conf,
                verbose=False,
            )
            count = 0
            ann_path_str = ""
            if res_list:
                r0 = res_list[0]
                count = int(len(r0.boxes)) if r0.boxes is not None else 0
                if config.save_annotated:
                    safe_rel = "_".join(item.path.relative_to(config.input_dir).parts)
                    ann_file = annotated_dir / safe_rel
                    r0.save(filename=str(ann_file))
                    ann_path_str = str(ann_file)

            logging.info(
                "[%s | %s | plant %s] %s -> %d stomata",
                item.experiment,
                item.run_name,
                item.plant_id,
                item.path.name,
                count,
            )
            records.append(
                ImageRecord(
                    experiment=item.experiment,
                    plant_id=item.plant_id,
                    run_name=item.run_name,
                    count=count,
                    image_path=str(item.path),
                    annotated_path=ann_path_str,
                )
            )
        except Exception as exc:
            skipped += 1
            logging.error("Failed to process %s: %s", item.path, exc)

    logging.info("Processed %d image(s); skipped %d.", len(records), skipped)
    return records


def records_to_dataframe(records: Sequence[ImageRecord]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Experiment": r.experiment,
                "Plant_ID": r.plant_id,
                "Run_Name": r.run_name,
                "Count": r.count,
                "Image_Path": r.image_path,
                "Annotated_Path": r.annotated_path,
            }
            for r in records
        ]
    )


def calculate_density(records: Sequence[ImageRecord], config: Config) -> pd.DataFrame:
    if not records:
        return pd.DataFrame()

    raw = records_to_dataframe(records)
    rows: List[dict] = []
    group_cols = ["Experiment", "Plant_ID", "Run_Name"]

    for (experiment, plant_id, run_name), grp in raw.groupby(group_cols, sort=False):
        counts = grp["Count"].tolist()
        if len(counts) > config.max_reps:
            LOGGER.warning(
                "%s/%s/%s has %d replicates; only %d shown as Rep columns "
                "(all are included in the average).",
                experiment, plant_id, run_name, len(counts), config.max_reps,
            )

        average = sum(counts) / len(counts)
        row: dict = {
            "Experiment": experiment,
            "Plant_ID": plant_id,
            "Run_Name": run_name,
        }
        for i in range(config.max_reps):
            row[f"Rep_{i + 1}"] = counts[i] if i < len(counts) else "N/A"
        row["Average"] = round(average, 2)
        row["Density"] = round(average / config.image_area_mm2, 2)
        rows.append(row)

    tidy = pd.DataFrame(rows)
    tidy["_sort_id"] = pd.to_numeric(tidy["Plant_ID"], errors="coerce")
    tidy = tidy.sort_values(by=["Experiment", "_sort_id", "Run_Name"])
    return tidy.drop(columns="_sort_id").reset_index(drop=True)


def build_wide_dataframe(tidy_df: pd.DataFrame, config: Config) -> pd.DataFrame:
    if tidy_df.empty:
        return pd.DataFrame()

    all_runs = sorted(tidy_df["Run_Name"].unique())
    rep_cols = [f"Rep_{i + 1}" for i in range(config.max_reps)]
    wide_rows: List[dict] = []

    for (experiment, plant_id), group in tidy_df.groupby(
        ["Experiment", "Plant_ID"], sort=False
    ):
        by_run = group.set_index("Run_Name")
        row: dict = {"Experiment": experiment, "Absolute_Plant_ID": plant_id}

        for idx, run in enumerate(all_runs):
            block = idx + 1
            if idx > 0:
                base = idx * SPACER_WIDTH
                for offset in range(SPACER_WIDTH):
                    row[" " * (base + offset)] = ""

            if run in by_run.index:
                data = by_run.loc[run]
                row[f"Run_{block}"] = run
                for j, rep_col in enumerate(rep_cols):
                    row[f"Rep_{j + 1}_{block}"] = data[rep_col]
                row[f"Average_{block}"] = data["Average"]
                row[f"Density_per_mm2_{block}"] = data["Density"]
            else:
                row[f"Run_{block}"] = ""
                for j in range(config.max_reps):
                    row[f"Rep_{j + 1}_{block}"] = ""
                row[f"Average_{block}"] = ""
                row[f"Density_per_mm2_{block}"] = ""

        wide_rows.append(row)

    return pd.DataFrame(wide_rows).fillna("")


def _write_csv(df: pd.DataFrame, path: Path, label: str) -> Optional[Path]:
    try:
        df.to_csv(path, index=False)
    except OSError as exc:
        LOGGER.error("Failed to write %s to %s: %s", label, path, exc)
        return None
    LOGGER.info("%s written to %s", label, path)
    return path


def export_to_csv(
    records: Sequence[ImageRecord], tidy_df: pd.DataFrame, config: Config
) -> Optional[Path]:
    if tidy_df.empty:
        LOGGER.warning("No data to export; skipping CSV output.")
        return None

    _write_csv(records_to_dataframe(records), config.output_dir / RAW_CSV_NAME,
               "Raw per-image counts")
    _write_csv(tidy_df, config.output_dir / TIDY_CSV_NAME, "Tidy density table")
    wide_df = build_wide_dataframe(tidy_df, config)
    return _write_csv(wide_df, config.output_dir / WIDE_CSV_NAME,
                      "Wide-format density report")


_RUN_PALETTE: Tuple[Tuple[str, str], ...] = (
    ("2F5597", "4472C4"),
    ("548235", "70AD47"),
    ("7F6000", "BF9000"),
    ("833C00", "C55A11"),
    ("5B2A86", "7C4DA3"),
)
_COMPARE_FILL: Tuple[str, str] = ("595959", "808080")


def _plant_sort_key(plant_id: str) -> Tuple[int, int, str]:
    try:
        return (0, int(plant_id), "")
    except (TypeError, ValueError):
        return (1, 0, str(plant_id))


def _replicates_by_group(
    records: Sequence[ImageRecord],
) -> Dict[Tuple[str, str], Dict[str, List[int]]]:
    raw = records_to_dataframe(records)
    grouped: Dict[Tuple[str, str], Dict[str, List[int]]] = {}
    for (exp, pid, run), grp in raw.groupby(
        ["Experiment", "Plant_ID", "Run_Name"], sort=False
    ):
        grouped.setdefault((exp, pid), {})[run] = [int(c) for c in grp["Count"]]
    return grouped


def _hdr_cell(cell, ctx: SimpleNamespace, fill_hex: str) -> None:
    cell.font = ctx.f_hdr
    cell.fill = ctx.PatternFill("solid", fgColor=fill_hex)
    cell.alignment = ctx.center
    cell.border = ctx.border


def _build_density_sheet(
    ws,
    ctx: SimpleNamespace,
    keys: List[Tuple[str, str]],
    groups: Dict[Tuple[str, str], Dict[str, List[int]]],
    runs: List[str],
    run_reps: Dict[str, int],
) -> SimpleNamespace:
    gc = ctx.get_col
    ws.title = "Density"
    ws.sheet_view.showGridLines = False

    experiments: List[str] = []
    for exp, _pid in keys:
        if exp not in experiments:
            experiments.append(exp)
    title_exp = experiments[0] if len(experiments) == 1 else "multiple experiments"

    ws["A1"] = f"Stomatal Density -- {title_exp}"
    ws["A1"].font = ctx.f_title
    ws["A4"] = "Area imaged per photo (mm2):"
    ws["A4"].font = ctx.f_lbl
    ws["A4"].comment = ctx.Comment(
        "Change this one cell to re-scale every density value in the sheet.", "pipeline"
    )
    area = ws["B4"]
    area.value = ctx.config.image_area_mm2
    area.font = ctx.f_input
    area.fill = ctx.fill_area
    area.border = ctx.border
    area.number_format = "0.00"
    ws["A5"] = (
        "Blue = measured stomata counts (editable) - black = calculated. "
        "Blank cells = not measured (plant harvested or replicate missing); "
        "nothing is estimated."
    )
    ws["A5"].font = ctx.f_note

    rep_cols: Dict[str, List[int]] = {}
    mean_col: Dict[str, int] = {}
    dens_col: Dict[str, int] = {}
    run_span: Dict[str, Tuple[int, int]] = {}
    col = 3
    for r in runs:
        start = col
        rep_cols[r] = []
        for _ in range(run_reps[r]):
            rep_cols[r].append(col)
            col += 1
        mean_col[r] = col
        col += 1
        dens_col[r] = col
        col += 1
        run_span[r] = (start, col - 1)
    delta_col = pct_col = None
    if len(runs) == 2:
        delta_col, pct_col = col, col + 1
        col += 2
    last_col = col - 1

    GROUP_ROW, SUB_ROW, FIRST = 7, 8, 9

    for c, label in ((1, "Experiment"), (2, "Plant ID")):
        ws.merge_cells(start_row=GROUP_ROW, start_column=c, end_row=SUB_ROW, end_column=c)
        cell = ws.cell(GROUP_ROW, c, label)
        cell.font = ctx.f_hdr
        cell.fill = ctx.fill_idhdr
        cell.alignment = ctx.center
        cell.border = ctx.border

    for i, r in enumerate(runs):
        gfill, hfill = _RUN_PALETTE[i % len(_RUN_PALETTE)]
        s, e = run_span[r]
        ws.merge_cells(start_row=GROUP_ROW, start_column=s, end_row=GROUP_ROW, end_column=e)
        g = ws.cell(GROUP_ROW, s, r)
        g.font = ctx.f_group
        g.fill = ctx.PatternFill("solid", fgColor=gfill)
        g.alignment = ctx.cen
        for k, c in enumerate(rep_cols[r]):
            _hdr_cell(ws.cell(SUB_ROW, c, f"Rep {k + 1}"), ctx, hfill)
        _hdr_cell(ws.cell(SUB_ROW, mean_col[r], "Mean"), ctx, hfill)
        _hdr_cell(ws.cell(SUB_ROW, dens_col[r], "Density\n(/mm2)"), ctx, hfill)

    if delta_col is not None:
        gfill, hfill = _COMPARE_FILL
        ws.merge_cells(
            start_row=GROUP_ROW, start_column=delta_col, end_row=GROUP_ROW, end_column=pct_col
        )
        g = ws.cell(GROUP_ROW, delta_col, "Run Comparison")
        g.font = ctx.f_group
        g.fill = ctx.PatternFill("solid", fgColor=gfill)
        g.alignment = ctx.cen
        _hdr_cell(ws.cell(SUB_ROW, delta_col, f"D Density\n({runs[1]}-{runs[0]})"), ctx, hfill)
        _hdr_cell(ws.cell(SUB_ROW, pct_col, "% Change"), ctx, hfill)

    exp_ranges: Dict[str, List[int]] = {}
    row = FIRST
    for exp, pid in keys:
        runmap = groups[(exp, pid)]
        ws.cell(row, 1, exp).font = ctx.f_plain
        idcell = ws.cell(row, 2)
        try:
            idcell.value = int(pid)
        except (TypeError, ValueError):
            idcell.value = pid
        idcell.font = ctx.f_lbl
        idcell.alignment = ctx.cen

        for r in runs:
            counts = runmap.get(r, [])
            for k, c in enumerate(rep_cols[r]):
                if k < len(counts):
                    cell = ws.cell(row, c, counts[k])
                    cell.font = ctx.f_input
                    cell.number_format = "0"
            rc = rep_cols[r]
            rng = f"{gc(rc[0])}{row}:{gc(rc[-1])}{row}"
            m = ws.cell(row, mean_col[r], f'=IF(COUNT({rng})=0,"",AVERAGE({rng}))')
            m.font, m.number_format = ctx.f_calc, "0.00"
            mref = f"{gc(mean_col[r])}{row}"
            d = ws.cell(row, dens_col[r], f'=IF({mref}="","",{mref}/$B$4)')
            d.font, d.number_format = ctx.f_calc, "0.00"

        if delta_col is not None:
            d0 = f"{gc(dens_col[runs[0]])}{row}"
            d1 = f"{gc(dens_col[runs[1]])}{row}"
            de = ws.cell(row, delta_col, f'=IF(OR({d0}="",{d1}=""),"",{d1}-{d0})')
            de.font, de.number_format = ctx.f_calc, "0.00"
            pc = ws.cell(
                row, pct_col, f'=IF(OR({d0}="",{d1}="",{d0}=0),"",({d1}-{d0})/{d0})'
            )
            pc.font, pc.number_format = ctx.f_calc, "0.0%"

        stripe = (row - FIRST) % 2 == 1
        for c in range(1, last_col + 1):
            cell = ws.cell(row, c)
            cell.border = ctx.border
            if stripe and (cell.fill is None or cell.fill.fgColor.rgb in (None, "00000000")):
                cell.fill = ctx.fill_stripe

        exp_ranges.setdefault(exp, [row, row])[1] = row
        row += 1

    last_row = row - 1

    ws.column_dimensions["A"].width = min(28, max(12, max((len(e) for e in exp_ranges), default=12)))
    ws.column_dimensions["B"].width = 9
    for r in runs:
        for c in rep_cols[r]:
            ws.column_dimensions[gc(c)].width = 7
        ws.column_dimensions[gc(mean_col[r])].width = 8
        ws.column_dimensions[gc(dens_col[r])].width = 10
    if delta_col is not None:
        ws.column_dimensions[gc(delta_col)].width = 12
        ws.column_dimensions[gc(pct_col)].width = 10

    ws.freeze_panes = f"C{FIRST}"
    ws.auto_filter.ref = f"A{SUB_ROW}:{gc(last_col)}{last_row}"

    dens_ranges = " ".join(
        f"{gc(dens_col[r])}{FIRST}:{gc(dens_col[r])}{last_row}" for r in runs
    )
    ws.conditional_formatting.add(
        dens_ranges,
        ctx.ColorScaleRule(
            start_type="min", start_color="FFFFFF", end_type="max", end_color="63BE7B"
        ),
    )

    return SimpleNamespace(
        runs=runs,
        dens_col={r: gc(dens_col[r]) for r in runs},
        delta_col=(gc(delta_col) if delta_col is not None else None),
        first=FIRST,
        last=last_row,
        exp_ranges={e: tuple(v) for e, v in exp_ranges.items()},
    )


def _build_summary_sheet(ws, ctx: SimpleNamespace, layout: SimpleNamespace) -> None:
    gc = ctx.get_col
    runs = layout.runs
    dens = layout.dens_col
    ws.title = "Summary"
    ws.sheet_view.showGridLines = False
    ws["A1"] = "Summary -- stomatal density"
    ws["A1"].font = ctx.f_title
    ws["A2"] = "All statistics are live formulas over the Density sheet."
    ws["A2"].font = ctx.f_note

    def dens_range(run: str, r0: int, r1: int) -> str:
        col = dens[run]
        return f"Density!{col}{r0}:{col}{r1}"

    def stat_block(top: int, title: str, r0: int, r1: int) -> int:
        ws.cell(top, 1, title).font = ctx.f_title
        hr = top + 1
        head = ws.cell(hr, 1, "Metric")
        head.font, head.alignment, head.border = ctx.f_hdr, ctx.cen, ctx.border
        head.fill = ctx.PatternFill("solid", fgColor="4472C4")
        for j, run in enumerate(runs):
            c = ws.cell(hr, 2 + j, run)
            c.font, c.alignment, c.border = ctx.f_hdr, ctx.cen, ctx.border
            c.fill = ctx.PatternFill("solid", fgColor="4472C4")
        metrics = [
            ("Plants measured (n)", "COUNT", "0"),
            ("Mean density (/mm2)", "AVERAGE", "0.00"),
            ("Std. deviation", "STDEV", "0.00"),
            ("CV (%)", "CV", "0.0%"),
            ("Minimum", "MIN", "0.00"),
            ("Median", "MEDIAN", "0.00"),
            ("Maximum", "MAX", "0.00"),
        ]
        r = hr + 1
        for name, fn, fmt in metrics:
            lbl = ws.cell(r, 1, name)
            lbl.font, lbl.border = ctx.f_lbl, ctx.border
            for j, run in enumerate(runs):
                rng = dens_range(run, r0, r1)
                if fn == "COUNT":
                    formula = f"=COUNT({rng})"
                elif fn == "CV":
                    formula = f'=IFERROR(STDEV({rng})/AVERAGE({rng}),"")'
                else:
                    formula = f'=IFERROR({fn}({rng}),"")'
                c = ws.cell(r, 2 + j, formula)
                c.font, c.number_format, c.border, c.alignment = (
                    ctx.f_calc, fmt, ctx.border, ctx.cen
                )
            r += 1
        return r

    def paired_block(top: int, title: str, r0: int, r1: int) -> int:
        dcol = layout.delta_col
        rng = f"Density!{dcol}{r0}:{dcol}{r1}"
        ws.cell(top, 1, title).font = ctx.f_title
        rows = [
            ("Plants with both runs", f"=COUNT({rng})", "0"),
            ("Mean D density (/mm2)", f'=IFERROR(AVERAGE({rng}),"")', "0.00"),
            (f"Higher in {runs[1]}", f'=COUNTIF({rng},">0")', "0"),
            (f"Higher in {runs[0]}", f'=COUNTIF({rng},"<0")', "0"),
        ]
        r = top + 1
        for name, formula, fmt in rows:
            lbl = ws.cell(r, 1, name)
            lbl.font, lbl.border = ctx.f_lbl, ctx.border
            c = ws.cell(r, 2, formula)
            c.font, c.number_format, c.border, c.alignment = (
                ctx.f_calc, fmt, ctx.border, ctx.cen
            )
            r += 1
        return r

    r0, r1 = layout.first, layout.last
    next_row = stat_block(4, "All data", r0, r1)
    multi_exp = len(layout.exp_ranges) > 1
    if multi_exp:
        for exp, (er0, er1) in layout.exp_ranges.items():
            next_row = stat_block(next_row + 1, exp, er0, er1)
    if layout.delta_col is not None:
        next_row = paired_block(next_row + 1, "Paired comparison (both runs)", r0, r1)
        if multi_exp:
            for exp, (er0, er1) in layout.exp_ranges.items():
                next_row = paired_block(next_row + 1, f"Paired -- {exp}", er0, er1)

    ws.column_dimensions["A"].width = 34
    for j in range(len(runs)):
        ws.column_dimensions[gc(2 + j)].width = 13

    hx = next_row + 2
    ws.cell(hx, 1, "Run").font = ctx.f_lbl
    ws.cell(hx, 2, "Mean density (/mm2)").font = ctx.f_lbl
    for j, run in enumerate(runs):
        ws.cell(hx + 1 + j, 1, run)
        col = dens[run]
        c = ws.cell(hx + 1 + j, 2, f'=IFERROR(AVERAGE(Density!{col}{r0}:{col}{r1}),"")')
        c.number_format = "0.00"
    chart = ctx.BarChart()
    chart.type, chart.legend = "col", None
    chart.title = "Mean stomatal density by run"
    chart.y_axis.title = "Density (/mm2)"
    chart.height, chart.width = 7, 12
    data = ctx.Reference(ws, min_col=2, min_row=hx, max_row=hx + len(runs))
    cats = ctx.Reference(ws, min_col=1, min_row=hx + 1, max_row=hx + len(runs))
    chart.add_data(data, titles_from_data=True)
    chart.set_categories(cats)
    ws.add_chart(chart, "E4")


def export_to_excel(records: Sequence[ImageRecord], config: Config) -> Optional[Path]:
    try:
        from openpyxl import Workbook
        from openpyxl.chart import BarChart, Reference
        from openpyxl.comments import Comment
        from openpyxl.formatting.rule import ColorScaleRule
        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
        from openpyxl.utils import get_column_letter
    except ImportError:
        LOGGER.warning(
            "openpyxl is not installed; skipping the Excel report "
            "(CSV outputs are unaffected). Install it with `pip install openpyxl`."
        )
        return None

    if not records:
        LOGGER.warning("No data to export; skipping Excel report.")
        return None

    try:
        groups = _replicates_by_group(records)
        keys = sorted(groups, key=lambda k: (str(k[0]), _plant_sort_key(k[1])))
        runs = sorted({run for runmap in groups.values() for run in runmap})
        run_reps = {
            r: max(1, max((len(rm[r]) for rm in groups.values() if r in rm), default=1))
            for r in runs
        }

        arial = "Arial"
        thin = Side(style="thin", color="BFBFBF")
        ctx = SimpleNamespace(
            config=config,
            get_col=get_column_letter,
            PatternFill=PatternFill,
            Comment=Comment,
            ColorScaleRule=ColorScaleRule,
            BarChart=BarChart,
            Reference=Reference,
            f_title=Font(name=arial, size=14, bold=True),
            f_note=Font(name=arial, size=9, italic=True, color="595959"),
            f_group=Font(name=arial, size=11, bold=True, color="FFFFFF"),
            f_hdr=Font(name=arial, size=10, bold=True, color="FFFFFF"),
            f_input=Font(name=arial, size=10, color="0000FF"),
            f_calc=Font(name=arial, size=10, color="000000"),
            f_lbl=Font(name=arial, size=10, bold=True),
            f_plain=Font(name=arial, size=10),
            fill_area=PatternFill("solid", fgColor="FFF2CC"),
            fill_stripe=PatternFill("solid", fgColor="F2F2F2"),
            fill_idhdr=PatternFill("solid", fgColor="404040"),
            border=Border(left=thin, right=thin, top=thin, bottom=thin),
            center=Alignment(horizontal="center", vertical="center", wrap_text=True),
            cen=Alignment(horizontal="center", vertical="center"),
        )

        wb = Workbook()
        layout = _build_density_sheet(wb.active, ctx, keys, groups, runs, run_reps)
        _build_summary_sheet(wb.create_sheet("Summary"), ctx, layout)

        out_path = config.output_dir / EXCEL_NAME
        wb.save(out_path)
    except Exception as exc:  # noqa: BLE001
        LOGGER.error("Failed to build Excel report: %s", exc)
        return None

    LOGGER.info("Excel report written to %s", out_path)
    return out_path


def run(
    config: Config,
    model: Optional["YOLO"] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> Optional[Path]:
    if model is None:
        model = load_model(config.model_path)

    records = process_images(config, model, progress_callback=progress_callback)
    if not records:
        LOGGER.warning("No processable images found under %s.", config.input_dir)
        return None

    tidy_df = calculate_density(records, config)
    csv_path = export_to_csv(records, tidy_df, config)
    if config.write_excel:
        export_to_excel(records, config)
    LOGGER.info(
        "Done. %d plant/run rows across %d image(s).", len(tidy_df), len(records)
    )
    return csv_path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch stomata detection and density reporting with YOLOv8.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-i", "--input", required=True, help="Root folder of images to process.")
    parser.add_argument("-m", "--model", default=str(DEFAULT_MODEL_PATH), help="Path to YOLO weights (best.pt).")
    parser.add_argument("-o", "--output", default=None, help="Output folder. Default: ./runs/detect/Batch_Run_<timestamp>.")
    parser.add_argument("--area", type=float, default=DEFAULT_IMAGE_AREA_MM2, help="Imaged area per photo in mm^2.")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF, help="YOLO confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ, help="YOLO inference image size.")
    parser.add_argument("--max-reps", type=int, default=DEFAULT_MAX_REPS, help="Replicate columns emitted per run.")
    parser.add_argument("--extensions", nargs="+", default=list(DEFAULT_EXTENSIONS), help="Image file extensions.")
    parser.add_argument("--id-regex", default=None, help="Regex to extract plant ID.")
    parser.add_argument("--id-index", type=int, default=DEFAULT_ID_INDEX, help="Digit-run index for plant ID.")
    parser.add_argument("--no-save", action="store_true", help="Do not save YOLO annotated images.")
    parser.add_argument("--no-excel", action="store_true", help="Skip the formatted Excel report.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging.")
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace) -> Config:
    model_path = Path(args.model).expanduser()
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model weights not found: {model_path}. "
            "Place best.pt in models/best.pt or pass --model path/to/best.pt."
        )

    input_dir = Path(args.input).expanduser()
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input image folder not found: {input_dir}")

    if args.output:
        output_dir = Path(args.output).expanduser()
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path.cwd() / "runs" / "detect" / f"Batch_Run_{stamp}"

    if args.area <= 0:
        raise ValueError("--area must be a positive number (mm^2).")
    if args.max_reps < 1:
        raise ValueError("--max-reps must be >= 1.")

    extensions = tuple(
        e.lower() if e.startswith(".") else f".{e.lower()}"
        for e in (args.extensions or DEFAULT_EXTENSIONS)
    )

    return Config(
        model_path=model_path,
        input_dir=input_dir,
        output_dir=output_dir,
        image_area_mm2=args.area,
        conf=args.conf,
        imgsz=args.imgsz,
        max_reps=args.max_reps,
        extensions=extensions,
        id_regex=args.id_regex,
        id_index=args.id_index,
        save_annotated=not args.no_save,
        write_excel=not args.no_excel,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    setup_logging(args.verbose)

    try:
        config = build_config(args)
        setup_directories(config)
    except (ValueError, FileNotFoundError, OSError) as exc:
        LOGGER.error("%s", exc)
        return 2

    attach_log_file(config.output_dir / LOG_FILE_NAME)

    try:
        run(config)
    except RuntimeError as exc:
        LOGGER.error("%s", exc)
        return 1
    except Exception as exc:  # noqa: BLE001
        LOGGER.exception("Unexpected failure: %s", exc)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
