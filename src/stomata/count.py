"""Run the model over a folder of photos and turn per-image counts into densities."""

from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from . import __version__, names

DEFAULT_MODEL = Path(__file__).resolve().parent / "best.pt"
DEFAULT_CONF = 0.55
REPLICATE_SPREAD = 0.25  # flag a plant whose replicates differ by more than this share of their mean

IMAGE_COLUMNS = [
    "file", "experiment", "run", "plant", "replicate",
    "count", "corrected_count", "flag", "error", "annotated",
]


def load_model(path: Path):
    """Load YOLO weights. Imported here so that --help and `report` stay fast."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"Model weights not found: {path}")
    from ultralytics import YOLO

    return YOLO(str(path))


def count_folder(
    photos: Path,
    model,
    out: Path,
    conf: float = DEFAULT_CONF,
    id_regex: Optional[str] = None,
    save_annotated: bool = True,
    progress: Optional[Callable[[int, int, str], None]] = None,
) -> pd.DataFrame:
    """One row per photo. Failed and unreadable formats get a row with an `error`."""
    photos = Path(photos)
    if not photos.is_dir():
        raise FileNotFoundError(f"Photo folder not found: {photos}")
    items = names.discover_and_parse_images(photos, id_regex=id_regex, exclude=out)

    rows = []
    for number, item in enumerate(items, start=1):
        relative = item.path.relative_to(photos)
        row = dict.fromkeys(IMAGE_COLUMNS, "")
        row.update(
            file=relative.as_posix(), experiment=item.experiment, run=item.run_name,
            plant=item.plant_id, replicate=item.replicate,
        )
        if progress:
            progress(number, len(items), relative.as_posix())
        try:
            result = model.predict(source=str(item.path), conf=conf, verbose=False)[0]
            row["count"] = 0 if result.boxes is None else len(result.boxes)
            if save_annotated:
                # Always JPEG, so the results page can show TIFF input.
                target = Path("annotated") / (relative.as_posix() + ".jpg")
                (out / target).parent.mkdir(parents=True, exist_ok=True)
                result.save(filename=str(out / target))
                row["annotated"] = target.as_posix()
        except Exception as exc:  # one bad file must not stop a batch; it is reported instead
            row["count"] = ""
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)

    for path in names.collect_image_paths(photos, names.UNSUPPORTED_EXTS, exclude=out):
        row = dict.fromkeys(IMAGE_COLUMNS, "")
        row.update(
            file=path.relative_to(photos).as_posix(),
            error=f"unsupported format {path.suffix}; save it as JPG, PNG or TIFF",
        )
        rows.append(row)

    return add_flags(pd.DataFrame(rows, columns=IMAGE_COLUMNS))


def used_counts(images: pd.DataFrame) -> pd.Series:
    """The count that enters the statistics: the correction if given, else the model's."""
    corrected = images["corrected_count"].astype(str).str.strip().replace({"nan": "", "None": ""})
    values = corrected.where(corrected != "", images["count"].astype(str))
    numbers = pd.to_numeric(values.str.replace(",", "."), errors="coerce")
    bad = (corrected != "") & numbers.isna()
    if bad.any():
        raise ValueError(f"corrected_count is not a number for: {', '.join(images.loc[bad, 'file'])}")
    wrong = (corrected != "") & ((numbers < 0) | (numbers % 1 != 0))
    if wrong.any():
        raise ValueError(f"corrected_count must be a whole number for: {', '.join(images.loc[wrong, 'file'])}")
    return numbers


def add_flags(images: pd.DataFrame) -> pd.DataFrame:
    """Mark rows a person should look at."""
    images = images.copy()
    counts = used_counts(images)
    flags = pd.Series("", index=images.index)
    flags[images["error"].astype(str) != ""] = "not counted"
    flags[counts == 0] = "no stomata found"
    measured = images[counts.notna()]
    for _, group in measured.groupby(["experiment", "run", "plant"], sort=False):
        values = counts[group.index]
        if len(values) > 1 and values.mean() > 0:
            if (values.max() - values.min()) / values.mean() > REPLICATE_SPREAD:
                flags[group.index] = "replicates differ"
    images["flag"] = flags
    return images


def plant_table(images: pd.DataFrame, area: float) -> pd.DataFrame:
    """One row per plant and run: replicate counts, their mean and the density per mm^2."""
    counts = used_counts(images)
    data = images.assign(n=counts)[counts.notna()]
    if data.empty:
        raise ValueError("No photo could be counted.")
    groups = []
    for key, group in data.groupby(["experiment", "plant", "run"], sort=False):
        order = sorted(group.index, key=lambda i: names.natural_sort_key(group.at[i, "replicate"]))
        groups.append((key, [group.at[i, "n"] for i in order]))
    groups.sort(key=lambda g: [names.natural_sort_key(v) for v in (g[0][0], g[0][1], g[0][2])])

    reps = max(len(values) for _, values in groups)
    rows = []
    for (experiment, plant, run), values in groups:
        mean = sum(values) / len(values)
        row = {"Experiment": experiment, "Plant_ID": plant, "Run_Name": run}
        for i in range(reps):
            row[f"Rep_{i + 1}"] = int(values[i]) if i < len(values) else ""
        row["Average"] = round(mean, 2)
        row["Density"] = round(mean / area, 2)
        rows.append(row)
    return pd.DataFrame(rows)


def wide_table(tidy: pd.DataFrame) -> pd.DataFrame:
    """One row per plant with the runs side by side, separated by blank columns."""
    runs = sorted(tidy["Run_Name"].unique(), key=names.natural_sort_key)
    reps = [c for c in tidy.columns if c.startswith("Rep_")]
    rows = []
    for (experiment, plant), group in tidy.groupby(["Experiment", "Plant_ID"], sort=False):
        by_run = group.set_index("Run_Name")
        row = {"Experiment": experiment, "Absolute_Plant_ID": plant}
        for block, run in enumerate(runs, start=1):
            if block > 1:
                for offset in range(4):
                    row[" " * ((block - 1) * 4 + offset)] = ""
            found = run in by_run.index
            data = by_run.loc[run] if found else {}
            row[f"Run_{block}"] = run if found else ""
            for rep in reps:
                row[f"{rep}_{block}"] = data.get(rep, "")
            row[f"Average_{block}"] = data.get("Average", "")
            row[f"Density_per_mm2_{block}"] = data.get("Density", "")
        rows.append(row)
    return pd.DataFrame(rows)


def run_info(photos: Path, model_path: Path, conf: float, area: float, paired: bool) -> dict:
    """What is needed to repeat or defend a result."""
    return {
        "tool_version": __version__,
        "date": datetime.now().isoformat(timespec="seconds"),
        "photo_folder": Path(photos).resolve().name,
        "model_file": Path(model_path).name,
        "model_sha256": hashlib.sha256(Path(model_path).read_bytes()).hexdigest(),
        "confidence": conf,
        "area_mm2": area,
        "paired": paired,
    }
