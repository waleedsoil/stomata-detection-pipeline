"""Compare model counts with hand counts on labelled photos."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd

from .labels import list_images, parse_yolo_label_file


def validate(images_dir: Path, labels_dir: Path, model, conf: float) -> Tuple[pd.DataFrame, dict]:
    """Per-photo hand and model counts, plus summary errors. An empty label file means zero."""
    rows = []
    for image in list_images(images_dir):
        label = labels_dir / f"{image.stem}.txt"
        if not label.is_file():
            continue
        boxes, errors = parse_yolo_label_file(label)
        if errors:
            raise ValueError(f"{label.name}: {errors[0]}. Fix it with `stomata check` first.")
        result = model.predict(source=str(image), conf=conf, verbose=False)[0]
        found = 0 if result.boxes is None else len(result.boxes)
        rows.append({"file": image.name, "hand": len(boxes), "model": found, "difference": found - len(boxes)})
    if not rows:
        raise ValueError(f"No photo in {images_dir} has a label file in {labels_dir}.")

    table = pd.DataFrame(rows)
    error = table["difference"].abs()
    total = int(table["hand"].sum())
    nonzero = table["hand"] > 0
    varies = len(table) > 1 and table["hand"].nunique() > 1 and table["model"].nunique() > 1
    summary = {
        "photos": len(table),
        "stomata_counted_by_hand": total,
        "mean_absolute_error_per_photo": round(float(error.mean()), 2),
        "bias_per_photo": round(float(table["difference"].mean()), 2),
        "mean_percent_error": round(float((error[nonzero] / table["hand"][nonzero]).mean() * 100), 1) if nonzero.any() else None,
        "photos_within_1": f"{int((error <= 1).sum())} of {len(table)}",
        "pearson_r": round(float(table["hand"].corr(table["model"])), 3) if varies else None,
    }
    return table, summary
