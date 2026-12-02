#!/usr/bin/env python3
"""Dataset quality-control and 80/20 train/val splitting utilities for YOLOv8.

Provides two student-friendly workflows (usable via CLI or Stomata Studio):
1. `verify`: Validates YOLO `.txt` bounding-box annotations against leaf
   micrographs, flags missing/malformed labels, and renders green ground-truth
   overlays into `visualized_labels/` for visual inspection before training.
2. `split`: Reproducibly splits paired images and YOLO labels into an 80/20
   `train`/`val` directory tree and generates a ready-to-train `data.yaml`.

Authors & Credits (CRediT)
--------------------------
- Waleed Ramzan (Lead Developer -- Conceptualization, Software, Methodology,
  Data Curation, Validation, Visualization)
- Ahmad Tariq (Supporting Developer -- Software, Initial Model Training)
- Irsa Ejaz (Principal Investigator -- Supervision, Resources, Review)
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

IMAGE_EXTENSIONS: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def list_images(images_dir: Path) -> List[Path]:
    """Return sorted image paths inside `images_dir`."""
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images folder not found: {images_dir}")
    return sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def parse_yolo_label_file(label_path: Path) -> Tuple[List[Tuple[int, float, float, float, float]], List[str]]:
    """Parse one YOLO label file into (boxes, errors)."""
    boxes: List[Tuple[int, float, float, float, float]] = []
    errors: List[str] = []

    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return boxes, errors

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        parts = raw_line.strip().split()
        if len(parts) != 5:
            errors.append(f"Line {line_no}: expected 5 values, got {len(parts)}")
            continue
        try:
            cls_id = int(parts[0])
            xc, yc, w, h = (float(v) for v in parts[1:])
        except ValueError:
            errors.append(f"Line {line_no}: non-numeric coordinate value")
            continue

        if cls_id < 0:
            errors.append(f"Line {line_no}: negative class ID ({cls_id})")
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            errors.append(f"Line {line_no}: normalized coordinates out of [0, 1] range")
        boxes.append((cls_id, xc, yc, w, h))

    return boxes, errors


def verify_labels(
    images_dir: Path,
    labels_dir: Path,
    output_dir: Optional[Path] = Path("visualized_labels"),
    save_overlays: bool = True,
) -> Dict[str, object]:
    """Audit YOLO labels and optionally draw ground-truth boxes on images."""
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Labels folder not found: {labels_dir}")

    images = list_images(images_dir)
    if not images:
        raise ValueError(f"No images found in {images_dir}")

    cv2 = None
    if save_overlays:
        try:
            import cv2 as _cv2
            cv2 = _cv2
        except ImportError as exc:
            raise RuntimeError(
                "opencv-python is required to draw label overlays. "
                "Install it with `pip install opencv-python`."
            ) from exc
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)

    missing_labels: List[str] = []
    empty_labels: List[str] = []
    malformed_files: Dict[str, List[str]] = {}
    overlay_paths: List[str] = []
    total_boxes = 0

    for img_path in images:
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            missing_labels.append(img_path.name)
            continue

        boxes, errors = parse_yolo_label_file(lbl_path)
        if errors:
            malformed_files[lbl_path.name] = errors
        if not boxes:
            empty_labels.append(lbl_path.name)
        total_boxes += len(boxes)

        if save_overlays and cv2 is not None and output_dir is not None:
            img = cv2.imread(str(img_path))
            if img is None:
                malformed_files.setdefault(img_path.name, []).append("Unreadable image file")
                continue
            h_img, w_img = img.shape[:2]
            for cls_id, xc, yc, bw, bh in boxes:
                x1 = max(0, int((xc - bw / 2.0) * w_img))
                y1 = max(0, int((yc - bh / 2.0) * h_img))
                x2 = min(w_img - 1, int((xc + bw / 2.0) * w_img))
                y2 = min(h_img - 1, int((yc + bh / 2.0) * h_img))
                cv2.rectangle(img, (x1, y1), (x2, y2), (40, 200, 60), 2)
                cv2.putText(
                    img,
                    str(cls_id),
                    (x1, max(14, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (40, 200, 60),
                    1,
                    cv2.LINE_AA,
                )
            out_file = output_dir / img_path.name
            cv2.imwrite(str(out_file), img)
            overlay_paths.append(str(out_file))

    image_stems = {p.stem for p in images}
    orphan_labels = sorted(
        p.name for p in labels_dir.glob("*.txt") if p.stem not in image_stems
    )

    return {
        "total_images": len(images),
        "matched_labels": len(images) - len(missing_labels),
        "total_boxes": total_boxes,
        "missing_labels": missing_labels,
        "empty_labels": empty_labels,
        "orphan_labels": orphan_labels,
        "malformed_files": malformed_files,
        "overlay_paths": overlay_paths,
        "output_dir": str(output_dir) if (save_overlays and output_dir is not None) else "",
    }


def write_data_yaml(dataset_dir: Path, class_name: str = "stomata") -> Path:
    """Write a YOLOv8-compatible `data.yaml` inside `dataset_dir`."""
    yaml_path = dataset_dir / "data.yaml"
    content = (
        f"path: {dataset_dir.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n\n"
        "nc: 1\n"
        f"names: ['{class_name}']\n"
    )
    yaml_path.write_text(content, encoding="utf-8")
    return yaml_path


def split_dataset(
    images_dir: Path,
    labels_dir: Path,
    output_dir: Path = Path("student_dataset"),
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Dict[str, object]:
    """Split paired images and YOLO labels into train/val folders and write data.yaml."""
    if not (0.0 < val_ratio < 1.0):
        raise ValueError("--val-ratio must be strictly between 0 and 1 (e.g., 0.2).")
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Labels folder not found: {labels_dir}")

    images = list_images(images_dir)
    paired: List[Tuple[Path, Path]] = []
    skipped_unlabeled: List[str] = []

    for img_path in images:
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if lbl_path.is_file():
            paired.append((img_path, lbl_path))
        else:
            skipped_unlabeled.append(img_path.name)

    if len(paired) < 2:
        raise ValueError(
            f"Need at least 2 labeled images to split into train/val; found {len(paired)}."
        )

    rng = random.Random(seed)
    rng.shuffle(paired)

    n_val = max(1, int(round(len(paired) * val_ratio)))
    if n_val >= len(paired):
        n_val = len(paired) - 1

    val_pairs = paired[:n_val]
    train_pairs = paired[n_val:]

    for subset, pairs in (("train", train_pairs), ("val", val_pairs)):
        img_dst = output_dir / "images" / subset
        lbl_dst = output_dir / "labels" / subset
        img_dst.mkdir(parents=True, exist_ok=True)
        lbl_dst.mkdir(parents=True, exist_ok=True)
        for img_src, lbl_src in pairs:
            shutil.copy2(img_src, img_dst / img_src.name)
            shutil.copy2(lbl_src, lbl_dst / lbl_src.name)

    yaml_path = write_data_yaml(output_dir)
    return {
        "total_paired": len(paired),
        "train_count": len(train_pairs),
        "val_count": len(val_pairs),
        "skipped_unlabeled": skipped_unlabeled,
        "output_dir": str(output_dir),
        "yaml_path": str(yaml_path),
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify YOLO stomata labels and split datasets into train/val.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ver = sub.add_parser("verify", help="Check YOLO labels and render bounding-box overlays.")
    p_ver.add_argument("--images", required=True, help="Folder of leaf images.")
    p_ver.add_argument("--labels", required=True, help="Folder of YOLO .txt label files.")
    p_ver.add_argument("--out", default="visualized_labels", help="Output folder for box overlays.")
    p_ver.add_argument("--no-overlays", action="store_true", help="Skip saving annotated preview images.")

    p_spl = sub.add_parser("split", help="Split paired images + labels into 80/20 train/val.")
    p_spl.add_argument("--images", required=True, help="Folder of leaf images.")
    p_spl.add_argument("--labels", required=True, help="Folder of YOLO .txt label files.")
    p_spl.add_argument("--out", default="student_dataset", help="Output dataset directory.")
    p_spl.add_argument("--val-ratio", type=float, default=0.2, help="Validation fraction (0-1).")
    p_spl.add_argument("--seed", type=int, default=42, help="Random seed for reproducible split.")

    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == "verify":
            summary = verify_labels(
                images_dir=Path(args.images).expanduser(),
                labels_dir=Path(args.labels).expanduser(),
                output_dir=Path(args.out).expanduser(),
                save_overlays=not args.no_overlays,
            )
            print(f"Images scanned : {summary['total_images']}")
            print(f"Matched labels : {summary['matched_labels']}")
            print(f"Total stomata  : {summary['total_boxes']}")
            if summary["missing_labels"]:
                print(f"Missing labels : {len(summary['missing_labels'])} -> {summary['missing_labels'][:5]}")
            if summary["empty_labels"]:
                print(f"Empty labels   : {len(summary['empty_labels'])} -> {summary['empty_labels'][:5]}")
            if summary["malformed_files"]:
                print(f"Malformed files: {summary['malformed_files']}")
            if summary["output_dir"]:
                print(f"Overlays saved : {summary['output_dir']}")
            return 0

        if args.command == "split":
            summary = split_dataset(
                images_dir=Path(args.images).expanduser(),
                labels_dir=Path(args.labels).expanduser(),
                output_dir=Path(args.out).expanduser(),
                val_ratio=args.val_ratio,
                seed=args.seed,
            )
            print(f"Paired samples : {summary['total_paired']}")
            print(f"Train / Val    : {summary['train_count']} / {summary['val_count']}")
            print(f"Dataset config : {summary['yaml_path']}")
            if summary["skipped_unlabeled"]:
                print(f"Skipped (no txt): {len(summary['skipped_unlabeled'])}")
            return 0
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        sys.stderr.write(f"[dataset_tools] Error: {exc}\n")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
