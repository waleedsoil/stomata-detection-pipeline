"""Check YOLO labels, draft them with the model, and split them for training."""

from __future__ import annotations

import random
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .names import IMAGE_EXTS

def list_images(images_dir: Path) -> List[Path]:
    """Return sorted image paths inside `images_dir`."""
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images folder not found: {images_dir}")
    return sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTS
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
    output_dir: Optional[Path] = Path("label_check"),
    save_overlays: bool = True,
) -> Dict[str, object]:
    """Audit YOLO labels and optionally draw ground-truth boxes on images."""
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Labels folder not found: {labels_dir}")

    images = list_images(images_dir)
    if not images:
        raise ValueError(f"No images found in {images_dir}")

    cv2 = None
    if save_overlays and output_dir is not None:
        if output_dir.resolve() == images_dir.resolve():
            raise ValueError("The overlay folder is the photo folder; the originals would be overwritten.")
        import cv2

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


SPLIT_MARKER = ".stomata-split"


def _clear_previous_split(output_dir: Path, sources: Tuple[Path, Path]) -> None:
    """Remove an earlier split so train and val cannot overlap. Deletes nothing it did not write."""
    targets = [output_dir / kind / subset for kind in ("images", "labels") for subset in ("train", "val")]
    for source in sources:
        if any(source.resolve().is_relative_to((output_dir / kind).resolve()) for kind in ("images", "labels")):
            raise ValueError(f"{source} is inside the output folder; choose another -o.")
    used = [t for t in targets if t.is_dir() and any(t.iterdir())]
    if used and not (output_dir / SPLIT_MARKER).is_file():
        raise ValueError(f"{used[0]} already has files this tool did not write; choose an empty -o folder.")
    for target in targets:
        if target.is_dir():
            shutil.rmtree(target)
        target.with_suffix(".cache").unlink(missing_ok=True)


def split_dataset(
    images_dir: Path,
    labels_dir: Path,
    output_dir: Path = Path("yolo_dataset"),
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

    _clear_previous_split(output_dir, (images_dir, labels_dir))

    for subset, pairs in (("train", train_pairs), ("val", val_pairs)):
        img_dst = output_dir / "images" / subset
        lbl_dst = output_dir / "labels" / subset
        img_dst.mkdir(parents=True, exist_ok=True)
        lbl_dst.mkdir(parents=True, exist_ok=True)
        for img_src, lbl_src in pairs:
            shutil.copy2(img_src, img_dst / img_src.name)
            shutil.copy2(lbl_src, lbl_dst / lbl_src.name)

    yaml_path = write_data_yaml(output_dir)
    (output_dir / SPLIT_MARKER).write_text("Written by `stomata split`; safe to rebuild.\n", encoding="utf-8")
    return {
        "total_paired": len(paired),
        "train_count": len(train_pairs),
        "val_count": len(val_pairs),
        "skipped_unlabeled": skipped_unlabeled,
        "output_dir": str(output_dir),
        "yaml_path": str(yaml_path),
    }


def draft_labels(images_dir: Path, labels_dir: Path, model, conf: float = 0.35) -> Dict[str, int]:
    """Write model detections as starting labels. Existing files are never touched.

    A photo with no detection gets no file: an empty one would teach "no stomata here".
    """
    images = list_images(images_dir)
    labels_dir.mkdir(parents=True, exist_ok=True)
    classes = labels_dir / "classes.txt"
    if not classes.is_file():
        classes.write_text("stomata\n", encoding="utf-8")

    result = {"drafted": 0, "kept": 0, "nothing_found": 0}
    for image in images:
        target = labels_dir / f"{image.stem}.txt"
        if target.is_file():
            result["kept"] += 1
            continue
        boxes = model.predict(source=str(image), conf=conf, verbose=False)[0].boxes
        if boxes is None or len(boxes) == 0:
            result["nothing_found"] += 1
            continue
        lines = [
            f"{int(cls)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"
            for cls, (x, y, w, h) in zip(boxes.cls.tolist(), boxes.xywhn.tolist())
        ]
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        result["drafted"] += 1
    return result
