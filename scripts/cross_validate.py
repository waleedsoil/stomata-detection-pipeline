"""Score a retraining recipe without setting aside a separate test set.

    python scripts/cross_validate.py TEST_PHOTOS TEST_LABELS [--extra PHOTOS LABELS]

The test photos are split into groups by plant. Each group is scored by a model
trained on the other groups plus any --extra photos, using the weights from the
last epoch, so the scored photos never influence which weights are kept. A final
model is then trained on everything.
"""
import argparse
import csv
import random
import shutil
import statistics as st
from pathlib import Path

import torch

from stomata.count import DEFAULT_CONF, load_model
from stomata.labels import list_images, parse_yolo_label_file, write_data_yaml
from stomata.names import discover_and_parse_images

BUNDLED = Path(__file__).resolve().parents[1] / "src/stomata/best.pt"


def labelled(photos_dir: Path, labels_dir: Path) -> dict:
    """{photo: label file} for every photo that has one."""
    pairs = {p.resolve(): (labels_dir / f"{p.stem}.txt").resolve() for p in list_images(photos_dir)}
    return {p: t for p, t in pairs.items() if t.exists()}


def plant_groups(photos_dir: Path, photos: list, folds: int) -> list:
    """Split photos into folds, keeping all photos of one plant in the same fold."""
    plant = {i.path.resolve(): i.plant_id for i in discover_and_parse_images(photos_dir)}
    members = {}
    for p in photos:
        members.setdefault(plant[p], []).append(p)
    names = sorted(members)
    random.Random(7).shuffle(names)
    names.sort(key=lambda n: -len(members[n]))
    groups = [[] for _ in range(folds)]
    for name in names:
        min(groups, key=len).extend(members[name])
    assert sorted(p for g in groups for p in g) == sorted(photos) and all(groups), "need at least one plant per fold"
    return groups


def iou(a, b) -> float:
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    both = width * height
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both) if both else 0.0


def score(model, photo: Path, label: Path) -> tuple:
    """(counted by hand, counted by the model, boxes that match)."""
    # No imgsz here: each model predicts at the size it was trained at, as `stomata count` does.
    result = model.predict(str(photo), conf=DEFAULT_CONF, verbose=False)[0]
    height, width = result.orig_shape
    boxes, errors = parse_yolo_label_file(label)
    if errors:
        raise ValueError(f"{label}: {errors[0]}")
    left = [((x - w / 2) * width, (y - h / 2) * height, (x + w / 2) * width, (y + h / 2) * height)
            for _, x, y, w, h in boxes]
    hand, found, matched = len(left), result.boxes.xyxy.tolist(), 0
    for box in found:
        best = max(left, key=lambda t: iou(box, t), default=None)
        if best is not None and iou(box, best) >= 0.5:
            left.remove(best)
            matched += 1
    return hand, len(found), matched


def interval(values) -> str:
    """95% bootstrap confidence interval of the mean."""
    rng = random.Random(1)
    means = sorted(st.mean(rng.choices(values, k=len(values))) for _ in range(10000))
    return f"{means[249]:+.2f} to {means[9749]:+.2f}"


def describe(title: str, scores: list) -> list:
    hand, found, matched = zip(*scores)
    diff = [f - h for h, f in zip(hand, found)]
    error = [abs(d) for d in diff]
    precision = sum(matched) / sum(found) if sum(found) else 0.0
    recall = sum(matched) / sum(hand)
    f1 = 2 * precision * recall / (precision + recall) if matched and sum(matched) else 0.0
    return [title,
            f"  mean absolute error per photo: {st.mean(error):.2f}  (95% CI {interval(error)})",
            f"  bias per photo:                {st.mean(diff):+.2f}  (95% CI {interval(diff)})",
            f"  mean percent error:            {100 * st.mean(e / h for e, h in zip(error, hand) if h):.1f}",
            f"  photos within 1:               {sum(e <= 1 for e in error)} of {len(error)}",
            f"  precision / recall / F1:       {precision:.3f} / {recall:.3f} / {f1:.3f}",
            ""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("photos", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--extra", nargs=2, type=Path, action="append", default=[], metavar=("PHOTOS", "LABELS"),
                        help="labelled photos used for training only")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("-o", "--out", type=Path, default=Path("cv_run"))
    args = parser.parse_args()

    out = args.out.resolve()
    if out.exists():
        parser.error(f"{out} exists; choose another --out")
    test = labelled(args.photos, args.labels)
    extra = {}
    for photos_dir, labels_dir in args.extra:
        extra.update(labelled(photos_dir, labels_dir))
    if len(test) < args.folds:
        parser.error(f"only {len(test)} labelled photos for {args.folds} folds")
    if {p.name for p in test} & {p.name for p in extra}:
        parser.error("a photo name appears in both the test and the extra photos")
    groups = plant_groups(args.photos, list(test), args.folds)
    device = 0 if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    def train(name: str, train_set: dict, val_set: dict) -> Path:
        data = out / "data" / name
        for split, pairs in (("train", train_set), ("val", val_set)):
            (data / "images" / split).mkdir(parents=True)
            (data / "labels" / split).mkdir(parents=True)
            for photo, label in pairs.items():
                target = data / "images" / split / photo.name
                try:
                    target.symlink_to(photo)
                except OSError:  # Windows without developer mode
                    shutil.copy(photo, target)
                shutil.copy(label, data / "labels" / split / f"{photo.stem}.txt")
        load_model(BUNDLED).train(data=str(write_data_yaml(data)), epochs=args.epochs, patience=args.epochs,
                                  batch=args.batch, imgsz=args.imgsz, workers=args.workers, device=device,
                                  project=str(out / "runs"), name=name, plots=False, seed=0)
        return out / "runs" / name / "weights" / "last.pt"

    current = load_model(BUNDLED)
    results = {p: {"current": score(current, p, t)} for p, t in test.items()}
    for number, group in enumerate(groups, 1):
        train_set = {p: t for p, t in test.items() if p not in group} | extra
        model = load_model(train(f"fold{number}", train_set, {p: test[p] for p in group}))
        for p in group:
            results[p].update(new=score(model, p, test[p]), fold=number)
    everything = test | extra
    shutil.copy(train("final", everything, everything), out / "final_model.pt")

    lines = [f"{len(test)} photos, {sum(r['current'][0] for r in results.values())} stomata counted by hand, "
             f"{len(extra)} extra training photos, {args.epochs} epochs, image size {args.imgsz}, "
             f"confidence {DEFAULT_CONF}", ""]
    lines += describe("Bundled model", [r["current"] for r in results.values()])
    lines += describe("New model, cross-validated", [r["new"] for r in results.values()])
    change = [abs(r["new"][1] - r["new"][0]) - abs(r["current"][1] - r["current"][0]) for r in results.values()]
    lines += [f"New minus bundled, absolute error per photo: {st.mean(change):+.2f}  (95% CI {interval(change)})",
              "Negative means the new model is better. If the interval includes 0, the difference may be chance."]

    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(out / "per_photo.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["photo", "fold", "hand", "bundled_model", "new_model"])
        for p, r in results.items():
            writer.writerow([p.name, r["fold"], r["current"][0], r["current"][1], r["new"][1]])
    print("\n" + "\n".join(lines) + f"\n\nSaved in {out}")


if __name__ == "__main__":
    main()
