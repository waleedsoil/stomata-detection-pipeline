"""The `stomata` command. Run it with no arguments for a guided count."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from . import __version__, count, labels


def _positive(text: str) -> float:
    value = float(text.replace(",", "."))  # accept 0,48 as well as 0.48
    if not value > 0:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return value


def _progress(number: int, total: int, name: str) -> None:
    print(f"  [{number}/{total}] {name}")


def _new_folder() -> Path:
    return Path(f"stomata_results_{datetime.now():%Y%m%d_%H%M%S}")


def run_count(args) -> int:
    from . import report

    out = Path(args.output) if args.output else _new_folder()
    if (out / report.IMAGES_NAME).exists():
        raise ValueError(
            f"{out} already holds results, possibly with your corrections. "
            "Use another -o, or `stomata report` to rebuild them."
        )
    model_path = Path(args.model)
    model = count.load_model(model_path)
    out.mkdir(parents=True, exist_ok=True)
    images = count.count_folder(
        Path(args.photos), model, out, conf=args.conf, id_regex=args.id_regex,
        save_annotated=not args.no_images, progress=_progress,
    )
    if images.empty:
        print(f"No photos found in {args.photos}.", file=sys.stderr)
        return 2
    if count.used_counts(images).isna().all():
        for file, error in zip(images["file"], images["error"]):
            print(f"NOT COUNTED {file}: {error}", file=sys.stderr)
        print("No photo could be counted.", file=sys.stderr)
        return 1
    report.write_images(images, out)
    info = count.run_info(Path(args.photos), model_path, args.conf, args.area, args.paired)
    page = report.write_reports(images, out, info)

    failed = images[(images["error"] != "") & (images["plant"] != "")]
    skipped = images[(images["error"] != "") & (images["plant"] == "")]
    print(f"\nCounted {len(images) - len(failed) - len(skipped)} photo(s). Results: {out.resolve()}")
    flagged = int((images["flag"] != "").sum())
    if flagged:
        print(f"{flagged} photo(s) need a look; they are listed first on the results page.")
    for part in (skipped, failed):
        for file, error in zip(part["file"], part["error"]):
            print(f"NOT COUNTED {file}: {error}", file=sys.stderr)
    if not args.no_open:
        webbrowser.open(page.resolve().as_uri())
    return 1 if len(failed) else 0


def run_report(args) -> int:
    from . import report

    out = Path(args.results)
    images = report.read_images(out)
    info_path = out / report.INFO_NAME
    if not info_path.is_file():
        raise FileNotFoundError(f"No {report.INFO_NAME} in {out}.")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if args.area:
        info["area_mm2"] = args.area
    if args.paired is not None:
        info["paired"] = args.paired
    page = report.write_reports(images, out, info)
    print(f"Reports rebuilt in {out.resolve()}")
    if not args.no_open:
        webbrowser.open(page.resolve().as_uri())
    return 0


def run_draft(args) -> int:
    model = count.load_model(Path(args.model))
    result = labels.draft_labels(Path(args.photos), Path(args.labels), model, args.conf)
    print(f"Drafted {result['drafted']}, kept {result['kept']} existing, "
          f"nothing found in {result['nothing_found']}. Check every box before training.")
    return 0


def run_check(args) -> int:
    summary = labels.verify_labels(Path(args.photos), Path(args.labels), Path(args.output), not args.no_overlays)
    print(f"Photos {summary['total_images']}, labelled {summary['matched_labels']}, "
          f"boxes {summary['total_boxes']}")
    for key, text in (("missing_labels", "No label file"), ("empty_labels", "Empty label file"),
                      ("orphan_labels", "Label without photo")):
        found = [name for name in summary[key] if name != "classes.txt"]
        if found:
            print(f"{text} ({len(found)}): {', '.join(found[:10])}")
    for name, errors in summary["malformed_files"].items():
        print(f"BROKEN {name}: {'; '.join(errors)}", file=sys.stderr)
    if summary["output_dir"]:
        print(f"Box overlays: {summary['output_dir']}")
    return 1 if summary["malformed_files"] else 0


def run_split(args) -> int:
    result = labels.split_dataset(
        Path(args.photos), Path(args.labels), Path(args.output), args.val_ratio, args.seed
    )
    print(f"Train {result['train_count']}, validation {result['val_count']}.")
    print("To train, run:")
    print(f'  yolo detect train data="{result["yaml_path"]}" model="{count.DEFAULT_MODEL}" epochs=100 imgsz=640')
    return 0


def run_validate(args) -> int:
    from .validate import validate

    model = count.load_model(Path(args.model))
    table, summary = validate(Path(args.photos), Path(args.labels), model, args.conf)
    table.to_csv(args.output, index=False, encoding="utf-8-sig")
    for key, value in summary.items():
        print(f"{key.replace('_', ' ')}: {value}")
    print(f"Per-photo table: {args.output}")
    return 0


def parser() -> argparse.ArgumentParser:
    main_parser = argparse.ArgumentParser(
        prog="stomata", description="Count stomata in leaf photos. Run without arguments for a guided count."
    )
    main_parser.add_argument("--version", action="version", version=__version__)
    sub = main_parser.add_subparsers(dest="command")

    def command(name, func, text):
        p = sub.add_parser(name, help=text, description=text)
        p.set_defaults(func=func)
        return p

    def model_options(p, conf=count.DEFAULT_CONF):
        p.add_argument("-m", "--model", default=str(count.DEFAULT_MODEL), help="YOLO weights (.pt)")
        p.add_argument("--conf", type=_positive, default=conf, help=f"detection confidence (default {conf})")

    p = command("count", run_count, "Count stomata and build the reports.")
    p.add_argument("photos", help="folder of photos; subfolders are treatments or runs")
    p.add_argument("--area", type=_positive, required=True, help="leaf area in one photo, in mm^2")
    p.add_argument("-o", "--output", help="results folder (default: a new stomata_results_<time>)")
    p.add_argument("--id-regex", help="pattern that finds the plant number in a file name")
    p.add_argument("--paired", action="store_true", help="the same plants were measured in both runs")
    p.add_argument("--no-images", action="store_true", help="do not save photos with boxes")
    p.add_argument("--no-open", action="store_true", help="do not open the results page")
    model_options(p)

    p = command("report", run_report, "Rebuild the reports after editing images.xlsx.")
    p.add_argument("results", help="results folder made by `count`")
    p.add_argument("--area", type=_positive, help="change the field area")
    p.add_argument("--paired", action=argparse.BooleanOptionalAction, help="change the kind of test")
    p.add_argument("--no-open", action="store_true", help="do not open the results page")

    p = command("draft", run_draft, "Pre-label photos with the model, for you to correct.")
    p.add_argument("photos")
    p.add_argument("labels")
    model_options(p, conf=0.35)

    p = command("check", run_check, "Check label files and draw their boxes.")
    p.add_argument("photos")
    p.add_argument("labels")
    p.add_argument("-o", "--output", default="label_check", help="folder for the drawings")
    p.add_argument("--no-overlays", action="store_true")

    p = command("split", run_split, "Split labelled photos into training and validation sets.")
    p.add_argument("photos")
    p.add_argument("labels")
    p.add_argument("-o", "--output", default="yolo_dataset")
    p.add_argument("--val-ratio", type=_positive, default=0.2)
    p.add_argument("--seed", type=int, default=42)

    p = command("validate", run_validate, "Compare model counts with your hand labels.")
    p.add_argument("photos")
    p.add_argument("labels")
    p.add_argument("-o", "--output", default="validation.csv")
    model_options(p)
    return main_parser


def _dragged_path(text: str) -> Path:
    """Terminals paste a dragged folder with quotes (Windows) or backslash escapes (macOS, Linux)."""
    text = text.strip()
    if Path(text).expanduser().is_dir():
        return Path(text).expanduser()
    if sys.platform == "win32":
        return Path(text.strip("\"'"))
    try:
        parts = shlex.split(text)
    except ValueError:
        parts = [text]
    return Path(parts[0] if len(parts) == 1 else text).expanduser()


def guided_arguments() -> List[str]:
    print("Stomata counter. Press Ctrl+C to stop.\n")
    while True:
        photos = _dragged_path(input("Drag your photo folder into this window, then press Enter:\n> "))
        if photos.is_dir():
            break
        print(f"That is not a folder: {photos}\n")
    while True:
        answer = input("Leaf area in one photo, in mm^2 (width x height of the field of view):\n> ")
        try:
            area = _positive(answer.strip())
            break
        except (ValueError, argparse.ArgumentTypeError):
            print("Type a number, for example 0.48\n")
    paired = input("Were the same plants measured in two runs? [y/N] ").strip().lower().startswith("y")
    out = photos.resolve().parent / f"{photos.resolve().name}_results_{datetime.now():%Y%m%d_%H%M%S}"
    return ["count", str(photos), "--area", str(area), "-o", str(out)] + (["--paired"] if paired else [])


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        if not argv:
            argv = guided_arguments()
        args = parser().parse_args(argv)
        if not args.command:
            parser().print_help()
            return 2
        return args.func(args)
    except (KeyboardInterrupt, EOFError):
        print("\nStopped.", file=sys.stderr)
        return 130
    except PermissionError as exc:
        print(f"Cannot write {exc.filename}. If it is open in Excel, close it and try again.", file=sys.stderr)
        return 2
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
