"""Read experiment, run, plant and replicate from folder and file names."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
# Formats people do bring along but the model cannot read; reported, never skipped silently.
UNSUPPORTED_EXTS = {".heic", ".heif", ".dng", ".raw", ".cr2", ".nef", ".arw", ".webp", ".gif", ".czi", ".nd2"}

GENERIC_ROOT_NAMES = {
    "unlabel",
    "unlabeled",
    "dataset",
    "datasets",
    "data",
    "images",
    "raw_images",
    "photos",
    "peels",
    "input",
    "inputs",
    "desktop",
    "downloads",
    "documents",
}

GENERIC_FILE_TOKENS = {
    "img",
    "image",
    "photo",
    "pic",
    "picture",
    "leaf",
    "peel",
    "stomata",
    "stoma",
    "plant",
    "pl",
    "sample",
    "smp",
    "genotype",
    "gen",
    "line",
    "rep",
    "replicate",
    "fov",
    "field",
    "view",
    "sub",
    "id",
    "exp",
    "experiment",
    "scan",
    "slide",
    "micrograph",
    "abaxial",
    "adaxial",
}


@dataclass
class ParsedImageItem:
    """Resolved experimental metadata for a single leaf micrograph."""

    path: Path
    experiment: str
    run_name: str
    plant_id: str
    replicate: str


def natural_sort_key(text: str) -> List[object]:
    """Sort strings naturally so '1st run' < '2nd run' and '71' < '242'."""
    parts = re.split(r"(\d+)", str(text))
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def collect_image_paths(
    input_dir: Path, exts: set = IMAGE_EXTS, exclude: Optional[Path] = None
) -> List[Path]:
    """Files under input_dir with the given extensions, hidden files and `exclude` left out."""
    if not input_dir.is_dir():
        return []
    skip = exclude.resolve() if exclude else None
    files = [
        p
        for p in input_dir.rglob("*")
        if p.is_file()
        and not p.name.startswith(".")
        and p.suffix.lower() in exts
        and not (skip and p.resolve().is_relative_to(skip))
    ]
    return sorted(files, key=lambda p: natural_sort_key(str(p.relative_to(input_dir))))


def _infer_flat_folder_runs(stems: Sequence[str]) -> Dict[str, str]:
    """Detect treatment/run prefixes when all images sit in a single flat folder."""
    if len(stems) < 4:
        return {}

    first_tokens: List[Optional[str]] = []
    for s in stems:
        # Split on underscore, hyphen, or space
        parts = [p.strip() for p in re.split(r"[_\-\s]+", s) if p.strip()]
        if len(parts) < 2:
            first_tokens.append(None)
            continue
        tok = parts[0]
        # Strip trailing digits from tokens like Run1 / T1 / Cond2, unless the entire token is generic (image0323)
        alpha_prefix = re.sub(r"\d+$", "", tok).lower()
        if not alpha_prefix or alpha_prefix in GENERIC_FILE_TOKENS or tok.isdigit():
            first_tokens.append(None)
        else:
            first_tokens.append(tok)

    valid_tokens = [t for t in first_tokens if t is not None]
    if len(valid_tokens) < len(stems) * 0.75:
        return {}

    counts = Counter(valid_tokens)
    # Must have 2..25 distinct treatment labels, each appearing at least twice
    if 2 <= len(counts) <= 25 and min(counts.values()) >= 2:
        return {stem: tok for stem, tok in zip(stems, first_tokens) if tok is not None}
    return {}


def _extract_meaningful_numbers(stem: str) -> List[int]:
    """All integers in a name (image244 -> 244), without magnifications and session labels."""
    # Drop tokens such as _40x, -20X, exp3 or day-2: they are never plant numbers.
    cleaned = re.sub(
        r"(?:^|(?<=[_\-\s]))(?:\d+x|(?:exp|experiment|run|day|trial|set)[-_ ]?\d+)(?=$|[_\-\s])",
        "",
        stem,
        flags=re.IGNORECASE,
    )
    return [int(m.group(1)) for m in re.finditer(r"0*(\d+)", cleaned)]


def _looks_like_date(n: int) -> bool:
    return 1900 <= n <= 2100 or n >= 100000


def compile_id_regex(id_regex: Optional[str]) -> Optional[re.Pattern]:
    if not id_regex:
        return None
    try:
        return re.compile(id_regex)
    except re.error as exc:
        raise ValueError(f"--id-regex {id_regex!r} is not a valid pattern: {exc}") from exc


def _parse_group_filenames(
    paths: Sequence[Path],
    compiled_rx: Optional[re.Pattern] = None,
) -> Dict[Path, Tuple[str, str]]:
    """Infer (plant_id, replicate) across a batch of filenames within one experiment/run."""
    # 1. Extract numbers per stem & detect batch-constant numbers (dates, session codes)
    per_file_nums: Dict[Path, List[int]] = {}
    num_doc_freq: Counter[int] = Counter()
    for p in paths:
        nums = _extract_meaningful_numbers(p.stem)
        per_file_nums[p] = nums
        for n in set(nums):
            num_doc_freq[n] += 1

    constant_nums = set()
    if len(paths) >= 4:
        for n, freq in num_doc_freq.items():
            if freq >= len(paths) * 0.80:
                constant_nums.add(n)

    results: Dict[Path, Tuple[str, str]] = {}
    for p in paths:
        stem = p.stem

        # Explicit user regex override: group "plant_id", else the first group, else the whole match
        if compiled_rx is not None:
            m = compiled_rx.search(stem)
            if m:
                if "plant_id" in compiled_rx.groupindex:
                    pid = m.group("plant_id")
                else:
                    pid = m.group(1) if compiled_rx.groups else m.group(0)
                if pid:
                    tail = re.search(r"[-_ ]0*(\d+)$", stem[m.end():])
                    results[p] = (str(int(pid)) if pid.isdigit() else pid, tail.group(1) if tail else "1")
                    continue

        # Explicit keyword tags (e.g., Plant071_Rep1, P71_FOV2)
        m_plant = re.search(
            r"(?:^|[^a-zA-Z0-9])(?:plant|pl|sample|smp|genotype|gen|line|id|p)[-_ ]?0*(\d+)",
            stem,
            re.IGNORECASE,
        )
        m_rep = re.search(
            r"(?:^|[^a-zA-Z0-9])(?:rep|replicate|r|fov|field|view|sub)[-_ ]?0*(\d+)",
            stem,
            re.IGNORECASE,
        )
        if m_plant:
            pid_clean = str(int(m_plant.group(1)))
            # "Plant01_2": no keyword, so take the number that follows the plant number
            tail = m_rep or re.search(r"[-_ ]0*(\d+)$", stem[m_plant.end():])
            rep_clean = str(int(tail.group(1))) if tail else "1"
            results[p] = (pid_clean, rep_clean)
            continue

        # Numbers shared by most files are noise (dates, session codes), but a plant photographed
        # many times also repeats, so a number is only dropped if plant and replicate remain.
        raw_nums = per_file_nums[p]
        nums = [n for n in raw_nums if not (n in constant_nums and _looks_like_date(n))] or raw_nums
        trimmed = [n for n in nums if n not in constant_nums]
        if len(trimmed) >= 2:
            nums = trimmed

        if len(nums) >= 2:
            # e.g., 071-1.tif -> (71, 1), image0323-2.tif -> (323, 2)
            results[p] = (str(nums[-2]), str(nums[-1]))
        elif len(nums) == 1:
            # e.g., image0332.tif -> (332, 1), or 071a.tif -> (71, a)
            m_letter = re.search(r"\d+([a-zA-Z])$", stem)
            rep_clean = m_letter.group(1).lower() if m_letter else "1"
            results[p] = (str(nums[0]), rep_clean)
        else:
            # Non-numeric filenames: strip trailing _a/_b or _1/_2 if present
            m_tail = re.match(r"^(.+?)[-_ ]([a-zA-Z0-9])$", stem)
            if m_tail:
                results[p] = (m_tail.group(1), m_tail.group(2))
            else:
                results[p] = (stem, "1")

    return results


def discover_and_parse_images(
    input_dir: Path,
    id_regex: Optional[str] = None,
    exclude: Optional[Path] = None,
) -> List[ParsedImageItem]:
    """Automatically resolve Experiment, Run_Name, Plant_ID, and Replicate for any folder structure."""
    compiled_rx = compile_id_regex(id_regex)
    files = collect_image_paths(input_dir, exclude=exclude)
    if not files:
        return []

    root_name = input_dir.resolve().name or "Experiment"
    root_is_generic = root_name.lower() in GENERIC_ROOT_NAMES

    rel_dirs = [p.relative_to(input_dir).parts[:-1] for p in files]
    top_folders = {parts[0] for parts in rel_dirs if len(parts) >= 1}

    # Check flat-folder filename treatment prefixes if all files are at depth 0
    flat_run_map: Dict[str, str] = {}
    if all(len(parts) == 0 for parts in rel_dirs):
        flat_run_map = _infer_flat_folder_runs([p.stem for p in files])

    preliminary: List[Tuple[Path, str, str]] = []
    for p, parts in zip(files, rel_dirs):
        if len(parts) == 0:
            exp = root_name
            run = flat_run_map.get(p.stem, "Default_Run")
        elif len(parts) == 1:
            # If input_dir is an experiment folder containing 2+ runs (e.g., 1st run, 2nd run),
            # keep input_dir as Experiment and use subfolder as Run_Name.
            if len(top_folders) >= 2 and not root_is_generic:
                exp = root_name
                run = parts[0]
            else:
                exp = parts[0]
                run = "Default_Run"
        elif len(parts) == 2:
            exp = parts[0]
            run = parts[1]
        else:
            # 3+ nested levels (e.g., Genotype / Nitrogen / Water, or Root / Experiment / FactorA / FactorB)
            if len(top_folders) >= 2 and not root_is_generic:
                exp = root_name
                run = " / ".join(parts)
            else:
                exp = parts[0]
                run = " / ".join(parts[1:])
        preliminary.append((p, exp, run))

    # Group by (experiment, run_name) so batch-level filename rules apply cleanly per run
    grouped_paths: Dict[Tuple[str, str], List[Path]] = {}
    for p, exp, run in preliminary:
        grouped_paths.setdefault((exp, run), []).append(p)

    parsed_ids: Dict[Path, Tuple[str, str]] = {}
    for _, grp_paths in grouped_paths.items():
        parsed_ids.update(_parse_group_filenames(grp_paths, compiled_rx))

    items = [
        ParsedImageItem(
            path=p,
            experiment=exp,
            run_name=run,
            plant_id=parsed_ids[p][0],
            replicate=parsed_ids[p][1],
        )
        for p, exp, run in preliminary
    ]

    items.sort(
        key=lambda it: (
            natural_sort_key(it.experiment),
            natural_sort_key(it.run_name),
            natural_sort_key(it.plant_id),
            natural_sort_key(it.replicate),
            natural_sort_key(it.path.name),
        )
    )
    return items
