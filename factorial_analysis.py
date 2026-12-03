#!/usr/bin/env python3
"""JASP-style 1-way and 2-way factorial analysis, naming-scheme parsing, and Excel reporting."""

from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import openpyxl
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd
from scipy import stats

import count_stomata as cs


@dataclass
class FactorialImageRecord:
    """Single micrograph count annotated with experimental design factors."""

    factor_a: str
    factor_b: str
    plant_id: str
    replicate_label: str
    count: int
    image_path: str
    annotated_path: str = ""


def parse_filename_tokens(
    filename: str,
    delimiter: str = "_",
    factor_a_idx: int = 0,
    factor_b_idx: Optional[int] = 1,
    plant_id_idx: int = 2,
    rep_idx: Optional[int] = 3,
) -> Dict[str, str]:
    """Parse Factor A, Factor B, Plant ID, and Replicate from a structured filename."""
    stem = Path(filename).stem
    parts = [p.strip() for p in stem.split(delimiter) if p.strip()] if delimiter else [stem]

    def _get_token(idx: Optional[int], fallback: str) -> str:
        if idx is None or idx < 0 or idx >= len(parts):
            return fallback
        return parts[idx]

    fa = _get_token(factor_a_idx, "Level_1")
    fb = _get_token(factor_b_idx, "All") if factor_b_idx is not None else "All"

    raw_plant = _get_token(plant_id_idx, stem)
    digits = re.findall(r"\d+", raw_plant)
    plant_id = str(int(digits[-1])) if digits else raw_plant

    rep_val = _get_token(rep_idx, "1") if rep_idx is not None else "1"
    return {
        "Factor_A": fa,
        "Factor_B": fb,
        "Plant_ID": plant_id,
        "Replicate": rep_val,
    }


def list_images_in_folder(folder: Path) -> List[Path]:
    """Return sorted readable micrograph files directly inside `folder` (or subfolders)."""
    if not folder.is_dir():
        return []
    files: List[Path] = []
    for p in sorted(folder.rglob("*")):
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in getattr(cs, "IMAGE_EXTS", {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}):
            files.append(p)
    return files


def aggregate_plant_level(
    records: Sequence[FactorialImageRecord],
    image_area_mm2: float,
    factor_a_order: Optional[Sequence[str]] = None,
    factor_b_order: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Average microscope fields of view per (Factor_A, Factor_B, Plant_ID) to avoid pseudoreplication."""
    raw_rows = [
        {
            "Factor_A": r.factor_a,
            "Factor_B": r.factor_b,
            "Plant_ID": str(r.plant_id),
            "Replicate": r.replicate_label,
            "Count": int(r.count),
            "Density_FOV": float(r.count) / float(image_area_mm2),
            "Image_Path": r.image_path,
            "Annotated_Path": r.annotated_path,
        }
        for r in records
    ]
    raw_df = pd.DataFrame(raw_rows)
    if raw_df.empty:
        return raw_df, pd.DataFrame()

    grouped = (
        raw_df.groupby(["Factor_A", "Factor_B", "Plant_ID"], sort=False, as_index=False)
        .agg(
            Fields_of_View=("Count", "count"),
            Mean_Count=("Count", "mean"),
            SD_Count=("Count", "std"),
            Density=("Density_FOV", "mean"),
            SD_Density_FOV=("Density_FOV", "std"),
        )
    )
    grouped["SD_Count"] = grouped["SD_Count"].fillna(0.0)
    grouped["SD_Density_FOV"] = grouped["SD_Density_FOV"].fillna(0.0)

    if factor_a_order:
        cat_a = [x for x in factor_a_order if x in set(grouped["Factor_A"])]
        extra_a = [x for x in grouped["Factor_A"].unique() if x not in cat_a]
        grouped["Factor_A"] = pd.Categorical(grouped["Factor_A"], categories=cat_a + extra_a, ordered=True)
    if factor_b_order:
        cat_b = [x for x in factor_b_order if x in set(grouped["Factor_B"])]
        extra_b = [x for x in grouped["Factor_B"].unique() if x not in cat_b]
        grouped["Factor_B"] = pd.Categorical(grouped["Factor_B"], categories=cat_b + extra_b, ordered=True)

    grouped = grouped.sort_values(["Factor_A", "Factor_B", "Plant_ID"]).reset_index(drop=True)
    grouped["Factor_A"] = grouped["Factor_A"].astype(str)
    grouped["Factor_B"] = grouped["Factor_B"].astype(str)
    return raw_df, grouped


def _summarize_series(df_sub: pd.DataFrame) -> Dict[str, Any]:
    """Compute JASP-style descriptive statistics on plant-level Density."""
    vals = df_sub["Density"].to_numpy(dtype=float)
    n = len(vals)
    photos = int(df_sub["Fields_of_View"].sum()) if "Fields_of_View" in df_sub.columns else n
    mean_val = float(np.mean(vals)) if n > 0 else float("nan")
    sd_val = float(np.std(vals, ddof=1)) if n > 1 else 0.0
    se_val = sd_val / math.sqrt(n) if n > 1 else 0.0
    if n > 1:
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        ci_low = mean_val - t_crit * se_val
        ci_high = mean_val + t_crit * se_val
    else:
        ci_low = mean_val
        ci_high = mean_val
    cv_val = (sd_val / mean_val * 100.0) if (n > 1 and mean_val > 0) else 0.0

    return {
        "Photos": photos,
        "Plants (n)": n,
        "Mean": round(mean_val, 2),
        "SD": round(sd_val, 2),
        "SE": round(se_val, 2),
        "95% CI Lower": round(ci_low, 2),
        "95% CI Upper": round(ci_high, 2),
        "Median": round(float(np.median(vals)), 2),
        "Min": round(float(np.min(vals)), 2),
        "Max": round(float(np.max(vals)), 2),
        "CV (%)": round(cv_val, 1),
    }


def compute_descriptives(
    plant_df: pd.DataFrame,
    factor_a_name: str,
    factor_b_name: Optional[str] = None,
) -> Dict[str, pd.DataFrame]:
    """Compute cell descriptives and marginal descriptives for Factor A and Factor B."""
    is_two_way = bool(factor_b_name) and plant_df["Factor_B"].nunique() > 1

    cell_rows: List[Dict[str, Any]] = []
    if is_two_way:
        for (fa, fb), grp in plant_df.groupby(["Factor_A", "Factor_B"], sort=False):
            row = {factor_a_name: fa, factor_b_name: fb}
            row.update(_summarize_series(grp))
            cell_rows.append(row)
    else:
        for fa, grp in plant_df.groupby("Factor_A", sort=False):
            row = {factor_a_name: fa}
            row.update(_summarize_series(grp))
            cell_rows.append(row)

    cell_df = pd.DataFrame(cell_rows)

    marg_a_rows: List[Dict[str, Any]] = []
    for fa, grp in plant_df.groupby("Factor_A", sort=False):
        row = {factor_a_name: fa}
        row.update(_summarize_series(grp))
        marg_a_rows.append(row)
    marg_a_df = pd.DataFrame(marg_a_rows)

    marg_b_df = pd.DataFrame()
    if is_two_way and factor_b_name:
        marg_b_rows: List[Dict[str, Any]] = []
        for fb, grp in plant_df.groupby("Factor_B", sort=False):
            row = {factor_b_name: fb}
            row.update(_summarize_series(grp))
            marg_b_rows.append(row)
        marg_b_df = pd.DataFrame(marg_b_rows)

    return {
        "cells": cell_df,
        "marginal_a": marg_a_df,
        "marginal_b": marg_b_df,
    }


def _sum_contrast_matrix(series: pd.Series, levels: Sequence[str]) -> np.ndarray:
    """Construct JASP-compatible sum-to-zero (deviation) contrast columns."""
    k = len(levels)
    n = len(series)
    if k < 2:
        return np.zeros((n, 0), dtype=float)
    mat = np.zeros((n, k - 1), dtype=float)
    last_lvl = levels[-1]
    for i, val in enumerate(series.astype(str)):
        if val == last_lvl:
            mat[i, :] = -1.0
        else:
            for j in range(k - 1):
                if val == levels[j]:
                    mat[i, j] = 1.0
                    break
    return mat


def _rss(X: np.ndarray, y: np.ndarray) -> Tuple[float, int]:
    """Return residual sum of squares and effective matrix rank for OLS fit."""
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return float(np.dot(resid, resid)), int(rank)


def compute_anova_type3(
    plant_df: pd.DataFrame,
    factor_a_name: str,
    factor_b_name: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Compute Type III Sum of Squares 1-way or 2-way ANOVA matching JASP defaults."""
    y = plant_df["Density"].to_numpy(dtype=float)
    n_total = len(y)
    levels_a = list(dict.fromkeys(plant_df["Factor_A"].astype(str)))
    levels_b = list(dict.fromkeys(plant_df["Factor_B"].astype(str)))
    is_two_way = bool(factor_b_name) and len(levels_b) >= 2

    if len(levels_a) < 2:
        info = {
            "valid": False,
            "reason": f"At least 2 levels of {factor_a_name} are required to compute ANOVA.",
            "is_two_way": is_two_way,
            "n_total": n_total,
        }
        return pd.DataFrame(), info

    intercept = np.ones((n_total, 1), dtype=float)
    X_a = _sum_contrast_matrix(plant_df["Factor_A"], levels_a)

    if is_two_way and factor_b_name:
        X_b = _sum_contrast_matrix(plant_df["Factor_B"], levels_b)
        ab_cols = [X_a[:, i : i + 1] * X_b[:, j : j + 1] for i in range(X_a.shape[1]) for j in range(X_b.shape[1])]
        X_ab = np.hstack(ab_cols) if ab_cols else np.zeros((n_total, 0), dtype=float)
        X_full = np.hstack([intercept, X_a, X_b, X_ab])
    else:
        X_b = np.zeros((n_total, 0), dtype=float)
        X_ab = np.zeros((n_total, 0), dtype=float)
        X_full = np.hstack([intercept, X_a])

    ss_err, rank_full = _rss(X_full, y)
    df_err = n_total - rank_full

    if df_err <= 0:
        info = {
            "valid": False,
            "reason": (
                f"Need at least 2 biological replicates (plants) in at least one treatment cell "
                f"(currently {n_total} plants across {rank_full} cells, leaving 0 error degrees of freedom)."
            ),
            "is_two_way": is_two_way,
            "n_total": n_total,
        }
        return pd.DataFrame(), info

    ms_err = ss_err / df_err

    def _term_stats(label: str, X_reduced: np.ndarray) -> Dict[str, Any]:
        ss_red, rank_red = _rss(X_reduced, y)
        ss_term = max(0.0, ss_red - ss_err)
        df_term = max(1, rank_full - rank_red)
        ms_term = ss_term / df_term
        if ms_err > 0:
            f_val = ms_term / ms_err
            p_val = float(stats.f.sf(f_val, df_term, df_err))
        else:
            f_val = float("nan")
            p_val = float("nan")
        eta2_p = ss_term / (ss_term + ss_err) if (ss_term + ss_err) > 0 else 0.0
        return {
            "Cases": label,
            "Sum of Squares": round(ss_term, 2),
            "df": int(df_term),
            "Mean Square": round(ms_term, 2),
            "F": round(f_val, 3) if not math.isnan(f_val) else None,
            "p": round(p_val, 4) if not math.isnan(p_val) else None,
            "p_raw": p_val,
            "η²p": round(eta2_p, 3),
        }

    rows: List[Dict[str, Any]] = []
    terms: Dict[str, Dict[str, Any]] = {}

    if is_two_way and factor_b_name:
        t_a = _term_stats(factor_a_name, np.hstack([intercept, X_b, X_ab]))
        t_b = _term_stats(factor_b_name, np.hstack([intercept, X_a, X_ab]))
        inter_label = f"{factor_a_name} × {factor_b_name}"
        t_ab = _term_stats(inter_label, np.hstack([intercept, X_a, X_b]))
        rows.extend([t_a, t_b, t_ab])
        terms["A"] = t_a
        terms["B"] = t_b
        terms["AB"] = t_ab
    else:
        t_a = _term_stats(factor_a_name, intercept)
        rows.append(t_a)
        terms["A"] = t_a

    rows.append(
        {
            "Cases": "Residuals",
            "Sum of Squares": round(ss_err, 2),
            "df": int(df_err),
            "Mean Square": round(ms_err, 2),
            "F": None,
            "p": None,
            "p_raw": None,
            "η²p": None,
        }
    )

    anova_df = pd.DataFrame(rows).drop(columns=["p_raw"])
    info = {
        "valid": True,
        "is_two_way": is_two_way,
        "n_total": n_total,
        "df_err": df_err,
        "terms": terms,
    }
    return anova_df, info


def _fmt_p(p_val: Optional[float]) -> str:
    if p_val is None or math.isnan(p_val):
        return "N/A"
    if p_val < 0.001:
        return "< .001"
    return f"= {p_val:.3f}"


def generate_interpretation(
    anova_info: Dict[str, Any],
    desc: Dict[str, pd.DataFrame],
    plant_df: pd.DataFrame,
    factor_a_name: str,
    factor_b_name: Optional[str] = None,
) -> str:
    """Produce a plain-English, statistically sound interpretation for students."""
    total_photos = int(plant_df["Fields_of_View"].sum())
    total_plants = len(plant_df)
    lines: List[str] = [
        f"**Replication Structure:** Analyzed **{total_photos} micrographs** averaged into "
        f"**{total_plants} independent biological replicates (plants)** so multiple fields of view "
        f"from the same plant are not double-counted as independent replicates."
    ]

    if not anova_info.get("valid"):
        lines.append(f"**Statistical Note:** {anova_info.get('reason', 'Insufficient replication for ANOVA.')}")
        return "\n\n".join(lines)

    terms = anova_info["terms"]
    is_two_way = anova_info["is_two_way"]

    if is_two_way and factor_b_name and "AB" in terms:
        t_ab = terms["AB"]
        p_ab = t_ab["p_raw"]
        sig_ab = p_ab is not None and p_ab < 0.05
        if sig_ab:
            lines.append(
                f"**1. Interaction Effect (`{factor_a_name} × {factor_b_name}` — Significant):** "
                f"There is a statistically significant interaction between **{factor_a_name}** and **{factor_b_name}** "
                f"($F({t_ab['df']}, {anova_info['df_err']}) = {t_ab['F']:.2f}$, $p {_fmt_p(p_ab)}$, $\\eta^2_p = {t_ab['η²p']:.3f}$). "
                f"Because the effect of {factor_a_name} depends on the level of {factor_b_name} (non-parallel lines in the interaction plot), "
                f"interpret the individual treatment combinations below rather than main effects alone:"
            )
            cell_df = desc["cells"]
            for fb_val, sub in cell_df.groupby(factor_b_name, sort=False):
                sub_sorted = sub.sort_values("Mean", ascending=False)
                hi = sub_sorted.iloc[0]
                lo = sub_sorted.iloc[-1]
                pct = ((hi["Mean"] - lo["Mean"]) / lo["Mean"] * 100.0) if lo["Mean"] > 0 else 0.0
                lines.append(
                    f"- Within **{factor_b_name} = {fb_val}**: **{hi[factor_a_name]}** had the highest stomatal density "
                    f"(**{hi['Mean']:.1f} ± {hi['SE']:.1f}** stomata/mm²) vs. **{lo[factor_a_name]}** "
                    f"(**{lo['Mean']:.1f} ± {lo['SE']:.1f}** stomata/mm², a **+{pct:.1f}%** difference)."
                )
        else:
            lines.append(
                f"**1. Interaction Effect (`{factor_a_name} × {factor_b_name}` — Not Significant):** "
                f"The interaction is not statistically significant ($F({t_ab['df']}, {anova_info['df_err']}) = {t_ab['F']:.2f}$, "
                f"$p {_fmt_p(p_ab)}$, $\\eta^2_p = {t_ab['η²p']:.3f}$), indicating that **{factor_a_name}** and **{factor_b_name}** "
                f"act roughly additively across treatments."
            )

        for idx_num, (key, fname, mdf) in enumerate(
            [("A", factor_a_name, desc["marginal_a"]), ("B", factor_b_name, desc["marginal_b"])],
            start=2,
        ):
            t_m = terms[key]
            p_m = t_m["p_raw"]
            sig_m = p_m is not None and p_m < 0.05
            mdf_s = mdf.sort_values("Mean", ascending=False)
            hi, lo = mdf_s.iloc[0], mdf_s.iloc[-1]
            pct = ((hi["Mean"] - lo["Mean"]) / lo["Mean"] * 100.0) if lo["Mean"] > 0 else 0.0
            verdict = "Significant" if sig_m else "Not Significant"
            lines.append(
                f"**{idx_num}. Main Effect of {fname} ({verdict}):** "
                f"$F({t_m['df']}, {anova_info['df_err']}) = {t_m['F']:.2f}$, $p {_fmt_p(p_m)}$, $\\eta^2_p = {t_m['η²p']:.3f}$. "
                f"Marginal mean density ranged from **{lo['Mean']:.1f} ± {lo['SE']:.1f}** ({lo[fname]}) to "
                f"**{hi['Mean']:.1f} ± {hi['SE']:.1f}** stomata/mm² ({hi[fname]}, **{pct:+.1f}%**)."
            )
    else:
        t_a = terms["A"]
        p_a = t_a["p_raw"]
        sig_a = p_a is not None and p_a < 0.05
        mdf_s = desc["marginal_a"].sort_values("Mean", ascending=False)
        hi, lo = mdf_s.iloc[0], mdf_s.iloc[-1]
        pct = ((hi["Mean"] - lo["Mean"]) / lo["Mean"] * 100.0) if lo["Mean"] > 0 else 0.0
        verdict = "Significant Treatment Effect" if sig_a else "No Statistically Significant Difference"
        lines.append(
            f"**{verdict} ({factor_a_name}):** $F({t_a['df']}, {anova_info['df_err']}) = {t_a['F']:.2f}$, "
            f"$p {_fmt_p(p_a)}$, $\\eta^2_p = {t_a['η²p']:.3f}$. "
            f"Mean stomatal density was highest in **{hi[factor_a_name]}** (**{hi['Mean']:.1f} ± {hi['SE']:.1f}** stomata/mm²) "
            f"and lowest in **{lo[factor_a_name]}** (**{lo['Mean']:.1f} ± {lo['SE']:.1f}** stomata/mm², **{pct:+.1f}%**)."
        )

    return "\n\n".join(lines)


def build_factorial_plots(
    plant_df: pd.DataFrame,
    cell_df: pd.DataFrame,
    factor_a_name: str,
    factor_b_name: Optional[str] = None,
    error_bar: str = "SE",
) -> plt.Figure:
    """Render JASP-style interaction line plot and grouped bar + individual plant replicate plot."""
    is_two_way = bool(factor_b_name) and plant_df["Factor_B"].nunique() > 1
    palette = ["#1B5E20", "#D95F02", "#1F78B4", "#7570B3", "#E7298A", "#66A61E"]
    markers = ["o", "s", "^", "D", "v", "P"]

    if is_two_way and factor_b_name:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
        levels_a = list(dict.fromkeys(cell_df[factor_a_name].astype(str)))
        levels_b = list(dict.fromkeys(cell_df[factor_b_name].astype(str)))
        x_idx = np.arange(len(levels_a), dtype=float)

        # Panel 1: JASP Interaction Line Plot
        for j, fb in enumerate(levels_b):
            sub = cell_df[cell_df[factor_b_name] == fb].set_index(factor_a_name).reindex(levels_a)
            means = sub["Mean"].to_numpy(dtype=float)
            errs = sub["SD"].to_numpy(dtype=float) if error_bar == "SD" else sub["SE"].to_numpy(dtype=float)
            offset = (j - (len(levels_b) - 1) / 2.0) * 0.04
            ax1.errorbar(
                x_idx + offset,
                means,
                yerr=errs,
                label=str(fb),
                color=palette[j % len(palette)],
                marker=markers[j % len(markers)],
                markersize=7,
                linewidth=2.0,
                capsize=4,
            )
        ax1.set_xticks(x_idx)
        ax1.set_xticklabels(levels_a)
        ax1.set_xlabel(factor_a_name)
        ax1.set_ylabel(f"Stomatal Density (stomata/mm² ± {error_bar})")
        ax1.set_title(f"Interaction Plot ({factor_a_name} × {factor_b_name})")
        ax1.legend(title=factor_b_name, frameon=False)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        # Panel 2: Grouped Bars + Individual Plant Replicate Points
        width = 0.72 / max(1, len(levels_b))
        rng = np.random.default_rng(42)
        for j, fb in enumerate(levels_b):
            sub = cell_df[cell_df[factor_b_name] == fb].set_index(factor_a_name).reindex(levels_a)
            means = sub["Mean"].to_numpy(dtype=float)
            errs = sub["SD"].to_numpy(dtype=float) if error_bar == "SD" else sub["SE"].to_numpy(dtype=float)
            pos = x_idx + (j - (len(levels_b) - 1) / 2.0) * width
            color = palette[j % len(palette)]
            ax2.bar(
                pos,
                means,
                width=width * 0.9,
                yerr=errs,
                capsize=4,
                color=color,
                alpha=0.78,
                label=str(fb),
            )
            for i, fa in enumerate(levels_a):
                pts = plant_df[(plant_df["Factor_A"] == fa) & (plant_df["Factor_B"] == fb)]["Density"].to_numpy()
                if len(pts) > 0:
                    jitter = rng.uniform(-width * 0.22, width * 0.22, size=len(pts))
                    ax2.scatter(
                        np.full(len(pts), pos[i]) + jitter,
                        pts,
                        color="#111111",
                        s=24,
                        alpha=0.75,
                        zorder=4,
                    )

        ax2.set_xticks(x_idx)
        ax2.set_xticklabels(levels_a)
        ax2.set_xlabel(factor_a_name)
        ax2.set_ylabel(f"Stomatal Density (stomata/mm² ± {error_bar})")
        ax2.set_title("Treatment Means & Individual Plant Replicates")
        ax2.legend(title=factor_b_name, frameon=False)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        fig.tight_layout()
        return fig

    # 1-Way Plot: Bars + Individual Plant Replicate Dots
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    levels_a = list(dict.fromkeys(cell_df[factor_a_name].astype(str)))
    x_idx = np.arange(len(levels_a), dtype=float)
    means = cell_df["Mean"].to_numpy(dtype=float)
    errs = cell_df["SD"].to_numpy(dtype=float) if error_bar == "SD" else cell_df["SE"].to_numpy(dtype=float)
    bars = ax.bar(x_idx, means, width=0.55, yerr=errs, capsize=5, color="#2E7D32", alpha=0.82)
    for idx_b, bar in enumerate(bars):
        bar.set_color(palette[idx_b % len(palette)])

    rng = np.random.default_rng(42)
    for i, fa in enumerate(levels_a):
        pts = plant_df[plant_df["Factor_A"] == fa]["Density"].to_numpy()
        if len(pts) > 0:
            jitter = rng.uniform(-0.12, 0.12, size=len(pts))
            ax.scatter(np.full(len(pts), x_idx[i]) + jitter, pts, color="#111111", s=26, alpha=0.8, zorder=4)

    ax.set_xticks(x_idx)
    ax.set_xticklabels(levels_a)
    ax.set_xlabel(factor_a_name)
    ax.set_ylabel(f"Stomatal Density (stomata/mm² ± {error_bar})")
    ax.set_title(f"Stomatal Density by {factor_a_name} (Dots = Individual Plants)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def export_factorial_excel(
    output_path: Path,
    anova_df: pd.DataFrame,
    desc: Dict[str, pd.DataFrame],
    plant_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    interpretation_md: str,
    image_area_mm2: float,
    fig: Optional[plt.Figure] = None,
) -> Path:
    """Export JASP-style ANOVA, Descriptives, Plant Data, Interpretation, and Chart to .xlsx."""
    wb = openpyxl.Workbook()
    ws_summary = wb.active
    ws_summary.title = "ANOVA_and_Descriptives"

    header_fill = PatternFill(start_color="1B5E20", end_color="1B5E20", fill_type="solid")
    sub_fill = PatternFill(start_color="E8F5E9", end_color="E8F5E9", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True)
    title_font = Font(size=13, bold=True, color="1B5E20")
    section_font = Font(size=11, bold=True, color="1B5E20")
    thin = Side(border_style="thin", color="CCCCCC")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    ws_summary["A1"] = "Stomata Studio — Factorial Statistical Report"
    ws_summary["A1"].font = title_font
    ws_summary["A2"] = f"Calibrated Microscope Field Area (mm²): {image_area_mm2:.4f}"

    row_cursor = 4

    def _write_df_block(ws, title: str, df_block: pd.DataFrame, start_row: int) -> int:
        if df_block.empty:
            return start_row
        ws.cell(row=start_row, column=1, value=title).font = section_font
        r = start_row + 1
        for c_idx, col_name in enumerate(df_block.columns, start=1):
            cell = ws.cell(row=r, column=c_idx, value=str(col_name))
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center")
            cell.border = border
        r += 1
        for row_vals in df_block.itertuples(index=False):
            for c_idx, val in enumerate(row_vals, start=1):
                clean_val = None if (val is None or (isinstance(val, float) and math.isnan(val))) else val
                cell = ws.cell(row=r, column=c_idx, value=clean_val)
                cell.border = border
                if isinstance(clean_val, (int, float)):
                    cell.alignment = Alignment(horizontal="right")
            r += 1
        return r + 1

    if not anova_df.empty:
        row_cursor = _write_df_block(ws_summary, "ANOVA — Stomatal Density (Type III Sum of Squares)", anova_df, row_cursor)

    row_cursor = _write_df_block(ws_summary, "Descriptives — Treatment Combinations", desc["cells"], row_cursor)
    row_cursor = _write_df_block(ws_summary, "Marginal Descriptives — Factor A", desc["marginal_a"], row_cursor)
    if not desc["marginal_b"].empty:
        row_cursor = _write_df_block(ws_summary, "Marginal Descriptives — Factor B", desc["marginal_b"], row_cursor)

    ws_summary.cell(row=row_cursor, column=1, value="Automated Statistical & Biological Interpretation").font = section_font
    row_cursor += 1
    clean_interp = interpretation_md.replace("**", "").replace("$", "")
    for line in [ln.strip() for ln in clean_interp.split("\n\n") if ln.strip()]:
        ws_summary.cell(row=row_cursor, column=1, value=line)
        row_cursor += 1

    if fig is not None:
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
        buf.seek(0)
        xl_img = XLImage(buf)
        ws_summary.add_image(xl_img, f"A{row_cursor + 1}")

    for sheet_name, df_sheet in [("Plant_Level_Data", plant_df), ("Image_Counts_Raw", raw_df)]:
        ws_s = wb.create_sheet(title=sheet_name)
        for c_idx, col_name in enumerate(df_sheet.columns, start=1):
            cell = ws_s.cell(row=1, column=c_idx, value=str(col_name))
            cell.fill = header_fill
            cell.font = header_font
        for r_idx, row_vals in enumerate(df_sheet.itertuples(index=False), start=2):
            for c_idx, val in enumerate(row_vals, start=1):
                ws_s.cell(row=r_idx, column=c_idx, value=val)

    for ws in wb.worksheets:
        for col in ws.columns:
            col_letter = get_column_letter(col[0].column)
            max_len = max((len(str(c.value or "")) for c in col[:40]), default=10)
            ws.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 34)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output_path)
    return output_path


def diagnose_training_fit(results_csv_path: Path) -> Dict[str, Any]:
    """Read Ultralytics results.csv and generate a student-friendly model fit diagnosis."""
    df = pd.read_csv(results_csv_path)
    df.columns = [c.strip() for c in df.columns]
    if df.empty:
        return {"status": "Empty training log", "notes": []}

    last = df.iloc[-1]
    best_idx = int(df["metrics/mAP50(B)"].idxmax()) if "metrics/mAP50(B)" in df.columns else len(df) - 1
    best_row = df.iloc[best_idx]

    prec = float(best_row.get("metrics/precision(B)", 0.0))
    rec = float(best_row.get("metrics/recall(B)", 0.0))
    map50 = float(best_row.get("metrics/mAP50(B)", 0.0))
    map50_95 = float(best_row.get("metrics/mAP50-95(B)", 0.0))

    notes: List[str] = []

    # 1. Overall Detection Readiness
    if map50 >= 0.90:
        notes.append(
            f"✅ **Strong Stomata Detection (`mAP@50 = {map50:.3f}` at epoch {best_idx + 1}):** "
            f"The model reliably locates stomata and is ready for stomatal density counting."
        )
    elif map50 >= 0.75:
        notes.append(
            f"⚠️ **Moderate Detection Accuracy (`mAP@50 = {map50:.3f}`):** "
            f"Usable, but adding 30–50 more diverse labeled micrographs or training 30 more epochs should improve accuracy."
        )
    else:
        notes.append(
            f"❌ **Low Detection Accuracy (`mAP@50 = {map50:.3f}`):** "
            f"Do not use for automated counting yet. Check that your labels in `raw_labels/` are in YOLO format (`0 x y w h`) and every visible stoma in each training image was boxed."
        )

    # 2. Overfitting vs Underfitting Check
    if "train/box_loss" in df.columns and "val/box_loss" in df.columns and len(df) >= 6:
        mid = len(df) // 2
        train_drop = float(df["train/box_loss"].iloc[mid] - last["train/box_loss"])
        val_rise = float(last["val/box_loss"] - df["val/box_loss"].iloc[mid])
        if train_drop > 0.05 and val_rise > 0.08:
            notes.append(
                "⚠️ **Signs of Overfitting:** Training box loss kept falling while validation box loss climbed in the second half of training. "
                "Ultralytics automatically saved `best.pt` from the peak validation epoch, so `best.pt` is still safe to use—add more varied leaf peels if retraining."
            )
        else:
            notes.append(
                "✅ **Healthy Convergence:** Training and validation box losses tracked together without severe overfitting."
            )

    # 3. Precision vs Recall Balance
    if prec - rec > 0.12:
        notes.append(
            f"🔍 **Conservative Detector (`Precision = {prec:.3f}` > `Recall = {rec:.3f}`):** "
            f"Rarely flags debris, but misses faint or blurry stomata. Try lowering the **Confidence Threshold** slider to `0.40–0.45` in Batch Counter."
        )
    elif rec - prec > 0.12:
        notes.append(
            f"🔍 **Sensitive Detector (`Recall = {rec:.3f}` > `Precision = {prec:.3f}`):** "
            f"Finds almost every stoma, but occasionally flags epidermal cell corners or trichomes. Raise the **Confidence Threshold** slider to `0.60–0.70`."
        )
    else:
        notes.append(
            f"✅ **Balanced Precision & Recall (`Precision = {prec:.3f}`, `Recall = {rec:.3f}`):** "
            f"Well-balanced false-positive and false-negative rates around the default `0.55` threshold."
        )

    # 4. Box Tightness
    if map50 >= 0.85 and map50_95 < 0.50:
        notes.append(
            f"📐 **Loose Bounding Boxes (`mAP@50-95 = {map50_95:.3f}`):** "
            f"Counts are accurate, but predicted boxes are slightly wider/looser than ground truth. Draw tighter boxes around guard cells in LabelImg if box size matters."
        )

    return {
        "best_epoch": best_idx + 1,
        "precision": prec,
        "recall": rec,
        "map50": map50,
        "map50_95": map50_95,
        "notes": notes,
    }
