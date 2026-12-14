"""Excel workbook, CSV tables and the results page."""

from __future__ import annotations

import html
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple
from urllib.parse import quote

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.comments import Comment
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from . import count, names

IMAGES_NAME = "images.xlsx"
EXCEL_NAME = "stomata_density_report.xlsx"
TIDY_CSV_NAME = "density_by_run_tidy.csv"
WIDE_CSV_NAME = "master_density_log_WIDE.csv"
INFO_NAME = "run_info.json"
PAGE_NAME = "index.html"
P_FORMAT = '[<0.0001]"< 0.0001";0.0000'

_RUN_PALETTE = (
    ("2F5597", "4472C4"),
    ("548235", "70AD47"),
    ("7F6000", "BF9000"),
    ("833C00", "C55A11"),
    ("5B2A86", "7C4DA3"),
)
_COMPARE_FILL = ("595959", "808080")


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
    area_mm2: float,
    paired: bool,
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
    area.value = area_mm2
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
    if paired and len(runs) == 2:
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
        _hdr_cell(ws.cell(SUB_ROW, delta_col, f"Difference\n({runs[1]} - {runs[0]})"), ctx, hfill)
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
        exp_runs={e: {r for k in keys if k[0] == e for r in groups[k]} for e in exp_ranges},
    )


def _build_summary_sheet(ws, ctx: SimpleNamespace, layout: SimpleNamespace, paired: bool) -> None:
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
            ("Standard error", "SE", "0.00"),
            ("95% CI (plus or minus)", "CI", "0.00"),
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
                elif fn == "SE":
                    formula = f'=IFERROR(STDEV({rng})/SQRT(COUNT({rng})),"")'
                elif fn == "CI":
                    formula = f'=IFERROR(TINV(0.05,COUNT({rng})-1)*STDEV({rng})/SQRT(COUNT({rng})),"")'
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

    def put(row: int, column: int, value, fmt: str = "General") -> None:
        cell = ws.cell(row, column, value)
        cell.font, cell.number_format, cell.border = ctx.f_calc, fmt, ctx.border
        cell.alignment = ctx.cen

    def comparison_block(top: int, title: str, present: List[str], r0: int, r1: int) -> int:
        ws.cell(top, 1, title).font = ctx.f_title
        row = top + 1
        ranges = [dens_range(run, r0, r1) for run in present]
        if paired and layout.delta_col is None:
            ws.cell(row, 1, "No paired test: it needs exactly two runs in the whole report.").font = ctx.f_note
            return row + 1
        if len(present) == 2:
            if paired:
                d = f"Density!{layout.delta_col}{r0}:{layout.delta_col}{r1}"
                lines = [
                    ("Plants with both runs", f"=COUNT({d})", "0"),
                    ("Mean difference (/mm2)", f'=IFERROR(AVERAGE({d}),"")', "0.00"),
                    (f"Higher in {present[1]}", f'=COUNTIF({d},">0")', "0"),
                    (f"Higher in {present[0]}", f'=COUNTIF({d},"<0")', "0"),
                    ("Paired t-test p-value",
                     f'=IFERROR(TDIST(ABS(AVERAGE({d})/(STDEV({d})/SQRT(COUNT({d})))),COUNT({d})-1,2),"")',
                     P_FORMAT),
                ]
                note = "Paired t-test: the same plants measured in both runs."
            else:
                a, b = ranges
                lines = [
                    (f"Difference of means ({present[1]} - {present[0]})",
                     f'=IFERROR(AVERAGE({b})-AVERAGE({a}),"")', "0.00"),
                    ("Welch t-test p-value", f'=IFERROR(TTEST({a},{b},2,3),"")', P_FORMAT),
                ]
                note = "Welch t-test: treats the groups as different plants. Same plants twice? Rebuild with --paired."
            for name, formula, fmt in lines:
                lbl = ws.cell(row, 1, name)
                lbl.font, lbl.border = ctx.f_lbl, ctx.border
                put(row, 2, formula, fmt)
                row += 1
        else:
            for column, head in enumerate(("Source", "SS", "df", "MS", "F", "p-value"), start=1):
                _hdr_cell(ws.cell(row, column, head), ctx, "4472C4")
            every = ",".join(ranges)
            between = "+".join(f"COUNT({r})*(AVERAGE({r})-AVERAGE({every}))^2" for r in ranges)
            within = "+".join(f"DEVSQ({r})" for r in ranges)
            k = len(ranges)
            b_row, w_row = row + 1, row + 2
            for line, name, ss, df in (
                (b_row, "Between groups", between, f"={k - 1}"),
                (w_row, "Within groups", within, f"=COUNT({every})-{k}"),
            ):
                lbl = ws.cell(line, 1, name)
                lbl.font, lbl.border = ctx.f_lbl, ctx.border
                put(line, 2, f'=IFERROR({ss},"")', "0.00")
                put(line, 3, df, "0")
                put(line, 4, f'=IFERROR(B{line}/C{line},"")', "0.00")
            put(b_row, 5, f'=IFERROR(D{b_row}/D{w_row},"")', "0.000")
            put(b_row, 6, f'=IFERROR(FDIST(E{b_row},C{b_row},C{w_row}),"")', P_FORMAT)
            row = w_row + 1
            note = "One-way ANOVA: asks whether any group mean differs, not which one."
        ws.cell(row, 1, note).font = ctx.f_note
        return row + 1

    r0, r1 = layout.first, layout.last
    next_row = stat_block(4, "All data", r0, r1)
    multi_exp = len(layout.exp_ranges) > 1
    if multi_exp:
        for exp, (er0, er1) in layout.exp_ranges.items():
            next_row = stat_block(next_row + 1, exp, er0, er1)
    for exp, (er0, er1) in layout.exp_ranges.items():
        present = [run for run in runs if run in layout.exp_runs[exp]]
        if len(present) >= 2:
            title = f"Comparison: {exp}" if multi_exp else "Comparison between groups"
            next_row = comparison_block(next_row + 1, title, present, er0, er1)

    ws.column_dimensions["A"].width = 44
    for j in range(max(len(runs), 5)):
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
    ws.add_chart(chart, f"{gc(max(len(runs) + 3, 8))}4")


def write_images(images: pd.DataFrame, out: Path) -> Path:
    """The editable sheet. Only `count` writes it, so corrections are never overwritten."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Images"
    ws.append(list(images.columns))
    for record in images.to_dict("records"):
        ws.append([record[c] for c in images.columns])
    for cell in ws[1]:
        cell.font = Font(bold=True)
    yellow = PatternFill("solid", fgColor="FFF2CC")
    for index, column in enumerate(images.columns, start=1):
        letter = get_column_letter(index)
        ws.column_dimensions[letter].width = 34 if column in ("file", "error", "annotated") else 16
        if column in ("plant", "replicate", "corrected_count"):
            for cell in ws[letter][1:]:
                cell.fill = yellow
        if column == "annotated":
            for cell in ws[letter][1:]:
                if cell.value:
                    cell.hyperlink, cell.style = quote(cell.value), "Hyperlink"
    ws.freeze_panes = "B2"
    path = out / IMAGES_NAME
    wb.save(path)
    return path


def read_images(out: Path) -> pd.DataFrame:
    path = out / IMAGES_NAME
    if not path.is_file():
        raise FileNotFoundError(f"No {IMAGES_NAME} in {out}. Run `stomata count` first.")
    images = pd.read_excel(path, sheet_name="Images", dtype=str, keep_default_na=False)
    missing = [c for c in count.IMAGE_COLUMNS if c not in images.columns]
    if missing:
        raise ValueError(f"{IMAGES_NAME} is missing the column(s): {', '.join(missing)}")
    for column in ("experiment", "run", "plant", "replicate"):
        images[column] = images[column].str.strip()
    digits = images["plant"].str.isdigit()
    images.loc[digits, "plant"] = images.loc[digits, "plant"].map(lambda v: str(int(v)))
    return images


def write_excel(images: pd.DataFrame, out: Path, info: dict) -> Path:
    counts = count.used_counts(images)
    groups: Dict[Tuple[str, str], Dict[str, List[int]]] = {}
    for i in images.index[counts.notna()]:
        key = (images.at[i, "experiment"], images.at[i, "plant"])
        groups.setdefault(key, {}).setdefault(images.at[i, "run"], []).append(int(counts[i]))
    keys = sorted(groups, key=lambda k: [names.natural_sort_key(v) for v in k])
    runs = sorted({run for runmap in groups.values() for run in runmap}, key=names.natural_sort_key)
    run_reps = {r: max(len(m[r]) for m in groups.values() if r in m) for r in runs}

    arial = "Arial"
    thin = Side(style="thin", color="BFBFBF")
    ctx = SimpleNamespace(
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
    layout = _build_density_sheet(
        wb.active, ctx, keys, groups, runs, run_reps, info["area_mm2"], info["paired"]
    )
    _build_summary_sheet(wb.create_sheet("Summary"), ctx, layout, info["paired"])

    sheet = wb.create_sheet("Run info")
    extra = {
        "photos": len(images),
        "photos_counted": int(counts.notna().sum()),
        "photos_not_counted": int(counts.isna().sum()),
        "counts_corrected_by_hand": int((images["corrected_count"].astype(str).str.strip() != "").sum()),
    }
    for key, value in {**info, **extra}.items():
        sheet.append([key, value])
    sheet.column_dimensions["A"].width = 28
    sheet.column_dimensions["B"].width = 70

    path = out / EXCEL_NAME
    wb.save(path)
    return path


_PAGE_STYLE = """
:root{color-scheme:light dark}
body{font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:auto;padding:24px}
table{border-collapse:collapse}td,th{border:1px solid #8886;padding:4px 12px;text-align:right}
td:first-child,th:first-child{text-align:left}
.bar{height:12px;background:#2e7d32;border-radius:3px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:16px}
figure{margin:0;border:1px solid #8886;border-radius:6px;padding:8px}img{width:100%;height:auto}
.flag{color:#c62828;font-weight:600}
"""


def write_page(images: pd.DataFrame, tidy: pd.DataFrame, out: Path, info: dict) -> Path:
    """A single offline page: group means first, then every photo with its boxes."""
    e = html.escape
    counts = count.used_counts(images)
    stats = tidy.groupby(["Experiment", "Run_Name"], sort=False)["Density"].agg(["count", "mean", "std", "sem"])
    top = stats["mean"].max() or 1
    order = sorted(stats.index, key=lambda key: [names.natural_sort_key(v) for v in key])
    stats = stats.loc[order]
    number = lambda v: "" if pd.isna(v) else f"{v:.2f}"

    table = "".join(
        f"<tr><td>{e(exp)} / {e(run)}</td><td>{int(r['count'])}</td><td>{number(r['mean'])}</td>"
        f"<td>{number(r['std'])}</td><td>{number(r['sem'])}</td>"
        f"<td style='width:240px'><div class='bar' style='width:{100 * r['mean'] / top:.0f}%'></div></td></tr>"
        for (exp, run), r in stats.iterrows()
    )

    def card(i) -> str:
        row = images.loc[i]
        value = "not counted" if pd.isna(counts[i]) else f"{int(counts[i])} stomata"
        if str(row["corrected_count"]).strip():
            value += f" (corrected, model found {row['count']})"
        note = " · ".join(v for v in (row["flag"], row["error"]) if v)
        picture = (
            f"<a href='{quote(row['annotated'])}'><img loading='lazy' src='{quote(row['annotated'])}' alt=''></a>"
            if row["annotated"] else ""
        )
        return (
            f"<figure>{picture}<figcaption><b>{e(value)}</b><br>{e(row['file'])}<br>"
            f"{e(row['run'])} · plant {e(row['plant'])} · replicate {e(row['replicate'])}"
            f"<br><span class='flag'>{e(note)}</span></figcaption></figure>"
        )

    flagged = [i for i in images.index if images.at[i, "flag"]]
    clean = [i for i in images.index if not images.at[i, "flag"]]
    sections = ""
    if flagged:
        sections += f"<h2>Check these ({len(flagged)})</h2><div class='grid'>{''.join(map(card, flagged))}</div>"
    if clean:
        sections += f"<h2>Other photos ({len(clean)})</h2><div class='grid'>{''.join(map(card, clean))}</div>"

    page = (
        "<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
        f"<title>Stomata results</title><style>{_PAGE_STYLE}</style><h1>Stomata results</h1>"
        f"<p>{e(info['date'].replace('T', ' '))} · field area {info['area_mm2']} mm² · confidence {info['confidence']} · "
        f"version {e(info['tool_version'])}</p>"
        "<table><tr><th>Group</th><th>Plants</th><th>Mean density /mm²</th><th>SD</th><th>SE</th><th></th></tr>"
        f"{table}</table><p>Statistical tests are in <a href='{EXCEL_NAME}'>{EXCEL_NAME}</a>. "
        f"To fix a plant number or a count, edit <a href='{IMAGES_NAME}'>{IMAGES_NAME}</a>, save it, "
        "and run <code>stomata report</code> on this folder.</p>"
        f"{sections}"
    )
    path = out / PAGE_NAME
    path.write_text(page, encoding="utf-8")
    return path


def write_reports(images: pd.DataFrame, out: Path, info: dict) -> Path:
    """Build every report from the image table. Returns the results page."""
    images = count.add_flags(images)
    tidy = count.plant_table(images, info["area_mm2"])
    # utf-8-sig so that Excel shows non-English folder names correctly
    tidy.to_csv(out / TIDY_CSV_NAME, index=False, encoding="utf-8-sig")
    count.wide_table(tidy).to_csv(out / WIDE_CSV_NAME, index=False, encoding="utf-8-sig")
    write_excel(images, out, info)
    (out / INFO_NAME).write_text(json.dumps(info, indent=2), encoding="utf-8")
    return write_page(images, tidy, out, info)
