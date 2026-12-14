"""One end-to-end run with the real model on the sample photos."""

import os
from pathlib import Path

import pytest

from stomata import cli, report

SAMPLES = Path(__file__).resolve().parents[1] / "sample_data" / "Demo_Experiment"


def test_sample_counts(tmp_path):
    out = tmp_path / "out"
    assert cli.main(["count", str(SAMPLES), "--area", "0.48", "-o", str(out), "--no-open"]) == 0
    images = report.read_images(out)
    assert images["count"].tolist() == ["22", "21", "20", "20"]
    assert images["plant"].tolist() == ["1", "1", "2", "2"]
    assert all((out / path).is_file() for path in images["annotated"])


def test_windows_drag_adds_quotes(monkeypatch, tmp_path):
    monkeypatch.setattr("sys.platform", "win32")
    assert cli._dragged_path(f'"{tmp_path}"') == tmp_path


@pytest.mark.skipif(os.name == "nt", reason="backslash escapes are a Unix terminal habit")
def test_guided_mode_asks_for_folder_and_area(monkeypatch, tmp_path):
    folder = tmp_path / "my photos"
    folder.mkdir()
    dragged = str(folder).replace(" ", "\\ ") + " "
    answers = iter(["nonsense", dragged, "zero", "0,48", "y"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    monkeypatch.setattr("sys.platform", "linux")
    argv = cli.guided_arguments()
    assert argv[:4] == ["count", str(folder), "--area", "0.48"]
    assert argv[-1] == "--paired"
