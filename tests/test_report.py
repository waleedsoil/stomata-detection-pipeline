import openpyxl
import pytest

from stomata import cli, count, report


@pytest.fixture
def fake(monkeypatch, model, tmp_path):
    monkeypatch.setattr(count, "load_model", lambda path: model)
    monkeypatch.chdir(tmp_path)


def run(photos, out, *extra):
    return cli.main(["count", str(photos), "--area", "0.5", "-o", str(out), "--no-open", *extra])


def rows(out, name=report.TIDY_CSV_NAME):
    return (out / name).read_text(encoding="utf-8-sig").splitlines()


def test_failed_and_unsupported_files_are_listed(fake, make, tmp_path, capsys):
    photos = make({"A/1-1.tif": 10, "A/1-2.tif": "bad", "A/2-1.heic": 3})
    assert run(photos, tmp_path / "out") == 1
    images = report.read_images(tmp_path / "out").set_index("file")
    assert "cannot read image" in images.at["A/1-2.tif", "error"]
    assert "unsupported format .heic" in images.at["A/2-1.heic", "error"]
    assert "NOT COUNTED A/1-2.tif" in capsys.readouterr().err
    assert rows(tmp_path / "out")[1].endswith(",10,10.0,20.0")


def test_corrections_rebuild_the_reports(fake, make, tmp_path):
    out = tmp_path / "out"
    photos = make({"A/1-1.tif": 10, "A/1-2.tif": 20})
    assert run(photos, out) == 0
    assert report.read_images(out)["flag"].tolist() == ["replicates differ"] * 2

    book = openpyxl.load_workbook(out / report.IMAGES_NAME)
    sheet = book["Images"]
    header = [c.value for c in sheet[1]]
    sheet.cell(2, header.index("corrected_count") + 1, 20)
    sheet.cell(2, header.index("plant") + 1, "071")
    sheet.cell(3, header.index("plant") + 1, 71)
    book.save(out / report.IMAGES_NAME)

    assert cli.main(["report", str(out), "--no-open"]) == 0
    assert rows(out)[1].split(",")[1:] == ["71", "Default_Run", "20", "20", "20.0", "40.0"]
    assert "corrected, model found 10" in (out / report.PAGE_NAME).read_text(encoding="utf-8")


def test_count_never_overwrites_corrections(fake, make, tmp_path):
    photos = make({"A/1-1.tif": 10})
    assert run(photos, tmp_path / "out") == 0
    assert run(photos, tmp_path / "out") == 2


def test_results_inside_photo_folder_are_not_recounted(fake, make):
    photos = make({"1-1.tif": 10})
    assert run(photos, photos / "results") == 0
    assert len(report.read_images(photos / "results")) == 1


def summary_text(out):
    sheet = openpyxl.load_workbook(out / report.EXCEL_NAME)["Summary"]
    return "\n".join(str(c.value) for row in sheet.iter_rows() for c in row if c.value is not None)


@pytest.mark.parametrize("groups, extra, expected, absent", [
    (("A", "B"), (), "TTEST(", "FDIST("),
    (("A", "B"), ("--paired",), "TDIST(", "TTEST("),
    (("A", "B", "C"), (), "FDIST(", "TTEST("),
])
def test_statistics_match_the_design(fake, make, tmp_path, groups, extra, expected, absent):
    photos = make({f"{g}/{plant}-1.tif": 10 + plant for g in groups for plant in (1, 2, 3)})
    assert run(photos, tmp_path / "out", *extra) == 0
    text = summary_text(tmp_path / "out")
    assert expected in text and absent not in text
    assert "95% CI" in text


def test_page_lists_runs_in_order(fake, make, tmp_path):
    photos = make({"10th run/1-1.tif": 5, "2nd run/1-1.tif": 6, "2nd run/2-1.tif": 7, "10th run/2-1.tif": 8})
    assert run(photos, tmp_path / "out") == 0
    page = (tmp_path / "out" / report.PAGE_NAME).read_text(encoding="utf-8")
    assert page.index("Exp / 2nd run") < page.index("Exp / 10th run")


@pytest.mark.parametrize("files, code, message", [
    ({"a.heic": 1}, 1, "unsupported format .heic"),
    ({"a.jpg": "bad"}, 1, "cannot read image"),
    ({"notes.txt": 1}, 2, "No photos found"),
])
def test_nothing_to_count_says_why(fake, make, tmp_path, capsys, files, code, message):
    assert run(make(files), tmp_path / "out") == code
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("value", ["20.5", "-1", "many"])
def test_correction_must_be_a_whole_number(fake, make, tmp_path, value):
    out = tmp_path / "out"
    assert run(make({"1-1.tif": 10}), out) == 0
    book = openpyxl.load_workbook(out / report.IMAGES_NAME)
    sheet = book["Images"]
    sheet.cell(2, [c.value for c in sheet[1]].index("corrected_count") + 1, value)
    book.save(out / report.IMAGES_NAME)
    assert cli.main(["report", str(out), "--no-open"]) == 2
