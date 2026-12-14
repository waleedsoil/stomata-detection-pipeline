import pytest

from stomata import labels
from stomata.validate import validate


@pytest.fixture
def labelled(make):
    photos = make({f"{i}.jpg": 2 for i in range(10)}, "photos")
    boxes = make({f"{i}.txt": "0 .5 .5 .1 .1\n" for i in range(10)}, "labels")
    return photos, boxes


def names_in(folder):
    return {p.name for p in folder.iterdir()}


def test_resplit_never_overlaps(labelled, tmp_path):
    out = tmp_path / "set"
    for seed in (1, 2, 3):
        labels.split_dataset(*labelled, out, seed=seed)
    train, val = names_in(out / "images/train"), names_in(out / "images/val")
    assert not train & val and len(train | val) == 10


def test_split_will_not_delete_files_it_did_not_write(labelled, tmp_path):
    mine = tmp_path / "set/images/train/keep.jpg"
    mine.parent.mkdir(parents=True)
    mine.write_text("x")
    with pytest.raises(ValueError, match="did not write"):
        labels.split_dataset(*labelled, tmp_path / "set")
    assert mine.exists()


def test_split_refuses_sources_inside_output(labelled, tmp_path):
    out = tmp_path / "set"
    labels.split_dataset(*labelled, out)
    with pytest.raises(ValueError, match="inside the output"):
        labels.split_dataset(out / "images/train", out / "labels/train", out)
    assert names_in(out / "images/train")


def test_draft_skips_empty_and_keeps_existing(make, model, tmp_path):
    photos = make({"a.jpg": 0, "b.jpg": 2, "c.jpg": 2}, "photos")
    boxes = make({"c.txt": "mine"}, "labels")
    assert labels.draft_labels(photos, boxes, model) == {"drafted": 1, "kept": 1, "nothing_found": 1}
    assert not (boxes / "a.txt").exists()
    assert len((boxes / "b.txt").read_text().splitlines()) == 2
    assert (boxes / "c.txt").read_text() == "mine"


def test_overlays_cannot_overwrite_photos(labelled):
    with pytest.raises(ValueError, match="overwritten"):
        labels.verify_labels(*labelled, output_dir=labelled[0])


def test_validate_reports_count_error(make, model):
    photos = make({"a.jpg": 3, "b.jpg": 2}, "photos")
    boxes = make({"a.txt": "0 .5 .5 .1 .1\n" * 2, "b.txt": "0 .5 .5 .1 .1\n" * 2}, "labels")
    _, summary = validate(photos, boxes, model, 0.55)
    assert summary["mean_absolute_error_per_photo"] == 0.5
    assert summary["bias_per_photo"] == 0.5
    assert summary["mean_percent_error"] == 25.0
    assert summary["photos_within_1"] == "2 of 2"
