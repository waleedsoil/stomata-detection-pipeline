import pytest

from stomata import names


def parse(make, files, **kwargs):
    items = names.discover_and_parse_images(make({f: 1 for f in files}), **kwargs)
    return {i.path.name: (i.plant_id, i.replicate) for i in items}


def test_many_replicates_stay_one_plant(make):
    got = parse(make, [f"071-{i}.tif" for i in range(1, 9)] + ["072-1.tif"])
    assert {got[f"071-{i}.tif"] for i in range(1, 9)} == {("71", str(i)) for i in range(1, 9)}
    assert got["072-1.tif"] == ("72", "1")


def test_plant_keyword_keeps_replicate_number(make):
    got = parse(make, ["Plant01_1.jpg", "Plant01_2.jpg", "P002_1.tif"])
    assert got == {"Plant01_1.jpg": ("1", "1"), "Plant01_2.jpg": ("1", "2"), "P002_1.tif": ("2", "1")}


@pytest.mark.parametrize("files, plants", [
    ([f"20261203_{n}.jpg" for n in (325, 326, 327, 328)], {"325", "326", "327", "328"}),
    ([f"20261203_071-{n}.jpg" for n in (1, 2, 3, 4)], {"71"}),
    ([f"exp3_071-{n}.jpg" for n in (1, 2, 3, 4)], {"71"}),
    (["image244-1.tif", "image244-2.tif", "image245-1.tif"], {"244", "245"}),
])
def test_session_numbers_are_not_plants(make, files, plants):
    assert {plant for plant, _ in parse(make, files).values()} == plants


def test_id_regex_without_brackets_uses_whole_match(make):
    assert parse(make, ["x071-2.tif"], id_regex=r"\d+")["x071-2.tif"] == ("71", "2")


def test_bad_id_regex_is_reported(make):
    with pytest.raises(ValueError, match="not a valid pattern"):
        parse(make, ["071-1.tif"], id_regex="(")


def test_runs_sort_by_number(make):
    items = names.discover_and_parse_images(make({"10th run/1-1.tif": 1, "2nd run/1-1.tif": 1}))
    assert [i.run_name for i in items] == ["2nd run", "10th run"]
