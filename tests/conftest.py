from pathlib import Path

import pytest


class _Boxes(list):
    cls = property(lambda self: _Tensor([0] * len(self)))
    xywhn = property(lambda self: _Tensor([[0.5, 0.5, 0.1, 0.1]] * len(self)))


class _Tensor:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


class _Result:
    def __init__(self, n):
        self.boxes = _Boxes(range(n))

    def save(self, filename):
        Path(filename).write_bytes(b"jpg")


class FakeModel:
    """Each test photo holds its own stomata count as text; "bad" raises like a corrupt file."""

    def predict(self, source, **_):
        text = Path(source).read_text()
        if text == "bad":
            raise OSError("cannot read image")
        return [_Result(int(text))]


@pytest.fixture
def model():
    return FakeModel()


@pytest.fixture
def make(tmp_path):
    def _make(files: dict, root: str = "Exp") -> Path:
        base = tmp_path / root
        for name, content in files.items():
            path = base / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(str(content))
        return base

    return _make
