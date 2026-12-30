"""Tests for file utilities."""

import shutil
import urllib.request
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from sahi.utils.file import (
    download_from_url,
    get_base_filename,
    get_file_extension,
    import_model_class,
    increment_path,
    is_colab,
    list_files,
    list_files_recursively,
    load_json,
    load_pickle,
    load_yaml,
    save_json,
    save_pickle,
    save_yaml,
    unzip,
)


def test_list_files(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    assert len(list_files("tests/data/coco_utils/", contains=["json"], verbose=False)) == 11

    # copy into an isolated folder, other tests create *coco.json files under tests/data
    for f in Path("tests/data/coco_utils/").iterdir():
        if f.is_file() and "coco.json" in f.name:
            shutil.copy(f, tmp_path / f.name)
    relative_filepath_list, abs_filepath_list = list_files_recursively(str(tmp_path), contains=["coco.json"])
    assert len(relative_filepath_list) == len(abs_filepath_list) == 7
    assert "There are 7 listed files" in capsys.readouterr().out


@pytest.mark.parametrize(
    "suffix, expected",
    [
        ("", ["/train/images/a.json", "/val/b.json"]),
        ("/", ["train/images/a.json", "val/b.json"]),
    ],
)
def test_list_files_recursively_relative_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str, expected: list[str]
) -> None:
    """Relative paths drop only the leading directory, even when its name repeats further down."""
    for name in ["images/train/images/a.json", "images/val/b.json"]:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("{}")
    monkeypatch.chdir(tmp_path)

    relative_filepath_list, abs_filepath_list = list_files_recursively("images" + suffix, verbose=False)

    assert sorted(Path(p).as_posix() for p in relative_filepath_list) == expected
    assert sorted(Path(p).as_posix() for p in abs_filepath_list) == [
        "images/train/images/a.json",
        "images/val/b.json",
    ]


def test_list_files_skips_directories_and_matches_case_insensitively(tmp_path: Path) -> None:
    (tmp_path / "sub.jpg").mkdir()
    (tmp_path / "a.JPG").write_bytes(b"")
    (tmp_path / "b.txt").write_bytes(b"")

    assert [Path(p).name for p in list_files(str(tmp_path), contains=[".JPG"], verbose=False)] == ["a.JPG"]
    relative, _ = list_files_recursively(str(tmp_path), contains=[".JPG"], verbose=False)
    assert [Path(p).name for p in relative] == ["a.JPG"]


def test_json_round_trip(tmp_path: Path) -> None:
    """save_json writes numpy values as plain numbers and lists, and creates the folder."""
    data = {"int": np.int64(3), "float": np.float32(0.5), "array": np.arange(3), "text": "caf\u00e9"}
    save_json(data, tmp_path / "a" / "data.json", indent=2)
    assert load_json(str(tmp_path / "a" / "data.json")) == {
        "int": 3,
        "float": 0.5,
        "array": [0, 1, 2],
        "text": "caf\u00e9",
    }
    with pytest.raises(TypeError, match="not JSON serializable"):
        save_json({"set": {1}}, tmp_path / "set.json")


def test_pickle_and_zip(tmp_path: Path) -> None:
    save_pickle({"text": "caf\u00e9"}, tmp_path / "b" / "data.pickle")
    assert load_pickle(tmp_path / "b" / "data.pickle") == {"text": "caf\u00e9"}

    with zipfile.ZipFile(tmp_path / "data.zip", "w") as zf:
        zf.writestr("inner/file.txt", "hello")
    unzip(str(tmp_path / "data.zip"), str(tmp_path / "out"))
    assert (tmp_path / "out" / "inner" / "file.txt").read_text() == "hello"


def test_path_helpers() -> None:
    assert get_base_filename("dir/sub/image.v1.jpg") == ("image.v1.jpg", "image.v1")
    assert get_file_extension("dir/image.PNG") == ".PNG"
    assert import_model_class("ultralytics", "UltralyticsDetectionModel").__name__ == "UltralyticsDetectionModel"
    assert is_colab() is False


def test_yaml_round_trip(tmp_path: Path) -> None:
    """save_yaml writes what load_yaml and any YAML reader read back."""
    data = {"path": "C:\\data", "names": ["car", "it's", "caf\u00e9", "\x85"], "nc": 4, "empty": None, "on": True}
    save_yaml(data, tmp_path / "data.yml")
    assert load_yaml(tmp_path / "data.yml") == data


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("a: 1\nb: 2.5\nc: text # comment\n", {"a": 1, "b": 2.5, "c": "text"}, id="scalars"),
        pytest.param("---\n# comment\n\na: ~\nb: null\nc:\n", {"a": None, "b": None, "c": None}, id="nulls"),
        pytest.param("a: True\nb: false\n", {"a": True, "b": False}, id="booleans"),
        pytest.param("a: 'it''s # not a comment'\nb: \"x\"\n", {"a": "it's # not a comment", "b": "x"}, id="quotes"),
        pytest.param("names: [car, 'bus', 3]\n", {"names": ["car", "bus", 3]}, id="flow-list"),
        pytest.param("names:\n- car\n-\n- 'bus'\n", {"names": ["car", None, "bus"]}, id="block-list"),
        pytest.param("\ufeff'key': value\n", {"key": "value"}, id="bom-and-quoted-key"),
    ],
)
def test_load_yaml(tmp_path: Path, text: str, expected: dict) -> None:
    (tmp_path / "data.yml").write_text(text, encoding="utf-8")
    assert load_yaml(tmp_path / "data.yml") == expected


@pytest.mark.parametrize(
    ("text", "match"),
    [
        pytest.param("- car\n", "a list item needs a key above it", id="list-without-key"),
        pytest.param("a: 1\n- car\n", "a list item needs a key above it", id="list-under-scalar"),
        pytest.param("a:\n  b: 1\n", "only flat 'key: value' lines", id="nested"),
        pytest.param("just text\n", "only flat 'key: value' lines", id="no-colon"),
    ],
)
def test_load_yaml_rejects_unsupported_yaml(tmp_path: Path, text: str, match: str) -> None:
    (tmp_path / "data.yml").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_yaml(tmp_path / "data.yml")


def test_increment_path() -> None:
    with patch("sahi.utils.file.Path.exists", return_value=False):
        assert increment_path("test.txt") == "test.txt"
    with patch("sahi.utils.file.Path.exists", return_value=True):
        assert increment_path("test.txt", exist_ok=False) == "test.txt2"
        assert increment_path("test.txt", exist_ok=True) == "test.txt"


@pytest.mark.parametrize("name", ["exp", "v1.0", "exp(1)", "a+b", "run [v2]"])
def test_increment_path_never_returns_existing_path(tmp_path: Path, name: str) -> None:
    """Repeated runs get distinct directories whatever characters the name contains."""
    created = []
    for _ in range(4):
        path = Path(increment_path(tmp_path / "runs [1]" / name, exist_ok=False))
        assert not path.exists()
        path.mkdir(parents=True)
        created.append(path.name)

    assert created == [name, f"{name}2", f"{name}3", f"{name}4"]


def test_download_from_url(tmp_path: Path) -> None:
    """A finished download lands at the target path, an interrupted one leaves nothing behind."""
    source = tmp_path / "source.bin"
    source.write_bytes(b"weights")
    target = tmp_path / "models" / "model.pt"

    def fail_midway(url: str, filename: str) -> None:
        Path(filename).write_bytes(b"wei")
        raise ConnectionError("connection dropped")

    with patch.object(urllib.request, "urlretrieve", side_effect=fail_midway), pytest.raises(ConnectionError):
        download_from_url(source.as_uri(), str(target))
    assert list(target.parent.iterdir()) == []

    download_from_url(source.as_uri(), str(target))
    assert target.read_bytes() == b"weights"
    assert list(target.parent.iterdir()) == [target]
    # an existing file is kept and nothing is downloaded
    with patch.object(urllib.request, "urlretrieve") as urlretrieve:
        download_from_url(source.as_uri(), str(target))
    urlretrieve.assert_not_called()

    # on Windows another process can hold the finished file open
    other = tmp_path / "models" / "other.pt"
    with patch("os.replace", side_effect=PermissionError("in use")), pytest.raises(PermissionError):
        download_from_url(source.as_uri(), str(other))
    assert not other.exists()

    def finished_elsewhere(src: str, dst: str) -> None:
        Path(dst).write_bytes(b"weights")
        raise PermissionError("in use")

    with patch("os.replace", side_effect=finished_elsewhere):
        download_from_url(source.as_uri(), str(other))
    assert sorted(path.name for path in target.parent.iterdir()) == ["model.pt", "other.pt"]
