"""Tests for file utilities."""

from pathlib import Path
from unittest.mock import patch

import pytest


class TestFileUtils:
    """Test file utility functions."""

    def test_list_files(self) -> None:
        """Test listing files with filters."""
        from sahi.utils.file import list_files

        directory = "tests/data/coco_utils/"
        filepath_list = list_files(directory, contains=["json"], verbose=False)
        assert len(filepath_list) == 11

    def test_list_files_recursively(self, tmp_path: Path) -> None:
        """Test recursive file listing."""
        import shutil
        from pathlib import Path

        from sahi.utils.file import list_files_recursively

        # Copy only the target json files into an isolated temp directory to avoid race
        # with other tests that may create additional *coco.json files recursively.
        src_dir = Path("tests/data/coco_utils/")
        for f in src_dir.iterdir():
            if f.is_file() and "coco.json" in f.name:
                shutil.copy(f, tmp_path / f.name)

        relative_filepath_list, abs_filepath_list = list_files_recursively(
            str(tmp_path), contains=["coco.json"], verbose=False
        )
        assert len(relative_filepath_list) == 7
        assert len(abs_filepath_list) == 7

    @pytest.mark.parametrize(
        "suffix, expected",
        [
            ("", ["/train/images/a.json", "/val/b.json"]),
            ("/", ["train/images/a.json", "val/b.json"]),
        ],
    )
    def test_list_files_recursively_relative_paths(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str, expected: list[str]
    ) -> None:
        """Relative paths drop only the leading directory, even when its name repeats further down."""
        from sahi.utils.file import list_files_recursively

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

    def test_increment_path(self) -> None:
        """Test path incrementing for duplicate filenames."""
        from sahi.utils.file import increment_path

        with patch("sahi.utils.file.Path.exists", return_value=False):
            path = increment_path("test.txt")
            assert path == "test.txt"
        with patch("sahi.utils.file.Path.exists", return_value=True):
            path = increment_path("test.txt", exist_ok=False)
            assert path == "test.txt2"

    @pytest.mark.parametrize("name", ["exp", "v1.0", "exp(1)", "a+b", "run [v2]"])
    def test_increment_path_never_returns_existing_path(self, tmp_path: Path, name: str) -> None:
        """Repeated runs get distinct directories whatever characters the name contains."""
        from sahi.utils.file import increment_path

        created = []
        for _ in range(4):
            path = Path(increment_path(tmp_path / "runs [1]" / name, exist_ok=False))
            assert not path.exists()
            path.mkdir(parents=True)
            created.append(path.name)

        assert created == [name, f"{name}2", f"{name}3", f"{name}4"]

    def test_increment_path_ignores_digits_in_parent_directories(self, tmp_path: Path) -> None:
        """Digits in parent directory names must not be read as the path's increment."""
        from sahi.utils.file import increment_path

        parent = tmp_path / "exp7"
        base = parent / "runs" / "exp"
        base.mkdir(parents=True)

        assert increment_path(base, exist_ok=False) == str(parent / "runs" / "exp2")

        (parent / "runs" / "exp3").mkdir()
        assert increment_path(base, exist_ok=False) == str(parent / "runs" / "exp4")

    def test_download_from_url(self, tmp_path: Path) -> None:
        """A finished download lands at the target path with no leftover part file."""
        from sahi.utils.file import download_from_url

        source = tmp_path / "source.bin"
        source.write_bytes(b"weights")
        target = tmp_path / "models" / "model.pt"

        download_from_url(source.as_uri(), str(target))

        assert target.read_bytes() == b"weights"
        assert list(target.parent.iterdir()) == [target]

    def test_download_from_url_interrupted(self, tmp_path: Path) -> None:
        """An interrupted download leaves nothing at the target path, so the next call downloads again."""
        import urllib.request

        from sahi.utils.file import download_from_url

        source = tmp_path / "source.bin"
        source.write_bytes(b"weights")
        target = tmp_path / "models" / "model.pt"

        def fail_midway(url: str, filename: str) -> None:
            Path(filename).write_bytes(b"wei")
            raise ConnectionError("connection dropped")

        with patch.object(urllib.request, "urlretrieve", side_effect=fail_midway):
            try:
                download_from_url(source.as_uri(), str(target))
            except ConnectionError:
                pass

        assert list(target.parent.iterdir()) == []

        download_from_url(source.as_uri(), str(target))
        assert target.read_bytes() == b"weights"
