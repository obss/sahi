import subprocess
import sys

import pytest

from sahi.utils.compatibility import fix_full_shape_list, fix_shift_amount_list


def test_fix_lists() -> None:
    assert fix_shift_amount_list(None) == [[0, 0]]
    assert fix_full_shape_list(None) is None
    for fix in (fix_shift_amount_list, fix_full_shape_list):
        assert fix([]) == []
        assert fix([1, 2]) == [[1, 2]]
        assert fix([[1, 2], [3, 4]]) == [[1, 2], [3, 4]]


@pytest.mark.parametrize(
    ("code", "output"),
    [
        pytest.param(
            "import importlib.metadata as metadata\n"
            "def version(name): raise metadata.PackageNotFoundError(name)\n"
            "metadata.version = version\n"
            "import sahi\n"
            "print(sahi.__version__)",
            "development",
            id="no-package-metadata",
        ),
        # a broken cv2 import names the conflicting OpenCV packages, then raises
        pytest.param(
            "import sys\n"
            "sys.modules['cv2'] = None\n"
            "import sahi.utils.import_utils as import_utils\n"
            "import_utils.get_opencv_conflict_message = lambda: 'two OpenCV packages'\n"
            "try:\n"
            "    import sahi.utils.cv\n"
            "except ImportError as error:\n"
            "    print(type(error).__name__)",
            "ERROR - two OpenCV packages\nModuleNotFoundError",
            id="broken-cv2",
        ),
        pytest.param(
            "import sys\n"
            "for name in ('pycocotools', 'pycocotools.coco', 'pycocotools.cocoeval'):\n"
            "    sys.modules[name] = None\n"
            "from sahi.scripts import coco_error_analysis\n"
            "try:\n"
            "    coco_error_analysis.analyse('dataset.json', 'result.json')\n"
            "except ModuleNotFoundError as error:\n"
            "    print(error)",
            "pycocotools not installed",
            id="no-pycocotools",
        ),
    ],
)
def test_imports_without_optional_parts(code: str, output: str) -> None:
    """sahi imports and explains itself when metadata, OpenCV or pycocotools are missing."""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    for line in output.splitlines():
        assert line in result.stderr + result.stdout
