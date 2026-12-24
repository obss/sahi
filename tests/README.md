# SAHI Test Suite

Tests use pytest. Most files cover one model backend (for example
`test_ultralytics_model.py`, `test_huggingface_model.py`,
`test_mmdetection_model.py`) or one module (for example `test_slicing.py`,
`test_coco_utils.py`).

## Running tests

```bash
# install sahi with the dev tools and every test backend
uv sync --group dev --extra ci

# run the whole suite in parallel
uv run pytest -n auto

# run a single file
uv run pytest tests/test_slicing.py
```

Model weights are downloaded into `tests/data/models` on first use.

## Optional backends

Tests for a backend that is not installed skip themselves, so a partial install
still runs. Some backends are also limited by Python version:

- MMDetection tests only run on Python 3.11 and are not installed by the `ci`
  extra, so CI skips them.
- Roboflow tests can run on Python 3.12 and 3.13 on Linux. CI runs them on 3.12.
- ONNX tests skip on Python 3.15 until onnxruntime ships wheels for it.

## CI

`.github/workflows/ci.yml` runs the suite on Python 3.10 to 3.15 on Ubuntu, and
on Python 3.12 on macOS and Windows. `test_cli.py` runs the `sahi` CLI commands.
Tests marked `huggingface` run on Ubuntu with Python 3.10 and 3.14, and tests
marked `roboflow` on Ubuntu with Python 3.12. The Ubuntu Python 3.12 and 3.14 jobs
measure coverage together, and CI fails when the total drops below 97%. To skip them locally:

```bash
uv run pytest -n auto -m "not huggingface and not roboflow"
```

## FiftyOne

The FiftyOne integration needs a local FiftyOne app and MongoDB, so CI does not
run it and coverage leaves it out. Check it by hand after `uv pip install fiftyone`:

```bash
sahi coco fiftyone --image_dir tests/data/coco_utils --dataset_json_path tests/data/coco_utils/terrain2_coco.json
sahi predict-fiftyone --model_type ultralytics --model_path tests/data/models/yolo26n.pt --image_dir tests/data/coco_utils --dataset_json_path tests/data/coco_utils/terrain2_coco.json
```

Both open the FiftyOne app in the browser. Stop them with Ctrl+C.

## Writing new tests

Most behaviour already has a parametrized test. Add a row to that table instead
of writing a new test function, and give it an id and its expected values.
To see what is not covered yet, run `uv run pytest -n auto --cov=sahi --cov-report=term-missing`.

- Use plain pytest assertions.
- Skip with `pytest.importorskip("package")` when a test needs an optional
  dependency.
- Keep related tests in the same file.
