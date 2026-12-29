import os
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from garbage_train import data_copy, modify_file_name, random_pick, train

BASE = Path(__file__).resolve().parents[1] / "garbage_train"


def run_script(cwd, script, *args):
    return subprocess.run(
        [sys.executable, "-B", BASE / script, *args], cwd=cwd, capture_output=True,
        encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"}, timeout=15,
    )


@pytest.mark.parametrize("script", [
    "convert.py", "data_copy.py", "data_extension.py", "infer_label.py",
    "modify_file_name.py", "random_pick.py", "train.py", "relabel_tool.py",
])
def test_help_without_hardware_or_ml(script, tmp_path):
    result = run_script(tmp_path, script, "--help")
    assert result.returncode == 0, result.stderr
    assert "--help" in result.stdout and "--" in result.stdout.split("--help")[-1]
    assert not list(tmp_path.iterdir())


def test_portable_paths():
    for path in [*BASE.glob("*.py"), BASE / "dataset.yaml"]:
        assert not re.search(r"[a-zA-Z]:[\\/]", path.read_text(encoding="utf8")), path
    config = yaml.safe_load((BASE / "dataset.yaml").read_text(encoding="utf8"))
    assert len(config["names"]) == 13
    for split in ("train", "val"):
        assert config[split] == f"outputs/augmented/images/{split}"


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "原始样本"
    images, labels = root / "images/train", root / "labels/train"
    for folder in (images, labels):
        folder.mkdir(parents=True)
    for i, ext in enumerate(["jpg", "png", "JPEG", "jpg"]):
        (images / f"{i}.{ext}").write_bytes(bytes([i]))
    for i in reversed(range(4)):
        (labels / f"{i}.txt").write_bytes(bytes([i]))
    (images / "missing.jpg").touch()
    return root


def check_pairs(root, split, count):
    images = list((root / "images" / split).iterdir())
    labels = root / "labels" / split
    assert len(images) == len(list(labels.glob("*.txt"))) == count
    for image in images:
        assert image.read_bytes() == (labels / (image.stem + ".txt")).read_bytes()


def test_copy_cli(source, tmp_path):
    output = tmp_path / "复制"
    result = run_script(tmp_path, "data_copy.py", "--dataset-dir", source, "--output-dir",
                        output, "--factor", "2", "--split-ratio", "0.75", "--seed", "42")
    assert result.returncode == 0, result.stderr
    check_pairs(output, "train", 6)
    check_pairs(output, "val", 2)
    with pytest.raises(FileExistsError):
        data_copy.duplicate_data(dataset_dir=source, output_dir=output)
    check_pairs(output, "val", 2)


def test_rename_then_pick(source, tmp_path):
    dest = tmp_path / "renamed"
    images, labels = dest / "images/train", dest / "labels/train"
    args = (source / "images/train", source / "labels/train", images, labels, "test_")
    modify_file_name.rename_and_copy_files(*args)
    with pytest.raises(FileExistsError):
        modify_file_name.rename_and_copy_files(*args)
    assert random_pick.random_pick(images, labels, 0.5, seed=12) == 2
    check_pairs(dest, "val", 2)
    assert (images / "test_missing.jpg").exists()
    assert len(list((source / "images/train").iterdir())) == 5
    with pytest.raises(ValueError):
        random_pick.random_pick(images, labels, 2)


def test_pick_refuses_overwrite(source):
    val = source / "labels/val"
    val.mkdir()
    (val / "0.txt").write_bytes(b"original")
    with pytest.raises(FileExistsError):
        random_pick.random_pick(source / "images/train", source / "labels/train", 1)
    assert (val / "0.txt").read_bytes() == b"original"
    assert len(list((source / "images/train").iterdir())) == 5


def test_train_defaults_from_other_directory(tmp_path, monkeypatch):
    library = Mock()
    monkeypatch.setitem(sys.modules, "ultralytics", library)
    monkeypatch.chdir(tmp_path)
    train.train()
    library.YOLO.assert_called_once_with(str(BASE / "yolo11n.pt"))
    library.YOLO.return_value.train.assert_called_once_with(
        data=str(BASE / "dataset.yaml"), epochs=150, project=str(BASE / "runs/detect"),
    )


def test_copy_detects_generated_name_collision(source, tmp_path):
    (source / "images/train/1_copy_0.jpg").touch()
    (source / "labels/train/1_copy_0.txt").touch()
    output = tmp_path / "copies"
    with pytest.raises(FileExistsError):
        data_copy.duplicate_data(2, dataset_dir=source, output_dir=output)
    assert not output.exists()
