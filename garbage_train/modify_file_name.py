import argparse
import shutil
from pathlib import Path

BASE = Path(__file__).resolve().parent
SOURCE = BASE / "data/dataset_refine"
DEST = BASE / "outputs/renamed"


def rename_and_copy_files(src_images, src_labels, dest_images, dest_labels, prefix):
    if any(char in prefix for char in ("/", chr(92), ":")):
        raise ValueError("前缀不能包含路径分隔符或盘符")
    jobs = []
    for source, target, suffixes in (
        (src_images, dest_images, {".jpg", ".jpeg", ".png"}),
        (src_labels, dest_labels, {".txt"}),
    ):
        for path in sorted(Path(source).iterdir()):
            if path.is_file() and path.suffix.lower() in suffixes:
                dest = Path(target) / (prefix + path.name)
                if dest.exists():
                    raise FileExistsError(f"目标已存在：{dest}")
                jobs.append((path, dest))
    for path, dest in jobs:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, dest)


def main():
    parser = argparse.ArgumentParser(description="按相同前缀复制图片及标签",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--src-images", type=Path, default=SOURCE / "images/train", help="源图片目录")
    parser.add_argument("--src-labels", type=Path, default=SOURCE / "labels/train", help="源标签目录")
    parser.add_argument("--dest-images", type=Path, default=DEST / "images/train", help="目标图片目录")
    parser.add_argument("--dest-labels", type=Path, default=DEST / "labels/train", help="目标标签目录")
    parser.add_argument("--prefix", default="refine_", help="文件名前缀")
    try:
        rename_and_copy_files(**vars(parser.parse_args()))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
