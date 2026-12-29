"""YOLO 数据准备脚本共享的路径、配对和划分规则。"""
import argparse
import random
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATASET = BASE / "data" / "dataset_refine"
OUTPUTS = BASE / "outputs"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def paired_files(images, labels):
    images, labels = Path(images), Path(labels)
    if not images.is_dir() or not labels.is_dir():
        raise FileNotFoundError(f"请检查图片和标签目录：{images}、{labels}")
    seen = set()
    for image in sorted(images.iterdir()):
        if not image.is_file() or image.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label = labels / (image.stem + ".txt")
        if not label.is_file():
            print(f"跳过缺少标签的图片：{image.name}")
            continue
        if label in seen:
            raise ValueError(f"多张图片对应同一标签：{label}")
        seen.add(label)
        yield image, label


def prepare(dataset_dir, output_dir, factor, suffix):
    if factor < 1:
        raise ValueError("倍数必须为正整数")
    dataset, output = Path(dataset_dir), Path(output_dir)
    pairs = list(paired_files(dataset / "images/train", dataset / "labels/train"))
    if not pairs:
        raise ValueError(f"找不到成对的训练图片和标签：{dataset}")
    # 已扩充过的数据集可能含有本轮即将生成的同名标签。
    originals = {label.name for _, label in pairs}
    for image, _ in pairs:
        for index in range(factor - 1):
            name = f"{image.stem}{suffix}{index}.txt"
            if name in originals:
                raise FileExistsError(f"生成的标签与输入样本重名：{name}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"输出目录非空，请选择新目录：{output}")
    images, labels = output / "all_images", output / "all_labels"
    images.mkdir(parents=True)
    labels.mkdir()
    return pairs, images, labels


def split_dataset(split_ratio=0.8, *, output_dir, seed=None):
    if not 0 <= split_ratio <= 1:
        raise ValueError("训练集比例必须在 0 到 1 之间")
    output = Path(output_dir)
    images, labels = output / "all_images", output / "all_labels"
    pairs = list(paired_files(images, labels))
    if not pairs:
        raise ValueError("没有可划分的图片和标签")
    random.Random(seed).shuffle(pairs)
    boundary = int(len(pairs) * split_ratio)
    for split, samples in (("train", pairs[:boundary]), ("val", pairs[boundary:])):
        dst_images, dst_labels = output / "images" / split, output / "labels" / split
        for folder in (dst_images, dst_labels):
            folder.mkdir(parents=True, exist_ok=True)
            if any(folder.iterdir()):
                raise FileExistsError(f"目标目录非空：{folder}")
        for image, label in samples:
            image.rename(dst_images / image.name)
            label.rename(dst_labels / label.name)
        print(f"{split}: {len(samples)}")
    images.rmdir()
    labels.rmdir()


def run_expansion(operation, description, default_output, default_factor):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET, help="包含 images/train 和 labels/train 的目录")
    parser.add_argument("--output-dir", type=Path, default=default_output, help="空输出目录")
    parser.add_argument("--factor", type=int, default=default_factor, help="含原图的总倍数")
    parser.add_argument("--split-ratio", type=float, default=0.8, help="训练集比例")
    parser.add_argument("--seed", type=int, help="划分数据集时的随机种子")
    args = parser.parse_args()
    if not 0 <= args.split_ratio <= 1 or args.factor < 1:
        parser.error("倍数须为正整数，训练集比例须在 0 到 1 之间")
    try:
        operation(args.factor, dataset_dir=args.dataset_dir, output_dir=args.output_dir)
        split_dataset(args.split_ratio, output_dir=args.output_dir, seed=args.seed)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
