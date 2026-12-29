import argparse
import random
from pathlib import Path

if __package__:
    from ._dataset import OUTPUTS, paired_files
else:
    from _dataset import OUTPUTS, paired_files


def random_pick(img_path, label_path, pick_rate=0.15, seed=None):
    if not 0 <= pick_rate <= 1:
        raise ValueError("抽样比例须在 0 到 1 之间")
    pairs = list(paired_files(img_path, label_path))
    picked = random.Random(seed).sample(pairs, int(len(pairs) * pick_rate))
    images, labels = Path(img_path).parent / "val", Path(label_path).parent / "val"
    for image, label in picked:
        if (images / image.name).exists() or (labels / label.name).exists():
            raise FileExistsError(f"验证集已存在同名样本：{image.stem}")
    images.mkdir(exist_ok=True)
    labels.mkdir(exist_ok=True)
    for image, label in picked:
        image.rename(images / image.name)
        try:
            label.rename(labels / label.name)
        except OSError:
            (images / image.name).rename(image)
            raise
    return len(picked)


def main():
    parser = argparse.ArgumentParser(description="将配对的图片和标签从 train 移至同级 val（请在副本上运行）",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--images-dir", type=Path, default=OUTPUTS / "renamed/images/train", help="训练图片目录")
    parser.add_argument("--labels-dir", type=Path, default=OUTPUTS / "renamed/labels/train", help="训练标签目录")
    parser.add_argument("--pick-rate", type=float, default=0.15, help="移入验证集的比例")
    parser.add_argument("--seed", type=int, help="抽样随机种子")
    args = parser.parse_args()
    try:
        count = random_pick(args.images_dir, args.labels_dir, args.pick_rate, args.seed)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"已移动 {count} 对样本")


if __name__ == "__main__":
    main()
