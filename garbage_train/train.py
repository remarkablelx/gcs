import argparse
from multiprocessing import freeze_support
from pathlib import Path

BASE = Path(__file__).resolve().parent


def train(model=BASE / "yolo11n.pt", data=BASE / "dataset.yaml", epochs=150, project=BASE / "runs/detect"):
    from ultralytics import YOLO

    return YOLO(str(model)).train(data=str(Path(data).resolve()), epochs=epochs, project=str(project))


def main():
    parser = argparse.ArgumentParser(description="训练 YOLO 垃圾分类检测模型",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model", type=Path, default=BASE / "yolo11n.pt", help="初始权重")
    parser.add_argument("--data", type=Path, default=BASE / "dataset.yaml", help="数据集配置")
    parser.add_argument("--epochs", type=int, default=150, help="训练轮数")
    parser.add_argument("--project", type=Path, default=BASE / "runs/detect", help="训练结果根目录")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("训练轮数必须为正整数")
    if not args.data.is_file():
        parser.error(f"数据集配置不存在：{args.data}")
    train(**vars(args))


if __name__ == "__main__":
    freeze_support()
    main()
