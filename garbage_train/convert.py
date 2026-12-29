import argparse
from pathlib import Path

BASE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="将 YOLO 权重导出为同目录下的 ONNX 模型",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model", type=Path, default=BASE / "runs/detect/train/weights/best.pt", help="训练好的权重")
    parser.add_argument("--imgsz", type=int, default=320, help="推理输入尺寸")
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"模型文件不存在：{args.model}")
    if args.imgsz < 1:
        parser.error("输入尺寸必须为正整数")

    from ultralytics import YOLO

    YOLO(str(args.model)).export(format="onnx", imgsz=args.imgsz)


if __name__ == "__main__":
    main()
