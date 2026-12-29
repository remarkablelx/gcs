import argparse
from pathlib import Path

if __package__:
    from ._dataset import BASE, DATASET, IMAGE_SUFFIXES, OUTPUTS
else:
    from _dataset import BASE, DATASET, IMAGE_SUFFIXES, OUTPUTS

MODEL_PATH = BASE.parent / "wobudaoa/model/test82_refine_ex.onnx"
IMAGE_DIR = DATASET / "images/train"
LABEL_DIR = OUTPUTS / "predicted_labels"
CONF_THRESHOLD = 0.4


def auto_label_images(model_path=MODEL_PATH, image_dir=IMAGE_DIR, label_dir=LABEL_DIR,
                      conf_threshold=CONF_THRESHOLD, device="cpu"):
    model_path, image_dir, label_dir = map(Path, (model_path, image_dir, label_dir))
    if not 0 <= conf_threshold <= 1:
        raise ValueError("置信度阈值必须在 0 到 1 之间")
    if not model_path.is_file():
        raise FileNotFoundError(f"模型文件未找到：{model_path}")
    images = [p for p in sorted(image_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
    if not images:
        raise ValueError(f"未找到图片：{image_dir}")

    from ultralytics import YOLO
    from tqdm import tqdm

    model = YOLO(str(model_path), task="detect")
    label_dir.mkdir(parents=True, exist_ok=True)
    for image in tqdm(images, desc="自动标注"):
        label = label_dir / (image.stem + ".txt")
        if label.exists():
            print(f"保留已有标签：{label}")
            continue
        try:
            result = model(image, conf=conf_threshold, verbose=False, device=device)[0]
            lines = []
            for box in result.boxes:
                coords = " ".join(f"{v:.6f}" for v in box.xywhn[0].tolist())
                lines.append(f"{int(box.cls)} {coords}\n")
            with label.open("x", encoding="utf-8") as file:
                file.writelines(lines)
        except Exception as exc:
            print(f"处理 {image.name} 失败：{exc}")


def main():
    parser = argparse.ArgumentParser(description="使用 YOLO 生成标签，保留已有文件",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model", dest="model_path", type=Path, default=MODEL_PATH, help="ONNX 或 PT 模型")
    parser.add_argument("--images-dir", dest="image_dir", type=Path, default=IMAGE_DIR, help="待标注图片目录")
    parser.add_argument("--labels-dir", dest="label_dir", type=Path, default=LABEL_DIR, help="预测标签输出目录")
    parser.add_argument("--conf", dest="conf_threshold", type=float, default=CONF_THRESHOLD, help="置信度阈值")
    parser.add_argument("--device", default="cpu", help="推理设备，如 cpu 或 0")
    try:
        auto_label_images(**vars(parser.parse_args()))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
