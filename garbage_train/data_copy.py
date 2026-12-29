import shutil

if __package__:
    from . import _dataset as dataset
else:
    import _dataset as dataset

SUFFIX = "_copy_"
OUTPUT_DIR = dataset.OUTPUTS / "copied"


def duplicate_data(factor=20, *, dataset_dir=dataset.DATASET, output_dir=OUTPUT_DIR):
    pairs, images, labels = dataset.prepare(dataset_dir, output_dir, factor, SUFFIX)
    for image, label in pairs:
        for i in range(factor):
            stem = image.stem if i == 0 else f"{image.stem}{SUFFIX}{i - 1}"
            shutil.copy(image, images / (stem + image.suffix))
            shutil.copy(label, labels / (stem + ".txt"))


def split_dataset(split_ratio=0.8, *, output_dir=OUTPUT_DIR, seed=None):
    dataset.split_dataset(split_ratio, output_dir=output_dir, seed=seed)


if __name__ == "__main__":
    dataset.run_expansion(duplicate_data, "按倍数复制 YOLO 数据并划分训练集与验证集", OUTPUT_DIR, 20)
