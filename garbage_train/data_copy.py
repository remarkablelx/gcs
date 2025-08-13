import os
import shutil
from pathlib import Path
from tqdm import tqdm
import random

# --- 1. 设置路径 ---
# 路径保持不变，请根据您的实际情况进行设置
dataset_dir = Path(
    r"E:\大学学习资料\上课\竞赛\2025年中国大学生工程实践与创新能力大赛\智能垃圾桶\garbage_train\data\test729")
images_dir = dataset_dir / "images/train"
labels_dir = dataset_dir / "labels/train"
# 输出目录名可以根据需要修改
output_dir = dataset_dir.parent / "test729_copy_dataset_20x"

def duplicate_data(factor=20):
    """
    执行数据复制的核心函数。
    为每个图像和标签文件创建 factor-1 个副本。
    """
    temp_img_output = output_dir / "all_images"
    temp_lbl_output = output_dir / "all_labels"

    print(f"清空并创建临时输出目录...")
    if output_dir.exists():
        shutil.rmtree(output_dir)
    temp_img_output.mkdir(parents=True, exist_ok=True)
    temp_lbl_output.mkdir(parents=True, exist_ok=True)

    image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))
    if not image_files:
        print(f"错误：在 {images_dir} 中没有找到任何图像文件 (.jpg, .png)。请检查路径。")
        return

    print(f"找到 {len(image_files)} 张原始图像，开始复制到 {len(image_files) * factor} 张...")

    for img_path in tqdm(image_files, desc="复制数据中"):
        label_path = labels_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            print(f"警告：图像 {img_path.name} 对应的标签文件不存在，将跳过此图像。")
            continue

        # 复制 factor-1 次，因为原始文件也会被复制一次，总数即为 factor
        for i in range(factor - 1):
            new_img_name = f"{img_path.stem}_copy_{i}{img_path.suffix}"
            new_lbl_name = f"{label_path.stem}_copy_{i}.txt"

            # 复制图像和标签
            shutil.copy(img_path, temp_img_output / new_img_name)
            shutil.copy(label_path, temp_lbl_output / new_lbl_name)

        # 复制原始文件本身
        shutil.copy(img_path, temp_img_output / img_path.name)
        shutil.copy(label_path, temp_lbl_output / label_path.name)

    print("数据复制完成！")


def split_dataset(split_ratio=0.8):
    """
    将生成的数据集划分为训练集和验证集 (此函数保持不变)
    """
    print("\n开始划分数据集...")

    temp_img_output = output_dir / "all_images"
    temp_lbl_output = output_dir / "all_labels"

    all_files = [p.stem for p in temp_img_output.glob("*.jpg")] + [p.stem for p in temp_img_output.glob("*.png")]
    random.shuffle(all_files)

    split_point = int(len(all_files) * split_ratio)
    train_files = all_files[:split_point]
    val_files = all_files[split_point:]

    print(f"总共 {len(all_files)} 个样本，划分为：")
    print(f" - 训练集: {len(train_files)} 个")
    print(f" - 验证集: {len(val_files)} 个")

    train_img_dir = output_dir / "images/train"
    train_lbl_dir = output_dir / "labels/train"
    val_img_dir = output_dir / "images/val"
    val_lbl_dir = output_dir / "labels/val"

    for d in [train_img_dir, train_lbl_dir, val_img_dir, val_lbl_dir]:
        d.mkdir(parents=True, exist_ok=True)

    def move_files(file_list, target_img_dir, target_lbl_dir):
        for file_stem in tqdm(file_list, desc=f"移动文件到 {target_img_dir.parent.name}"):
            # 确定原始文件的后缀是 .jpg 还是 .png
            original_img_path = next(temp_img_output.glob(f"{file_stem}.*"), None)
            if original_img_path is None:
                print(f"警告：找不到图像文件 {file_stem}，跳过移动。")
                continue

            shutil.move(
                str(original_img_path),
                str(target_img_dir / original_img_path.name)
            )
            shutil.move(
                str(temp_lbl_output / f"{file_stem}.txt"),
                str(target_lbl_dir / f"{file_stem}.txt")
            )

    move_files(train_files, train_img_dir, train_lbl_dir)
    move_files(val_files, val_img_dir, val_lbl_dir)

    # 删除临时的 all_images 和 all_labels 文件夹
    if temp_img_output.exists():
        shutil.rmtree(temp_img_output)
    if temp_lbl_output.exists():
        shutil.rmtree(temp_lbl_output)

    print("\n数据集划分完成！")
    print(f"最终数据集已保存在: {output_dir}")


if __name__ == '__main__':
    # --- 参数设置 ---
    # 设置您希望每张图片被复制的总次数
    DUPLICATION_FACTOR = 20
    # 设置训练集和验证集的划分比例
    TRAIN_VAL_SPLIT_RATIO = 0.8

    duplicate_data(factor=DUPLICATION_FACTOR)
    split_dataset(split_ratio=TRAIN_VAL_SPLIT_RATIO)