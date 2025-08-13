import os
import cv2
import numpy as np
import albumentations as A
from pathlib import Path
from tqdm import tqdm
import random
import shutil

# --- 1. 设置路径 ---
# 路径保持不变
dataset_dir = Path(
    r"E:\大学学习资料\上课\竞赛\2025年中国大学生工程实践与创新能力大赛\智能垃圾桶\garbage_train\data\test82")
images_dir = dataset_dir / "images/train"
labels_dir = dataset_dir / "labels/train"
output_dir = dataset_dir.parent / "test82_refine_expanded_dataset_20x"

# --- 2. 定义数据增强流程 ---
# 这部分保持不变
transform = A.Compose([
    # 几何增强
    A.HorizontalFlip(p=0.5),
    A.Rotate(limit=25, p=0.7, border_mode=cv2.BORDER_CONSTANT),
    A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=15, p=0.8, border_mode=cv2.BORDER_CONSTANT),
    # A.RandomSizedBBoxSafeCrop(width=640, height=640, erosion_rate=0.2, p=0.3),

    # 颜色增强
    # A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),  # 降低强度
    # A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.6),
    # A.RGBShift(r_shift_limit=25, g_shift_limit=25, b_shift_limit=25, p=0.5),

    # 其他增强
    # A.GaussNoise(var_limit=(5.0, 15.0), p=0.2),  # 降低噪声强度
    # A.Blur(blur_limit=(1, 3), p=0.1),  # 轻微模糊
], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels'], min_area=16, min_visibility=0.2))


def augment_data(factor=20):
    """
    执行数据增强的核心函数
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

    print(f"找到 {len(image_files)} 张原始图像，开始增强到 {len(image_files) * factor} 张...")

    for img_path in tqdm(image_files, desc="数据增强中"):
        label_path = labels_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            print(f"警告：图像 {img_path.name} 对应的标签文件不存在，将跳过此图像。")
            continue

        try:
            image = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise IOError("无法解码图像，文件可能已损坏。")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        except Exception as e:
            print(f"错误：无法读取或解码图像文件 {img_path}，原因: {e}")
            continue

        with open(label_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        bboxes = []
        class_labels = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) == 5:
                class_id = int(parts[0])
                bbox = [float(p) for p in parts[1:]]
                bboxes.append(bbox)
                class_labels.append(class_id)

        for i in range(factor - 1):
            try:
                augmented = transform(image=image, bboxes=bboxes, class_labels=class_labels)
                aug_image = augmented['image']
                aug_bboxes = augmented['bboxes']
                aug_labels = augmented['class_labels']

                if not aug_bboxes:
                    continue

                new_img_name = f"{img_path.stem}_test726_aug_{i}.jpg"
                new_lbl_name = f"{img_path.stem}_test726_aug_{i}.txt"

                aug_image_bgr = cv2.cvtColor(aug_image, cv2.COLOR_RGB2BGR)
                is_success, im_buf_arr = cv2.imencode(".jpg", aug_image_bgr)
                if is_success:
                    im_buf_arr.tofile(str(temp_img_output / new_img_name))
                else:
                    print(f"警告：无法为 {new_img_name} 编码图像。")
                    continue

                with open(temp_lbl_output / new_lbl_name, 'w', encoding='utf-8') as f:
                    for lbl, bbox in zip(aug_labels, aug_bboxes):
                        # --- 修改点：将类别标签强制转换为整数 ---
                        f.write(f"{int(lbl)} {' '.join(map(str, bbox))}\n")

            except Exception as e:
                print(f"处理文件 {img_path.name} 的第 {i} 次增强时发生错误: {e}")

        shutil.copy(img_path, temp_img_output / img_path.name)
        shutil.copy(label_path, temp_lbl_output / label_path.name)

    print("数据增强完成！")


def split_dataset(split_ratio=0.8):
    """
    将生成的数据集划分为训练集和验证集
    """
    print("\n开始划分数据集...")

    temp_img_output = output_dir / "all_images"
    temp_lbl_output = output_dir / "all_labels"

    all_files = [p.stem for p in temp_img_output.glob("*.jpg")]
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
            shutil.move(
                str(temp_img_output / f"{file_stem}.jpg"),
                str(target_img_dir / f"{file_stem}.jpg")
            )
            shutil.move(
                str(temp_lbl_output / f"{file_stem}.txt"),
                str(target_lbl_dir / f"{file_stem}.txt")
            )

    move_files(train_files, train_img_dir, train_lbl_dir)
    move_files(val_files, val_img_dir, val_lbl_dir)

    shutil.rmtree(temp_img_output)
    shutil.rmtree(temp_lbl_output)

    print("\n数据集划分完成！")
    print(f"最终数据集已保存在: {output_dir}")


if __name__ == '__main__':
    EXPANSION_FACTOR = 10
    TRAIN_VAL_SPLIT_RATIO = 0.8

    augment_data(factor=EXPANSION_FACTOR)
    split_dataset(split_ratio=TRAIN_VAL_SPLIT_RATIO)
