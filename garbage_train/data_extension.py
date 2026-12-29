import shutil

if __package__:
    from . import _dataset as dataset
else:
    import _dataset as dataset

SUFFIX = "_test726_aug_"
OUTPUT_DIR = dataset.OUTPUTS / "augmented"


def augment_data(factor=20, *, dataset_dir=dataset.DATASET, output_dir=OUTPUT_DIR):
    import albumentations as A
    import cv2
    import numpy as np
    from tqdm import tqdm

    transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=25, p=0.7, border_mode=cv2.BORDER_CONSTANT),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=15,
                           p=0.8, border_mode=cv2.BORDER_CONSTANT),
    ], bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"],
                                min_area=16, min_visibility=0.2))
    pairs, temp_img_output, temp_lbl_output = dataset.prepare(dataset_dir, output_dir, factor, SUFFIX)
    for img_path, label_path in tqdm(pairs, desc="数据增强中"):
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

                new_img_name = f"{img_path.stem}{SUFFIX}{i}.jpg"
                new_lbl_name = f"{img_path.stem}{SUFFIX}{i}.txt"

                aug_image_bgr = cv2.cvtColor(aug_image, cv2.COLOR_RGB2BGR)
                is_success, im_buf_arr = cv2.imencode(".jpg", aug_image_bgr)
                if is_success:
                    im_buf_arr.tofile(str(temp_img_output / new_img_name))
                else:
                    print(f"警告：无法为 {new_img_name} 编码图像。")
                    continue

                with open(temp_lbl_output / new_lbl_name, 'w', encoding='utf-8') as f:
                    for lbl, bbox in zip(aug_labels, aug_bboxes):
                        f.write(f"{int(lbl)} {' '.join(map(str, bbox))}\n")

            except Exception as e:
                print(f"处理文件 {img_path.name} 的第 {i} 次增强时发生错误: {e}")

        shutil.copy(img_path, temp_img_output / img_path.name)
        shutil.copy(label_path, temp_lbl_output / label_path.name)

    print("数据增强完成！")


def split_dataset(split_ratio=0.8, *, output_dir=OUTPUT_DIR, seed=None):
    dataset.split_dataset(split_ratio, output_dir=output_dir, seed=seed)


if __name__ == "__main__":
    dataset.run_expansion(augment_data, "增强 YOLO 数据并划分训练集与验证集", OUTPUT_DIR, 10)
