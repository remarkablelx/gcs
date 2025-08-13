import os
from pathlib import Path
from ultralytics import YOLO
from tqdm import tqdm

# ==============================================================================
#                               配置区域
# ==============================================================================

# 1. 指定您训练好的模型路径 (可以是 .pt 或 .onnx 文件)
#    请确保这个模型是您用13个类别训练好的那个
MODEL_PATH = r"E:\大学学习资料\上课\竞赛\2025年中国大学生工程实践与创新能力大赛\智能垃圾桶\wobudaoa\model\test82_refine_ex.onnx"

# 2. 指定需要进行自动标注的新图片所在的文件夹
#    *** 这是您唯一需要修改的地方 ***
IMAGE_DIR = Path(
    r"E:\大学学习资料\上课\竞赛\2025年中国大学生工程实践与创新能力大赛\智能垃圾桶\garbage_train\data\test82\images\train")

# 3. 指定生成的标签文件 (.txt) 要保存到的文件夹
#    建议与图片文件夹同级，方便管理
LABEL_DIR = Path(
    r"E:\大学学习资料\上课\竞赛\2025年中国大学生工程实践与创新能力大赛\智能垃圾桶\garbage_train\data\test82\labels\train")

# 4. 置信度阈值：只有当模型的预测置信度高于此值时，才会保存为标签
#    这个值可以根据您的模型效果进行调整 (范围 0.0 - 1.0)
#    - 如果自动生成的框太多、很多是错的，可以调高这个值 (例如 0.5)
#    - 如果希望模型尽可能多地找出物体（即使不太确定），可以调低这个值 (例如 0.3)
CONF_THRESHOLD = 0.4


# ==============================================================================

def auto_label_images():
    """
    使用YOLO模型对指定目录的图片进行推理，并生成YOLO格式的标签文件。
    """
    # 检查路径是否存在
    if not Path(MODEL_PATH).exists():
        print(f"[错误] 模型文件未找到: {MODEL_PATH}")
        return
    if not IMAGE_DIR.is_dir():
        print(f"[错误] 图片目录未找到: {IMAGE_DIR}")
        return

    # 创建保存标签的目录
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"生成的标签将保存在: {LABEL_DIR}")

    # 加载YOLO模型
    try:
        # --- 修改点 1：明确指定任务类型，消除警告 ---
        model = YOLO(MODEL_PATH, task='detect')
        print("YOLO模型加载成功。")
    except Exception as e:
        print(f"[错误] 加载模型失败: {e}")
        return

    # 获取所有图片文件
    image_files = list(IMAGE_DIR.glob("*.jpg")) + list(IMAGE_DIR.glob("*.png"))
    if not image_files:
        print(f"[信息] 在 {IMAGE_DIR} 中没有找到任何图片文件。")
        return

    print(f"找到 {len(image_files)} 张图片，开始进行自动标注...")

    # 遍历所有图片进行推理
    for img_path in tqdm(image_files, desc="自动标注进度"):
        try:
            # --- 修改点 2：在执行推理时，强制使用CPU ---
            results = model(img_path, conf=CONF_THRESHOLD, verbose=False, device='cpu')
            result = results[0]  # 获取第一张图片的结果

            # 准备保存标签的文件路径
            label_path = LABEL_DIR / f"{img_path.stem}.txt"

            with open(label_path, 'w') as f:
                # 遍历所有检测到的边界框
                for box in result.boxes:
                    # 获取类别ID
                    class_id = int(box.cls)

                    # 获取归一化的xywh坐标 (YOLO标准格式)
                    # box.xywhn 是一个包含 [x_center, y_center, width, height] 的张量
                    x_center, y_center, width, height = box.xywhn[0].tolist()

                    # 写入文件
                    f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")

        except Exception as e:
            print(f"\n处理图片 {img_path.name} 时发生错误: {e}")

    print("\n自动标注完成！")
    print("下一步建议：使用 relabel_tool.py 工具对生成的标签进行检查和微调。")


if __name__ == '__main__':
    auto_label_images()
