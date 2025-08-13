import cv2
from ultralytics import YOLO
from pathlib import Path
import time  # 【新增】导入 time 模块用于计算时间

# --- 1. 参数配置 ---

# 请根据您的运行环境，选择正确的模型路径
# model_path = r"E:\大学学习资料\上课\竞赛\2025年中国大学生工程实践与创新能力大赛\智能垃圾桶\wobudaoa\model\test727.onnx" # Windows 路径
model_path = "/home/pi5/project/python/garbage/model/test83_refine_ex.onnx" # Raspberry Pi 路径

# 图片保存目录
img_save_path = Path("/home/pi5/project/python/camera/test_img")


# --- 2. 初始化 ---

# 加载YOLO模型
model = YOLO(model_path, task='detect')

# 确保图片保存目录存在
img_save_path.mkdir(parents=True, exist_ok=True)

# 智能计算下一个要保存的文件名索引
try:
    # 获取目录中现有的图片文件
    imgs = list(img_save_path.glob("img*.jpg"))
    if imgs:
        # 提取所有文件名中的数字并找到最大的一个
        numbers = [int(f.stem[3:]) for f in imgs if f.stem.startswith("img") and f.stem[3:].isdigit()]
        idx = max(numbers) + 1 if numbers else 0
    else:
        idx = 0
except Exception as e:
    print(f"计算文件索引时出错: {e}, 将从 0 开始。")
    idx = 0

# 打开摄像头
cam = cv2.VideoCapture(0)
if not cam.isOpened():
    print("错误：无法打开摄像头。请检查摄像头是否连接正确。")
    exit()

print("程序启动成功！")
print(f"按 's' 键保存当前画面到 '{img_save_path}'")
print("按 'q' 键退出程序。")

# 【新增】用于计算FPS的变量
prev_time = 0
current_time = 0


# --- 3. 主循环 ---

try:
    while True:
        # 读取一帧摄像头画面
        flag, original_img = cam.read()
        if not flag:
            print("错误：无法读取摄像头画面。")
            continue

        # 【新增】记录处理开始时间
        current_time = time.time()

        # 使用模型进行推理
        results = model.predict(original_img, imgsz=320, verbose=False)

        # 从推理结果中获取绘制了检测框的画面
        annotated_frame = results[0].plot()

        # 【新增】计算并格式化FPS
        # FPS = 1 / 处理一帧所需的时间
        fps = 1 / (current_time - prev_time)
        prev_time = current_time
        # 将FPS文本绘制到画面左上角
        cv2.putText(annotated_frame, f"FPS: {int(fps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)


        # 显示带有检测框和FPS的画面
        cv2.imshow("Inference and Save", annotated_frame)

        # 监听键盘按键
        key = cv2.waitKey(1) & 0xFF

        if key == ord("s"):  # 如果按下 's' 键
            img_name = f"img{idx}.jpg"
            # 保存的是【原始图像】，而不是带有检测框的图像
            cv2.imwrite(str(img_save_path / img_name), original_img)
            print(f"成功保存 {img_name}")
            idx += 1
        elif key == ord("q"):  # 如果按下 'q' 键
            break
finally:
    # 释放资源
    print("正在退出程序并释放资源...")
    cam.release()
    cv2.destroyAllWindows()