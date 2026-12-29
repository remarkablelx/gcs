import argparse
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="拍摄原图并预览检测结果")
    parser.add_argument("--model", type=Path, default=BASE.parent / "model/test83_refine_ex.onnx")
    parser.add_argument("--output-dir", type=Path, default=BASE / "test_img")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    import cv2
    from ultralytics import YOLO

    img_save_path = args.output_dir
    model = YOLO(str(args.model), task="detect")
    img_save_path.mkdir(parents=True, exist_ok=True)
    indices = (int(p.stem[3:]) for p in img_save_path.glob("img*.jpg") if p.stem[3:].isdigit())
    idx = max(indices, default=-1) + 1
    cam = cv2.VideoCapture(args.camera)
    if not cam.isOpened():
        print("错误：无法打开摄像头。请检查摄像头是否连接正确。")
        cam.release()
        return

    print("程序启动成功！")
    print(f"按 's' 键保存当前画面到 '{img_save_path}'")
    print("按 'q' 键退出程序。")

    prev_time = time.monotonic()

    try:
        while True:
            # 读取一帧摄像头画面
            flag, original_img = cam.read()
            if not flag:
                print("错误：无法读取摄像头画面。")
                continue

            current_time = time.monotonic()

            # 使用模型进行推理
            results = model.predict(original_img, imgsz=320, verbose=False)

            # 从推理结果中获取绘制了检测框的画面
            annotated_frame = results[0].plot()

            # FPS = 1 / 处理一帧所需的时间
            fps = 1 / max(current_time - prev_time, 1e-6)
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
                success, encoded = cv2.imencode(".jpg", original_img)
                if not success:
                    print("图片编码失败")
                    continue
                with (img_save_path / img_name).open("xb") as output:
                    output.write(encoded)
                print(f"成功保存 {img_name}")
                idx += 1
            elif key == ord("q"):  # 如果按下 'q' 键
                break
    finally:
        # 释放资源
        print("正在退出程序并释放资源...")
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
