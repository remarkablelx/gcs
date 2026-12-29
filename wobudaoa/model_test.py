import argparse
import time
from pathlib import Path

if __package__:
    from .trans import TransBelt
else:
    from trans import TransBelt

GATE_LINE_Y = 234


def print_help_menu():
    """打印操作菜单"""
    print("\n" + "=" * 60)
    print("=== 交互式模型与硬件测试工具 ===")
    print("--- 模式切换 ---")
    print("  按 'E' 键:          切换到/退出手动模式 (Enable/Exit Manual)")
    print("\n--- 手动模式下的指令 (仅在手动模式下有效) ---")
    print("  数字 1-7:           启动对应的单根传送带")
    print("  按 'A':             启动所有传送带 (速度1, 快)")
    print("  按 'Z':             启动所有传送带 (速度2, 慢)")
    print("  按 'B':             倒转所有传送带")
    print("  按 'S':             停止所有传送带")
    print("  按 'D':             打开挡板")
    print("  按 'C':             关闭挡板")
    print("\n--- 其他 ---")
    print("  按 'Q' 键:          退出程序")
    print("=" * 60)


def main():
    """主测试函数"""
    parser = argparse.ArgumentParser(description="交互式模型与硬件测试")
    parser.add_argument("--model", type=Path, default=Path(__file__).resolve().parent / "model/test83_refine_ex.onnx")
    args = parser.parse_args()
    import cv2
    from ultralytics import YOLO

    print("[测试工具] 正在初始化...")

    # 1. 初始化模型
    try:
        model = YOLO(str(args.model), task="detect")
        print("[测试工具] YOLO模型加载成功。")
    except Exception as e:
        print(f"[错误] 加载YOLO模型失败: {e}")
        return

    # 2. 初始化 TransBelt 模块，并进行硬件初始化
    trans_controller = TransBelt()
    if not trans_controller.initialize_hardware():
        print("[错误] 硬件初始化失败，程序退出。")
        return
    print("[测试工具] TransBelt 硬件和逻辑模块已加载。")

    # 3. 初始化摄像头
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[错误] 无法打开摄像头。")
        return

    print_help_menu()

    # 4. 主循环控制变量
    auto_mode = True  # 默认以自动模式启动

    while True:
        # 读取摄像头画面
        ret, frame = cap.read()
        if not ret:
            print("[错误] 无法读取视频帧。")
            break

        # --- 核心：处理键盘输入 ---
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("正在退出...")
            break
        elif key == ord('e'):
            auto_mode = not auto_mode
            if auto_mode:
                print("\n>>> 已切换到【自动模式】<<<")
            else:
                print("\n>>> 已切换到【手动模式】，请在摄像头窗口按键操作 <<<")
                # 进入手动模式时，先停止传送带
                trans_controller.stop_trans()

        # --- 如果是手动模式 ---
        if not auto_mode:
            # 在手动模式下，我们只显示画面，不做任何自动处理
            if ord('1') <= key <= ord('7'):
                belt_id = key - ord('0')
                print(f"[手动指令] 启动传送带: {belt_id}")
                trans_controller.send_strategy([belt_id])
            elif key == ord('a'):
                print("[手动指令] 启动所有传送带 (速度1)")
                trans_controller.send_strategy([1, 2, 3, 4, 5, 6, 7], speed=1)
            elif key == ord('z'):
                print("[手动指令] 启动所有传送带 (速度2)")
                trans_controller.send_strategy([1, 2, 3, 4, 5, 6, 7], speed=2)
            elif key == ord('b'):
                print("[手动指令] 倒转所有传送带")
                trans_controller.send_strategy_back()
            elif key == ord('s'):
                print("[手动指令] 停止所有传送带")
                trans_controller.stop_trans()
            elif key == ord('d'):
                print("[手动指令] 打开挡板")
                trans_controller.open_gate()
            elif key == ord('c'):
                print("[手动指令] 关闭挡板")
                trans_controller.close_gate()

            # 持续显示文本提示当前是手动模式
            cv2.putText(frame, "MANUAL MODE", (frame.shape[1] - 250, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

        # --- 如果是自动模式 ---
        if auto_mode:
            results = model.predict(frame, imgsz=320, verbose=False)
            detections = results[0].boxes

            lowest_detection = None;
            max_y2 = -1
            if len(detections) > 0:
                for box in detections:
                    _, _, _, y2 = box.xyxy[0].tolist()
                    if y2 > max_y2: max_y2 = y2; lowest_detection = box

            belts_to_move = []
            speed_to_use = 1
            if lowest_detection:
                object_box = lowest_detection.xyxy[0].tolist()
                belts_to_move = trans_controller.find_belts_with_significant_overlap(object_box)
                if max_y2 > GATE_LINE_Y: speed_to_use = 2

            # --- 核心：执行传送带运动，但不发送分类 ---
            if belts_to_move:
                trans_controller.send_strategy(belts_to_move, speed=speed_to_use)
            else:
                trans_controller.stop_trans()

            # --- 在终端打印模拟结果 ---
            print("\n--- 自动模式 ---")
            if lowest_detection:
                class_id = int(lowest_detection.cls[0])
                class_name = results[0].names.get(class_id, "未知类别")
                confidence = float(lowest_detection.conf[0])
                print(f"识别到最靠下的物体: 【{class_name}】 (置信度: {confidence:.2f})")
                if belts_to_move:
                    print(f"运动指令已发送: 启动传送带 {belts_to_move}，速度: {speed_to_use}")
                else:
                    print("运动指令已发送: 停止传送带")
            else:
                print("当前画面无物体，运动指令已发送: 停止传送带")

            # 在画面上绘制所有检测框
            for box in detections:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                class_id = int(box.cls[0]);
                class_name = results[0].names.get(class_id, "未知");
                conf = float(box.conf[0])
                label = f"{class_name} {conf:.2f}"
                is_controlled = (
                            lowest_detection is not None and box.xyxy[0].tolist() == lowest_detection.xyxy[0].tolist())
                color = (0, 255, 0) if is_controlled else (255, 0, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # 统一的可视化部分
        cv2.line(frame, (0, GATE_LINE_Y), (frame.shape[1], GATE_LINE_Y), (0, 255, 255), 2)
        cv2.putText(frame, "GATE Line", (10, GATE_LINE_Y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # 显示最终画面
        cv2.imshow("Interactive Model and Hardware Test", frame)

    # 释放资源
    cap.release()
    cv2.destroyAllWindows()
    # 确保退出时传送带是停止的
    trans_controller.stop_trans()
    trans_controller.shutdown()
    print("\n--- 测试结束 ---")


if __name__ == '__main__':
    main()