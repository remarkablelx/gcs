import cv2
import numpy as np

# --- 全局变量 ---
top_points = []
bottom_points = []
current_mode = 'top'  # 当前标记模式: 'top' 或 'bottom'
current_mouse_pos = (0, 0)


def mouse_callback(event, x, y, flags, param):
    """
    鼠标事件的回调函数
    """
    global current_mouse_pos, top_points, bottom_points, current_mode

    # 更新鼠标的当前位置
    current_mouse_pos = (x, y)

    # 如果是左键单击事件
    if event == cv2.EVENT_LBUTTONDOWN:
        # 根据当前模式，将点添加到对应的列表
        if current_mode == 'top':
            top_points.append((x, y))
            print(f"上排坐标点已记录 (Top): ({x}, {y})")
        else:  # current_mode == 'bottom'
            bottom_points.append((x, y))
            print(f"下排坐标点已记录 (Bottom): ({x}, {y})")


def main():
    """主函数"""
    global current_mode  # 声明需要修改全局变量

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[错误] 无法打开摄像头。请检查摄像头是否连接正确或被占用。")
        return

    # 创建一个窗口并绑定鼠标回调函数
    window_name = 'Coordinate Picker - (S: Switch | C: Clear | Q: Quit)'
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)

    # 更新说明文字
    print("--- 坐标拾取工具已启动 ---")
    print("默认开始标记【上排】的点 (Top Points)。")
    print("左键点击来选择并记录一个点。")
    print("按 's' 键切换到标记【下排】的点 (Bottom Points)。")
    print("按 'c' 键可以清除所有已记录的点。")
    print("按 'q' 键退出程序并输出结果。")
    print("---------------------------------")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[错误] 无法读取视频帧。")
            break

        display_frame = frame.copy()

        # 1. 在左上角显示当前模式
        mode_text = f"MODE: Marking {current_mode.upper()} Points"
        color = (0, 255, 0) if current_mode == 'top' else (0, 165, 255)
        cv2.putText(display_frame, mode_text, (10, 30), cv2.FONT_HERSHEY_DUPLEX, 0.7, color, 2)

        # 2. 绘制所有已点击的点
        # 绘制上排点 (蓝色)
        for i, point in enumerate(top_points):
            cv2.circle(display_frame, point, 5, (255, 100, 100), -1)
            cv2.putText(display_frame, f"T{i + 1}", (point[0] + 10, point[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        # 绘制下排点 (红色)
        for i, point in enumerate(bottom_points):
            cv2.circle(display_frame, point, 5, (100, 100, 255), -1)
            cv2.putText(display_frame, f"B{i + 1}", (point[0] + 10, point[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        # 3. 绘制跟随鼠标的实时十字准星和坐标
        mx, my = current_mouse_pos
        cv2.line(display_frame, (mx, 0), (mx, frame.shape[0]), (0, 255, 0), 1)
        cv2.line(display_frame, (0, my), (frame.shape[1], my), (0, 255, 0), 1)
        coord_text = f"({mx}, {my})"
        cv2.putText(display_frame, coord_text, (mx + 15, my - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # 显示最终的画面
        cv2.imshow(window_name, display_frame)

        # 等待按键事件
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("\n--- 程序退出 ---")
            break
        elif key == ord('c'):
            top_points.clear()
            bottom_points.clear()
            current_mode = 'top'  # 清除后重置为 top 模式
            print("所有已记录的点已清除，已重置为标记【上排】模式。")
        elif key == ord('s'):
            if current_mode == 'top':
                current_mode = 'bottom'
                print("\n>> 已切换到标记【下排】的点 <<")
            else:
                current_mode = 'top'
                print("\n>> 已切换到标记【上排】的点 <<")

    cap.release()
    cv2.destroyAllWindows()

    # --- 按照指定格式输出最终结果 ---
    print("\n--- 格式化坐标点输出 ---")
    # 使用 f-string 直接打印列表，会自动生成您需要的格式
    print(f"top_points = {top_points}")
    print(f"bottom_points = {bottom_points}")


if __name__ == '__main__':
    main()