import cv2
import numpy as np

# --- 1. 整理您提供的坐标数据 ---

# 从左到右的上边角点 (8个点)
top_points = [
    (144, 63), (190, 69), (233, 71), (278, 71),
    (324, 70), (372, 74), (415, 77), (459, 76)
]

# 从左到右的下边角点 (8个点)
bottom_points = [
    (61, 419), (123, 423), (191, 423), (261, 425),
    (334, 418), (402, 420), (463, 420), (530, 403)
]

# --- 2. 根据角点定义7根传送带 ---
# 每根传送带由4个点定义：左上, 右上, 右下, 左下
belts_corners = []
for i in range(7):
    belt = [
        top_points[i],  # 左上角 (Top-Left)
        top_points[i + 1],  # 右上角 (Top-Right)
        bottom_points[i + 1],  # 右下角 (Bottom-Right)
        bottom_points[i]  # 左下角 (Bottom-Left)
    ]
    belts_corners.append(belt)


# --- 3. 可视化函数 ---
def visualize_belts(width=640, height=480):
    """创建一个黑色画布，并在上面绘制出所有传送带的轮廓和编号"""

    # 创建一个黑色的画布
    canvas = np.zeros((height, width, 3), dtype="uint8")

    # 遍历每一根传送带并绘制
    for i, corners in enumerate(belts_corners):

        # 将坐标点转换为Numpy数组格式，以便OpenCV使用
        pts = np.array(corners, np.int32)

        # 绘制传送带的多边形轮廓 (黄色，厚度为2)
        cv2.polylines(canvas, [pts], isClosed=True, color=(0, 255, 255), thickness=2)

        # 计算多边形的中心，以便放置编号文本
        M = cv2.moments(pts)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            # 在中心位置写上传送带的编号 (1 到 7)
            cv2.putText(canvas, str(i + 1), (cx - 10, cy + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # 显示绘制好的布局图
    cv2.imshow("Conveyor Belt Layout (Press any key to close)", canvas)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# --- 4. 核心逻辑：判断点在哪根传送带上 ---
def find_belt_for_point(point_xy):
    """
    输入一个点的坐标 (x, y)，返回它所在的传送带编号 (1-7)。
    如果没有落在任何传送带上，则返回 -1。
    """
    for i, corners in enumerate(belts_corners):
        # 将传送带的角点转换为Numpy数组
        contour = np.array(corners, np.int32)

        # 使用OpenCV的 pointPolygonTest 函数来判断点是否在多边形内部
        # result > 0: 点在内部
        # result = 0: 点在边上
        # result < 0: 点在外部
        result = cv2.pointPolygonTest(contour, point_xy, False)

        if result >= 0:
            return i + 1  # 返回传送带编号 (1到7)

    return -1  # 点不属于任何传送带


if __name__ == '__main__':
    # --- 主程序入口 ---

    # 首先，可视化你的传送带布局，请检查它是否正确
    visualize_belts()

    # 然后，我们可以测试一下判断逻辑
    print("\n--- 测试点在哪个传送带上 ---")

    # 模拟一个垃圾的中心点坐标
    test_point_1 = (250, 250)
    belt_number_1 = find_belt_for_point(test_point_1)
    if belt_number_1 != -1:
        print(f"测试点 {test_point_1} 在第 {belt_number_1} 根传送带上。")
    else:
        print(f"测试点 {test_point_1} 不在任何传送带上。")

    test_point_2 = (440, 300)
    belt_number_2 = find_belt_for_point(test_point_2)
    if belt_number_2 != -1:
        print(f"测试点 {test_point_2} 在第 {belt_number_2} 根传送带上。")
    else:
        print(f"测试点 {test_point_2} 不在任何传送带上。")

    test_point_3 = (100, 100)  # 这个点应该在所有传送带的外部
    belt_number_3 = find_belt_for_point(test_point_3)
    if belt_number_3 != -1:
        print(f"测试点 {test_point_3} 在第 {belt_number_3} 根传送带上。")
    else:
        print(f"测试点 {test_point_3} 不在任何传送带上。")