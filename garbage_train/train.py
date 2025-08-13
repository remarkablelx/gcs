from multiprocessing import Process, freeze_support, set_start_method
from ultralytics import YOLO


# model = YOLO("yolo11s.pt")
model = YOLO("yolo11n.pt")
# model = YOLO(r"E:\大学学习资料\上课\竞赛\2025年中国大学生工程实践与创新能力大赛\智能垃圾桶\garbage_train\runs\detect\train\weights\last.pt")  # Load a pre-trained model

def train():
    results = model.train(
        data="dataset.yaml",
        epochs=150,  # 设置新的总epoch数
        # lr0=0.0005,  # 使用更低的学习率
        # lrf=0.00005,  # 最终学习率
        # batch=16,
        # imgsz=640,
        # optimizer='AdamW'  # 明确指定优化器
    )

    print("训练结束")
    # print("新训练结束")
    # print("增量训练结束")

if __name__ == '__main__':
    # For spawn and forkserver methods, use freeze_support
    freeze_support()

    # Set the start method if not using default
    set_start_method('spawn')

    # Now create and start the process
    p = Process(target=train)
    p.start()
    p.join()

