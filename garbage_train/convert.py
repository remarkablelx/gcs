from ultralytics import YOLO

# Load the YOLOv8 model
model = YOLO(R'E:\大学学习资料\上课\竞赛\2025年中国大学生工程实践与创新能力大赛\智能垃圾桶\garbage_train\runs\detect\83ex13_150epoch\weights\best.pt')

# Export the model to ONNX format
model.export(format="onnx", imgsz=320)