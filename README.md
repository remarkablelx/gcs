# 🗑️ 2025年中国大学生工程实践与创新能力大赛 - 生活垃圾智能分类赛项

<div align="center">

![GitHub](https://img.shields.io/badge/🗑️比赛-中国大学生工程实践与创新能力大赛-blue)

![奖项](https://img.shields.io/badge/🏆奖项-重庆市省赛第一|全国总决赛一等奖-red)

![技术](https://img.shields.io/badge/🚀技术-YOLOv11|PySide6|ONNX-green)

</div>

## 🏆 项目简介
本项目为智能垃圾桶的代码仓库，包含：
- **垃圾分类模型训练与推理** (基于YOLOv11n)
- **上位机交互系统** (基于Pyside6和Serial通信)

## 📂 项目结构
```

./

│ 📄 amcap v3.0.9.exe    # 🎥 摄像头调试工具
│ 📄 requirements.txt    # 📦 Python依赖库
│
├─🧠 garbage_train/      # 🤖 模型训练和转换模块
│ │ 📄 convert.py        # 🔄 模型格式转换（pt -> onnx）
│ │ 📄 dataset.yaml      # 📊 数据集配置
│ │ 📄 data_copy.py      # ⎘ 数据集复制工具
│ │ 📄 data_extension.py # ➕ 数据集增强脚本
│ │ 📄 garbage_type.txt  # 🏷️ 垃圾类别标签
│ │ 📄 infer_label.py    # 🏷️ 标签推理工具
│ │ 📄 modify_file_name.py # ✏️ 文件名修改工具
│ │ 📄 random_pick.py    # 🎲 划分训练集和验证集
│ │ 📄 README.md         # 📝 打标签和模型训练全过程说明
│ │ 📄 relabel_tool.py   # 🔖 重新标注qt工具
│ │ 📄 train.py          # 🏋️ 训练脚本
│ │ 📄 yolo11n.pt        # ⚙️ YOLOv11预训练权重
│ │ 📄 yolov8n.pt        # ⚙️ YOLOv8预训练权重
│ │
│ └─🗃️ data/
│  └─dataset_refine/
│   ├─📂 images/
│    └─📂 train/     # 🖼️ 训练图片
│   └─📂 labels/
│    └─📂 train/     # 📝 训练标签
│
└─💻 wobudaoa/                 # 🖥️ 上位机系统
│   📄 coordinate_picker.py    # 🎯 坐标提取工具
│   📄 visualize_layout.py     # 🎨 布局可视化
│   📄 debug_headless.py       # 🐛 无界面调试模式
│   📄 model_test.py           # 🧪 模型测试脚本
│   📄 logic_thread.py         # 🤔 视觉处理线程（测试）
│   📄 trans_test.py           # 🧪 通信协议（测试）
│   📄 qt_test.py              # 🧪 主界面逻辑（测试）
│   📄 yolo_thread.py          # 👁️ 视觉处理线程
│   📄 yolo_thread_chusai.py   # 🏆 视觉处理线程（初赛专用）
│   📄 trans.py                # 🔄 通信协议
│   📄 qt_backend.py           # 🖌️ 主界面逻辑
│
├─📂 backups/
│ ├─📂 84决赛前测试单垃圾不改动/
│ │ 📄 qt_backend.py
│ │ 📄 trans.py
│ │ 📄 yolo_thread_chusai.py
│ │
│ └─📂 84决赛前调试多垃圾稳定能运行决策/
│   📄 logic_thread.py
│   📄 qt_test.py
│   📄 trans_test.py
│
├─📂 camera/
│   📄 combine.py          # 🎥 拍照+模型推理+可视化
│
├─📂 img/
│   📄 cover.jpg           # 🖼️ 封面图
│   📄 cqu.png             # 🏫 校徽LOGO
│   📄 garbageicon.png     # 🗑️ 垃圾图标
│   📄 logo.png            # 🔷 项目LOGO
│
├─📂 model/
│   📄 test82_refine_ex.onnx # 🧠 优化模型v82
│   📄 test83_refine_ex.onnx # 🧠 优化模型v83
│
└─📂 video/
    📄 garbage.mp4    # 📹 演示视频
```

## 🚀 快速开始

以下命令从仓库根目录运行。建议使用 Python 3.11 和独立虚拟环境。

### 🧪 无硬件自检

只需安装轻量依赖即可测试串口协议、传送带几何和数据脚本。测试使用模拟串口及临时数据，不启动摄像头、Qt 或模型训练。

```bash
python -m pip install pytest pyserial numpy PyYAML
python -B -m pytest -p no:cacheprovider tests/
```

### 💻 启动上位机

```bash
python -m pip install -r requirements.txt
```

默认串口为 `/dev/my_uart`，波特率为 `9600`。按设备实际配置修改当前终端的环境变量。例如在 Linux 下执行

```bash
export GCS_UART_PORT=/dev/ttyUSB0
export GCS_UART_BAUDRATE=9600
```

Windows PowerShell 下可用 `$env:GCS_UART_PORT = "COM3"` 和 `$env:GCS_UART_BAUDRATE = "9600"`。也可在代码中传入 `TransBelt(port="COM3", baudrate=115200)`。波特率参数为默认值 9600 时会读取环境变量。

启动前请检查摄像头、串口权限和机构安全。连接成功后会向下位机发送关闭挡板指令。

```bash
python wobudaoa/qt_backend.py
```

### 🧠 数据准备与训练

每个脚本都支持 `--help`。默认路径以脚本位置为准，命令行指定的相对路径以当前目录为准。仓库样本只提供 `train`。以下命令将图片和标签复制到新目录，并生成与 `dataset.yaml` 匹配的训练集和验证集。

```bash
python garbage_train/data_copy.py --factor 1 --split-ratio 0.8 --seed 42 --output-dir garbage_train/outputs/augmented
```

也可以选择增强流程。为避免两种 OpenCV 包共用 `cv2`，在**单独的增强环境**中运行下面两条命令。两种流程默认示例使用同一输出目录，请二选一。脚本会拒绝写入非空目录。

```bash
python -m pip install -r garbage_train/requirements-augment.txt
python garbage_train/data_extension.py --factor 10 --split-ratio 0.8 --seed 42
```

`--seed` 控制数据划分。复制多份或增强后再划分，可能让同一原图的变体进入两个集合。评估泛化能力时建议用 `--factor 1` 先划分，单独保留验证集。

回到安装了根目录依赖的环境后，按需训练和导出。重复训练时请把 `--model` 指向对应训练目录的最佳权重。

```bash
python garbage_train/train.py --data garbage_train/dataset.yaml --epochs 150
python garbage_train/convert.py --model garbage_train/runs/detect/train/weights/best.pt --imgsz 320
```

### 🏷️ 其他数据工具

```bash
# 为副本加前缀，再将其中 15% 的成对样本移到同级 val
python garbage_train/modify_file_name.py --prefix refine_
python garbage_train/random_pick.py --pick-rate 0.15 --seed 42

# 生成预测标签，用 Qt 校对，保存时写回指定的标签目录
python garbage_train/infer_label.py --conf 0.4 --device cpu
python garbage_train/relabel_tool.py --labels-dir garbage_train/outputs/predicted_labels
```

`random_pick.py` 会移动所选文件，指定自定义目录时请使用副本。详见[数据标注与训练说明](garbage_train/README.md)。

### 📦 大文件维护

后续版本可将演示视频和模型权重发布到 GitHub Releases，在这里列出版本、下载链接、SHA-256 校验值和文件放置路径。迁移前保留现有文件，历史清理需另行评估。

## 📜 许可协议
本项目采用 [MIT License](LICENSE)

---
<div align="center">
  <img src="wobudaoa/img/logo.png" width="200">
  <br>
  <em>重庆大学工创赛团队 <span style="display: inline-block;
                                  font-size: 16px;
                                  font-weight: bold;
                                  color: white;
                                  background: linear-gradient(90deg, #ff512f, #dd2476);
                                  border-radius: 8px;
                                  padding: 2px 8px;
                                  box-shadow: 2px 2px 5px rgba(0,0,0,0.5);">我不到啊</span>  
@2025</em>
</div>