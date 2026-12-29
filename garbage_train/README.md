# 🏷️ 垃圾检测数据标注与训练

安装和命令示例见[项目快速开始](../README.md#-快速开始)。以下路径以 `garbage_train/` 为基准。

1. 在 makesense 中选择 Object Detection，按 [dataset.yaml](dataset.yaml) 的 **13 个细分类别**标注并导出 YOLO 格式。中文名称见 [garbage_type.txt](garbage_type.txt)。下位机使用的四种投放类别由上位机映射，不能直接用作这套模型的标签编号。
2. 将图片和同名的 `.txt` 放在数据集的 `images/train`、`labels/train`。每个目标占一行，依次为类别编号、归一化中心坐标和宽高。默认输入为 `data/dataset_refine/`。
3. 可选用 `modify_file_name.py` 加前缀并复制到 `outputs/renamed/`，再用 `random_pick.py` 从副本移出验证集。也可以用 `infer_label.py` 生成预测标签，再用 `relabel_tool.py` 校对。预测标签默认保存在 `outputs/predicted_labels/`，不会自动合并到训练集。
4. `data_copy.py` 默认输出到 `outputs/copied/`，`data_extension.py` 默认输出到 `outputs/augmented/`。两者均支持 `--dataset-dir` 和 `--output-dir`，只处理输入目录下的训练样本。若已留出验证集，可用 `--split-ratio 1` 只扩充训练集，并在 YAML 中将 `val` 指向留出的图片目录。
5. 检查 YAML 中的 `train` 与 `val`，路径相对于 YAML 文件。用 `train.py` 训练，默认使用随仓库提供的 `yolo11n.pt`。用 `convert.py --model <最佳权重路径>` 导出 ONNX。
