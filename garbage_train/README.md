### 这里是garbage打标签训练流程
### 1. 准备数据
拍照并且下载到本地，使用`makesense`进行标注，选择`Object Detection`，
使用如下的顺序（或者导入类别文件）输入标签：
```
0: recycle
1: harmful
2: kitchen
3: others
``` 

标注完成后，导出为`YOLO`格式，导出后会生成一个包含`labels`的文件夹，里面是标注好的图片的标签和坐标。

### 2. 修改文件名并且合并
执行[modify_file_name.py](modify_file_name.py)
### 3. 数据增强（与3选择一种就行，且都进行了训练集验证集划分）
执行[data_extension.py](data_extension.py)

### 4. 数据复制（与2选择一种就行，且都进行了训练集验证集划分）
修改[data_copy.py](data_copy.py)的路径（最好使用绝对路径），然后直接运行

### 5. 准备训练文件
修改[dataset.yaml](dataset.yaml)的路径（最好使用绝对路径），可以适当修改不同训练参数
### 6. 训练
执行[train.py](train.py)
### 7. 模型转换
执行[convert.py](convert.py)，将训练好的模型转换为`ONNX`格式
### 8. 批量处理
[infer_label.py](infer_label.py)
### 9. 重新打标签qt工具
[relabel_tool.py](relabel_tool.py)