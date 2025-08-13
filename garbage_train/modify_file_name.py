# 假如我需要对文件夹里面的文件进行重命名，就是加前缀，怎么操作，
# 比如我要对E:\大学学习资料\上课\竞赛\2025年中国大学生工程实践与创新能力大赛\智能垃圾桶\garbage_train\data\test728\images\train
# 和E:\大学学习资料\上课\竞赛\2025年中国大学生工程实践与创新能力大赛\智能垃圾桶\garbage_train\data\test728\labels\train
# 下的图片和标签文件进行重命名，加上前缀“test728_”，然后复制保存在另外一个文件夹中，那么可以使用Python脚本来实现这个功能。以下是一个示例脚本：

import os
import shutil
def rename_and_copy_files(src_images, src_labels, dest_images, dest_labels, prefix):
    # Ensure destination directories exist
    os.makedirs(dest_images, exist_ok=True)
    os.makedirs(dest_labels, exist_ok=True)

    # Rename and copy image files
    for filename in os.listdir(src_images):
        if filename.endswith(('.jpg', '.jpeg', '.png')):  # Add more extensions if needed
            new_name = prefix + filename
            shutil.copy(os.path.join(src_images, filename), os.path.join(dest_images, new_name))

    # Rename and copy label files
    for filename in os.listdir(src_labels):
        if filename.endswith('.txt'):  # Assuming labels are in .txt format
            new_name = prefix + filename
            shutil.copy(os.path.join(src_labels, filename), os.path.join(dest_labels, new_name))
# Example usage

src_images = r'E:\大学学习资料\上课\竞赛\2025年中国大学生工程实践与创新能力大赛\智能垃圾桶\garbage_train\data\test728\images\train'
src_labels = r'E:\大学学习资料\上课\竞赛\2025年中国大学生工程实践与创新能力大赛\智能垃圾桶\garbage_train\data\test728\labels\train'
dest_images = r'E:\大学学习资料\上课\竞赛\2025年中国大学生工程实践与创新能力大赛\智能垃圾桶\garbage_train\data\test728\images\renamed'
dest_labels = r'E:\大学学习资料\上课\竞赛\2025年中国大学生工程实践与创新能力大赛\智能垃圾桶\garbage_train\data\test728\labels\renamed'
prefix = 'test728_'
rename_and_copy_files(src_images, src_labels, dest_images, dest_labels, prefix)
