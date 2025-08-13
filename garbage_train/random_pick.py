from pathlib import Path
import random

img_path = Path(
    R"E:\大学学习资料\上课\竞赛\第九届2024年重庆市大学生工程实践与创新能力大赛\智能垃圾桶\garbage-brand-new\data\test719_fewdata\images\train")

label_path = Path(
    R"E:\大学学习资料\上课\竞赛\第九届2024年重庆市大学生工程实践与创新能力大赛\智能垃圾桶\garbage-brand-new\data\test719_fewdata\labels\train")


pick_rate = 0.15


imgs = list(img_path.iterdir())
labels = list(label_path.iterdir())
num = len(imgs)
pick_num = int(num * pick_rate)

ids = random.sample(range(num), pick_num)
for id in range(num):
    if (id in ids):
        new_path = img_path / '..' / 'val' / imgs[id].name
        imgs[id].rename(new_path)
        new_path = label_path / '..' / 'val' / labels[id].name
        labels[id].rename(new_path)
        # else:
        # new_path = img_path / 'train' / imgs[id].name
        # imgs[id].rename(new_path)
        # new_path = label_path / 'train' / labels[id].name
        # labels[id].rename(new_path)
