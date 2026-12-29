import argparse
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
IMAGE_DIR = BASE / "data/dataset_refine/images/train"
LABEL_DIR = BASE / "outputs/predicted_labels"
CLASS_FILE = BASE / "garbage_type.txt"


def parse_args():
    parser = argparse.ArgumentParser(description="用 Qt 检查和修改 YOLO 标签，保存时写回指定标签目录",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--images-dir", type=Path, default=IMAGE_DIR, help="图片目录")
    parser.add_argument("--labels-dir", type=Path, default=LABEL_DIR, help="标签目录")
    parser.add_argument("--class-file", type=Path, default=CLASS_FILE, help="类别名称文件")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    IMAGE_DIR, LABEL_DIR, CLASS_FILE = args.images_dir, args.labels_dir, args.class_file

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QVBoxLayout, QHBoxLayout,
    QRadioButton, QGroupBox, QPushButton, QStatusBar, QGridLayout, QButtonGroup
)
from PySide6.QtGui import QPixmap, QPainter, QPen, QColor, QFont, QKeySequence, QShortcut
from PySide6.QtCore import Qt, QSize

# --- 可自定义的显示配置 ---
BOX_COLOR = QColor(0, 255, 0, 200)
SELECTED_BOX_COLOR = QColor(255, 0, 0, 255)
TEXT_COLOR = QColor(255, 255, 0)
BOX_TEXT_FONT_SIZE = 20  # 图像上标签的字体大小
RADIO_BUTTON_FONT_SIZE = 11  # 四周单选框的字体大小
RADIO_INDICATOR_SIZE = 20  # 单选框圆圈的大小 (像素)


class ImageLabel(QLabel):
    """自定义QLabel以处理鼠标点击事件"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.parent.select_box_at(event.pos())


class LabelingApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLO 标签修改工具 (Z/C: 切换框, A/D: 切换图片, 空格: 保存并切换)")
        self.setGeometry(100, 100, 1600, 900)

        self.image_paths = []
        self.class_names = []
        self.current_index = -1
        self.bboxes = []
        self.selected_box_index = -1
        self.base_pixmap = QPixmap()
        self.radio_buttons = []

        # *** Bug修复：创建一个统一的按钮组来管理所有单选框，确保互斥性 ***
        self.radio_button_group = QButtonGroup(self)

        self.init_ui()
        self.load_class_names()
        self.load_file_list()

        if self.image_paths:
            self.load_image_by_index(0)

        self.setup_shortcuts()

    def init_ui(self):
        main_widget = QWidget()
        main_grid = QGridLayout(main_widget)
        self.setCentralWidget(main_widget)

        self.top_panel = QGroupBox("有害垃圾")
        self.left_panel = QGroupBox("可回收物")
        self.right_panel = QGroupBox("厨余垃圾")
        self.bottom_panel = QGroupBox("其他垃圾")

        self.top_layout = QHBoxLayout(self.top_panel)
        self.left_layout = QVBoxLayout(self.left_panel)
        self.right_layout = QVBoxLayout(self.right_panel)
        self.bottom_layout = QHBoxLayout(self.bottom_panel)

        self.image_label = ImageLabel(self)
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(640, 480)

        main_grid.addWidget(self.top_panel, 0, 1)
        main_grid.addWidget(self.left_panel, 1, 0)
        main_grid.addWidget(self.image_label, 1, 1)
        main_grid.addWidget(self.right_panel, 1, 2)
        main_grid.addWidget(self.bottom_panel, 2, 1)

        save_button = QPushButton("保存并切换 (空格)")
        save_button.clicked.connect(self.save_and_next)

        bottom_right_widget = QWidget()
        bottom_right_layout = QVBoxLayout(bottom_right_widget)
        bottom_right_layout.addStretch()
        bottom_right_layout.addWidget(save_button)
        main_grid.addWidget(bottom_right_widget, 2, 2)

        main_grid.setRowStretch(1, 1)
        main_grid.setColumnStretch(1, 1)

        self.setStatusBar(QStatusBar(self))

    def setup_shortcuts(self):
        QShortcut(QKeySequence(Qt.Key_A), self, self.prev_image)
        QShortcut(QKeySequence(Qt.Key_D), self, self.next_image)
        QShortcut(QKeySequence(Qt.Key_Space), self, self.save_and_next)
        QShortcut(QKeySequence(Qt.Key_Q), self, self.select_previous_box)
        QShortcut(QKeySequence(Qt.Key_E), self, self.select_next_box)

    def load_class_names(self):
        if not CLASS_FILE.exists():
            self.statusBar().showMessage(f"错误: 类别文件未找到 {CLASS_FILE}")
            return

        with open(CLASS_FILE, 'r', encoding='utf-8') as f:
            self.class_names = [line.split(':', 1)[1].strip() for line in f if ':' in line]

        font = QFont()
        font.setPointSize(RADIO_BUTTON_FONT_SIZE)

        for i, name in enumerate(self.class_names):
            rb = QRadioButton(f"{i}: {name}")
            rb.setFont(font)
            rb.toggled.connect(self.on_radio_button_toggled)

            # *** Bug修复：将按钮添加到统一的逻辑组中 ***
            self.radio_button_group.addButton(rb)

            if i <= 2:
                self.top_layout.addWidget(rb)
            elif 3 <= i <= 6:
                self.left_layout.addWidget(rb)
            elif 7 <= i <= 9:
                self.right_layout.addWidget(rb)
            else:
                self.bottom_layout.addWidget(rb)

            self.radio_buttons.append(rb)

    def load_file_list(self):
        if not IMAGE_DIR.is_dir() or not LABEL_DIR.is_dir():
            self.statusBar().showMessage("错误: 图片或标签目录不存在")
            return

        for img_path in sorted(IMAGE_DIR.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            label_path = LABEL_DIR / f"{img_path.stem}.txt"
            if label_path.exists():
                self.image_paths.append(img_path)

        self.statusBar().showMessage(f"加载了 {len(self.image_paths)} 张带标签的图片")

    def load_image_by_index(self, index):
        if not (0 <= index < len(self.image_paths)):
            return

        self.current_index = index
        self.selected_box_index = -1
        self.bboxes.clear()

        img_path = self.image_paths[self.current_index]
        self.base_pixmap = QPixmap(str(img_path))

        label_path = LABEL_DIR / f"{img_path.stem}.txt"
        with open(label_path, 'r') as f:
            for line in f.readlines():
                parts = line.strip().split()
                if len(parts) == 5:
                    class_id = int(parts[0])
                    x_center, y_center, width, height = map(float, parts[1:])
                    self.bboxes.append({
                        'class_id': class_id,
                        'coords': [x_center, y_center, width, height]
                    })

        self.update_display()
        self.update_status_bar()

    def update_display(self):
        if self.base_pixmap.isNull():
            return

        pixmap = self.base_pixmap.copy()
        painter = QPainter(pixmap)

        img_w, img_h = pixmap.width(), pixmap.height()

        for i, bbox in enumerate(self.bboxes):
            x_center, y_center, w, h = bbox['coords']
            px_x = (x_center - w / 2) * img_w
            px_y = (y_center - h / 2) * img_h
            px_w = w * img_w
            px_h = h * img_h

            pen = QPen()
            pen.setWidth(2)
            if i == self.selected_box_index:
                pen.setColor(SELECTED_BOX_COLOR)
            else:
                pen.setColor(BOX_COLOR)
            painter.setPen(pen)
            painter.drawRect(int(px_x), int(px_y), int(px_w), int(px_h))

            class_id = bbox['class_id']
            label_text = f"{class_id}: {self.class_names[class_id]}"

            painter.setPen(QPen(TEXT_COLOR))
            font = QFont()
            font.setPointSize(BOX_TEXT_FONT_SIZE)
            font.setBold(True)
            painter.setFont(font)

            text_metrics = painter.fontMetrics()
            text_width = text_metrics.horizontalAdvance(label_text)
            text_height = text_metrics.height()

            bg_rect_x = int(px_x)
            bg_rect_y = int(px_y) - text_height

            if bg_rect_y < 0:
                bg_rect_y = int(px_y)

            painter.fillRect(bg_rect_x, bg_rect_y, text_width + 4, text_height, QColor(0, 0, 0, 150))
            painter.drawText(bg_rect_x + 2, bg_rect_y + text_metrics.ascent(), label_text)

        painter.end()
        self.image_label.setPixmap(pixmap.scaled(self.image_label.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                                 Qt.TransformationMode.SmoothTransformation))

    def update_status_bar(self):
        filename = self.image_paths[self.current_index].name
        self.statusBar().showMessage(f"文件: {filename}  ({self.current_index + 1} / {len(self.image_paths)})")

    def select_box_at(self, pos):
        scaled_pixmap = self.image_label.pixmap()
        if not scaled_pixmap: return

        label_w, label_h = self.image_label.width(), self.image_label.height()
        pixmap_w, pixmap_h = scaled_pixmap.width(), scaled_pixmap.height()
        offset_x = (label_w - pixmap_w) / 2
        offset_y = (label_h - pixmap_h) / 2
        real_x = pos.x() - offset_x
        real_y = pos.y() - offset_y

        if not (0 <= real_x < pixmap_w and 0 <= real_y < pixmap_h): return

        img_w, img_h = self.base_pixmap.width(), self.base_pixmap.height()

        found = False
        for i, bbox in reversed(list(enumerate(self.bboxes))):
            x_center, y_center, w, h = bbox['coords']
            px_x1 = (x_center - w / 2) * img_w
            px_y1 = (y_center - h / 2) * img_h
            px_x2 = (x_center + w / 2) * img_w
            px_y2 = (y_center + h / 2) * img_h
            click_x_on_img = (real_x / pixmap_w) * img_w
            click_y_on_img = (real_y / pixmap_h) * img_h

            if px_x1 <= click_x_on_img <= px_x2 and px_y1 <= click_y_on_img <= px_y2:
                self.selected_box_index = i
                self.update_radio_buttons()
                found = True
                break

        if not found:
            self.selected_box_index = -1

        self.update_display()

    def update_radio_buttons(self):
        if self.selected_box_index != -1:
            class_id = self.bboxes[self.selected_box_index]['class_id']
            if 0 <= class_id < len(self.radio_buttons):
                target_rb = self.radio_buttons[class_id]

                # 临时屏蔽信号，防止在程序设置状态时触发toggled事件
                self.radio_button_group.blockSignals(True)
                target_rb.setChecked(True)
                self.radio_button_group.blockSignals(False)

    def on_radio_button_toggled(self, checked):
        if checked and self.selected_box_index != -1:
            sender = self.sender()
            new_class_id = self.radio_buttons.index(sender)
            self.bboxes[self.selected_box_index]['class_id'] = new_class_id
            self.update_display()

    def save_labels(self):
        if not self.bboxes: return
        img_path = self.image_paths[self.current_index]
        label_path = LABEL_DIR / f"{img_path.stem}.txt"
        with open(label_path, 'w') as f:
            for bbox in self.bboxes:
                class_id = bbox['class_id']
                x, y, w, h = bbox['coords']
                f.write(f"{class_id} {x} {y} {w} {h}\n")
        self.statusBar().showMessage(f"已保存: {label_path.name}", 3000)

    def next_image(self):
        if self.image_paths:
            self.load_image_by_index((self.current_index + 1) % len(self.image_paths))

    def prev_image(self):
        if self.image_paths:
            self.load_image_by_index((self.current_index - 1 + len(self.image_paths)) % len(self.image_paths))

    def save_and_next(self):
        self.save_labels()
        self.next_image()

    def select_next_box(self):
        if not self.bboxes: return
        self.selected_box_index = (self.selected_box_index + 1) % len(self.bboxes)
        self.update_radio_buttons()
        self.update_display()

    def select_previous_box(self):
        if not self.bboxes: return
        self.selected_box_index = (self.selected_box_index - 1 + len(self.bboxes)) % len(self.bboxes)
        self.update_radio_buttons()
        self.update_display()

    def resizeEvent(self, event):
        self.update_display()
        super().resizeEvent(event)


if __name__ == '__main__':
    app = QApplication([sys.argv[0]])

    app.setStyleSheet(f"""
        QRadioButton::indicator {{
            width: {RADIO_INDICATOR_SIZE}px;
            height: {RADIO_INDICATOR_SIZE}px;
        }}
    """)

    window = LabelingApp()
    window.show()
    sys.exit(app.exec())
