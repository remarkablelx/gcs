# qt_backend.py

import sys
import numpy as np
import cv2

from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QTableWidgetItem, QTableWidget, QHeaderView,
    QStackedLayout
)
from PySide6.QtCore import QTimer, QEvent, Qt, QThread, Signal
from PySide6.QtGui import QIcon, QPainter, QPixmap, QImage
from PySide6.QtCharts import (
    QChartView, QChart, QBarSeries, QBarSet, QBarCategoryAxis, QValueAxis,
)
from logic_thread import Yolo_Thread
from trans_test import TransBelt


def get_resource_path(relative_path):
    return relative_path


class HardwareMonitorThread(QThread):
    full_status_updated = Signal(list)

    def __init__(self, trans_controller: TransBelt):
        super().__init__();
        self.trans = trans_controller;
        self.timer = None;
        self._is_running = False

    def run(self):
        self._is_running = True;
        self.timer = QTimer();
        self.timer.timeout.connect(self.check_full_status);
        self.timer.start(1000);
        self.exec()

    def check_full_status(self):
        if not self.trans.is_connected(): self.full_status_updated.emit([False, False, False, False]); return
        self.full_status_updated.emit(self.trans.get_full_status())

    def stop(self):
        self._is_running = False
        if self.isRunning(): self.quit(); self.wait()


# ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼ 【删除】 ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
# 整个 VideoPlayer 类被移除，因为它不再需要
# ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲ 【删除】 ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("智能垃圾桶系统 - 实时监控")
        self.setWindowFlags(Qt.Window | Qt.FramelessWindowHint)
        self.showFullScreen()
        self.setWindowIcon(QIcon(get_resource_path("/home/pi5/project/python/garbage/img/garbageicon.png")))
        self.garbage_counts = [0, 0, 0, 0]
        self.manzai_garbage_types = ["有害垃圾", "可回收垃圾", "其他垃圾", "厨余垃圾"]
        self.garbage_types = ["可回收垃圾", "有害垃圾", "厨余垃圾", "其他垃圾"]
        self.entry_number = 1

        self.setup_ui()
        self.installEventFilter(self)

        self.trans_controller = TransBelt()
        self.yolo_thread = Yolo_Thread(trans_controller=self.trans_controller)
        # ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼ 【修改】 ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
        # 连接新的 frame_updated 信号
        self.yolo_thread.frame_updated.connect(self.update_video_display)
        # ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲ 【修改】 ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲
        self.yolo_thread.category.connect(self.update_info_display)
        self.yolo_thread.summary.connect(self.update_stats_display)
        self.yolo_thread.hardware_status.connect(self.update_connection_status)

        self.hw_monitor_thread = HardwareMonitorThread(trans_controller=self.trans_controller)
        self.hw_monitor_thread.full_status_updated.connect(self.update_full_alert)

        self.yolo_thread.start()
        self.hw_monitor_thread.start()

    def setup_ui(self):
        """创建主UI布局"""
        central_layout = QHBoxLayout(self)
        central_layout.setContentsMargins(20, 20, 20, 20)

        # 左侧容器（视频和状态）
        left_container = QWidget()
        left_layout = QVBoxLayout(left_container)
        left_layout.setContentsMargins(0, 0, 0, 0)

        # 视频显示区域使用 QStackedLayout 来叠加状态蒙版
        video_stack_container = QWidget()
        self.video_stack_layout = QStackedLayout(video_stack_container)

        self.video_display_label = QLabel("正在初始化摄像头...")
        self.video_display_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_display_label.setStyleSheet("background-color: black; color: white; font-size: 20px;")
        self.video_display_label.setScaledContents(True)

        self.status_overlay_label = QLabel()
        self.status_overlay_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_overlay_label.setStyleSheet(
            "background-color: rgba(0, 0, 0, 0.7); color: white; font-size: 28px; font-weight: bold; border-radius: 15px;")

        self.video_stack_layout.addWidget(self.video_display_label)
        self.video_stack_layout.addWidget(self.status_overlay_label)
        self.video_stack_layout.setCurrentWidget(self.video_display_label)  # 默认显示视频

        # 垃圾桶已满的警告
        self.full_alert = QLabel("垃圾桶已满，请更换！")
        self.full_alert.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.full_alert.setStyleSheet(
            "background-color: rgba(255, 0, 0, 0.8); color: white; font-size: 24px; font-weight: bold; border-radius: 10px; padding: 10px;")
        self.full_alert.setVisible(False)
        self.full_alert.setFixedHeight(60)

        left_layout.addWidget(self.full_alert)
        left_layout.addWidget(video_stack_container, 1)  # 视频区域占主要空间

        # 右侧容器（统计和信息）
        right_container = QWidget()
        right_layout = QVBoxLayout(right_container)
        self.stats_widget = self.create_stats_page()
        self.info_widget = self.create_info_page()
        right_layout.addWidget(self.stats_widget)
        right_layout.addWidget(self.info_widget)

        central_layout.addWidget(left_container, 2)  # 左侧占2/3
        central_layout.addWidget(right_container, 1)  # 右侧占1/3

    # ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼ 【新增】 ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
    def update_video_display(self, cv_img):
        """将从YOLO线程接收到的OpenCV图像显示在UI上"""
        try:
            qt_img = self.convert_cv_qt(cv_img)
            self.video_display_label.setPixmap(qt_img)
        except Exception as e:
            print(f"Error updating video display: {e}")

    def convert_cv_qt(self, cv_img):
        """将OpenCV图像 (numpy array) 转换为 QPixmap"""
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        convert_to_Qt_format = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        return QPixmap.fromImage(convert_to_Qt_format)

    def update_connection_status(self, is_connected):
        """根据硬件连接状态，显示或隐藏状态蒙版"""
        if is_connected:
            self.video_stack_layout.setCurrentWidget(self.video_display_label)
        else:
            self.status_overlay_label.setText("硬件未连接，正在尝试重连...")
            self.video_stack_layout.setCurrentWidget(self.status_overlay_label)

    # ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲ 【新增】 ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲

    def closeEvent(self, event):
        print("[主窗口] 正在优雅地停止所有线程...")
        self.yolo_thread.stop()
        self.hw_monitor_thread.stop()
        self.yolo_thread.wait()
        self.hw_monitor_thread.wait()
        print("[主窗口] 所有线程已停止。正在关闭。")
        event.accept()

    def update_full_alert(self, full_status_list):
        full_bins = [self.manzai_garbage_types[i] for i, is_full in enumerate(full_status_list) if is_full]
        if full_bins:
            self.full_alert.setText("，".join(full_bins) + " 已满，请清空！")
            self.full_alert.setVisible(True)
        else:
            self.full_alert.setVisible(False)

    def create_stats_page(self):
        # ... 此方法及其他UI创建方法不变 ...
        widget = QWidget();
        layout = QVBoxLayout(widget);
        self.chart_view = QChartView(self.create_chart());
        self.chart_view.setRenderHint(QPainter.RenderHint.Antialiasing);
        layout.addWidget(self.chart_view);
        return widget

    def create_info_page(self):
        widget = QWidget();
        layout = QVBoxLayout(widget);
        self.table_widget = QTableWidget();
        self.table_widget.setColumnCount(4);
        self.table_widget.setHorizontalHeaderLabels(["序号", "类别", "总数", "状态"]);
        self.table_widget.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch);
        layout.addWidget(self.table_widget);
        return widget

    def create_chart(self):
        chart = QChart();
        chart.setTitle("垃圾数量统计");
        bar_series = QBarSeries();
        bar_set = QBarSet("数量");
        bar_set.append(self.garbage_counts);
        bar_series.append(bar_set);
        chart.addSeries(bar_series);
        categories = self.garbage_types;
        axisX = QBarCategoryAxis();
        axisX.append(categories);
        chart.addAxis(axisX, Qt.AlignmentFlag.AlignBottom);
        bar_series.attachAxis(axisX);
        axisY = QValueAxis();
        axisY.setRange(0, 10);
        chart.addAxis(axisY, Qt.AlignmentFlag.AlignLeft);
        bar_series.attachAxis(axisY);
        return chart

    def update_info_display(self, category):
        if 0 <= category < len(self.garbage_types):
            self.garbage_counts[category] += 1
            row_data = [str(self.entry_number), self.garbage_types[category], str(self.garbage_counts[category]),
                        "分类成功"]
            self.entry_number += 1
            self.table_widget.insertRow(self.table_widget.rowCount())
            for i, data in enumerate(row_data): self.table_widget.setItem(self.table_widget.rowCount() - 1, i,
                                                                          QTableWidgetItem(data))
            self.table_widget.scrollToBottom()
            self.update_stats_display()

    def update_stats_display(self):
        try:
            series = self.chart_view.chart().series()[0];
            set_ = series.barSets()[0]
            for i, count in enumerate(self.garbage_counts): set_.replace(i, count)
            axisY = self.chart_view.chart().axes(Qt.Orientation.Vertical, series)[0];
            axisY.setRange(0, max(10, max(self.garbage_counts)))
        except IndexError:
            pass

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.KeyPress:
            key = event.key()
            if key == Qt.Key.Key_6:
                self.setWindowFlags(Qt.Window); self.showNormal(); self.resize(1024, 600); self.move(0,
                                                                                                     0); self.show(); return True
            elif key == Qt.Key.Key_7:
                self.setWindowFlags(Qt.Window | Qt.FramelessWindowHint); self.showFullScreen(); return True
            elif key == Qt.Key.Key_Q:
                sys.exit(0)
        return super().eventFilter(obj, event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    main_window = MainWindow()
    main_window.show()
    sys.exit(app.exec())