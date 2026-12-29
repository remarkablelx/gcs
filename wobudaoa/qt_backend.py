import sys
import time
import cv2
from pathlib import Path

from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QTableWidgetItem, QTableWidget, QHeaderView,
    QStackedWidget
)
from PySide6.QtCore import QTimer, QEvent, Qt, QThread, Signal
from PySide6.QtGui import QIcon, QPainter, QPixmap, QImage
from PySide6.QtCharts import (
    QChartView, QChart, QBarSeries, QBarSet, QBarCategoryAxis, QValueAxis,
)
if __package__:
    from .trans import TransBelt
    from .yolo_thread import Yolo_Thread
else:
    from trans import TransBelt
    from yolo_thread import Yolo_Thread


def get_resource_path(relative_path):
    return str(Path(__file__).resolve().parent / relative_path)


class HardwareMonitorThread(QThread):
    full_status_updated = Signal(list)

    def __init__(self, trans_controller: TransBelt):
        super().__init__()
        self.trans = trans_controller
        self.timer = None
        # ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼ 【修改】 ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
        # 移除不必要的超时常量
        # self.FULL_SIGNAL_TIMEOUT_S = 2.5
        # ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲ 【修改】 ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲
        self._is_running = False

    def run(self):
        self._is_running = True
        print("[监控线程] 启动...")
        self.timer = QTimer()
        self.timer.timeout.connect(self.check_full_status)
        self.timer.start(1000) # 每秒查询一次状态
        self.exec()
        print("[监控线程] 事件循环已退出。")

    # ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼ 【修改后】 ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
    def check_full_status(self):
        """
        大幅简化的状态检查函数。
        直接查询并转发 TransBelt 中的状态。
        """
        # 检查硬件是否处于连接状态
        if not self.trans.is_connected():
            # 如果未连接，发送一个全为False的信号，以确保UI上的警告被清除
            self.full_status_updated.emit([False, False, False, False])
            return

        # 如果已连接，直接获取最新的状态并发送
        current_status = self.trans.get_full_status()
        self.full_status_updated.emit(current_status)
    # ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲ 【修改后】 ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲

    def stop(self):
        print("[监控线程] 收到停止请求...")
        self._is_running = False
        if self.isRunning(): self.quit(); self.wait()
        print("[监控线程] 已停止。")


class VideoPlayer(QWidget):
    def __init__(self):
        super().__init__()
        self.layout = QVBoxLayout();
        self.setLayout(self.layout);
        self.video_label = QLabel()
        self.video_label.setScaledContents(True);
        self.layout.addWidget(self.video_label)
        self.video_path = get_resource_path("video/garbage.mp4")
        self.cap = cv2.VideoCapture(self.video_path);
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame);
        self.is_paused = True

    def play_video(self):
        if not self.cap.isOpened(): return
        self.is_paused = False;
        self.timer.start(30)

    def update_frame(self):
        if self.is_paused: return
        ret, frame = self.cap.read()
        if not ret: self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0); return
        try:
            h, w = self.video_label.height(), self.video_label.width()
            if h > 0 and w > 0:
                resized_frame = cv2.resize(frame, (w, h))
                rgb_image = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
                qt_img = QImage(rgb_image.data, w, h, rgb_image.strides[0], QImage.Format_RGB888)
                self.video_label.setPixmap(QPixmap.fromImage(qt_img))
        except Exception as e:
            print(f"Error updating video frame: {e}")


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("智能垃圾桶系统")
        self.setWindowFlags(Qt.Window | Qt.FramelessWindowHint)
        self.showFullScreen()
        self.setWindowIcon(QIcon(get_resource_path("img/garbageicon.png")))
        self.garbage_counts = [0, 0, 0, 0]
        self.manzai_garbage_types = ["有害垃圾", "可回收垃圾", "其他垃圾", "厨余垃圾"]
        self.garbage_types = ["可回收垃圾", "有害垃圾", "厨余垃圾", "其他垃圾"]
        self.entry_number = 1

        self.main_stack = QStackedWidget()
        self.dashboard_page = self.create_dashboard_page()
        self.fullscreen_video_page = VideoPlayer()
        self.main_stack.addWidget(self.dashboard_page)
        self.main_stack.addWidget(self.fullscreen_video_page)
        central_layout = QVBoxLayout(self)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.addWidget(self.main_stack)
        self.installEventFilter(self)

        self.trans_controller = TransBelt()
        self.yolo_thread = Yolo_Thread(trans_controller=self.trans_controller)
        self.yolo_thread.category.connect(self.update_info_display)
        self.yolo_thread.summary.connect(self.update_stats_display)
        self.yolo_thread.hardware_status.connect(self.switch_view)

        # ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼ 【修改】 ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
        # 移除 processing_reset 的信号连接
        # self.yolo_thread.processing_reset.connect(self.clear_info_table)
        # ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲ 【修改】 ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲

        self.hw_monitor_thread = HardwareMonitorThread(trans_controller=self.trans_controller)
        self.hw_monitor_thread.full_status_updated.connect(self.update_full_alert)

        self.yolo_thread.start()
        self.hw_monitor_thread.start()

    def closeEvent(self, event):
        # ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼ 【修改】 ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
        # 恢复为优雅地停止线程，而不是强制退出
        print("[主窗口] 正在优雅地停止所有线程...")
        self.yolo_thread.stop()
        self.hw_monitor_thread.stop()  # 确保监控线程也被停止

        # 等待线程真正结束
        self.yolo_thread.wait()
        self.hw_monitor_thread.wait()

        print("[主窗口] 所有线程已停止。正在关闭。")
        event.accept()  # 接受关闭事件，允许Qt正常清理
        # ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲ 【修改】 ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲

    # ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼ 【修改】 ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
    # 移除 clear_info_table 方法
    # def clear_info_table(self):
    #     ...
    # ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲ 【修改】 ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲

    # ... 其他所有UI创建和更新的方法保持不变 ...
    def update_full_alert(self, full_status_list):
        full_bins = []
        if any(full_status_list):
            for i, is_full in enumerate(full_status_list):
                if is_full: full_bins.append(self.manzai_garbage_types[i])
        if full_bins:
            alert_text = "，".join(full_bins) + " 已满，请清空！"
            self.full_alert.setText(alert_text);
            self.full_alert.setVisible(True)
        else:
            self.full_alert.setVisible(False)

    def create_dashboard_page(self):
        dashboard_widget = QWidget()
        main_layout = QHBoxLayout(dashboard_widget)
        left_container = QWidget();
        left_layout = QVBoxLayout(left_container)
        left_layout.setContentsMargins(0, 0, 0, 0);
        self.full_alert = QLabel("垃圾桶已满，请更换！")
        self.full_alert.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.full_alert.setStyleSheet(
            "background-color: rgba(255, 0, 0, 0.8); color: white; font-size: 24px; font-weight: bold; border-radius: 10px; padding: 10px;")
        self.full_alert.setVisible(False);
        self.full_alert.setFixedHeight(60)
        self.dashboard_video_player = VideoPlayer();
        self.dashboard_video_player.setFixedSize(400, 200)
        # self.dashboard_video_player.setFixedSize(480, 270)
        team_widget = self.create_team_info();
        left_layout.addStretch()
        left_layout.addWidget(self.full_alert, alignment=Qt.AlignmentFlag.AlignCenter)
        left_layout.addWidget(self.dashboard_video_player, alignment=Qt.AlignmentFlag.AlignCenter)
        left_layout.addStretch();
        left_layout.addWidget(team_widget, alignment=Qt.AlignmentFlag.AlignBottom)
        right_layout = QVBoxLayout();
        self.stats_widget = self.create_stats_page()
        self.stats_widget.setFixedSize(512, 300);
        right_layout.addWidget(self.stats_widget, stretch=1)
        self.info_widget = self.create_info_page();
        self.info_widget.setFixedSize(512, 300)
        right_layout.addWidget(self.info_widget, stretch=1);
        main_layout.addWidget(left_container, stretch=1)
        main_layout.addLayout(right_layout, stretch=1);
        return dashboard_widget

    def switch_view(self, is_hardware_connected: bool):
        if is_hardware_connected:
            print("[GUI] 硬件连接成功，切换到仪表盘视图。")
            self.main_stack.setCurrentWidget(self.dashboard_page)
            self.dashboard_video_player.play_video();
            self.fullscreen_video_page.timer.stop()
        else:
            print("[GUI] 硬件未连接或失败，切换到全屏视频视图。")
            self.main_stack.setCurrentWidget(self.fullscreen_video_page)
            self.fullscreen_video_page.play_video()
            if hasattr(self, 'dashboard_video_player'): self.dashboard_video_player.timer.stop()

    def create_chart(self):
        chart = QChart();
        chart.setTitle("垃圾数量统计");
        bar_series = QBarSeries()
        bar_set = QBarSet("垃圾数量");
        bar_set.append(self.garbage_counts);
        bar_series.append(bar_set)
        chart.addSeries(bar_series);
        categories = self.garbage_types;
        axisX = QBarCategoryAxis()
        axisX.append(categories);
        chart.addAxis(axisX, Qt.AlignmentFlag.AlignBottom);
        bar_series.attachAxis(axisX)
        axisY_left = QValueAxis();
        axisY_left.setTitleText("垃圾数量");
        axisY_left.setRange(0, 10)
        chart.addAxis(axisY_left, Qt.AlignmentFlag.AlignLeft);
        bar_series.attachAxis(axisY_left);
        return chart

    def update_info_display(self, category):
        if 0 <= category < len(self.garbage_types):
            self.garbage_counts[category] += 1
            row_data = [str(self.entry_number), self.garbage_types[category], str(self.garbage_counts[category]), "OK!"]
            self.entry_number += 1;
            self.table_widget.insertRow(self.table_widget.rowCount())
            for col_index, data in enumerate(row_data):
                self.table_widget.setItem(self.table_widget.rowCount() - 1, col_index, QTableWidgetItem(data))
            self.table_widget.scrollToBottom();
            self.update_stats_display()

    def create_team_info(self):
        widget = QWidget();
        layout = QVBoxLayout(widget);
        first_row = QHBoxLayout()
        team_info_label = QLabel("我不到啊")
        team_info_label.setStyleSheet(
            "font-size: 16px; font-weight: bold; color: white; background: qlineargradient(spread:pad, x1:0, y1:0, x2:1, y2:0, stop:0 #ff512f, stop:1 #dd2476); border-radius: 8px; padding: 8px;")
        first_row.addWidget(team_info_label);
        first_row.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addLayout(first_row);
        second_row = QHBoxLayout();
        logo_label = QLabel()
        logo_pixmap = QPixmap(get_resource_path("img/logo.png")).scaled(100, 100,
                                                                                                         Qt.AspectRatioMode.KeepAspectRatio,
                                                                                                         Qt.TransformationMode.SmoothTransformation)
        logo_label.setPixmap(logo_pixmap);
        second_row.addWidget(logo_label)
        second_row.setAlignment(Qt.AlignmentFlag.AlignCenter);
        layout.addLayout(second_row);
        return widget

    def update_stats_display(self):
        try:
            chart = self.chart_view.chart();
            if not chart.series(): return
            bar_series = chart.series()[0];
            bar_set = bar_series.barSets()[0]
            for i, count in enumerate(self.garbage_counts): bar_set.replace(i, count)
            axisY = chart.axes(Qt.Orientation.Vertical, bar_series)[0];
            axisY.setRange(0, max(10, max(self.garbage_counts)))
        except IndexError:
            pass

    def create_chart_view(self):
        chart_view = QChartView(self.create_chart());
        chart_view.setRenderHint(QPainter.RenderHint.Antialiasing);
        return chart_view

    def create_info_page(self):
        widget = QWidget();
        layout = QVBoxLayout(widget);
        self.table_widget = QTableWidget()
        self.table_widget.setColumnCount(4);
        self.table_widget.setHorizontalHeaderLabels(["序号", "垃圾类别", "数量", "分类成功与否"])
        self.table_widget.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table_widget);
        return widget

    def create_stats_page(self):
        widget = QWidget();
        layout = QVBoxLayout(widget);
        self.chart_view = self.create_chart_view()
        layout.addWidget(self.chart_view);
        return widget

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.KeyPress:
            key = event.key()
            if key == Qt.Key.Key_6:
                self.setWindowFlags(Qt.Window);
                self.showNormal();
                self.resize(1024, 600);
                self.move(0, 0);
                self.show()
                return True
            elif key == Qt.Key.Key_7:
                self.setWindowFlags(Qt.Window | Qt.FramelessWindowHint);
                self.showFullScreen()
                return True
            elif key == Qt.Key.Key_Q:
                sys.exit(0)
        return super().eventFilter(obj, event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    main_window = MainWindow()
    main_window.show()
    sys.exit(app.exec())