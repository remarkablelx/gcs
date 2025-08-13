# logic_thread.py

from PySide6.QtCore import QThread, Signal
from ultralytics import YOLO
from trans import TransBelt
import cv2
import time
import numpy as np
import serial
import os
import traceback
# ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼ 【主要修改区域 1: 导入Counter】 ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
from collections import Counter


# ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲ 【修改结束】 ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲


def calculate_iou(boxA, boxB):
    # ... 保持不变 ...
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    unionArea = float(boxAArea + boxBArea - interArea)
    iou = interArea / unionArea if unionArea > 0 else 0
    return iou


class Yolo_Thread(QThread):
    frame_updated = Signal(np.ndarray)
    category = Signal(int)
    working = Signal()
    summary = Signal()
    hardware_status = Signal(bool)

    def __init__(self, trans_controller: TransBelt):
        super().__init__()
        self.trans = trans_controller
        self.model = None
        self._is_running = False
        self.fine_class_names = {
            0: "battery", 1: "drugs", 2: "inner packaging", 3: "paper cups",
            4: "plastic bottles", 5: "metal cans", 6: "waste paper", 7: "potato",
            8: "white radish", 9: "carrots", 10: "porcelain tiles", 11: "pebbles", 12: "bricks"
        }
        self.CLASS_MAP_TO_4 = {
            0: 1, 1: 1, 2: 1, 3: 0, 4: 0, 5: 0, 6: 0,
            7: 2, 8: 2, 9: 2, 10: 3, 11: 3, 12: 3
        }
        self.GATE_LINE_Y = 220
        self.DROP_LINE_Y = 390
        self.WARNING_LINE_Y = 360
        self.GATE_CLOSE_DELAY_S, self.RECYCLABLE_DELAY_S, self.DEFAULT_DELAY_S = 0.01, 14.0, 4.0

        # 现在只用于存放当前被跟踪的目标，它将包含投票信息
        self.tracked_objects = {}

        self.gate_is_open, self.gate_needs_closing, self.is_processing_drop = False, False, False
        self.gate_close_timer_start = 0
        self.hardware_is_ready = False
        self.last_heartbeat_time = 0
        self.HEARTBEAT_INTERVAL_S = 2.0
        self.system_state = "IDLE"
        self._initial_status_sent = False

    def stop(self):
        print("[YOLO 线程] 收到停止请求...")
        self._is_running = False

    def load_models_and_camera(self):
        try:
            if self.model is None: self.model = YOLO(
                "/home/pi5/project/python/garbage/model/test83_refine_ex.onnx", task="detect")
            self.camera = cv2.VideoCapture(0)
            if not self.camera.isOpened(): print("[严重错误] 摄像头无法打开！"); return False
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            return True
        except Exception as e:
            print(f"[严重错误] 加载模型或摄像头时发生异常: {e}");
            return False

    def draw_overlay(self, frame):
        """在图像上绘制所有可视化信息"""
        cv2.line(frame, (0, self.GATE_LINE_Y), (frame.shape[1], self.GATE_LINE_Y), (255, 255, 0), 1)
        cv2.putText(frame, 'Gate Open Line / Voting Start', (10, self.GATE_LINE_Y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 0),
                    1)
        cv2.line(frame, (0, self.WARNING_LINE_Y), (frame.shape[1], self.WARNING_LINE_Y), (0, 165, 255), 1)
        cv2.putText(frame, 'Approaching Drop Zone', (10, self.WARNING_LINE_Y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 165, 255), 1)
        cv2.line(frame, (0, self.DROP_LINE_Y), (frame.shape[1], self.DROP_LINE_Y), (0, 0, 255), 2)
        cv2.putText(frame, 'DROP LINE / Voting End', (10, self.DROP_LINE_Y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 255), 2)

        if self.tracked_objects:
            obj_data = self.tracked_objects.get(0)
            if obj_data:
                box = obj_data['box']
                x1, y1, x2, y2 = map(int, box)
                status = obj_data.get('status', 'tracking')
                color = (255, 0, 0)
                if status == 'decision_made':
                    color = (0, 255, 0)
                elif status == 'approaching_drop':
                    color = (0, 165, 255)

                # 如果在投票区，使用特殊颜色
                if y2 > self.GATE_LINE_Y and y1 < self.DROP_LINE_Y and status != 'decision_made':
                    color = (255, 0, 255)  # 品红色表示正在投票

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                # ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼ 【主要修改区域 A: 动态显示标签】 ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
                votes = obj_data.get('votes', [])
                vote_label = f"Votes: {len(votes)}"

                # 根据状态决定是显示实时跟踪结果，还是显示最终决策结果
                if status in ['decision_made', 'dropped']:
                    # 物体状态为“已决定”或“已掉落”，显示最终投票结果
                    final_id = obj_data.get('final_class_id', -1)
                    class_name = self.fine_class_names.get(final_id, "N/A")
                    main_label = f"FINAL: {class_name}"
                else:
                    # 物体还在跟踪或投票中，显示实时识别结果
                    realtime_id = obj_data.get('class_id', -1)
                    class_name = self.fine_class_names.get(realtime_id, "Detecting...")
                    confidence = obj_data.get('confidence', 0)
                    main_label = f"TRACKING: {class_name} ({confidence:.2f})"

                cv2.putText(frame, main_label, (x1, y1 - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                cv2.putText(frame, vote_label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                # ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲ 【修改结束】 ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲

            return frame

    def run(self):
        self._is_running = True
        if not self.load_models_and_camera():
            print("[严重错误] 摄像头加载失败，YOLO线程无法启动。")
            self.hardware_status.emit(False)
            blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(blank_frame, "Camera Failed to Open", (150, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255),
                        2)
            self.frame_updated.emit(blank_frame)
            return

        while self._is_running:
            try:
                if not self.check_and_manage_connection():
                    self.system_state = "IDLE"
                    self.msleep(2000)
                    continue

                flag, img = self.camera.read()
                if not flag: self.msleep(20); continue

                if self.hardware_is_ready:
                    self.trans.wait_if_blocked()
                    if self.trans.check_and_clear_reset_request(): self.reset_processing_state()

                    if self.system_state == "IDLE":
                        # 修改启动条件，防止在空闲时频繁预测
                        # 仅在需要时（例如，用户按下按钮或传感器触发）才启动一次预测来检测新物体
                        # 为简化，我们假设物体一进入视野就启动
                        if len(self.model.predict(img, imgsz=320, verbose=False)[0].summary()) > 0:
                            self.initialize_new_batch()
                            self.system_state = "PROCESSING"

                    elif self.system_state == "PROCESSING":
                        current_detections = self.get_current_detections(img)
                        self.update_timers()
                        if not self.is_processing_drop:
                            self.update_target_object(current_detections)
                            self.control_motion()
                            self.check_events()
                        else:
                            self.trans.stop_trans()

                        self.cleanup_objects()

                        if not self.tracked_objects and not self.is_processing_drop:
                            self.trans.stop_trans()
                            self.summarize_batch()
                            self.system_state = "IDLE"

                annotated_frame = self.draw_overlay(img.copy())
                self.frame_updated.emit(annotated_frame)
                self.msleep(10)

            except serial.SerialException as e:
                print(f"\n[操作错误] 在主循环中捕获到串口异常: {e}")
                if self.hardware_is_ready: self.hardware_is_ready = False; self.hardware_status.emit(
                    False); self.trans.shutdown()
                self.system_state = "IDLE"
            except Exception as e:
                print(f"\n[YOLO RUNTIME ERROR] 线程主循环发生未知严重错误: {e}")
                traceback.print_exc()
                if self.hardware_is_ready: self.hardware_is_ready = False; self.hardware_status.emit(False)
                self.system_state = "IDLE"
                self.msleep(3000)

        print("[YOLO 线程] 循环结束，正在释放资源...")
        if hasattr(self, 'camera') and self.camera.isOpened(): self.camera.release()
        if self.trans.is_connected(): self.trans.shutdown()
        print("[YOLO 线程] 资源已释放。")

    # ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼ 【主要修改区域 2: 重构目标更新与投票逻辑】 ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
    def update_target_object(self, current_detections):
        """
        更新最下方目标物体的信息，并在其位于投票区时进行投票。
        """
        if not current_detections:
            # 如果视野中没有物体，且我们之前跟踪的物体不是正在等待掉落，就清空它
            if self.tracked_objects and self.tracked_objects[0]['status'] not in ['decision_made', 'dropped']:
                self.tracked_objects.clear()
            return

        lowest_det = max(current_detections, key=lambda det: det['box'][3])

        # 情况1: 当前没有跟踪任何物体
        if not self.tracked_objects:
            print("[跟踪] 发现新的最低目标，开始跟踪。")
            self.tracked_objects[0] = {
                'box': lowest_det['box'],
                'center': lowest_det['center'],
                'status': 'tracking',
                'class_id': lowest_det['class_id'],
                'confidence': lowest_det['confidence'],
                'votes': []  # 初始化空的投票列表
            }
            return

        # 情况2: 已经有跟踪的物体，持续更新其信息
        tracked_obj_data = self.tracked_objects[0]

        # 只有在物体还未做出最终决定时才更新信息
        if tracked_obj_data['status'] not in ['decision_made', 'dropped']:
            tracked_obj_data['box'] = lowest_det['box']
            tracked_obj_data['center'] = lowest_det['center']
            tracked_obj_data['class_id'] = lowest_det['class_id']  # 更新当前帧的类别，用于显示和备用
            tracked_obj_data['confidence'] = lowest_det['confidence']

            # --- 投票逻辑 ---
            box = tracked_obj_data['box']
            top_y, bottom_y = box[1], box[3]

            # 检查物体是否在投票区域 (闸门线下方, 掉落线上方)
            if bottom_y > self.GATE_LINE_Y and top_y < self.DROP_LINE_Y:
                current_class_id = lowest_det['class_id']
                tracked_obj_data['votes'].append(current_class_id)
                # print(f"[投票] 目标在投票区。投一票给: {self.fine_class_names.get(current_class_id, '未知')}。 当前总票数: {len(tracked_obj_data['votes'])}")

    # ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲ 【修改结束】 ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲

    def reset_processing_state(self):
        # ... 此方法保持不变 ...
        print("\n[系统重置] 收到重置请求，正在重置处理逻辑...")
        self.system_state = "IDLE";
        self.tracked_objects.clear();
        self.is_processing_drop = False
        self.gate_is_open = False;
        self.gate_needs_closing = False
        try:
            self.trans.close_gate();
            self.trans.stop_trans()
        except Exception as e:
            print(f"[系统重置] 重置硬件时出错: {e}")
        print("[系统重置] 处理逻辑已重置。UI记录将保留。")

    def check_and_manage_connection(self):
        # ... 此方法保持不变 ...
        if time.time() - self.last_heartbeat_time < self.HEARTBEAT_INTERVAL_S: return self.hardware_is_ready
        self.last_heartbeat_time = time.time()
        try:
            if not self.trans.is_connected():
                if not self.trans.initialize_hardware(): raise serial.SerialException("硬件初始化失败")
            if not os.path.exists(self.trans.uart.name): raise serial.SerialException(
                f"设备文件 {self.trans.uart.name} 已消失")
            self.trans.send_heartbeat()
            if not self.hardware_is_ready:
                print("\n[!!!] 硬件连接已恢复/确认！\n");
                self.hardware_is_ready = True;
                self.hardware_status.emit(True)
        except serial.SerialException as e:
            if self.hardware_is_ready:
                print(f"\n[!!!] 硬件连接丢失 ({e})！\n");
                self.hardware_is_ready = False;
                self.hardware_status.emit(False);
                self.trans.shutdown()
            elif not self._initial_status_sent:
                print(f"[!!!] 初始检测失败: 硬件未连接 ({e})");
                self.hardware_status.emit(False)
        if not self._initial_status_sent: self._initial_status_sent = True
        return self.hardware_is_ready

    def trigger_decision(self, object_id):
        if object_id not in self.tracked_objects or self.tracked_objects[object_id]['status'] == 'decision_made': return

        self.trans.stop_trans()
        self.is_processing_drop = True
        if self.gate_is_open:
            self.gate_needs_closing = True
            self.gate_close_timer_start = time.time()

        obj_data = self.tracked_objects[object_id]
        obj_data['status'] = 'decision_made'
        obj_data['decision_time'] = time.time()

        # ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼ 【主要修改区域 3: 实现投票决策】 ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
        votes = obj_data.get('votes', [])
        print(f"[决策] 开始决策。收集到的总票数: {len(votes)} -> {votes}")

        if votes:
            # 使用Counter统计票数，找出出现次数最多的类别
            vote_counts = Counter(votes)
            # most_common(1) 返回一个列表，包含一个元组 [(胜出类别, 票数)]
            final_fine_class_id = vote_counts.most_common(1)[0][0]
            winner_name = self.fine_class_names.get(final_fine_class_id, "未知")
            print(f"[决策] 投票结果统计: {vote_counts}。最终选择的类别是: {final_fine_class_id} ({winner_name})")
        else:
            # 如果没有收集到任何投票（例如物体出现位置太靠下），则使用最后一次检测到的类别作为备用
            final_fine_class_id = obj_data.get('class_id', 12)  # 默认为"其他垃圾"
            fallback_name = self.fine_class_names.get(final_fine_class_id, "未知")
            print(
                f"[决策] **警告**: 投票列表为空！使用最后一次检测到的类别作为备选: {final_fine_class_id} ({fallback_name})")
        # ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲ 【修改结束】 ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲
        # ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼ 【主要修改区域 B: 存储最终结果】 ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
        # 将最终决策的类别ID存回对象数据中，以便UI可以在之后正确显示它
        obj_data['final_class_id'] = final_fine_class_id
        # ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲ 【修改结束】 ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲

        self.trans.send_garbage_type(final_fine_class_id)
        mapped_main_class_id = self.CLASS_MAP_TO_4.get(final_fine_class_id, 3)
        self.category.emit(mapped_main_class_id)
        delay_s = self.RECYCLABLE_DELAY_S if mapped_main_class_id == 0 else self.DEFAULT_DELAY_S
        obj_data['delay_duration'] = delay_s

    def summarize_batch(self):
        print("一次投放+处理完成");
        self.summary.emit()

    def check_events(self):
        # ... 此方法大部分保持不变，仅更新了Y坐标的获取方式 ...
        if not self.tracked_objects: return
        obj_id = next(iter(self.tracked_objects))
        obj_data = self.tracked_objects[obj_id]
        if obj_data['status'] not in ['tracking', 'approaching_drop']: return

        box = obj_data['box']
        top_y, bottom_y, center_y = box[1], box[3], obj_data['center'][1]

        gate_check_y = (bottom_y + center_y) / 2
        if not self.gate_is_open and gate_check_y > self.GATE_LINE_Y:
            self.trans.open_gate()
            self.gate_is_open = True

        if obj_data['status'] == 'tracking' and bottom_y > self.WARNING_LINE_Y:
            obj_data['status'] = 'approaching_drop'

        if obj_data['status'] == 'approaching_drop' and top_y > self.DROP_LINE_Y:
            self.trigger_decision(obj_id)

    def control_motion(self):
        # ... 此方法保持不变 ...
        if self.is_processing_drop or not self.tracked_objects: self.trans.stop_trans(); return
        obj_id = next(iter(self.tracked_objects));
        obj_data = self.tracked_objects[obj_id]
        if obj_data['status'] in ['tracking', 'approaching_drop']:
            object_box = obj_data['box'];
            bottom_y = object_box[3]
            final_belts_to_move = self.trans.find_belts_with_significant_overlap(object_box)
            if not final_belts_to_move:
                self.trans.stop_trans()
            else:
                speed_to_set = 3 if bottom_y > self.GATE_LINE_Y else 1
                self.trans.send_strategy(final_belts_to_move, speed=speed_to_set)
        else:
            self.trans.stop_trans()

    def update_timers(self):
        # ... 此方法保持不变 ...
        if self.gate_needs_closing and (time.time() - self.gate_close_timer_start) > self.GATE_CLOSE_DELAY_S:
            self.trans.close_gate();
            self.gate_is_open = False;
            self.gate_needs_closing = False
        for obj_id, obj_data in list(self.tracked_objects.items()):
            if obj_data.get('status') == 'decision_made':
                delay = obj_data.get('delay_duration', self.DEFAULT_DELAY_S)
                if (time.time() - obj_data.get('decision_time', time.time())) > delay:
                    obj_data['status'] = 'dropped';
                    self.is_processing_drop = False;

    def initialize_new_batch(self):
        # ... 此方法保持不变 ...
        self.working.emit();
        self.tracked_objects.clear();
        self.is_processing_drop = False
        self.gate_is_open = False;
        self.gate_needs_closing = False

    def cleanup_objects(self):
        # ... 此方法逻辑简化，仅清理已完成投放的 ...
        for obj_id in list(self.tracked_objects.keys()):
            if self.tracked_objects[obj_id].get('status') == 'dropped':
                del self.tracked_objects[obj_id]

    def get_current_detections(self, img):
        # ... 此方法保持不变 ...
        items = self.model.predict(img, imgsz=320, verbose=False)
        detections = []
        for box in items[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append(
                {'box': (x1, y1, x2, y2), 'center': ((x1 + x2) / 2, (y1 + y2) / 2), 'class_id': int(box.cls[0]),
                 'confidence': float(box.conf[0])})
        return detections