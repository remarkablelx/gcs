# yolo_thread.py

from PySide6.QtCore import QThread, Signal
from pathlib import Path
import cv2
import time
import numpy as np
import serial
import os
import traceback

if __package__:
    from .trans import TransBelt
else:
    from trans import TransBelt


def calculate_iou(boxA, boxB):
    # ... 不变 ...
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
    # 【重要】确保这里没有多余的信号定义
    category = Signal(int)
    working = Signal()
    summary = Signal()
    hardware_status = Signal(bool)

    def __init__(self, trans_controller: TransBelt):
        # ... 不变 ...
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
        self.GATE_CLOSE_DELAY_S, self.RECYCLABLE_DELAY_S, self.DEFAULT_DELAY_S = 0.05, 14.0, 4.0
        self.next_object_id, self.MAX_UNSEEN_FRAMES = 0, 15
        self.IOU_THRESHOLD = 0.3
        self.tracked_objects = {}
        self.gate_is_open, self.gate_needs_closing, self.is_processing_drop = False, False, False
        self.gate_close_timer_start = 0
        self.hardware_is_ready = False
        self.last_heartbeat_time = 0
        self.HEARTBEAT_INTERVAL_S = 2.0
        self.system_state = "IDLE"
        # 用于确保初始状态只发送一次
        self._initial_status_sent = False


    def stop(self):
        print("[YOLO 线程] 收到停止请求...")
        self._is_running = False

    def load_models_and_camera(self):
        try:
            if self.model is None:
                from ultralytics import YOLO

                model_path = Path(__file__).resolve().parent / "model/test83_refine_ex.onnx"
                self.model = YOLO(str(model_path), task="detect")
            self.camera = cv2.VideoCapture(0)
            if not self.camera.isOpened(): print("[严重错误] 摄像头无法打开！"); return False
            return True
        except Exception as e:
            print(f"[严重错误] 加载模型或摄像头时发生异常: {e}");
            return False

    def run(self):
        self._is_running = True
        if not self.load_models_and_camera():
            print("[严重错误] 摄像头加载失败，YOLO线程无法启动。")
            self.hardware_status.emit(False)
            return

        while self._is_running:
            try:
                # 现在所有连接管理逻辑都在 check_and_manage_connection 内部处理
                if not self.check_and_manage_connection():
                    self.system_state = "IDLE" # 如果硬件没准备好，就保持空闲
                    self.msleep(2000) # 等待一段时间再重试
                    continue

                self.trans.wait_if_blocked()

                if self.trans.check_and_clear_reset_request():
                    self.reset_processing_state()
                    continue

                flag, img = self.camera.read()
                if not flag:
                    self.msleep(20)
                    continue

                # ... run()循环的其余部分保持不变 ...
                if self.system_state == "IDLE":
                    print("\r[状态] 空闲等待中...", end="")
                    if len(self.model.predict(img, imgsz=320, verbose=False)[0].summary()) > 0:
                        print("\n[状态] 检测到物体！切换到处理模式。")
                        self.initialize_new_batch()
                        self.system_state = "PROCESSING"
                elif self.system_state == "PROCESSING":
                    current_detections = self.get_current_detections(img)
                    self.update_timers()
                    if not self.is_processing_drop:
                        if not self.tracked_objects and current_detections: self.lock_on_target(current_detections)
                        self.update_tracker(current_detections)
                        self.control_motion()
                        self.check_events()
                    else:
                        self.trans.stop_trans()

                    self.cleanup_objects()

                    if not self.tracked_objects and not self.is_processing_drop:
                        print("[状态] 本轮处理完成，返回空闲等待模式。")
                        self.trans.stop_trans()
                        self.summarize_batch()
                        self.system_state = "IDLE"

                self.msleep(10)

            except serial.SerialException as e:
                # 这个except块主要用于捕获在主循环操作中（非连接检查时）发生的串口错误
                print(f"\n[操作错误] 在主循环中捕获到串口异常: {e}")
                if self.hardware_is_ready:
                    self.hardware_is_ready = False
                    self.hardware_status.emit(False)
                    self.trans.shutdown()
                self.system_state = "IDLE"
            except Exception as e:
                print(f"\n[YOLO RUNTIME ERROR] 线程主循环发生未知严重错误: {e}")
                traceback.print_exc()
                if self.hardware_is_ready:
                    self.hardware_is_ready = False
                    self.hardware_status.emit(False)
                self.system_state = "IDLE"
                self.msleep(3000)

        print("[YOLO 线程] 循环结束，正在释放资源...")
        if hasattr(self, 'camera') and self.camera.isOpened(): self.camera.release()
        if self.trans.is_connected(): self.trans.shutdown()
        print("[YOLO 线程] 资源已释放。")

    def reset_processing_state(self):
        # ... 不变 ...
        print("\n[系统重置] 收到重置请求，正在重置处理逻辑...")
        self.system_state = "IDLE"
        self.tracked_objects.clear()
        self.is_processing_drop = False
        self.gate_is_open = False
        self.gate_needs_closing = False
        try:
            self.trans.close_gate()
            self.trans.stop_trans()
        except Exception as e:
            print(f"[系统重置] 重置硬件时出错: {e}")
        print("[系统重置] 处理逻辑已重置。UI记录将保留。")

    # ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼ 【核心修改】 ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
    def check_and_manage_connection(self):
        """
        健壮的连接管理函数，负责检查、恢复和维护硬件连接。
        """
        # 如果还没到下一次心跳检查时间，直接返回当前的硬件状态
        if time.time() - self.last_heartbeat_time < self.HEARTBEAT_INTERVAL_S:
            return self.hardware_is_ready

        # 到达检查时间，更新时间戳
        self.last_heartbeat_time = time.time()

        try:
            # 步骤 1: 如果未连接，则尝试初始化
            if not self.trans.is_connected():
                print("[连接管理] 串口未连接，尝试重新初始化...")
                if not self.trans.initialize_hardware():
                    # 如果初始化失败，则直接抛出异常，由下面的except块统一处理“连接失败”状态
                    raise serial.SerialException("硬件初始化失败，无法建立连接。")

            # 步骤 2: 验证设备文件是否存在 (此时 self.trans.uart 必然存在)
            if os.name != "nt" and not os.path.exists(self.trans.uart.name):
                raise serial.SerialException(f"设备文件 {self.trans.uart.name} 已消失，连接中断。")

            # 步骤 3: 发送心跳包以确认通信正常
            self.trans.send_heartbeat()

            # 步骤 4: 如果所有检查都通过，说明硬件已准备就绪
            if not self.hardware_is_ready:
                print("\n[!!!] 硬件连接已恢复/确认！系统准备就绪。\n")
                self.hardware_is_ready = True
                self.hardware_status.emit(True)

        except serial.SerialException as e:
            # 统一的异常处理: 任何串口相关的错误都会在这里处理
            if self.hardware_is_ready:
                # 如果之前是连接状态，现在出错了，说明是“连接丢失”
                print(f"\n[!!!] 硬件连接丢失 ({e})！正在关闭接口...\n")
                self.hardware_is_ready = False
                self.hardware_status.emit(False)
                self.trans.shutdown() # 清理旧的、无效的连接
            elif not self._initial_status_sent:
                # 如果程序刚启动，第一次检查就失败了
                print(f"[!!!] 初始检测失败: 硬件未连接 ({e})")
                self.hardware_status.emit(False)

        # 确保无论成功失败，初始状态信号只发送一次，避免UI闪烁
        if not self._initial_status_sent:
            self._initial_status_sent = True

        return self.hardware_is_ready
    # ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲ 【核心修改】 ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲

    # ... 其余所有辅助函数 (summarize_batch, check_events, etc.) 保持不变 ...
    def summarize_batch(self):
        print("一次投放+处理完成");
        self.summary.emit()

    def check_events(self):
        if not self.tracked_objects: return
        obj_id = next(iter(self.tracked_objects))
        obj_data = self.tracked_objects[obj_id]
        if obj_data['status'] not in ['tracking', 'approaching_drop']: return
        box = obj_data['box']
        top_y = box[1]
        bottom_y = box[3]
        center_y = obj_data['center'][1]
        gate_check_y = (bottom_y + center_y) / 2
        if not self.gate_is_open and gate_check_y > self.GATE_LINE_Y:
            print(f"[门控] 物体 ID:{obj_id} 中下部({gate_check_y:.2f})越过GATE线({self.GATE_LINE_Y})，打开挡板...")
            self.trans.open_gate()
            self.gate_is_open = True
        if obj_data['status'] == 'tracking' and bottom_y > self.WARNING_LINE_Y:
            print(
                f"[状态更新] 物体 ID:{obj_id} 底部({bottom_y:.2f})越过警告线({self.WARNING_LINE_Y})，状态变为 -> 'approaching_drop'")
            obj_data['status'] = 'approaching_drop'
        if obj_data['status'] == 'approaching_drop' and top_y > self.DROP_LINE_Y:
            print(f"[决策触发] 物体 ID:{obj_id} 上边缘({top_y:.2f})越过掉落线({self.DROP_LINE_Y})，立即触发最终决策！")
            self.trigger_decision(obj_id)

    def trigger_decision(self, object_id):
        if object_id not in self.tracked_objects or self.tracked_objects[object_id]['status'] == 'decision_made': return
        self.is_processing_drop = True
        print(f"[决策] 对物体 ID:{object_id} 进行最终裁决。系统进入处理锁定状态。")
        if self.gate_is_open:
            self.gate_needs_closing = True
            self.gate_close_timer_start = time.time()
        obj_data = self.tracked_objects[object_id]
        obj_data['status'] = 'decision_made'
        obj_data['decision_time'] = time.time()
        final_fine_class_id = obj_data.get('best_class_id', 12)
        fine_class_name = self.fine_class_names.get(final_fine_class_id, "未知细分类别")
        max_conf = obj_data.get('max_confidence', 0)
        print(
            f"[决策] ==> 根据最高置信度({max_conf:.2f})，最终裁定为精细类别: 【{fine_class_name}】 (ID: {final_fine_class_id})")
        self.trans.send_garbage_type(final_fine_class_id)
        mapped_main_class_id = self.CLASS_MAP_TO_4.get(final_fine_class_id, 3)
        self.category.emit(mapped_main_class_id)
        delay_s = self.RECYCLABLE_DELAY_S if mapped_main_class_id == 0 else self.DEFAULT_DELAY_S
        obj_data['delay_duration'] = delay_s

    def control_motion(self):
        if self.is_processing_drop: self.trans.stop_trans(); return
        if not self.tracked_objects: self.trans.stop_trans(); return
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

    def lock_on_target(self, current_detections):
        if self.tracked_objects or not current_detections: return
        target_det = max(current_detections, key=lambda det: det['box'][3])
        self.tracked_objects[self.next_object_id] = {'box': target_det['box'], 'center': target_det['center'],
                                                     'status': 'tracking', 'unseen_frames': 0,
                                                     'best_class_id': target_det['class_id'],
                                                     'max_confidence': target_det['confidence']}
        print(f"[跟踪] 锁定最下方物体为唯一目标 ID:{self.next_object_id}。");
        self.next_object_id += 1

    def update_timers(self):
        if self.gate_needs_closing and (time.time() - self.gate_close_timer_start) > self.GATE_CLOSE_DELAY_S:
            print(f"[门控] {self.GATE_CLOSE_DELAY_S}秒关门延时已到，关闭挡板。");
            self.trans.close_gate();
            self.gate_is_open = False;
            self.gate_needs_closing = False
        for obj_id, obj_data in list(self.tracked_objects.items()):
            if obj_data.get('status') == 'decision_made':
                delay = obj_data.get('delay_duration', self.DEFAULT_DELAY_S)
                if (time.time() - obj_data.get('decision_time', time.time())) > delay:
                    print(f"[状态] 物体 ID:{obj_id} 处理延时结束。");
                    obj_data['status'] = 'dropped';
                    self.is_processing_drop = False;
                    print("[状态] 处理锁定已解除，系统恢复。")

    def initialize_new_batch(self):
        print("识别到垃圾，开始处理...\n" + "---------------------------------------");
        self.working.emit();
        self.tracked_objects.clear();
        self.is_processing_drop = False
        self.gate_is_open = False
        self.gate_needs_closing = False

    def cleanup_objects(self):
        for obj_id in list(self.tracked_objects.keys()):
            obj_data = self.tracked_objects[obj_id]
            is_unseen_long_time = obj_data['unseen_frames'] > self.MAX_UNSEEN_FRAMES
            if is_unseen_long_time and obj_data['status'] == 'approaching_drop':
                print(f"[决策触发-备用] 物体 ID:{obj_id} 在决策区消失，触发决策！")
                self.trigger_decision(obj_id)
            if obj_data.get('status') == 'dropped' and obj_data['unseen_frames'] > 0:
                print(f"[清理] 已处理完的物体 ID:{obj_id} 已离开视野，清除记录。");
                del self.tracked_objects[obj_id]
                continue
            if is_unseen_long_time and obj_data['status'] == 'tracking':
                print(f"[清理] 丢失的跟踪中物体 ID:{obj_id} 未进入危险区，清除记录。")
                del self.tracked_objects[obj_id]

    def get_current_detections(self, img):
        items = self.model.predict(img, imgsz=320, verbose=False)
        detections = []
        for box in items[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append(
                {'box': (x1, y1, x2, y2), 'center': ((x1 + x2) / 2, (y1 + y2) / 2), 'class_id': int(box.cls[0]),
                 'confidence': float(box.conf[0]), 'matched': False})
        return detections

    def update_tracker(self, current_detections):
        if not self.tracked_objects: return
        obj_id = next(iter(self.tracked_objects));
        obj_data = self.tracked_objects[obj_id]
        obj_data['unseen_frames'] += 1;
        best_match_iou = -1
        best_match_det = None
        for det in current_detections:
            iou = calculate_iou(obj_data['box'], det['box'])
            if iou > best_match_iou:
                best_match_iou = iou;
                best_match_det = det
        if best_match_iou > self.IOU_THRESHOLD:
            det = best_match_det
            obj_data.update({'box': det['box'], 'center': det['center'], 'unseen_frames': 0});
            if det['confidence'] > obj_data.get('max_confidence', 0):
                obj_data['max_confidence'] = det['confidence'];
                obj_data['best_class_id'] = det['class_id']