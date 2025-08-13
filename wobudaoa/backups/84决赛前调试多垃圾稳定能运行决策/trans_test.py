import serial
import time
import numpy as np
import cv2
import threading


class TransBelt:
    def __init__(self):
        self.trans_num = 7
        self.is_moving = False
        self.full_status = [False, False, False, False]
        # self.last_full_signal_time = 0
        self.lock = threading.Lock()
        self.block_event = threading.Event()
        # ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼ 【新增】 ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
        # 用于在解除阻塞后，请求上层逻辑重置状态
        self.reset_requested = False
        self.reset_lock = threading.Lock()
        # ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲ 【新增】 ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲
        self.uart = None
        self.listener_thread = None
        self.is_listener_running = False

        top_points = [(149, 73), (197, 73), (244, 73), (294, 73), (343, 73), (390, 73), (440, 73), (482, 73)]
        bottom_points = [(76, 419), (156, 422), (226, 423), (293, 425), (359, 425), (429, 423), (502, 423), (567, 423)]

        self.belts_corners = []
        for i in range(7):
            self.belts_corners.append(np.array([
                top_points[i], top_points[i + 1], bottom_points[i + 1], bottom_points[i]
            ], dtype=np.int32))
        self.belts_corners.reverse()
        print("[配置] TransBelt: 传送带几何数据已加载。")

        self.HARDWARE_COMMAND_MAP = {
            0: b'\x02', 1: b'\x02', 2: b'\x02',
            3: b'\x01', 4: b'\x01', 5: b'\x01', 6: b'\x01',
            7: b'\x04', 8: b'\x04', 9: b'\x04',
            10: b'\x03', 11: b'\x03', 12: b'\x03'
        }

    def is_connected(self):
        return self.uart and self.uart.is_open

    def initialize_hardware(self):
        try:
            self.uart = serial.Serial("/dev/my_uart", 9600, timeout=1, write_timeout=2)
            if not self.uart.isOpen(): self.uart.open()
            print("[初始化] 串口连接成功。")
            self.close_gate()
            self.is_listener_running = True
            self.block_event.set()
            #【修改】确保每次初始化时重置请求为False
            with self.reset_lock:
                self.reset_requested = False
            if self.listener_thread is None or not self.listener_thread.is_alive():
                self.listener_thread = threading.Thread(target=self._serial_listener, daemon=True)
                self.listener_thread.start()
                print("[初始化] 后台串口监听线程已启动。")
            return True
        except serial.SerialException as e:
            print(f"[初始化错误] 无法打开串口: {e}")
            self.uart = None
            return False

    def shutdown(self):
        print("[硬件] 正在关闭硬件接口...")
        self.is_listener_running = False
        self.block_event.set()
        if self.listener_thread and self.listener_thread.is_alive():
            self.listener_thread.join(timeout=1.0)
        if self.uart and self.uart.isOpen():
            try:
                self.uart.close()
            except Exception as e:
                print(f"[硬件] 关闭串口时发生错误: {e}")
        self.uart = None
        self.listener_thread = None
        print("[硬件] 硬件接口已完全关闭。")

    def send_heartbeat(self):
        if not self.is_connected():
            raise serial.SerialException("Heartbeat failed: UART not open.")
        self.uart.write(b'\xa0')

    def _serial_listener(self):
        print("[硬件] 串口监听线程已开始。")
        while self.is_listener_running:
            try:
                if not self.is_connected(): break
                if self.uart.in_waiting > 0:
                    header = self.uart.read(1)
                    if header == b'\x5a':
                        # ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼ 【修改】 ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
                        # 简化满载信号处理逻辑，直接更新状态，不再关心时间戳
                        payload = self.uart.read(4)
                        if len(payload) == 4:
                            # 硬件接线定义：[有害, 可回收, 其他, 厨余]
                            # UI显示顺序：   [有害, 可回收, 其他, 厨余] (manzai_garbage_types)
                            # payload字节顺序对应：[可回收, 有害, 厨余, 其他] (根据之前逻辑反推)
                            # 转换为UI顺序：
                            new_status = [bool(payload[1]), bool(payload[0]), bool(payload[3]), bool(payload[2])]
                            print(f"[UART RX] 接收到满载信号: 5a {payload.hex(' ')} -> 解析为: {new_status}")
                            with self.lock:
                                self.full_status = new_status
                        # ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲ 【修改】 ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲
                    elif header == b'\x6a':
                        # ... 阻塞信号处理逻辑不变 ...
                        payload = self.uart.read(1)
                        print(f"[UART RX] 接收到阻塞信号: 6a {payload.hex(' ')}")
                        if payload == b'\x01':
                            if self.block_event.is_set():
                                print("[系统控制] 收到阻塞指令 (6a 01)，系统将暂停。")
                                self.block_event.clear()
                        elif payload == b'\x00':
                            if not self.block_event.is_set():
                                print("[系统控制] 收到恢复指令 (6a 00)，系统将继续。")
                                with self.reset_lock:
                                    self.reset_requested = True
                                self.block_event.set()
            except serial.SerialException: break
            except Exception as e: print(f"[监听线程错误] 未知异常: {e}")
            time.sleep(0.05)
        self.is_listener_running = False
        print("[硬件] 串口监听线程已停止。")

    def wait_if_blocked(self):
        if not self.block_event.is_set():
            print("\n[系统状态] 检测到阻塞信号，处理线程将在此暂停...")
            self.stop_trans()
            print("[安全操作] 已发送传送带停止指令。")
            self.block_event.wait()
            print("[系统状态] 阻塞已解除，处理线程继续执行。")

    # ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼ 【新增】 ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
    def check_and_clear_reset_request(self):
        """
        线程安全地检查并清除重置请求标志。
        """
        with self.reset_lock:
            was_requested = self.reset_requested
            self.reset_requested = False
            return was_requested
    # ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲ 【新增】 ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲

    # ... 其他方法保持不变 ...
    def get_full_status(self):
        with self.lock: return list(self.full_status)
    # def get_last_full_signal_time(self):
    #     with self.lock: return self.last_full_signal_time
    def find_belts_with_significant_overlap(self, object_box):
        activated_belts = [];
        object_x1, _, object_x2, _ = object_box;
        for i, corners in enumerate(self.belts_corners):
            belt_x_coords = corners[:, 0];
            belt_x_min = np.min(belt_x_coords);
            belt_x_max = np.max(belt_x_coords);
            overlap_x1 = max(object_x1, belt_x_min);
            overlap_x2 = min(object_x2, belt_x_max);
            overlap_width = max(0, overlap_x2 - overlap_x1)
            if overlap_width > 0: activated_belts.append(i + 1)
        return sorted(activated_belts)
    def send_strategy(self, belt_indices: list, speed: int = 1):
        if not self.is_connected(): return
        try:
            idx = [0] * self.trans_num
            if belt_indices:
                for belt_index in belt_indices:
                    if 1 <= belt_index <= self.trans_num: idx[belt_index - 1] = speed
            cont = b"\xa5" + bytes(idx)
            if any(idx): self.uart.write(cont); self.is_moving = True
        except serial.SerialException:
            print("[SEND ERROR] send_strategy failed.")
            raise
    def send_strategy_back(self):
        if not self.uart: return
        cont = b"\xa5\04\04\04\04\04\04\04"
        print(f"[UART TX] send_strategy_back, Hex: {cont.hex(' ')}")
        self.uart.write(cont)
        self.is_moving = True
    def stop_trans(self):
        if not self.is_connected() or not self.is_moving: return
        try:
            print("[发送指令] stop_trans -> 停止所有传送带")
            self.uart.write(b"\xa5\x00\x00\x00\x00\x00\x00\x00")
            self.is_moving = False
        except serial.SerialException:
            print("[SEND ERROR] stop_trans failed.")
            raise
    def open_gate(self):
        if not self.is_connected(): return
        self.uart.write(b"\xa4\x01")
    def close_gate(self):
        if not self.is_connected(): return
        self.uart.write(b"\xa4\x00")
    def send_garbage_type(self, idx: int):
        if not self.is_connected(): return
        command_byte = self.HARDWARE_COMMAND_MAP.get(idx)
        if command_byte: self.uart.write(b"\xa6" + command_byte)


# ... manual_control_main 部分无需修改 ...

def print_help_menu():
    """打印操作菜单"""
    print("\n" + "=" * 60)
    print("=== 硬件手动控制模式 ===")
    print("--- 传送带控制 ---")
    print("  输入数字 1-7:       启动对应的单根传送带 (例如: 输入 '3')")
    print("  输入逗号分隔的数字:  同时启动多根传送带 (例如: 输入 '2,3,4')")
    print("  输入 'a':  同时启动所有传送带，速度1快 (例如: 输入 'a')")
    print("  输入 'aa':  同时启动所有传送带，速度2慢 (例如: 输入 'aa')")
    print("  输入 'b':  同时倒退所有传送带，速度1快 (例如: 输入 'b')")
    print("  输入 's' 或 '0':     停止所有传送带")
    print("  输入 'd':  控制挡板开启 (例如: 输入 'd')")
    print("  输入 'c':  控制挡板关闭 (例如: 输入 'c')")
    print("\n--- 分类指令控制 ---")
    print("  输入 'w':           发送“可回收垃圾”指令 (类别 0)")
    print("  输入 'e':           发送“厨余垃圾”指令 (类别 1)")
    print("  输入 'r':           发送“有害垃圾”指令 (类别 2)")
    print("  输入 't':           发送“其他垃圾”指令 (类别 3)")
    print("\n--- 其他 ---")
    print("  输入 'help':        显示此帮助菜单")
    print("  输入 'q' 或 'quit': 退出程序")
    print("=" * 60)


def manual_control_main():
    """手动控制主函数"""

    trans_controller = TransBelt()

    # --- 核心修改点：调用硬件初始化 ---
    print("正在初始化硬件...")
    if not trans_controller.initialize_hardware():
        print("[错误] 硬件初始化失败，无法启动手动控制模式。")
        return  # 如果硬件初始化失败，直接退出
    print("硬件初始化成功！")
    # --- 修改结束 ---

    print_help_menu()

    while True:
        try:
            command = input("\n请输入指令: ").strip().lower()

            if command in ['q', 'quit']:
                print("正在退出程序...")
                break
            elif command in ['s', '0']:
                trans_controller.stop_trans()
            elif command.replace(',', '').isdigit():
                try:
                    belt_indices = [int(x.strip()) for x in command.split(',')]
                    trans_controller.send_strategy(belt_indices)
                except ValueError:
                    print("[错误] 请输入有效的数字或逗号分隔的数字。")
            elif command == 'a':
                trans_controller.send_strategy([1, 2, 3, 4, 5, 6, 7], speed=1)
            elif command == 'aa':
                trans_controller.send_strategy([1, 2, 3, 4, 5, 6, 7], speed=2)
            elif command == 'aaa':
                trans_controller.send_strategy([1, 2, 3, 4, 5, 6, 7], speed=3)
            elif command == 'b':
                trans_controller.send_strategy_back()
            elif command == 'd':
                trans_controller.open_gate()
            elif command == 'c':
                trans_controller.close_gate()
            elif command == 'w':
                trans_controller.send_garbage_type(3)
            elif command == 'e':
                trans_controller.send_garbage_type(0)
            elif command == 'r':
                trans_controller.send_garbage_type(7)
            elif command == 't':
                trans_controller.send_garbage_type(10)
            elif command == 'help':
                print_help_menu()
            else:
                print(f"[错误] 未知指令: '{command}'。")

        except KeyboardInterrupt:
            print("\n检测到 Ctrl+C，正在退出...")
            break
        except Exception as e:
            print(f"[运行时错误] 发生异常: {e}")

    if trans_controller.uart and trans_controller.uart.isOpen():
        trans_controller.uart.close()
        print("串口已关闭。")
    print("程序已停止。")


if __name__ == '__main__':
    manual_control_main()