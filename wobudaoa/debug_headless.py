import time

if __package__:
    from .trans import TransBelt
    from .yolo_thread import Yolo_Thread
else:
    from trans import TransBelt
    from yolo_thread import Yolo_Thread


def run_headless_debug_mode():
    """
    此函数在没有任何图形界面的情况下运行核心的 Yolo_Thread 逻辑。
    专门用于调试后台处理流程（摄像头、模型、串口通信）。
    """
    print("=" * 60)
    print(">>>   启动无界面调试模式 (Headless Debug Mode)   <<<")
    print(">>>   将直接运行 Yolo_Thread 的核心逻辑。      <<<")
    print(">>>   在终端中按 Ctrl+C 可以随时停止程序。        <<<")
    print("=" * 60)
    print("\n")
    time.sleep(1)

    yolo_worker = None  # 先声明，以便在finally中访问
    try:
        # 1. 创建 Yolo_Thread 实例
        # 这会打印出所有来自 __init__ 方法的 [诊断] 日志。
        print("--- 正在创建 Yolo_Thread 实例... ---")
        yolo_worker = Yolo_Thread(TransBelt())
        print("--- Yolo_Thread 实例创建完毕。 ---\n")

        # 2. 直接调用 run() 方法进入主循环
        # 注意：我们在这里直接调用 .run() 而不是 .start()。
        # 这是因为我们希望所有逻辑在主线程中按顺序执行，
        # 这样调试日志会更清晰，不会有线程并发问题。
        print("--- 即将调用 yolo_worker.run() 进入主处理循环... ---")
        yolo_worker.run()

    except KeyboardInterrupt:
        # 当用户按下 Ctrl+C 时
        print("\n\n[调试] 检测到 Ctrl+C，正在停止程序...")

    except Exception as e:
        # 捕获其他任何未预料到的错误
        print(f"\n\n[严重错误] 无界面调试时发生未捕获的异常: {e}")

    finally:
        # 确保程序退出时，串口和摄像头被释放
        if yolo_worker and yolo_worker.trans.is_connected():
            yolo_worker.trans.shutdown()
            print("[调试] 串口已关闭。")
        if yolo_worker and hasattr(yolo_worker, 'camera') and yolo_worker.camera.isOpened():
            yolo_worker.camera.release()
            print("[调试] 摄像头已释放。")
        print("[调试] 程序已停止。")


if __name__ == '__main__':
    run_headless_debug_mode()