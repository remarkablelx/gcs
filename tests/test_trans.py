from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Lock
from time import sleep
from unittest.mock import Mock, call

import pytest

from wobudaoa import trans


@pytest.fixture
def belt(monkeypatch):
    monkeypatch.delenv("GCS_UART_PORT", raising=False)
    monkeypatch.delenv("GCS_UART_BAUDRATE", raising=False)
    controller = trans.TransBelt()
    controller.uart = Mock(is_open=True, in_waiting=1)
    return controller


def test_config_and_lifecycle(belt, monkeypatch):
    assert (belt.port, belt.baudrate) == ("/dev/my_uart", 9600)
    monkeypatch.setenv("GCS_UART_PORT", "COM7")
    monkeypatch.setenv("GCS_UART_BAUDRATE", "115200")
    explicit = trans.TransBelt("COM8", 38400)
    assert (explicit.port, explicit.baudrate) == ("COM8", 38400)
    serial = Mock(return_value=belt.uart)
    monkeypatch.setattr(trans.serial, "Serial", serial)
    controller = trans.TransBelt()
    monkeypatch.setattr(controller, "_serial_listener", Mock())
    assert controller.initialize_hardware()
    serial.assert_called_once_with("COM7", 115200, timeout=1, write_timeout=2)
    belt.uart.write.assert_called_once_with(b"\xa4\x00")
    controller.shutdown()
    belt.uart.close.assert_called_once()
    assert not controller.is_connected()


def test_frames(belt):
    belt.send_heartbeat()
    belt.open_gate()
    belt.close_gate()
    belt.send_strategy([])
    belt.send_strategy([0, 8])
    belt.send_strategy([1, 3, 7], speed=2)
    assert belt.is_moving
    belt.stop_trans()
    belt.stop_trans()
    assert not belt.is_moving
    belt.send_strategy_back()
    assert belt.is_moving
    assert belt.uart.write.call_args_list == [
        call(b"\xa0"), call(b"\xa4\x01"), call(b"\xa4\x00"),
        call(b"\xa5\x02\x00\x02\x00\x00\x00\x02"),
        call(b"\xa5" + bytes(7)), call(b"\xa5" + b"\x04" * 7),
    ]


def test_all_classes(belt):
    for i in range(-1, 14):
        belt.send_garbage_type(i)
    expected = [2, 2, 2, 1, 1, 1, 1, 4, 4, 4, 3, 3, 3]
    assert belt.uart.write.call_args_list == [call(bytes([0xa6, n])) for n in expected]


def test_closed_serial(belt):
    belt.uart.is_open = False
    belt.send_strategy_back()
    belt.send_strategy([1])
    belt.open_gate()
    belt.close_gate()
    belt.send_garbage_type(2)
    belt.stop_trans()
    with pytest.raises(trans.serial.SerialException):
        belt.send_heartbeat()
    belt.uart.write.assert_not_called()


def test_writes_are_serialized(belt):
    active = Lock()

    def write(frame):
        assert belt.write_lock.locked()
        assert active.acquire(blocking=False)
        try:
            sleep(0.002)
        finally:
            active.release()

    belt.uart.write.side_effect = write
    actions = [belt.send_heartbeat, belt.send_strategy_back, belt.stop_trans, belt.open_gate]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda action: action(), actions * 4))
    assert belt.uart.write.call_count >= 12


def receive(belt, frame):
    stream = BytesIO(frame)

    def read(size):
        data = stream.read(size)
        if stream.tell() == len(frame):
            belt.is_listener_running = False
        return data

    belt.uart.read.side_effect = read
    belt.is_listener_running = True
    belt._serial_listener()


@pytest.mark.parametrize("index,slot", list(enumerate([1, 0, 3, 2])))
def test_full_status(belt, index, slot):
    payload = bytearray(4)
    payload[index] = 1
    receive(belt, b"\x5a" + payload)
    expected = [i == slot for i in range(4)]
    assert belt.get_full_status() == expected
    receive(belt, b"\x5a\x00")
    assert belt.get_full_status() == expected


def test_block_and_resume(belt):
    belt.block_event.set()
    receive(belt, b"\x6a\x01")
    assert not belt.block_event.is_set()
    assert not belt.check_and_clear_reset_request()
    receive(belt, b"\x6a\x00")
    assert belt.block_event.is_set()
    assert belt.check_and_clear_reset_request()
    assert not belt.check_and_clear_reset_request()
    receive(belt, b"\x6a\x00")
    assert not belt.check_and_clear_reset_request()


@pytest.mark.parametrize("left,right,expected", [
    (0, 87, []), (500, 570, [1]), (446, 450, [1, 2]), (90, 120, [7]),
    (0, 640, [1, 2, 3, 4, 5, 6, 7]),
])
def test_overlap(belt, left, right, expected):
    assert belt.find_belts_with_significant_overlap((left, 100, right, 200)) == expected
