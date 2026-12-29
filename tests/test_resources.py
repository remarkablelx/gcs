import sys
from pathlib import Path
from unittest.mock import Mock, patch


def test_import_and_resource_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = Path(__file__).resolve().parents[1] / "wobudaoa"
    cv2, yolo, serial = Mock(), Mock(), Mock()
    modules = {
        "cv2": cv2, "ultralytics": yolo, "PySide6": Mock(),
        "PySide6.QtWidgets": Mock(QWidget=object),
        "PySide6.QtCore": Mock(QThread=object),
        "PySide6.QtGui": Mock(), "PySide6.QtCharts": Mock(),
    }
    with patch.dict(sys.modules, modules), patch("serial.Serial", serial):
        from wobudaoa import qt_backend
        from wobudaoa.camera import combine

        assert combine.BASE == root / "camera"
        worker = qt_backend.Yolo_Thread(qt_backend.TransBelt())
        serial.assert_not_called()
        cv2.VideoCapture.assert_not_called()
        yolo.YOLO.assert_not_called()
        for name in ("img/logo.png", "img/garbageicon.png", "video/garbage.mp4"):
            path = Path(qt_backend.get_resource_path(name))
            assert path == root / name
            assert path.is_file()
        assert worker.load_models_and_camera()
        model = root / "model/test83_refine_ex.onnx"
        assert model.is_file()
        yolo.YOLO.assert_called_once_with(str(model), task="detect")
