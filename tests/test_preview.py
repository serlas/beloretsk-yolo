import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import cv2
import numpy as np
from PyQt6.QtWidgets import QApplication
from main import MainWindow, demo_frame


class PreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(['preview-tests'])

    def setUp(self):
        self.window = MainWindow()
        self.addCleanup(self.window.close)

    def test_open_and_save_preserve_exact_pixels_without_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, out = Path(tmp, 'shapes.png'), Path(tmp, 'snapshot.png')
            expected = demo_frame()
            self.assertTrue(cv2.imwrite(str(source), expected))
            with patch('main.QFileDialog.getOpenFileName', return_value=(str(source), '')):
                self.window.open_image_btn.click()
            np.testing.assert_array_equal(self.window.current_frame, expected)
            self.assertFalse(self.window.image_label.pixmap().isNull())
            with patch('main.QFileDialog.getSaveFileName', return_value=(str(out), '')), \
                    patch('main.QMessageBox.information') as note:
                self.window.save_snapshot_btn.click()
            note.assert_called_once()
            np.testing.assert_array_equal(cv2.imread(str(out)), expected)

    def test_save_failure_never_reports_success(self):
        self.window._show_frame(demo_frame())
        with patch('main.QFileDialog.getSaveFileName', return_value=('bad.png', '')), \
                patch('main.cv2.imwrite', return_value=False), \
                patch('main.QMessageBox.critical') as error, patch('main.QMessageBox.information') as ok:
            self.window.save_snapshot_btn.click()
            error.assert_called_once()
            ok.assert_not_called()

    def test_cancel_model_picker_is_a_no_op(self):
        with patch('main.QFileDialog.getOpenFileName', return_value=('', '')), \
                patch.object(self.window.detector, 'load_model') as load, \
                patch('main.QMessageBox.information') as note:
            self.window.load_model_btn.click()
            load.assert_not_called()
            note.assert_not_called()

    def test_entry_point_shows_synthetic_frame_before_event_loop(self):
        # Enter the real main.py path; leave Qt on its first event-loop tick.
        # Ultralytics is explicitly unavailable, even if installed on the developer machine.
        script = """
import runpy, sys
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication
sys.modules['ultralytics'] = None
def check():
    app = QApplication.instance()
    windows = [w for w in app.topLevelWidgets() if hasattr(w, 'current_frame') and w.isVisible()]
    ok = len(windows) == 1 and windows[0].current_frame.shape == (300, 480, 3)
    app.exit(0 if ok else 1)
original = QApplication.exec
def checked_event_loop():
    QTimer.singleShot(0, check)
    return original()
QApplication.exec = staticmethod(checked_event_loop)
sys.argv = ['main.py', '--demo']
runpy.run_path('main.py', run_name='__main__')
"""
        result = subprocess.run([sys.executable, '-c', script], cwd=Path(__file__).resolve().parents[1],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
