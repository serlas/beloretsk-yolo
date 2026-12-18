"""Opt-in real inference smoke test: no pretrained weights, downloads or media."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(os.environ.get('CHECK_YOLO_BACKEND') == '1', 'optional Ultralytics CPU check')
class BackendSmoke(unittest.TestCase):
    def test_local_weights_and_predict(self):
        import numpy as np
        from detection import Detector

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
            'YOLO_OFFLINE': 'true', 'YOLO_AUTOINSTALL': 'false', 'YOLO_CONFIG_DIR': tmp,
            'MPLCONFIGDIR': tmp,
        }):
            from ultralytics import YOLO
            from ultralytics.utils import ROOT

            # Construct the bundled architecture locally, then serialize our own random weights.
            # The output tensor path is exercised, not detection accuracy.
            model = YOLO(str(ROOT / 'cfg/models/v8/yolov8.yaml'), task='detect', verbose=False)
            path = Path(tmp, 'synthetic.pt')
            model.save(str(path))
            detector = Detector()
            detector.load_model(str(path), device='cpu')
            frame = np.full((96, 128, 3), (145, 90, 50), np.uint8)
            result = detector.process_frame(frame)
            self.assertEqual(result.shape, frame.shape)
            self.assertEqual(result.dtype, frame.dtype)
