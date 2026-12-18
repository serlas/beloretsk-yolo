import sys
import tempfile
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from detection import Detector


class Tensor:
    def __init__(self, value):
        self.value = np.array(value)

    def cpu(self):
        return self

    def numpy(self):
        return self.value


class DetectionTests(unittest.TestCase):
    def setUp(self):
        self.detector = Detector()
        self.frame = np.full((80, 120, 3), (205, 132, 59), dtype=np.uint8)

    def test_preview_keeps_input_when_no_model(self):
        np.testing.assert_array_equal(self.detector.process_frame(self.frame), self.frame)

    def test_missing_file_does_not_fall_back_to_download(self):
        with tempfile.TemporaryDirectory() as tmp, patch('detection._load_weights') as load:
            with self.assertRaises(FileNotFoundError):
                self.detector.load_model(str(Path(tmp) / 'missing.pt'))
            load.assert_not_called()

    def test_model_dependency_optional_with_actionable_error(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, ultralytics=None):
            path = Path(tmp, 'synthetic.pt')
            path.touch()
            with self.assertRaisesRegex(RuntimeError, 'requirements.txt'):
                self.detector.load_model(str(path))

    def test_failed_replacement_preserves_active_model_and_device(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp, 'test.pt')
            p.touch()
            previous = Mock()
            with patch('detection._load_weights', return_value=previous) as load:
                self.detector.load_model(str(p))
                load.assert_called_once_with(p.resolve())
            with patch('detection._load_weights', side_effect=ValueError('bad weights')):
                with self.assertRaisesRegex(ValueError, 'bad weights'):
                    self.detector.load_model(str(p), device='other')
            self.assertIs(self.detector.model, previous)
            self.assertEqual(self.detector.device, 'cpu')

    def test_synthetic_prediction_receives_bgr_and_marks_a_copy(self):
        model = self.detector.model = Mock()
        self.detector.names = {0: 'rectangle'}
        boxes = SimpleNamespace(xyxy=Tensor([[10, 30, 70, 60]]), conf=Tensor([.8]), cls=Tensor([0]))
        model.predict.return_value = [Mock(boxes=boxes)]
        source = self.frame.copy()
        result = self.detector.process_frame(self.frame, conf=.7)
        actual = model.predict.call_args
        np.testing.assert_array_equal(actual.args[0], source)
        self.assertEqual(actual.kwargs['conf'], .7)
        self.assertEqual(result.shape, source.shape)
        np.testing.assert_array_equal(result[30, 10], [0, 200, 0])
        np.testing.assert_array_equal(self.frame, source)

    def test_empty_result_preserves_pixels(self):
        self.detector.model = Mock()
        for result in ([], [Mock(boxes=None)]):
            with self.subTest(result=result):
                self.detector.model.predict.return_value = result
                np.testing.assert_array_equal(self.detector.process_frame(self.frame), self.frame)
