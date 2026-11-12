import os
import cv2
import numpy as np

try:
    from ultralytics import YOLO
except Exception as e:
    YOLO = None


class Detector:
    """Обёртка для модели YOLO (ultralytics).

    Методы:
    - load_model(model_path=None)
    - process_frame(frame, overlay=True)
    """

    def __init__(self):
        self.model = None
        self.names = None
        self.device = 'cpu'

    def load_model(self, model_path: str = None, device: str = None):
        if YOLO is None:
            raise RuntimeError('Пакет ultralytics не установлен. Установите через `pip install ultralytics`')
        if device:
            self.device = device
        if model_path and os.path.exists(model_path):
            self.model = YOLO(model_path)
        else:
            # use small pretrained if no path provided
            self.model = YOLO('yolov8n.pt')
        # try to read class names
        try:
            self.names = self.model.names
        except Exception:
            self.names = None

    def process_frame(self, frame: np.ndarray, overlay: bool = True, conf: float = 0.25):
        """Принимает BGR numpy frame, возвращает BGR annotated frame."""
        if self.model is None:
            # ничего не делать, вернуть оригинал
            return frame

        # ultralytics expects RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.model.predict(rgb, imgsz=640, device=self.device, conf=conf)
        # results is a list, берем первый
        if not results:
            return frame
        res = results[0]

        annotated = frame.copy()
        # boxes may be empty
        try:
            boxes = res.boxes
            if boxes is None:
                return annotated
            xyxy = boxes.xyxy.cpu().numpy() if hasattr(boxes, 'xyxy') else []
            confs = boxes.conf.cpu().numpy() if hasattr(boxes, 'conf') else []
            cls_ids = boxes.cls.cpu().numpy() if hasattr(boxes, 'cls') else []
        except Exception:
            # fallback: try to parse res.boxes.data
            try:
                data = res.boxes.data.cpu().numpy()
                xyxy = data[:, :4]
                confs = data[:, 4]
                cls_ids = data[:, 5].astype(int)
            except Exception:
                return annotated

        h, w = annotated.shape[:2]
        for i, box in enumerate(xyxy):
            x1, y1, x2, y2 = [int(x) for x in box]
            conf = float(confs[i]) if i < len(confs) else 0.0
            cls_id = int(cls_ids[i]) if i < len(cls_ids) else -1
            label = f'{self.names[cls_id]}' if (self.names and cls_id in self.names) else str(cls_id)
            caption = f'{label} {conf:.2f}'
            if overlay:
                color = (0, 200, 0)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                # put label background
                (tw, th), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(annotated, (x1, y1 - th - 6), (x1 + tw + 6, y1), color, -1)
                cv2.putText(annotated, caption, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        return annotated


if __name__ == '__main__':
    print('detection module loaded. Use Detector class from your application.')



