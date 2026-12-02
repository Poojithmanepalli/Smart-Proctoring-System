# yolo_detector.py
from ultralytics import YOLO
import numpy as np

class YoloProctorDetector:
    def __init__(self, model_path: str):
        self.model = YOLO(model_path)
        self.class_names = self.model.names  # dict: id -> name

    def detect(self, frame_bgr, conf=0.5):
        """
        Run YOLO on a BGR frame.
        Returns:
          list of dicts:
          {
            'cls_name': str,
            'conf': float,
            'bbox': (x1, y1, x2, y2)
          }
        """
        results = self.model(frame_bgr, imgsz=640, conf=conf, verbose=False)
        objects = []

        if not results:
            return objects

        r = results[0]
        if r.boxes is None:
            return objects

        for box in r.boxes:
            cls_id = int(box.cls[0].item())
            cls_name = self.class_names.get(cls_id, str(cls_id))
            conf_val = float(box.conf[0].item())
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            objects.append({
                "cls_name": cls_name,
                "conf": conf_val,
                "bbox": (x1, y1, x2, y2)
            })

        return objects
