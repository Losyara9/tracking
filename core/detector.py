import cv2
import numpy as np
from ultralytics import YOLO
from typing import List, Tuple, Dict, Optional
import config

class HumanDetector:
    def __init__(
            self,
            model_name: str = None,
            confidence_threshold: float = None,
            iou_threshold: float = None,
            roi_points: Optional[List[Tuple[float, float]]] = None,
            debug: bool = None
    ):
    # Аргументы: имя/путь к модели

        self.model_name = model_name or config.MODEL_NAME
        self.confidence_threshold = confidence_threshold or config.CONFIDENCE_THRESHOLD
        self.iou_threshold = iou_threshold or config.IOU_THRESHOLD
        self.roi_points = roi_points
        self.debug = debug if debug is not None else config.DEBUG_DETECTIONS

        # Счетчик кадров для статистики
        self.frame_count = 0

        # Загрузка модели
        self.model = YOLO(self.model_name)

    # Основная функция детекции
    # Передается кадр в качестве аргумента, возвращает координаты ббокса
    # Уверенность и класс
    def detect(self, frame: np.ndarray) -> List[Dict]:
        self.frame_count += 1

        # Запуск YOLO
        results = self.model(
            frame,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            classes=config.CLASS_IDS,
            verbose=False,
            imgsz=640
        )

        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = float(box.conf[0].cpu().numpy())
                class_id = int(box.cls[0].cpu().numpy())

                # Фильтрация только по классу person
                if class_id != 0:
                    continue

                detections.append({
                    'bbox': [float(x1), float(y1), float(x2), float(y2)],
                    'confidence': confidence,
                    'class_id': class_id
                })

        return detections

    def set_roi(self, roi_points: List[Tuple[float, float]]):
        if len(roi_points) != 4:
            raise ValueError('ROI должен содержать ровно 4 точки')
        self.roi_points = roi_points
        print(f"ROI‑фильтр включен, точек: {len(roi_points)}")

    def detect_batch(self, frames: List[np.ndarray]) -> List[List[Dict]]:
        all_detections = []
        for frame in frames:
            detections = self.detect(frame)
            all_detections.append(detections)
        return all_detections