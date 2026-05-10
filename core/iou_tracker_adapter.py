from core.base_tracker import BaseTracker
import numpy as np
from typing import List, Dict, Tuple
from narwhals.selectors import matches
import config


class Track:
    # Аргументы: id объекта, bbox, номер кадра
    def __init__(self, track_id: int, bbox: List[float], frame_id: int):
        self.track_id = track_id
        self.bbox = bbox
        self.frame_id = frame_id
        self.hits = 1
        self.age = 0
        self.time_since_update = 0
        self.trajectory = [(frame_id, bbox)]
        self.center = self.calculate_center(bbox)

    # центр bbox
    def calculate_center(self, bbox: List[float]) -> Tuple[float, float]:
        x1, y1, x2, y2 = bbox
        return (x1 + x2) / 2, (y1 + y2) / 2

    # обновление трека новой детекцией
    def update(self, bbox: List[float], frame_id: int):
        self.bbox = bbox
        self.frame_id = frame_id
        self.hits += 1
        self.age = 0
        self.time_since_update = 0
        self.center = self.calculate_center(bbox)
        self.trajectory.append((frame_id, bbox))


class HumanTracker:
    # Аргументы: кол-во кадров для потерянных треков, кол-во подтверждений для валидного трека
    def __init__(self, max_age: int = None, min_hits: int = None):
        self.max_age = max_age or config.MAX_AGE
        self.min_hits = min_hits or config.MIN_HITS
        self.tracks: List[Track] = []
        self.next_id = 1
        self.frame_id = 0
        self.completed_tracks: Dict[int, Dict] = {}

    # обновление трекера новыми детекциями, возвращает список треков
    def update(self, detections: List[Dict]) -> List[Dict]:
        self.frame_id += 1

        # увеличиваем возраст треков
        for track in self.tracks:
            track.age += 1
            track.time_since_update += 1

        # сопоставляем детекции с треками
        matched_tracks = []
        unmatched_detections = []
        unmatched_tracks = []

        if len(detections) > 0 and len(self.tracks) > 0:
            # матрица IOU
            iou_matrix = np.zeros((len(detections), len(self.tracks)))

            for d, det in enumerate(detections):
                for t, track in enumerate(self.tracks):
                    iou_matrix[d, t] = self.calculate_iou(det["bbox"], track.bbox)

            # сопоставление венгерским алгоритмом
            from scipy.optimize import linear_sum_assignment
            det_indices, track_indices = linear_sum_assignment(-iou_matrix)

            for d, t in zip(det_indices, track_indices):
                if iou_matrix[d, t] >= config.IOU_THRESHOLD:
                    matched_tracks.append((d, t))
                else:
                    unmatched_detections.append(d)
                    unmatched_tracks.append(t)

            unmatched_detections = [d for d in range(len(detections)) if d not in [m[0] for m in matched_tracks]]
            unmatched_tracks = [t for t in range(len(self.tracks)) if t not in [m[1] for m in matched_tracks]]
        else:
            unmatched_detections = list(range(len(detections)))
            unmatched_tracks = list(range(len(self.tracks)))

        # обновляем сопоставленные треки
        for d, t in matched_tracks:
            self.tracks[t].update(detections[d]["bbox"], self.frame_id)

        # создаем новые треки для несопоставленных детекций
        for d in unmatched_detections:
            new_track = Track(self.next_id, detections[d]["bbox"], self.frame_id)
            self.tracks.append(new_track)
            self.next_id += 1

        # удаляем старые треки
        self.tracks = [track for track in self.tracks if track.age <= self.max_age]

        # собираем активные треки
        active_tracks = []
        for track in self.tracks:
            if track.hits >= self.min_hits:
                active_tracks.append({
                    "track_id": track.track_id,
                    "bbox": track.bbox,
                    "center": track.center,
                    "trajectory": track.trajectory
                })

        return active_tracks

    # расчет IOU
    def calculate_iou(self, bbox1: List[float], bbox2: List[float]) -> float:
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2

        # пересечение
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)

        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0

        intersection = (x2_i - x1_i) * (y2_i - y1_i)

        # объединение
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0.0

    # получение всех треков
    def get_all_tracks(self) -> List[Dict]:
        return [
            {
                "track_id": track.track_id,
                "bbox": track.bbox,
                "center": track.center,
                "trajectory": track.trajectory
            }
            for track in self.tracks if track.hits >= self.min_hits
        ]

    # получение истории всех треков
    def get_all_tracks_history(self) -> Dict[int, List[Tuple[int, List[float]]]]:
        history = {}
        for track in self.tracks:
            history[track.track_id] = track.trajectory
        for track_id, track_data in self.completed_tracks.items():
            history[track_id] = track_data["trajectory"]
        return history

    # сброс трекера
    def reset(self):
        self.tracks = []
        self.next_id = 1
        self.frame_id = 0
        self.completed_tracks = {}


class IOUTrackerAdapter(BaseTracker):
    def __init__(self):
        self.tracker = HumanTracker()

    def update(self, detections, frame=None):
        return self.tracker.update(detections)

    def reset(self):
        self.tracker.reset()

    def get_all_tracks(self):
        return self.tracker.get_all_tracks()

    def get_all_tracks_history(self):
        return self.tracker.get_all_tracks_history()