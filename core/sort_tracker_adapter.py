from core.base_tracker import BaseTracker
from core.external.sort import Sort
import numpy as np


class SortTrackerAdapter(BaseTracker):
    def __init__(self):
        self.tracker = Sort()
        self.frame_id = 0
        self.track_history = {}
        self.last_tracks = []

    def update(self, detections, frame=None):
        self.frame_id += 1

        # формат SORT: [x1, y1, x2, y2, score]
        dets = []
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            score = det.get("confidence", 1.0)
            dets.append([x1, y1, x2, y2, score])

        if len(dets) == 0:
            dets = np.empty((0, 5))
        else:
            dets = np.array(dets)

        tracks = self.tracker.update(dets)

        results = []
        for t in tracks:
            x1, y1, x2, y2, track_id = t

            track_id = int(track_id)
            bbox = [x1, y1, x2, y2]

            if track_id not in self.track_history:
                self.track_history[track_id] = []

            self.track_history[track_id].append((self.frame_id, bbox))

            results.append({
                "track_id": track_id,
                "bbox": bbox,
                "center": [(x1 + x2) / 2, (y1 + y2) / 2],
                "trajectory": self.track_history[track_id]
            })

        self.last_tracks = results
        return results

    def get_all_tracks(self):
        return self.last_tracks

    def get_all_tracks_history(self):
        return self.last_tracks

    def reset(self):
        self.__init__()