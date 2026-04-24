from pathlib import Path

import numpy as np
import torch
from boxmot.trackers.botsort.botsort import BotSort

from core.base_tracker import BaseTracker


class BotTrackerAdapter(BaseTracker):
    """
    Real BoT-SORT adapter based on the `boxmot` implementation.

    The adapter keeps the same output contract as other trackers in this project:
    [
      {
        "track_id": int,
        "bbox": [x1, y1, x2, y2],
        "center": [cx, cy],
        "trajectory": [(frame_id, bbox), ...]
      },
      ...
    ]
    """

    def __init__(self):
        # BoT-SORT works with detections in [x1, y1, x2, y2, conf, cls].
        # We run it in class-agnostic mode for the current person-only pipeline.
        self.tracker = BotSort(
            reid_weights=Path("osnet_x0_25_msmt17.pt"),
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            half=bool(torch.cuda.is_available()),
            with_reid=False,
            per_class=False,
        )
        self.frame_id = 0
        self.track_history = {}
        self.last_tracks = []

    def update(self, detections, frame=None):
        self.frame_id += 1
        if frame is None:
            raise ValueError("BotTrackerAdapter requires frame for BoT-SORT update")

        dets = []
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            conf = float(det.get("confidence", 1.0))
            cls = float(det.get("class_id", 0))
            dets.append([x1, y1, x2, y2, conf, cls])

        if len(dets) == 0:
            dets_np = np.empty((0, 6), dtype=np.float32)
        else:
            dets_np = np.asarray(dets, dtype=np.float32)

        tracks = self.tracker.update(dets_np, frame)

        results = []
        for t in tracks:
            x1, y1, x2, y2 = map(float, t[:4])
            track_id = int(t[4])
            bbox = [x1, y1, x2, y2]

            if track_id not in self.track_history:
                self.track_history[track_id] = []
            self.track_history[track_id].append((self.frame_id, bbox))

            results.append(
                {
                    "track_id": track_id,
                    "bbox": bbox,
                    "center": [(x1 + x2) / 2.0, (y1 + y2) / 2.0],
                    "trajectory": self.track_history[track_id],
                }
            )

        self.last_tracks = results
        return results

    def get_all_tracks(self):
        return self.last_tracks

    def get_all_tracks_history(self):
        history_tracks = []
        for track_id, trajectory in self.track_history.items():
            if not trajectory:
                continue

            _, last_bbox = trajectory[-1]
            x1, y1, x2, y2 = last_bbox
            history_tracks.append(
                {
                    "track_id": int(track_id),
                    "bbox": last_bbox,
                    "center": [(x1 + x2) / 2.0, (y1 + y2) / 2.0],
                    "trajectory": trajectory,
                    "hits": len(trajectory),
                    "age": 0,
                }
            )
        return history_tracks

    def reset(self):
        self.__init__()
