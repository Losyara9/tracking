from core.base_tracker import BaseTracker
import numpy as np
import supervision as sv


class ByteTrackAdapter(BaseTracker):
    def __init__(self):
        self.tracker = sv.ByteTrack(
            track_activation_threshold=0.15,
            minimum_matching_threshold=0.75,
            lost_track_buffer=50,
            minimum_consecutive_frames=1
        )
        self.frame_id = 0
        self.track_history = {}
        self.last_tracks = []

    def update(self, detections, frame=None):
        self.frame_id += 1

        xyxy = []
        confidences = []

        for det in detections:
            xyxy.append(det["bbox"])
            confidences.append(det.get("confidence", 1.0))

        # 🔥 ВАЖНО: преобразование в numpy
        if len(xyxy) == 0:
            xyxy = np.empty((0, 4))
            confidences = np.array([])
        else:
            xyxy = np.array(xyxy, dtype=float)
            confidences = np.array(confidences, dtype=float)

        detections_sv = sv.Detections(
            xyxy=xyxy,
            confidence=confidences
        )

        tracks = self.tracker.update_with_detections(detections_sv)

        results = []
        for i in range(len(tracks)):
            bbox = tracks.xyxy[i]
            track_id = int(tracks.tracker_id[i])

            if track_id not in self.track_history:
                self.track_history[track_id] = []

            self.track_history[track_id].append((self.frame_id, bbox.tolist()))

            results.append({
                "track_id": track_id,
                "bbox": bbox.tolist(),
                "center": [
                    (bbox[0] + bbox[2]) / 2,
                    (bbox[1] + bbox[3]) / 2
                ],
                "trajectory": self.track_history[track_id]
            })

        self.last_tracks = results
        return results

    def get_all_tracks(self):
        return self.last_tracks

    def get_all_tracks_history(self):
        # Возвращаем историю по всем трек-ид, которые встречались
        # (в отличие от `get_all_tracks()`, где отдаётся только текущее состояние).
        history_tracks = []

        for track_id, traj in self.track_history.items():
            if not traj:
                continue

            last_frame_id, last_bbox = traj[-1]
            x1, y1, x2, y2 = last_bbox

            history_tracks.append({
                "track_id": int(track_id),
                "bbox": last_bbox,
                "center": [(x1 + x2) / 2, (y1 + y2) / 2],
                # trajectory: List[(frame_id, [x1, y1, x2, y2])]
                "trajectory": traj,
                "hits": len(traj),
                "age": 0,  # Байтовый трекер не хранит "age" в том же смысле, что IoU-трекер
            })

        return history_tracks

    def reset(self):
        self.__init__()