from core.base_tracker import BaseTracker
from deep_sort_realtime.deepsort_tracker import DeepSort


class DeepSortTrackerAdapter(BaseTracker):
    def __init__(self):
        self.tracker = DeepSort()
        self.last_tracks = []
        self.track_history = {}
        self.frame_id = 0

    def update(self, detections, frame=None):

        self.frame_id += 1

        bbox_list = []
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            w = x2 - x1
            h = y2 - y1
            bbox_list.append(([x1, y1, w, h], det.get("confidence", 1.0), "person"))

        tracks = self.tracker.update_tracks(bbox_list, frame=frame)

        results = []
        for track in tracks:
            if not track.is_confirmed():
                continue

            l, t, r, b = track.to_ltrb()

            track_id = int(track.track_id)
            bbox = [l, t, r, b]

            # если трек новый — создаем историю
            if track_id not in self.track_history:
                self.track_history[track_id] = []

            # добавляем точку в историю
            self.track_history[track_id].append((self.frame_id, bbox))

            results.append({
                "track_id": track_id,
                "bbox": bbox,
                "center": [(l + r) / 2, (t + b) / 2],
                "trajectory": self.track_history[track_id]
            })

        self.last_tracks = results
        return results

    def get_all_tracks(self):
        return self.last_tracks

    def get_all_tracks_history(self):
        history_tracks = []

        for track_id, trajectory in self.track_history.items():
            if not trajectory:
                continue

            last_frame_id, last_bbox = trajectory[-1]
            x1, y1, x2, y2 = last_bbox
            center = [(x1 + x2) / 2, (y1 + y2) / 2]

            history_tracks.append({
                "track_id": int(track_id),
                "bbox": last_bbox,
                "center": center,
                "trajectory": trajectory,
                "hits": len(trajectory),
                "age": 0,  # DeepSORT адаптер не хранит age в терминах IoU-трекера
            })

        return history_tracks

    def reset(self):
        self.__init__()