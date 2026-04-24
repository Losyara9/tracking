from core.base_tracker import BaseTracker
from core.tracker import HumanTracker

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