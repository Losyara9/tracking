from abc import ABC, abstractmethod

class BaseTracker:
    @abstractmethod
    def update(self, detections, frame=None):
        pass

    @abstractmethod
    def get_all_tracks(self):
        pass

    @abstractmethod
    def get_all_tracks_history(self):
        pass

    @abstractmethod
    def reset(self):
        raise NotImplementedError