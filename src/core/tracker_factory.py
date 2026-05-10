from .iou_tracker_adapter import IOUTrackerAdapter
from .deepsort_tracker_adapter import DeepSortTrackerAdapter
from .sort_tracker_adapter import SortTrackerAdapter
from .bytetrack_adapter import ByteTrackAdapter
from .bot_tracker_adapter import BotTrackerAdapter

def create_tracker(name):
    name = str(name).strip().lower()

    if name == "iou":
        return IOUTrackerAdapter()

    if name == "deepsort":
        return DeepSortTrackerAdapter()

    if name == "sort":
        return SortTrackerAdapter()

    if name == "bytetrack":
        return ByteTrackAdapter()

    if name in {"bot", "bottracker", "bot-tracker", "botsort", "bot-sort"}:
        return BotTrackerAdapter()

    raise ValueError("Unknown tracker")