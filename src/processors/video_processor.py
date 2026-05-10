import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

import config
from core.detector import HumanDetector
from core.tracker_factory import create_tracker
from io_results.tracking_io import build_tracking_row, write_tracking_results


def _load_camera_calibration(calibration_path: Optional[Path]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if calibration_path is None:
        return None
    calibration_path = Path(calibration_path)
    if not calibration_path.exists():
        return None
    with open(calibration_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return (
        np.array(payload["camera_matrix"], dtype=np.float64),
        np.array(payload["dist_coeffs"], dtype=np.float64),
    )


def _calculate_iou(box_a: List[float], box_b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    intersection = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(0.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(0.0, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def _match_confidence(track_bbox: List[float], detections: List[Dict[str, Any]]) -> Optional[float]:
    best_score = 0.0
    best_confidence: Optional[float] = None
    for det in detections:
        score = _calculate_iou(track_bbox, det["bbox"])
        if score > best_score:
            best_score = score
            best_confidence = det.get("confidence")
    if best_score < 0.3:
        return None
    return float(best_confidence) if best_confidence is not None else None


class DetectTrackRunner:
    def __init__(
        self,
        *,
        tracker_name: str = config.TRACKING_METHOD,
        model_name: str = config.MODEL_NAME,
        confidence_threshold: float = config.CONFIDENCE_THRESHOLD,
        iou_threshold: float = config.IOU_THRESHOLD,
        debug: bool = config.DEBUG_DETECTIONS,
    ) -> None:
        self.detector = HumanDetector(
            model_name=model_name,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            debug=debug,
        )
        self.tracker = create_tracker(tracker_name)
        self.tracker_name = tracker_name

    def set_roi(self, roi_points: Optional[List[Tuple[float, float]]]) -> None:
        if roi_points:
            self.detector.set_roi(roi_points)

    def run_video(
        self,
        *,
        video_path: Path,
        tracking_output_path: Path,
        source_name: Optional[str] = None,
        camera_calibration_path: Optional[Path] = None,
        max_frames: Optional[int] = None,
    ) -> Dict[str, Any]:
        video_path = Path(video_path)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Unable to open video source: {video_path}")

        fps = int(cap.get(cv2.CAP_PROP_FPS)) or config.VIDEO_FPS
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or config.VIDEO_WIDTH
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or config.VIDEO_HEIGHT
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        calibration = _load_camera_calibration(camera_calibration_path)
        camera_matrix = calibration[0] if calibration else None
        dist_coeffs = calibration[1] if calibration else None
        new_camera_matrix = None

        items: List[Dict[str, Any]] = []
        frame_times: List[float] = []
        detections_per_frame: List[int] = []
        frame_id = 0
        started_at = time.time()

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_started_at = time.time()
                frame_id += 1
                if max_frames is not None and frame_id > int(max_frames):
                    break

                if camera_matrix is not None and dist_coeffs is not None:
                    if new_camera_matrix is None:
                        new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(
                            camera_matrix, dist_coeffs, (width, height), 0.8, (width, height)
                        )
                    frame = cv2.undistort(frame, camera_matrix, dist_coeffs, None, new_camera_matrix)

                detections = self.detector.detect(frame)
                detections_per_frame.append(len(detections))
                tracks = self.tracker.update(detections, frame)

                for track in tracks:
                    bbox = [float(v) for v in track["bbox"]]
                    confidence = _match_confidence(bbox, detections)
                    items.append(
                        build_tracking_row(
                            frame_id=frame_id,
                            track_id=int(track["track_id"]),
                            bbox=bbox,
                            confidence=confidence,
                            source=source_name or video_path.name,
                        )
                    )

                frame_times.append(time.time() - frame_started_at)
        finally:
            cap.release()

        elapsed = time.time() - started_at
        processing_fps = 0.0
        if frame_times:
            valid_times = [t for t in frame_times if t > 1e-6]
            if valid_times:
                processing_fps = float(np.mean([1.0 / t for t in valid_times]))

        metadata = {
            "source": source_name or video_path.name,
            "video_path": str(video_path),
            "tracker": self.tracker_name,
            "fps": float(fps),
            "frame_width": int(width),
            "frame_height": int(height),
            "total_frames": int(total_frames) if total_frames > 0 else int(frame_id),
            "frames_processed": int(frame_id),
            "tracks_total": len({int(row["track_id"]) for row in items}),
            "elapsed_s": float(elapsed),
            "processing_fps": float(processing_fps),
            "avg_detections_per_frame": float(np.mean(detections_per_frame)) if detections_per_frame else 0.0,
            "min_detections_per_frame": int(min(detections_per_frame)) if detections_per_frame else 0,
            "max_detections_per_frame": int(max(detections_per_frame)) if detections_per_frame else 0,
        }
        write_tracking_results(items, tracking_output_path, metadata=metadata)
        return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Run detection and tracking only, then save tracking results.")
    parser.add_argument("--video", type=str, required=True, help="Path to input video")
    parser.add_argument("--output", type=str, required=True, help="Path to tracking_results.json")
    parser.add_argument("--tracker", type=str, default=config.TRACKING_METHOD)
    parser.add_argument("--camera-calibration", type=str, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    runner = DetectTrackRunner(tracker_name=args.tracker)
    metadata = runner.run_video(
        video_path=Path(args.video),
        tracking_output_path=Path(args.output),
        camera_calibration_path=Path(args.camera_calibration) if args.camera_calibration else None,
        max_frames=args.max_frames,
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
