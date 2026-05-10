import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import cv2

import config
from core.detector import HumanDetector
from core.tracker_factory import create_tracker
from io_results.tracking_io import build_tracking_row, write_tracking_results


def _calculate_iou(box_a: List[float], box_b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _match_confidence(track_bbox: List[float], detections: List[Dict[str, Any]]) -> float:
    best_iou = 0.0
    best_conf = 1.0
    for det in detections:
        score = _calculate_iou(track_bbox, det["bbox"])
        if score > best_iou:
            best_iou = score
            best_conf = float(det.get("confidence", 1.0))
    return best_conf if best_iou >= 0.3 else 1.0


class MOTBenchmarkRunner:
    def __init__(self, tracker_name: str = config.TRACKING_METHOD) -> None:
        self.detector = HumanDetector(
            model_name=config.MODEL_NAME,
            confidence_threshold=config.CONFIDENCE_THRESHOLD,
            iou_threshold=config.IOU_THRESHOLD,
            debug=config.DEBUG_DETECTIONS,
        )
        self.tracker = create_tracker(tracker_name)
        self.tracker_name = tracker_name

    def _iter_video_frames(self, video_path: Path) -> Iterable[tuple[int, Any]]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Unable to open video: {video_path}")
        frame_id = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_id += 1
                yield frame_id, frame
        finally:
            cap.release()

    def _iter_sequence_frames(self, sequence_dir: Path) -> Iterable[tuple[int, Any]]:
        image_dir = Path(sequence_dir)
        if image_dir.name != "img1" and (image_dir / "img1").exists():
            image_dir = image_dir / "img1"
        frame_files = sorted(image_dir.glob("*.jpg")) + sorted(image_dir.glob("*.png"))
        if not frame_files:
            raise FileNotFoundError(f"No frames found in {image_dir}")
        for index, frame_path in enumerate(frame_files, start=1):
            frame = cv2.imread(str(frame_path))
            if frame is None:
                continue
            yield index, frame

    def _process_frames(self, frames: Iterable[tuple[int, Any]], source_name: str) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        detections_per_frame: List[int] = []
        for frame_id, frame in frames:
            detections = self.detector.detect(frame)
            detections_per_frame.append(len(detections))
            tracks = self.tracker.update(detections, frame)
            for track in tracks:
                bbox = [float(v) for v in track["bbox"]]
                rows.append(
                    build_tracking_row(
                        frame_id=frame_id,
                        track_id=int(track["track_id"]),
                        bbox=bbox,
                        confidence=_match_confidence(bbox, detections),
                        source=source_name,
                    )
                )
        if detections_per_frame:
            avg_det = sum(detections_per_frame) / len(detections_per_frame)
            print(
                f"[{source_name}] detections/frame avg={avg_det:.2f}, "
                f"min={min(detections_per_frame)}, max={max(detections_per_frame)}"
            )
        return rows

    def _write_mot_txt(self, rows: List[Dict[str, Any]], output_path: Path) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            for row in rows:
                x1, y1, x2, y2 = row["bbox"]
                w = x2 - x1
                h = y2 - y1
                score = float(row.get("confidence", 1.0) or 1.0)
                line = f'{int(row["frame_id"])},{int(row["track_id"])},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},{score:.6f},1,-1,-1\n'
                f.write(line)
        return output_path

    def run(
        self,
        *,
        video_path: Optional[Path] = None,
        mot_sequence_dir: Optional[Path] = None,
        mot_output_path: Path,
        tracking_output_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        if not video_path and not mot_sequence_dir:
            raise ValueError("Either video_path or mot_sequence_dir must be provided")

        if video_path:
            rows = self._process_frames(self._iter_video_frames(Path(video_path)), Path(video_path).name)
            source_name = str(video_path)
        else:
            rows = self._process_frames(self._iter_sequence_frames(Path(mot_sequence_dir)), Path(mot_sequence_dir).name)
            source_name = str(mot_sequence_dir)

        mot_path = self._write_mot_txt(rows, mot_output_path)

        if tracking_output_path is not None:
            write_tracking_results(
                rows,
                tracking_output_path,
                metadata={
                    "source": source_name,
                    "tracker": self.tracker_name,
                    "format": "MOTChallenge",
                },
            )

        return {
            "mot_output_path": str(mot_path),
            "tracking_output_path": str(tracking_output_path) if tracking_output_path else None,
            "rows": len(rows),
            "tracks_total": len({int(row["track_id"]) for row in rows}),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run detect+track and export MOTChallenge results.")
    parser.add_argument("--video", type=str, default=None)
    parser.add_argument("--mot-seq-dir", type=str, default=None, help="Path to MOT sequence root or img1 directory")
    parser.add_argument("--output", type=str, required=True, help="Path to MOTChallenge txt output")
    parser.add_argument("--tracking-output", type=str, default=None, help="Optional tracking_results.json output")
    parser.add_argument("--tracker", type=str, default=config.TRACKING_METHOD)
    args = parser.parse_args()

    runner = MOTBenchmarkRunner(tracker_name=args.tracker)
    result = runner.run(
        video_path=Path(args.video) if args.video else None,
        mot_sequence_dir=Path(args.mot_seq_dir) if args.mot_seq_dir else None,
        mot_output_path=Path(args.output),
        tracking_output_path=Path(args.tracking_output) if args.tracking_output else None,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
