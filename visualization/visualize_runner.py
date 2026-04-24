import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, List, Optional, Tuple

import cv2

import config
from tracking_results_io import read_tracking_results
from utils.floor_map import FloorMapGenerator
from utils.visualization import TrajectoryVisualizer


def _group_by_frame(rows: List[Dict[str, Any]]) -> DefaultDict[int, List[Dict[str, Any]]]:
    grouped: DefaultDict[int, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["frame_id"])].append(row)
    return grouped


def _load_mapped_results(mapped_results_path: Optional[Path]) -> Dict[str, Any]:
    if mapped_results_path is None:
        return {"metadata": {}, "items": []}
    with open(mapped_results_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return {
        "metadata": payload.get("metadata", {}),
        "items": payload.get("items", []),
    }


class VisualizationRunner:
    def __init__(self) -> None:
        self.visualizer = TrajectoryVisualizer(
            trajectory_length=config.TRAJECTORY_LENGTH,
            bbox_color=config.BBOX_COLOR,
            trajectory_color=config.TRAJECTORY_COLOR,
            text_color=config.TEXT_COLOR,
        )

    def render(
        self,
        *,
        video_path: Path,
        tracking_results_path: Path,
        mapped_results_path: Optional[Path] = None,
        output_video_path: Optional[Path] = None,
        output_map_video_path: Optional[Path] = None,
        output_map_image_path: Optional[Path] = None,
        show: bool = False,
    ) -> Dict[str, Any]:
        tracking_payload = read_tracking_results(tracking_results_path)
        tracking_by_frame = _group_by_frame(tracking_payload["items"])

        mapped_payload = _load_mapped_results(mapped_results_path)
        mapped_by_frame = _group_by_frame(mapped_payload["items"])

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Unable to open video: {video_path}")

        fps = int(cap.get(cv2.CAP_PROP_FPS)) or config.VIDEO_FPS
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or config.VIDEO_WIDTH
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or config.VIDEO_HEIGHT

        video_writer = None
        map_writer = None
        live_world_trajectories: Dict[int, List[Tuple[int, Tuple[float, float]]]] = {}

        floor_map_generator = None
        if mapped_payload["items"]:
            metadata = mapped_payload["metadata"]
            floor_map_generator = FloorMapGenerator(
                width_meters=float(metadata.get("map_width_m") or config.FLOOR_MAP_WIDTH_METERS),
                height_meters=float(metadata.get("map_height_m") or config.FLOOR_MAP_HEIGHT_METERS),
                pixels_per_meter=config.FLOOR_MAP_PIXELS_PER_METER,
                calibration_width=float(metadata.get("calibration_area_width_m") or config.CALIBRATION_AREA_WIDTH),
                calibration_height=float(metadata.get("calibration_area_height_m") or config.CALIBRATION_AREA_HEIGHT),
            )
            # Set calibration points for drawing the room boundary
            image_points = metadata.get("image_points")
            if image_points and len(image_points) == 4:
                floor_map_generator.set_calibration_points(image_points)

        if output_video_path:
            output_video_path = Path(output_video_path)
            output_video_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            video_writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))

        if output_map_video_path and floor_map_generator is not None:
            output_map_video_path = Path(output_map_video_path)
            output_map_video_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            map_writer = cv2.VideoWriter(
                str(output_map_video_path),
                fourcc,
                fps,
                (floor_map_generator.map_width, floor_map_generator.map_height),
            )

        frame_id = 0
        final_map = None
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_id += 1
                feed_frame = frame.copy()

                for row in tracking_by_frame.get(frame_id, []):
                    feed_frame = self.visualizer.draw_track_video_feed(
                        feed_frame,
                        {"bbox": row["bbox"], "track_id": row["track_id"]},
                    )

                map_frame = None
                if floor_map_generator is not None:
                    map_frame = floor_map_generator.generate_map()
                    # Update trajectories
                    for row in mapped_by_frame.get(frame_id, []):
                        track_id = int(row["track_id"])
                        current_point = (float(row["x_norm"]), float(row["y_norm"]))
                        live_world_trajectories.setdefault(track_id, []).append((frame_id, current_point))
                    # Draw all trajectories
                    for track_id, trajectory in live_world_trajectories.items():
                        current_point = trajectory[-1][1] if trajectory else None
                        map_frame = self.visualizer.draw_trajectory_on_map(
                            map_frame,
                            trajectory,
                            track_id,
                            current_point,
                        )
                    final_map = map_frame.copy()

                if show:
                    cv2.imshow("Video feed", feed_frame)
                    if map_frame is not None:
                        cv2.imshow("2D floor map", map_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == 27:
                        break

                if video_writer is not None:
                    video_writer.write(feed_frame)
                if map_writer is not None and map_frame is not None:
                    map_writer.write(map_frame)
        finally:
            cap.release()
            if video_writer is not None:
                video_writer.release()
            if map_writer is not None:
                map_writer.release()
            if show:
                cv2.destroyAllWindows()

        if output_map_image_path and final_map is not None:
            output_map_image_path = Path(output_map_image_path)
            output_map_image_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(output_map_image_path), final_map)

        return {
            "frames_visualized": frame_id,
            "video_output": str(output_video_path) if output_video_path else None,
            "map_video_output": str(output_map_video_path) if output_map_video_path else None,
            "map_image_output": str(output_map_image_path) if output_map_image_path else None,
            "tracks_total": len(live_world_trajectories) if live_world_trajectories else len(
                {int(row["track_id"]) for row in tracking_payload["items"]}
            ),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Render video overlays and 2D map from saved tracking outputs.")
    parser.add_argument("--video", type=str, required=True)
    parser.add_argument("--tracking-results", type=str, required=True)
    parser.add_argument("--mapped-results", type=str, default=None)
    parser.add_argument("--output-video", type=str, default=None)
    parser.add_argument("--output-map-video", type=str, default=None)
    parser.add_argument("--output-map-image", type=str, default=None)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    runner = VisualizationRunner()
    result = runner.render(
        video_path=Path(args.video),
        tracking_results_path=Path(args.tracking_results),
        mapped_results_path=Path(args.mapped_results) if args.mapped_results else None,
        output_video_path=Path(args.output_video) if args.output_video else None,
        output_map_video_path=Path(args.output_map_video) if args.output_map_video else None,
        output_map_image_path=Path(args.output_map_image) if args.output_map_image else None,
        show=bool(args.show),
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
