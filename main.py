import argparse
import sys
from pathlib import Path
from typing import Optional

import cv2

import config
from evaluation.metrics_runner import MetricsRunner
from homography.homography_mapper import HomographyMapper
from tracking.detect_track_runner import DetectTrackRunner
from utils.floor_map import FloorMapGenerator, interactive_calibration
from utils.homography import HomographyTransformer
from visualization.visualize_runner import VisualizationRunner


DEFAULT_CAMERA_CALIBRATION = Path("scripts") / "calibration_result.json"


def _default_artifacts_dir(video_path: Path) -> Path:
    return Path("results") / video_path.stem


def _prepare_homography(
    *,
    video_path: Path,
    homography_path: Optional[Path],
    no_2d: bool,
) -> Optional[Path]:
    if no_2d:
        return None

    if homography_path and homography_path.exists():
        return homography_path

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video for calibration: {video_path}")

    try:
        ret, first_frame = cap.read()
    finally:
        cap.release()

    if not ret:
        raise RuntimeError("Unable to read first frame for interactive calibration")

    image_points = interactive_calibration(first_frame)
    if image_points is None:
        raise SystemExit(0)

    floor_map_generator = FloorMapGenerator(
        width_meters=config.FLOOR_MAP_WIDTH_METERS,
        height_meters=config.FLOOR_MAP_HEIGHT_METERS,
        pixels_per_meter=config.FLOOR_MAP_PIXELS_PER_METER,
        calibration_width=config.CALIBRATION_AREA_WIDTH,
        calibration_height=config.CALIBRATION_AREA_HEIGHT,
    )
    floor_map_generator.set_calibration_points(image_points)
    world_points = floor_map_generator.calibration_points_world

    transformer = HomographyTransformer()
    success = transformer.calibrate(image_points, world_points)
    if not success:
        raise RuntimeError("Homography calibration failed")

    transformer.image_points = image_points
    transformer.map_width_m = config.FLOOR_MAP_WIDTH_METERS
    transformer.map_height_m = config.FLOOR_MAP_HEIGHT_METERS
    transformer.offset_x_m = float(floor_map_generator.offset_x)
    transformer.offset_y_m = float(floor_map_generator.offset_y)

    output_path = homography_path or (config.DATA_DIR / "homography.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    transformer.save(output_path)
    return output_path


def _load_roi_points(homography_path: Optional[Path]) -> Optional[list]:
    if homography_path is None or not homography_path.exists():
        return None
    transformer = HomographyTransformer()
    transformer.load(homography_path)
    return transformer.image_points


def main() -> None:
    parser = argparse.ArgumentParser(description="Modular human tracking pipeline orchestrator.")
    parser.add_argument("--video", type=str, required=True, help="Path to input video")
    parser.add_argument("--output", type=str, default=None, help="Base output video path for visualized artifacts")
    parser.add_argument("--calibration", type=str, default=None, help="Path to homography JSON")
    parser.add_argument("--camera-calibration", type=str, default=str(DEFAULT_CAMERA_CALIBRATION))
    parser.add_argument("--export", type=str, choices=config.EXPORT_FORMATS, default=None)
    parser.add_argument("--show", action="store_true", help="Show generated visualizations")
    parser.add_argument("--no-2d", action="store_true", help="Disable 2D homography/map branch")
    parser.add_argument("--tracker", type=str, default=config.TRACKING_METHOD)
    parser.add_argument(
        "--stage",
        type=str,
        default="full",
        choices=["full", "detect_track", "map_to_metric", "visualize", "metrics"],
        help="Run full pipeline or only a specific stage",
    )
    parser.add_argument("--tracking-results", type=str, default=None)
    parser.add_argument("--mapped-results", type=str, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"Ошибка: видео не найдено: {video_path}")
        sys.exit(1)

    artifacts_dir = _default_artifacts_dir(video_path)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    tracking_results_path = Path(args.tracking_results) if args.tracking_results else artifacts_dir / f"{video_path.stem}_tracking_results.json"
    mapped_results_path = Path(args.mapped_results) if args.mapped_results else artifacts_dir / f"{video_path.stem}_mapped_results.json"
    metrics_output_path = artifacts_dir / f"{video_path.stem}_metrics.json"
    export_dir = artifacts_dir / "exports"

    output_base = Path(args.output) if args.output else None
    output_video_path = None
    output_map_video_path = None
    output_map_image_path = None
    if output_base is not None:
        output_base.parent.mkdir(parents=True, exist_ok=True)
        output_video_path = output_base.parent / f"{output_base.stem}_feed{output_base.suffix}"
        output_map_video_path = output_base.parent / f"{output_base.stem}_map{output_base.suffix}"
        output_map_image_path = output_base.parent / f"{output_base.stem}_2d_trajectories.png"

    homography_path = Path(args.calibration) if args.calibration else None

    if args.stage in {"full", "detect_track"}:
        prepared_homography = _prepare_homography(
            video_path=video_path,
            homography_path=homography_path,
            no_2d=bool(args.no_2d),
        )
        runner = DetectTrackRunner(tracker_name=args.tracker)
        roi_points = _load_roi_points(prepared_homography)
        runner.set_roi(roi_points)
        metadata = runner.run_video(
            video_path=video_path,
            tracking_output_path=tracking_results_path,
            camera_calibration_path=Path(args.camera_calibration) if args.camera_calibration else None,
            max_frames=args.max_frames,
        )
        print(f"Tracking results saved: {tracking_results_path}")
        if args.stage == "detect_track":
            print(metadata)
            return
        homography_path = prepared_homography

    if args.stage in {"full", "map_to_metric"} and not args.no_2d:
        if homography_path is None:
            raise ValueError("Homography path is required for map_to_metric stage")
        mapper = HomographyMapper(homography_path)
        mapper.run(tracking_results_path, mapped_results_path)
        print(f"Mapped results saved: {mapped_results_path}")
        if args.stage == "map_to_metric":
            return

    if args.stage in {"full", "visualize"}:
        visualization_runner = VisualizationRunner()
        visualization_runner.render(
            video_path=video_path,
            tracking_results_path=tracking_results_path,
            mapped_results_path=mapped_results_path if mapped_results_path.exists() and not args.no_2d else None,
            output_video_path=output_video_path,
            output_map_video_path=output_map_video_path if not args.no_2d else None,
            output_map_image_path=output_map_image_path if not args.no_2d else None,
            show=bool(args.show),
        )
        if args.stage == "visualize":
            return

    if args.stage in {"full", "metrics"}:
        metrics_runner = MetricsRunner()
        export_formats = [args.export] if args.export else None
        metrics_runner.run(
            tracking_results_path=tracking_results_path,
            mapped_results_path=mapped_results_path if mapped_results_path.exists() and not args.no_2d else None,
            metrics_output_path=metrics_output_path,
            export_dir=export_dir if export_formats else None,
            export_formats=export_formats,
        )
        print(f"Metrics saved: {metrics_output_path}")
        if export_formats:
            print(f"Exports saved in: {export_dir}")


if __name__ == "__main__":
    main()
