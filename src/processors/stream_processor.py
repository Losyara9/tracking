import argparse
import json
import os
import time
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

import config
from core.detector import HumanDetector
from core.tracker_factory import create_tracker
from io_results.tracking_io import build_tracking_row, write_tracking_results
from utils.export import TrajectoryExporter
from utils.floor_map import FloorMapGenerator
from utils.homography import HomographyTransformer
from utils.smoothing import CoordinateSmoother
from visualization.visualizer import TrajectoryVisualizer
import threading
import multiprocessing as mp


def _safe_dir_name(name: str) -> str:
    return name.replace("/", "_").replace("\\", "_").replace(":", "_")


@dataclass
class StreamSpec:
    camera_id: str
    url: Union[int, str]
    homography_path: str
    camera_calibration_path: Optional[str] = None
    output_stem: Optional[str] = None

    @staticmethod
    def _parse_url(v: Any) -> Union[int, str]:
        # Important for Windows webcams:
        # `cv2.VideoCapture(0)` expects int index, but JSON often stores "0" as string.
        if isinstance(v, int):
            return v
        if isinstance(v, str):
            s = v.strip()
            if s.isdigit():
                try:
                    return int(s)
                except Exception:
                    return s
            return s
        return str(v)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "StreamSpec":
        return StreamSpec(
            camera_id=str(d["camera_id"]),
            url=StreamSpec._parse_url(d["url"]),
            homography_path=str(d["homography_path"]),
            camera_calibration_path=str(d["camera_calibration_path"]) if d.get("camera_calibration_path") else None,
            output_stem=str(d["output_stem"]) if d.get("output_stem") else None,
        )


def _load_stream_specs(path: Path) -> List[StreamSpec]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, list):
        raise ValueError("streams-json must contain a JSON array")
    return [StreamSpec.from_dict(item) for item in raw]


def _maybe_load_camera_calibration(calib_path: Optional[str]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if not calib_path:
        return None
    p = Path(calib_path)
    if not p.exists():
        raise FileNotFoundError(f"camera_calibration_path not found: {p}")

    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)

    camera_matrix = np.array(data["camera_matrix"], dtype=np.float64)
    dist_coeffs = np.array(data["dist_coeffs"], dtype=np.float64)
    return camera_matrix, dist_coeffs


class FrameGrabber(threading.Thread):
    """
    Opens cv2.VideoCapture in the MAIN process, grabs frames in a thread,
    and pushes them to a multiprocessing.Queue for a worker process.

    This architecture is required on Windows for built-in webcams (url=0),
    because some OpenCV backends can't open a camera inside a spawn'ed process.
    """

    def __init__(
        self,
        stream: StreamSpec,
        out_queue: "mp.Queue",
        *,
        queue_maxsize: int,
        stop_event: threading.Event,
        read_sleep_s: float = 0.0,
        preferred_backend: Optional[int] = None,
    ) -> None:
        super().__init__(name=f"FrameGrabber[{stream.camera_id}]", daemon=True)
        self.stream = stream
        self.out_queue = out_queue
        self.queue_maxsize = max(1, int(queue_maxsize))
        self.stop_event = stop_event
        self.read_sleep_s = float(read_sleep_s)
        self.preferred_backend = preferred_backend

        self.cap: Optional[cv2.VideoCapture] = None
        self.fps: float = 0.0

    def _open_capture(self) -> cv2.VideoCapture:
        url = self.stream.url
        # Prefer DirectShow for local webcams on Windows if requested.
        if self.preferred_backend is not None:
            cap = cv2.VideoCapture(url, self.preferred_backend)
        else:
            cap = cv2.VideoCapture(url)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open stream in main process: {url}")
        return cap

    def _queue_put_drop_oldest(self, item: Any) -> None:
        # Keep the newest frames; drop old ones on backlog.
        try:
            self.out_queue.put_nowait(item)
            return
        except Exception:
            pass

        # If full, drop one and retry once.
        try:
            _ = self.out_queue.get_nowait()
        except Exception:
            return
        try:
            self.out_queue.put_nowait(item)
        except Exception:
            return

    def run(self) -> None:
        try:
            self.cap = self._open_capture()
            self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)

            frame_id = 0
            while not self.stop_event.is_set():
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    break
                frame_id += 1
                # Payload: (frame_id, frame)
                self._queue_put_drop_oldest((frame_id, frame))
                if self.read_sleep_s > 0:
                    time.sleep(self.read_sleep_s)
        except Exception as e:
            # Propagate error to worker via sentinel with error message.
            try:
                self._queue_put_drop_oldest(("__error__", str(e)))
            except Exception:
                pass
        finally:
            try:
                if self.cap is not None:
                    self.cap.release()
            except Exception:
                pass
            # End-of-stream sentinel
            try:
                self._queue_put_drop_oldest(None)
            except Exception:
                pass


def process_one_stream(spec: Dict[str, Any], cfg: Dict[str, Any], frame_queue: "mp.Queue") -> None:
    """
    Обработка одного видеопотока (детекция -> трекинг -> world coords -> экспорты).
    Вызывается из отдельного процесса при многопоточном запуске.
    """
    camera_id = str(spec["camera_id"])
    url = spec.get("url")
    homography_path = str(spec["homography_path"])
    camera_calibration_path = spec.get("camera_calibration_path")
    output_stem = spec.get("output_stem") or camera_id
    source_fps = float(spec.get("source_fps") or 0.0)

    output_root = Path(cfg["output_root"])
    output_dir = output_root / _safe_dir_name(camera_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    videos_dir = output_dir / "videos"
    exports_dir = output_dir / "exports"
    maps_dir = output_dir / "maps"
    videos_dir.mkdir(parents=True, exist_ok=True)
    exports_dir.mkdir(parents=True, exist_ok=True)
    maps_dir.mkdir(parents=True, exist_ok=True)
    batch_saved_frames: List[np.ndarray] = []
    last_video_frame: Optional[np.ndarray] = None

    # error log per camera
    error_path = output_dir / "error.json"
    if error_path.exists():
        error_path.unlink()

    start_time = time.time()
    frame_id = 0
    fps_times_total: List[float] = []

    try:
        homography_file = Path(homography_path)
        if not homography_file.exists():
            raise FileNotFoundError(f"Homography file not found: {homography_file}")

        # Load full homography payload to get optional metadata (real scale + ROI points).
        with open(homography_file, "r", encoding="utf-8") as f:
            homography_payload = json.load(f)

        # Detector & tracker are independent per stream/process.
        detector = HumanDetector(
            model_name=cfg.get("model_name"),
            confidence_threshold=cfg.get("confidence_threshold"),
            iou_threshold=cfg.get("iou_threshold"),
            debug=cfg.get("debug", False),
        )
        tracker = create_tracker(cfg.get("tracker", config.TRACKING_METHOD))

        # Homography + map generator.
        homography_transformer = HomographyTransformer()
        homography_transformer.load(homography_file)
        if not homography_transformer.calibrated or homography_transformer.homography_matrix is None:
            raise ValueError(f"Homography is not calibrated: {homography_file}")

        # If image points exist in the saved calibration, we can reuse them as ROI for detector filtering.
        img_pts = homography_payload.get("image_points")
        if isinstance(img_pts, list) and len(img_pts) == 4:
            try:
                detector.set_roi([(float(p[0]), float(p[1])) for p in img_pts])
            except Exception:
                pass

        floor_map_generator = FloorMapGenerator(
            width_meters=cfg.get("floor_map_width_m", config.FLOOR_MAP_WIDTH_METERS),
            height_meters=cfg.get("floor_map_height_m", config.FLOOR_MAP_HEIGHT_METERS),
            pixels_per_meter=cfg.get("floor_map_pixels_per_meter", config.FLOOR_MAP_PIXELS_PER_METER),
            calibration_width=cfg.get("calibration_area_width", config.CALIBRATION_AREA_WIDTH),
            calibration_height=cfg.get("calibration_area_height", config.CALIBRATION_AREA_HEIGHT),
        )

        visualizer = TrajectoryVisualizer(
            trajectory_length=cfg.get("trajectory_length", config.TRAJECTORY_LENGTH),
        )

        coordinate_smoother = None
        if not cfg.get("no_2d", False) and config.SMOOTHING_METHOD != "none":
            coordinate_smoother = CoordinateSmoother(
                method=config.SMOOTHING_METHOD,
                alpha=config.SMOOTHING_ALPHA,
                window_size=config.SMOOTHING_WINDOW_SIZE,
            )

        # Optional camera intrinsics undistort.
        cam_calib = _maybe_load_camera_calibration(camera_calibration_path)
        camera_matrix = cam_calib[0] if cam_calib else None
        dist_coeffs = cam_calib[1] if cam_calib else None
        newcameramtx = None

        # FPS comes from the main-process grabber when available, else fallback.
        fps = float(source_fps or 0.0)
        if fps <= 0.0:
            fps = float(cfg.get("fallback_fps", config.VIDEO_FPS))

        # Batch mode for long-running streams (24/7).
        # If batch_seconds is set, each batch is exported independently.
        batch_seconds = cfg.get("batch_seconds")
        batch_seconds = float(batch_seconds) if batch_seconds else None
        use_batch_mode = bool(batch_seconds and batch_seconds > 0)

        batch_idx = 1
        batch_start_time = time.time()
        batch_start_frame = frame_id + 1
        batch_frame_count = 0
        batch_fps_times: List[float] = []
        batch_world_trajectories: Dict[int, List[Tuple[int, Tuple[float, float]]]] = {}
        batch_bbox_trajectories: Dict[int, List[Tuple[int, List[float]]]] = {}

        # VideoWriter is created lazily for each batch.

        max_frames = cfg.get("max_frames")
        duration_seconds = cfg.get("duration_seconds")
        stop_time = time.time() + float(duration_seconds) if duration_seconds else None

        exporter = TrajectoryExporter()
        export_formats: List[str] = cfg.get("export_formats", ["xlsx", "json", "pdf"])

        knows_real_dimensions = bool(homography_payload.get("has_real_scale", False))
        map_width_m = homography_payload.get("map_width_m")
        map_height_m = homography_payload.get("map_height_m")
        offset_x_m = float(homography_payload.get("offset_x_m", 0.0) or 0.0)
        offset_y_m = float(homography_payload.get("offset_y_m", 0.0) or 0.0)

        def _finalize_batch() -> None:
            nonlocal batch_idx, batch_start_time, batch_start_frame
            nonlocal batch_frame_count, batch_fps_times, batch_world_trajectories, batch_bbox_trajectories

            if batch_frame_count <= 0:
                return

            # ---- REAL FPS BASED ON PROCESSING ----
            if batch_saved_frames:
                real_fps = batch_frame_count / sum(batch_fps_times) if batch_fps_times else fps

                batch_tag = f"batch_{batch_idx:06d}" if use_batch_mode else "full"
                feed_writer_path = videos_dir / f"{_safe_dir_name(output_stem)}_{batch_tag}_feed.mp4"

                h, w = batch_saved_frames[0].shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(feed_writer_path), fourcc, real_fps, (w, h))

                for f in batch_saved_frames:
                    writer.write(f)

                writer.release()

            # Build per-batch track payload for exporter.
            batch_tracks_to_export: List[Dict[str, Any]] = []
            for track_id, traj in batch_bbox_trajectories.items():
                if not traj:
                    continue
                last_frame_id, last_bbox = traj[-1]
                x1, y1, x2, y2 = last_bbox
                batch_tracks_to_export.append(
                    {
                        "track_id": int(track_id),
                        "bbox": last_bbox,
                        "center": [(x1 + x2) / 2.0, (y1 + y2) / 2.0],
                        "trajectory": traj,
                        "hits": len(traj),
                        "age": 0,
                    }
                )

            batch_tag = f"batch_{batch_idx:06d}" if use_batch_mode else "full"
            batch_stem = f"{_safe_dir_name(output_stem)}_{batch_tag}"
            batch_duration_s = sum(batch_fps_times) if batch_fps_times else 0.0
            batch_processing_fps = (
                float(np.mean([1.0 / t for t in batch_fps_times if t > 1e-6])) if batch_fps_times else 0.0
            )
            batch_avg_fps = (batch_frame_count / batch_duration_s) if batch_duration_s > 0 else 0.0

            # Batch 2D map.
            image_2d_path = None
            if not cfg.get("no_2d", False):
                floor_map = floor_map_generator.generate_map()
                for t_id, wtraj in batch_world_trajectories.items():
                    floor_map = visualizer.draw_trajectory_on_map(floor_map, wtraj, t_id, None)
                image_2d_path = maps_dir / f"{batch_stem}_2d_trajectories.png"
                cv2.imwrite(str(image_2d_path), floor_map)

            # Batch exports.
            for fmt in export_formats:
                export_path = exports_dir / f"{batch_stem}_tracks.{fmt}"
                if fmt == "json":
                    exporter.export_json(
                        batch_tracks_to_export,
                        export_path,
                        world_trajectories=batch_world_trajectories,
                        video_fps=fps,
                        processing_fps=batch_processing_fps,
                        map_width_m=map_width_m,
                        map_height_m=map_height_m,
                        offset_x_m=offset_x_m,
                        offset_y_m=offset_y_m,
                        knows_real_dimensions=knows_real_dimensions,
                    )
                elif fmt == "xlsx":
                    exporter.export_excel(
                        batch_tracks_to_export,
                        export_path,
                        world_trajectories=batch_world_trajectories,
                        video_fps=fps,
                        processing_fps=batch_processing_fps,
                        map_width_m=map_width_m,
                        map_height_m=map_height_m,
                        offset_x_m=offset_x_m,
                        offset_y_m=offset_y_m,
                        knows_real_dimensions=knows_real_dimensions,
                    )
                elif fmt == "pdf":
                    exporter.export_pdf(
                        batch_tracks_to_export,
                        export_path,
                        world_trajectories=batch_world_trajectories,
                        video_fps=fps,
                        processing_fps=batch_processing_fps,
                        map_width_m=map_width_m,
                        map_height_m=map_height_m,
                        offset_x_m=offset_x_m,
                        offset_y_m=offset_y_m,
                        knows_real_dimensions=knows_real_dimensions,
                    )
                else:
                    raise ValueError(f"Unknown export format: {fmt}")

            # Batch metrics.
            metrics = {
                "camera_id": camera_id,
                "url": url,
                "batch_index": batch_idx,
                "batch_tag": batch_tag,
                "frame_start": batch_start_frame,
                "frame_end": (batch_start_frame + batch_frame_count - 1),
                "frames_processed": batch_frame_count,
                "total_time_s": batch_duration_s,
                "avg_fps": float(batch_avg_fps),
                "processing_fps": float(batch_processing_fps),
                "tracks_seen": len(batch_bbox_trajectories),
                "2d_image": str(image_2d_path) if image_2d_path else None,
                "exports_dir": str(exports_dir),
                "video_path": str(feed_writer_path) if feed_writer_path else None,
            }
            metrics_path = output_dir / f"{batch_stem}_metrics.json"
            with open(metrics_path, "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2)

            # Reset batch accumulators.
            batch_idx += 1
            batch_start_time = time.time()
            batch_start_frame = frame_id + 1
            batch_frame_count = 0
            batch_fps_times = []
            batch_world_trajectories = {}
            batch_bbox_trajectories = {}
            batch_saved_frames.clear()
            last_video_frame = None

        while True:
            if stop_time is not None and time.time() >= stop_time:
                break

            frame_start = time.time()
            item = frame_queue.get()
            if item is None:
                break
            if isinstance(item, tuple) and len(item) == 2 and item[0] == "__error__":
                raise RuntimeError(f"FrameGrabber error for {camera_id}: {item[1]}")
            if not (isinstance(item, tuple) and len(item) == 2):
                continue
            _, frame = item
            if frame is None:
                break

            frame_id += 1
            if max_frames is not None and frame_id >= int(max_frames):
                break
            batch_frame_count += 1

            # Undistort if intrinsics present.
            if camera_matrix is not None and dist_coeffs is not None:
                if newcameramtx is None:
                    h, w = frame.shape[:2]
                    newcameramtx, _ = cv2.getOptimalNewCameraMatrix(
                        camera_matrix, dist_coeffs, (w, h), 0.8, (w, h)
                    )
                frame = cv2.undistort(frame, camera_matrix, dist_coeffs, None, newcameramtx)

            video_frame = frame.copy()

            detections = detector.detect(video_frame)
            tracks = tracker.update(detections, frame)

            # Draw tracks and build world trajectory points.
            for track in tracks:
                video_frame = visualizer.draw_track_video_feed(video_frame, track)

                if cfg.get("no_2d", False):
                    continue

                track_id = int(track["track_id"])
                x1, y1, x2, y2 = track["bbox"]
                foot_x = (x1 + x2) / 2.0
                foot_y = y2

                if coordinate_smoother is not None:
                    foot_x, foot_y = coordinate_smoother.smooth_point((foot_x, foot_y), track_id)

                world_point = homography_transformer.transform_point((foot_x, foot_y))
                if world_point is None:
                    continue

                if track_id not in batch_world_trajectories:
                    batch_world_trajectories[track_id] = []

                # batch_world_trajectories[track_id] is List[(global_frame_id, (x_norm, y_norm))]
                batch_world_trajectories[track_id].append((frame_id, (world_point[0], world_point[1])))

                if track_id not in batch_bbox_trajectories:
                    batch_bbox_trajectories[track_id] = []
                batch_bbox_trajectories[track_id].append((frame_id, [float(x1), float(y1), float(x2), float(y2)]))

            # Init writer on first frame (proper size).
            #if cfg.get("save_video", True) and feed_writer is None:
             #   h, w = video_frame.shape[:2]
              #  fourcc = cv2.VideoWriter_fourcc(*"mp4v")
               # batch_tag = f"batch_{batch_idx:06d}" if use_batch_mode else "full"
                #feed_writer_path = videos_dir / f"{_safe_dir_name(output_stem)}_{batch_tag}_feed.mp4"
                #feed_writer = cv2.VideoWriter(str(feed_writer_path), fourcc, fps, (w, h))

            if cfg.get("save_video", True):
                batch_saved_frames.append(video_frame.copy())
                last_video_frame = video_frame

            frame_elapsed = time.time() - frame_start
            batch_fps_times.append(frame_elapsed)
            fps_times_total.append(frame_elapsed)

            # Rotate batch by wall-clock duration for 24/7 mode.
            if use_batch_mode and (time.time() - batch_start_time) >= batch_seconds:
                _finalize_batch()

        _finalize_batch()

        # Overall stream session metrics.
        total_time = time.time() - start_time
        avg_fps = (frame_id / total_time) if total_time > 0 else 0.0
        processing_fps = 0.0
        if fps_times_total:
            valid_times = [t for t in fps_times_total if t > 1e-6]
            if valid_times:
                processing_fps = float(np.mean([1.0 / t for t in valid_times]))

        summary = {
            "camera_id": camera_id,
            "url": url,
            "batch_mode": use_batch_mode,
            "batch_seconds": batch_seconds if use_batch_mode else None,
            "total_frames_processed": frame_id,
            "total_time_s": total_time,
            "avg_fps": float(avg_fps),
            "processing_fps": float(processing_fps),
            "batches_exported": (batch_idx - 1),
        }
        with open(output_dir / f"{_safe_dir_name(output_stem)}_session_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    except Exception as e:
        payload = {
            "camera_id": camera_id,
            "url": url,
            "error": str(e),
        }
        try:
            with open(error_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
        except Exception:
            pass
        # Re-raise so the parent process can see failure.
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-stream human detection & tracking (Docker friendly).")
    parser.add_argument(
        "--streams-json",
        type=str,
        required=True,
        help="Path to JSON file: array of {camera_id, url, homography_path, camera_calibration_path(optional)}",
    )
    parser.add_argument("--output-root", type=str, default=str(config.OUTPUT_DIR))
    parser.add_argument("--tracker", type=str, default="bytetrack", help="Tracking method: bytetrack|deepsort|iou|sort")
    parser.add_argument(
        "--export-formats",
        type=str,
        default="json,xlsx,pdf",
        help="Comma-separated list: json,xlsx,pdf",
    )
    parser.add_argument("--no-2d", action="store_true", help="Disable 2D map generation")
    parser.add_argument("--no-save-video", action="store_true", help="Do not save video with bbox+tracks (feed)")
    parser.add_argument(
        "--batch-seconds",
        type=float,
        default=None,
        help="Rotate output artifacts every N seconds (recommended for 24/7 streams).",
    )
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N frames per stream")
    parser.add_argument("--duration-seconds", type=float, default=None, help="Stop after N seconds per stream")
    parser.add_argument("--max-concurrency", type=int, default=4, help="Max number of parallel streams")
    parser.add_argument("--debug", action="store_true", help="Enable detector debug printing")
    parser.add_argument(
        "--queue-size",
        type=int,
        default=8,
        help="Per-stream frame queue max size (newest frames are kept).",
    )

    args = parser.parse_args()

    streams_path = Path(args.streams_json)
    if not streams_path.exists():
        raise FileNotFoundError(f"--streams-json not found: {streams_path}")

    specs = _load_stream_specs(streams_path)
    export_formats = [x.strip() for x in args.export_formats.split(",") if x.strip()]

    cfg: Dict[str, Any] = {
        "output_root": args.output_root,
        "tracker": args.tracker,
        "export_formats": export_formats,
        "no_2d": bool(args.no_2d),
        "save_video": not bool(args.no_save_video),
        "batch_seconds": args.batch_seconds,
        "max_frames": args.max_frames,
        "duration_seconds": args.duration_seconds,
        "max_concurrency": args.max_concurrency,
        "debug": bool(args.debug),
        # Detector config overrides (optional)
        "model_name": config.MODEL_NAME,
        "confidence_threshold": config.CONFIDENCE_THRESHOLD,
        "iou_threshold": config.IOU_THRESHOLD,
        # Floor map config
        "floor_map_width_m": config.FLOOR_MAP_WIDTH_METERS,
        "floor_map_height_m": config.FLOOR_MAP_HEIGHT_METERS,
        "floor_map_pixels_per_meter": config.FLOOR_MAP_PIXELS_PER_METER,
        "calibration_area_width": config.CALIBRATION_AREA_WIDTH,
        "calibration_area_height": config.CALIBRATION_AREA_HEIGHT,
        "trajectory_length": config.TRAJECTORY_LENGTH,
        "fallback_fps": config.VIDEO_FPS,
    }

    ctx = get_context("spawn")

    # Convert specs to plain dicts for multiprocessing.
    max_conc = max(1, int(args.max_concurrency))
    queue_size = max(1, int(args.queue_size))

    # Main-process grabbers and worker processes.
    stop_events: Dict[str, threading.Event] = {}
    grabbers: Dict[str, FrameGrabber] = {}
    procs: List[Any] = []

    # On Windows, DirectShow is usually best for local webcams.
    preferred_backend = cv2.CAP_DSHOW if os.name == "nt" else None

    for s in specs:
        camera_id = s.camera_id
        stop_ev = threading.Event()
        stop_events[camera_id] = stop_ev

        q: mp.Queue = ctx.Queue(maxsize=queue_size)
        grabber = FrameGrabber(
            s,
            q,
            queue_maxsize=queue_size,
            stop_event=stop_ev,
            preferred_backend=preferred_backend if isinstance(s.url, int) else None,
        )
        grabber.start()
        grabbers[camera_id] = grabber

        spec_dict = {
            "camera_id": s.camera_id,
            "url": s.url,
            "homography_path": s.homography_path,
            "camera_calibration_path": s.camera_calibration_path,
            "output_stem": s.output_stem,
            # We'll update source_fps after grabber opened capture (best effort).
            "source_fps": 0.0,
        }

        # Wait a tiny bit for FPS to be available (non-blocking best effort).
        time.sleep(0.05)
        try:
            spec_dict["source_fps"] = float(grabber.fps or 0.0)
        except Exception:
            spec_dict["source_fps"] = 0.0

        p = ctx.Process(target=process_one_stream, args=(spec_dict, cfg, q))
        p.start()
        procs.append((camera_id, p))

        while len(procs) >= max_conc:
            cam0, p0 = procs[0]
            p0.join()
            stop_events[cam0].set()
            procs.pop(0)

    # Wait remaining
    for cam_id, p in procs:
        p.join()
        stop_events[cam_id].set()

    # Ensure grabbers exit
    for cam_id, g in grabbers.items():
        stop_events[cam_id].set()
        g.join(timeout=2.0)


if __name__ == "__main__":
    main()

