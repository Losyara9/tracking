import argparse
import json
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

import config
from ..utils.floor_map import FloorMapGenerator, interactive_calibration
from ..utils.homography import HomographyTransformer


def _load_camera_calibration(path: Optional[str]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Camera calibration file not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    camera_matrix = np.array(data["camera_matrix"], dtype=np.float64)
    dist_coeffs = np.array(data["dist_coeffs"], dtype=np.float64)
    return camera_matrix, dist_coeffs


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive homography calibration for one camera/stream.")
    parser.add_argument("--url", type=str, required=True, help="RTSP/HTTP url (or path to video file)")
    parser.add_argument("--output", type=str, required=True, help="Where to save homography JSON")
    parser.add_argument(
        "--camera-calibration",
        type=str,
        default=None,
        help="Optional camera intrinsics JSON (camera_matrix, dist_coeffs) for undistort before clicking.",
    )
    parser.add_argument(
        "--real-size",
        nargs=2,
        type=float,
        metavar=("WIDTH_M", "HEIGHT_M"),
        default=None,
        help="Real size of calibration area in meters (width, height). If set, exports will be in meters.",
    )
    parser.add_argument(
        "--frame-index",
        type=int,
        default=0,
        help="Frame index to use for clicking (for files). For streams, only first grabbed frame is used.",
    )
    args = parser.parse_args()

    try:
        camera_index = int(args.url)
        cap = cv2.VideoCapture(camera_index)
    except ValueError:
        # если не число, используем как путь/URL
        cap = cv2.VideoCapture(args.url)

    if not cap.isOpened():
        raise RuntimeError(f"Unable to open source: {args.url}")

    # For video files allow selecting a later frame
    if args.frame_index and args.frame_index > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.frame_index))

    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        raise RuntimeError("Unable to read a frame for calibration")

    cam_calib = _load_camera_calibration(args.camera_calibration)
    if cam_calib is not None:
        camera_matrix, dist_coeffs = cam_calib
        h, w = frame.shape[:2]
        newcameramtx, _ = cv2.getOptimalNewCameraMatrix(camera_matrix, dist_coeffs, (w, h), 0.8, (w, h))
        frame = cv2.undistort(frame, camera_matrix, dist_coeffs, None, newcameramtx)

    # Click 4 points (TL, TR, BR, BL)
    image_points = interactive_calibration(frame)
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

    # Real scale handling:
    # user provides real calibration area size; we scale the full "extended map" meters accordingly.
    knows_real_dimensions = bool(args.real_size)
    cal_w_m = float(args.real_size[0]) if args.real_size else None
    cal_h_m = float(args.real_size[1]) if args.real_size else None

    scale_x = (cal_w_m / float(config.CALIBRATION_AREA_WIDTH)) if knows_real_dimensions else 1.0
    scale_y = (cal_h_m / float(config.CALIBRATION_AREA_HEIGHT)) if knows_real_dimensions else 1.0

    map_width_m = float(config.FLOOR_MAP_WIDTH_METERS) * scale_x
    map_height_m = float(config.FLOOR_MAP_HEIGHT_METERS) * scale_y
    offset_x_m = float(floor_map_generator.offset_x) * scale_x
    offset_y_m = float(floor_map_generator.offset_y) * scale_y

    homography = HomographyTransformer()
    ok = homography.calibrate(
        image_points=image_points,
        world_points=world_points,
        real_width_m=cal_w_m,
        real_height_m=cal_h_m,
        knows_real_dimensions=knows_real_dimensions,
    )
    if not ok:
        raise RuntimeError("Homography calibration failed")

    # Store metadata needed for non-interactive processing/export.
    homography.image_points = image_points
    homography.map_width_m = map_width_m
    homography.map_height_m = map_height_m
    homography.offset_x_m = offset_x_m
    homography.offset_y_m = offset_y_m
    homography.calibration_area_width_m = cal_w_m
    homography.calibration_area_height_m = cal_h_m

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    homography.save(out)
    print(f"Saved homography: {out}")
    if knows_real_dimensions:
        print(f"Real calibration area: {cal_w_m}m × {cal_h_m}m")
        print(f"Extended map size: {map_width_m:.3f}m × {map_height_m:.3f}m, offset: {offset_x_m:.3f}m, {offset_y_m:.3f}m")


if __name__ == "__main__":
    main()

