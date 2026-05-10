import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple
import cv2 

import numpy as np

from src.utils.homography import HomographyTransformer


class HomographyAccuracyTester:
    def __init__(self, homography_path: Path, camera_calib_path: str = None):
        self.transformer = HomographyTransformer()
        self.transformer.load(Path(homography_path))
        self.camera_matrix = None
        self.dist_coeffs = None

        if camera_calib_path:
            with open(camera_calib_path, "r") as f:
                data = json.load(f)

            self.camera_matrix = np.array(data["camera_matrix"], dtype=np.float64)
            self.dist_coeffs = np.array(data["dist_coeffs"], dtype=np.float64)

    def evaluate(
        self,
        pixel_points: Sequence[Sequence[float]],
        real_points_m: Sequence[Sequence[float]],
    ) -> Dict[str, Any]:
        if len(pixel_points) != len(real_points_m):
            raise ValueError("pixel_points and real_points_m must have the same length")
        if not pixel_points:
            raise ValueError("At least one control point is required")

        map_width_m = float(self.transformer.map_width_m or 1.0)
        map_height_m = float(self.transformer.map_height_m or 1.0)
        offset_x_m = float(self.transformer.offset_x_m or 0.0)
        offset_y_m = float(self.transformer.offset_y_m or 0.0)

        errors: List[float] = []
        details: List[Dict[str, Any]] = []
        for pixel_point, expected_real_point in zip(pixel_points, real_points_m):
            pt = np.array([[pixel_point]], dtype=np.float32)
            if self.camera_matrix is not None:
                pt = cv2.undistortPoints(
                    pt,
                    self.camera_matrix,
                    self.dist_coeffs,
                    P=self.camera_matrix
                )
            pixel_point_used = pt[0][0]
            mapped = self.transformer.transform_point((float(pixel_point_used[0]), float(pixel_point_used[1])))
            if mapped is None:
                continue

            predicted_x_m = float(mapped[0]) * map_width_m - offset_x_m
            predicted_y_m = float(mapped[1]) * map_height_m - offset_y_m
            expected_x_m = float(expected_real_point[0])
            expected_y_m = float(expected_real_point[1])
            error = float(
                np.linalg.norm(
                    np.array([predicted_x_m, predicted_y_m], dtype=float)
                    - np.array([expected_x_m, expected_y_m], dtype=float)
                )
            )
            errors.append(error)
            details.append(
                {
                    "pixel_point": [float(pixel_point[0]), float(pixel_point[1])],
                    "predicted_m": [predicted_x_m, predicted_y_m],
                    "expected_m": [expected_x_m, expected_y_m],
                    "error_m": error,
                }
            )

        if not errors:
            raise ValueError("No points could be transformed with the provided homography")

        errors_np = np.array(errors, dtype=float)
        return {
            "point_count": len(errors),
            "mean_error_m": float(np.mean(errors_np)),
            "max_error_m": float(np.max(errors_np)),
            "std_error_m": float(np.std(errors_np)),
            "details": details,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate homography accuracy with control points.")
    parser.add_argument("--homography", type=str, required=True)
    parser.add_argument("--control-points", type=str, required=True, help="JSON file with pixel_points and real_points_m")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--camera-calibration", type=str, default=None, help="Optional camera intrinsics JSON for undistortion")
    args = parser.parse_args()

    with open(args.control_points, "r", encoding="utf-8") as f:
        payload = json.load(f)

    tester = HomographyAccuracyTester(Path(args.homography), args.camera_calibration)
    result = tester.evaluate(payload["pixel_points"], payload["real_points_m"])

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
