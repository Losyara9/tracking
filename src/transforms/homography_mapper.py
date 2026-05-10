import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from io_results.tracking_io import read_tracking_results
from utils.homography import HomographyTransformer


class HomographyMapper:
    def __init__(self, homography_path: Path) -> None:
        self.homography_path = Path(homography_path)
        self.transformer = HomographyTransformer()
        self.transformer.load(self.homography_path)
        if not self.transformer.calibrated or self.transformer.homography_matrix is None:
            raise ValueError(f"Homography is not calibrated: {self.homography_path}")

    def map_rows(self, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        mapped_rows: List[Dict[str, Any]] = []
        map_width_m = float(self.transformer.map_width_m or 1.0)
        map_height_m = float(self.transformer.map_height_m or 1.0)
        offset_x_m = float(self.transformer.offset_x_m or 0.0)
        offset_y_m = float(self.transformer.offset_y_m or 0.0)

        for row in rows:
            point = tuple(row["center"])
            mapped = self.transformer.transform_point(point)
            if mapped is None:
                continue

            x_norm, y_norm = float(mapped[0]), float(mapped[1])
            x_m = x_norm * map_width_m
            y_m = y_norm * map_height_m

            mapped_rows.append(
                {
                    "frame_id": int(row["frame_id"]),
                    "track_id": int(row["track_id"]),
                    "bbox": [float(v) for v in row["bbox"]],
                    "center": [float(v) for v in row["center"]],
                    "x_norm": x_norm,
                    "y_norm": y_norm,
                    "x_m": x_m,
                    "y_m": y_m,
                    "x_cal_m": x_m - offset_x_m,
                    "y_cal_m": y_m - offset_y_m,
                    "confidence": row.get("confidence"),
                    "source": row.get("source"),
                }
            )
        return mapped_rows

    def run(self, tracking_results_path: Path, output_path: Path) -> Path:
        tracking_payload = read_tracking_results(tracking_results_path)
        mapped_rows = self.map_rows(tracking_payload["items"])
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "schema": "mapped_results/v1",
            "metadata": {
                "tracking_schema": tracking_payload.get("schema"),
                "tracking_metadata": tracking_payload.get("metadata", {}),
                "homography_path": str(self.homography_path),
                "has_real_scale": bool(self.transformer.has_real_scale),
                "map_width_m": self.transformer.map_width_m,
                "map_height_m": self.transformer.map_height_m,
                "offset_x_m": self.transformer.offset_x_m,
                "offset_y_m": self.transformer.offset_y_m,
                "calibration_area_width_m": self.transformer.calibration_area_width_m,
                "calibration_area_height_m": self.transformer.calibration_area_height_m,
                "image_points": self.transformer.image_points,
            },
            "items": mapped_rows,
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Map saved tracking results to floor coordinates using homography.")
    parser.add_argument("--tracking-results", type=str, required=True)
    parser.add_argument("--homography", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    mapper = HomographyMapper(Path(args.homography))
    output = mapper.run(Path(args.tracking_results), Path(args.output))
    print(output)


if __name__ == "__main__":
    main()
