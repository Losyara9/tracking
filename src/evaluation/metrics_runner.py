import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, List, Optional, Tuple

import numpy as np

import config
from io_results.tracking_io import read_tracking_results
from utils.export import TrajectoryExporter


def _load_mapped_results(mapped_results_path: Optional[Path]) -> Dict[str, Any]:
    if mapped_results_path is None:
        return {"metadata": {}, "items": []}
    with open(mapped_results_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return {"metadata": payload.get("metadata", {}), "items": payload.get("items", [])}


class MetricsRunner:
    def __init__(self) -> None:
        self.exporter = TrajectoryExporter()

    def _group_tracking_by_track(self, rows: List[Dict[str, Any]]) -> DefaultDict[int, List[Dict[str, Any]]]:
        grouped: DefaultDict[int, List[Dict[str, Any]]] = defaultdict(list)
        for row in rows:
            grouped[int(row["track_id"])].append(row)
        for track_id in grouped:
            grouped[track_id] = sorted(grouped[track_id], key=lambda item: int(item["frame_id"]))
        return grouped

    def _build_tracks_for_export(self, grouped_rows: Dict[int, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        tracks: List[Dict[str, Any]] = []
        for track_id, rows in grouped_rows.items():
            last_row = rows[-1]
            trajectory = [(int(row["frame_id"]), [float(v) for v in row["bbox"]]) for row in rows]
            tracks.append(
                {
                    "track_id": int(track_id),
                    "bbox": [float(v) for v in last_row["bbox"]],
                    "center": [float(v) for v in last_row["center"]],
                    "trajectory": trajectory,
                    "hits": len(rows),
                    "age": 0,
                }
            )
        return tracks

    def _compute_pixel_metrics(self, grouped_rows: Dict[int, List[Dict[str, Any]]]) -> Dict[str, Any]:
        distances: List[float] = []
        for rows in grouped_rows.values():
            centers = [np.array(row["center"], dtype=float) for row in rows]
            if len(centers) < 2:
                continue
            for prev, curr in zip(centers, centers[1:]):
                distances.append(float(np.linalg.norm(curr - prev)))

        track_frames = [len(rows) for rows in grouped_rows.values()]
        return {
            "track_count": len(grouped_rows),
            "avg_track_length_frames": float(np.mean(track_frames)) if track_frames else 0.0,
            "total_pixel_path": float(np.sum(distances)) if distances else 0.0,
            "mean_pixel_step": float(np.mean(distances)) if distances else 0.0,
            "std_pixel_step": float(np.std(distances)) if distances else 0.0,
        }

    def _build_world_trajectories(self, mapped_items: List[Dict[str, Any]]) -> Dict[int, List[Tuple[int, Tuple[float, float]]]]:
        grouped: DefaultDict[int, List[Tuple[int, Tuple[float, float]]]] = defaultdict(list)
        for row in mapped_items:
            grouped[int(row["track_id"])].append(
                (int(row["frame_id"]), (float(row["x_norm"]), float(row["y_norm"])))
            )
        return dict(grouped)

    def run(
        self,
        *,
        tracking_results_path: Path,
        metrics_output_path: Path,
        mapped_results_path: Optional[Path] = None,
        export_dir: Optional[Path] = None,
        export_formats: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        tracking_payload = read_tracking_results(tracking_results_path)
        tracking_rows = tracking_payload["items"]
        grouped_tracking = self._group_tracking_by_track(tracking_rows)
        tracks_for_export = self._build_tracks_for_export(grouped_tracking)
        pixel_metrics = self._compute_pixel_metrics(grouped_tracking)

        mapped_payload = _load_mapped_results(mapped_results_path)
        world_trajectories = self._build_world_trajectories(mapped_payload["items"])

        metadata = tracking_payload.get("metadata", {})
        result = {
            "frames_processed": int(metadata.get("frames_processed", 0) or 0),
            "fps": float(metadata.get("fps", 0.0) or 0.0),
            "processing_fps": float(metadata.get("processing_fps", 0.0) or 0.0),
            "source": metadata.get("source"),
            "pixel_metrics": pixel_metrics,
            "has_mapped_results": bool(mapped_payload["items"]),
        }

        if mapped_payload["items"]:
            mapped_meta = mapped_payload["metadata"]
            result["map_metrics"] = {
                "map_width_m": mapped_meta.get("map_width_m"),
                "map_height_m": mapped_meta.get("map_height_m"),
                "offset_x_m": mapped_meta.get("offset_x_m"),
                "offset_y_m": mapped_meta.get("offset_y_m"),
                "has_real_scale": mapped_meta.get("has_real_scale"),
            }

        metrics_output_path = Path(metrics_output_path)
        metrics_output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(metrics_output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

        if export_dir and mapped_payload["items"]:
            export_dir = Path(export_dir)
            export_dir.mkdir(parents=True, exist_ok=True)
            export_formats = export_formats or ["json"]
            video_fps = float(metadata.get("fps", 0.0) or 0.0)
            map_meta = mapped_payload["metadata"]
            map_width_m = map_meta.get("map_width_m")
            map_height_m = map_meta.get("map_height_m")
            offset_x_m = float(map_meta.get("offset_x_m") or 0.0)
            offset_y_m = float(map_meta.get("offset_y_m") or 0.0)
            knows_real_dimensions = bool(map_meta.get("has_real_scale"))
            stem = Path(tracking_results_path).stem.replace("_tracking_results", "")

            for fmt in export_formats:
                export_path = export_dir / f"{stem}_tracks.{fmt}"
                if fmt == "json":
                    self.exporter.export_json(
                        tracks_for_export,
                        export_path,
                        world_trajectories=world_trajectories,
                        video_fps=video_fps,
                        processing_fps=float(metadata.get("processing_fps", 0.0) or 0.0),
                        map_width_m=map_width_m,
                        map_height_m=map_height_m,
                        offset_x_m=offset_x_m,
                        offset_y_m=offset_y_m,
                        knows_real_dimensions=knows_real_dimensions,
                    )
                elif fmt == "xlsx":
                    self.exporter.export_excel(
                        tracks_for_export,
                        export_path,
                        world_trajectories=world_trajectories,
                        video_fps=video_fps,
                        processing_fps=float(metadata.get("processing_fps", 0.0) or 0.0),
                        map_width_m=map_width_m,
                        map_height_m=map_height_m,
                        offset_x_m=offset_x_m,
                        offset_y_m=offset_y_m,
                        knows_real_dimensions=knows_real_dimensions,
                    )
                elif fmt == "pdf":
                    self.exporter.export_pdf(
                        tracks_for_export,
                        export_path,
                        world_trajectories=world_trajectories,
                        video_fps=video_fps,
                        processing_fps=float(metadata.get("processing_fps", 0.0) or 0.0),
                        map_width_m=map_width_m,
                        map_height_m=map_height_m,
                        offset_x_m=offset_x_m,
                        offset_y_m=offset_y_m,
                        knows_real_dimensions=knows_real_dimensions,
                    )
                else:
                    raise ValueError(f"Unsupported export format: {fmt}")

        return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Calculate metrics and optional exports from modular artifacts.")
    parser.add_argument("--tracking-results", type=str, required=True)
    parser.add_argument("--metrics-output", type=str, required=True)
    parser.add_argument("--mapped-results", type=str, default=None)
    parser.add_argument("--export-dir", type=str, default=None)
    parser.add_argument("--export-formats", type=str, default="json")
    args = parser.parse_args()

    runner = MetricsRunner()
    result = runner.run(
        tracking_results_path=Path(args.tracking_results),
        metrics_output_path=Path(args.metrics_output),
        mapped_results_path=Path(args.mapped_results) if args.mapped_results else None,
        export_dir=Path(args.export_dir) if args.export_dir else None,
        export_formats=[item.strip() for item in args.export_formats.split(",") if item.strip()],
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
