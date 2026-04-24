import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


TrackingRow = Dict[str, Any]


def compute_foot_center(bbox: List[float]) -> List[float]:
    x1, y1, x2, y2 = bbox
    return [float((x1 + x2) / 2.0), float(y2)]


def normalize_tracking_row(row: Dict[str, Any]) -> TrackingRow:
    bbox = [float(v) for v in row["bbox"]]
    center = row.get("center")
    if center is None:
        center = compute_foot_center(bbox)
    center = [float(center[0]), float(center[1])]

    normalized: TrackingRow = {
        "frame_id": int(row["frame_id"]),
        "track_id": int(row["track_id"]),
        "bbox": bbox,
        "center": center,
    }

    if "confidence" in row and row["confidence"] is not None:
        normalized["confidence"] = float(row["confidence"])
    if "source" in row and row["source"] is not None:
        normalized["source"] = str(row["source"])

    return normalized


def validate_tracking_row(row: Dict[str, Any]) -> None:
    required = ("frame_id", "track_id", "bbox", "center")
    for field in required:
        if field not in row:
            raise ValueError(f"Tracking row is missing required field: {field}")

    bbox = row["bbox"]
    center = row["center"]
    if not isinstance(bbox, list) or len(bbox) != 4:
        raise ValueError("Tracking row 'bbox' must be a list of four numbers")
    if not isinstance(center, list) or len(center) != 2:
        raise ValueError("Tracking row 'center' must be a list of two numbers")


def validate_tracking_results(rows: Iterable[Dict[str, Any]]) -> List[TrackingRow]:
    normalized_rows: List[TrackingRow] = []
    for row in rows:
        normalized = normalize_tracking_row(row)
        validate_tracking_row(normalized)
        normalized_rows.append(normalized)
    return normalized_rows


def build_tracking_row(
    *,
    frame_id: int,
    track_id: int,
    bbox: List[float],
    center: Optional[List[float]] = None,
    confidence: Optional[float] = None,
    source: Optional[str] = None,
) -> TrackingRow:
    row: TrackingRow = {
        "frame_id": int(frame_id),
        "track_id": int(track_id),
        "bbox": [float(v) for v in bbox],
        "center": [float(v) for v in (center if center is not None else compute_foot_center(bbox))],
    }
    if confidence is not None:
        row["confidence"] = float(confidence)
    if source is not None:
        row["source"] = str(source)
    return row


def write_tracking_results(rows: Iterable[Dict[str, Any]], output_path: Path, *, metadata: Optional[Dict[str, Any]] = None) -> Path:
    normalized_rows = validate_tracking_results(rows)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "schema": "tracking_results/v1",
        "metadata": metadata or {},
        "items": normalized_rows,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return output_path


def read_tracking_results(input_path: Path) -> Dict[str, Any]:
    input_path = Path(input_path)
    with open(input_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if isinstance(payload, list):
        items = validate_tracking_results(payload)
        return {"schema": "tracking_results/legacy", "metadata": {}, "items": items}

    if not isinstance(payload, dict):
        raise ValueError("Tracking results must be a JSON object or array")

    items = validate_tracking_results(payload.get("items", []))
    return {
        "schema": payload.get("schema", "tracking_results/v1"),
        "metadata": payload.get("metadata", {}),
        "items": items,
    }
