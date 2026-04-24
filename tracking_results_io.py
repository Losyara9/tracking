import importlib.util
from pathlib import Path


_MODULE_PATH = Path(__file__).parent / "io" / "tracking_results_io.py"
_SPEC = importlib.util.spec_from_file_location("_project_tracking_results_io", _MODULE_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Unable to load tracking_results_io from {_MODULE_PATH}")

_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)

TrackingRow = _MODULE.TrackingRow
build_tracking_row = _MODULE.build_tracking_row
compute_foot_center = _MODULE.compute_foot_center
normalize_tracking_row = _MODULE.normalize_tracking_row
read_tracking_results = _MODULE.read_tracking_results
validate_tracking_results = _MODULE.validate_tracking_results
write_tracking_results = _MODULE.write_tracking_results
