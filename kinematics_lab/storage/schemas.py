"""Arrow schemas of derived session data (architecture §6.2, SRS-DATA-002).

Every table is keyed by frame identity, so joins never depend on row order.
Each schema carries a `schema_version` in its metadata.
"""

import pyarrow as pa

SCHEMA_VERSION = "0.1"
SUBJECT_TRACK_ID = 0
"""`track_id` of the main subject. Other detections have a null `track_id`."""

_META = {b"schema_version": SCHEMA_VERSION.encode()}

FRAMES = pa.schema(
    [
        pa.field("session_id", pa.string(), nullable=False),
        pa.field("camera_id", pa.string(), nullable=False),
        pa.field("frame_id", pa.int64(), nullable=False),
        pa.field("timestamp_ns", pa.int64(), nullable=False),
        pa.field("timestamp_source", pa.string(), nullable=False),
        pa.field("device_frame_id", pa.int64()),
        pa.field("device_timestamp_ns", pa.int64()),
        pa.field("exposure_us", pa.float64()),
        pa.field("gain_db", pa.float64()),
        pa.field("drop_before", pa.int64(), nullable=False),
        pa.field("file_ref", pa.string(), nullable=False),
        pa.field("byte_offset", pa.int64(), nullable=False),
        pa.field("height", pa.int32(), nullable=False),
        pa.field("width", pa.int32(), nullable=False),
        pa.field("channels", pa.int32(), nullable=False),
        pa.field("pixel_format", pa.string(), nullable=False),
    ],
    metadata=_META,
)
"""One row per recorded frame. `drop_before` counts the frame IDs missing before it."""

POSE2D = pa.schema(
    [
        pa.field("session_id", pa.string(), nullable=False),
        pa.field("camera_id", pa.string(), nullable=False),
        pa.field("frame_id", pa.int64(), nullable=False),
        pa.field("person_id", pa.int32(), nullable=False),
        pa.field("track_id", pa.int32()),
        pa.field("keypoint", pa.string(), nullable=False),
        pa.field("x_px", pa.float32(), nullable=False),
        pa.field("y_px", pa.float32(), nullable=False),
        pa.field("score", pa.float32(), nullable=False),
        pa.field("bbox_x1_px", pa.float32(), nullable=False),
        pa.field("bbox_y1_px", pa.float32(), nullable=False),
        pa.field("bbox_x2_px", pa.float32(), nullable=False),
        pa.field("bbox_y2_px", pa.float32(), nullable=False),
        pa.field("skeleton", pa.string(), nullable=False),
        pa.field("timestamp_ns", pa.int64(), nullable=False),
        pa.field("model_id", pa.string(), nullable=False),
        pa.field("inference_ms", pa.float32(), nullable=False),
        pa.field("discarded_live", pa.bool_(), nullable=False),
    ],
    metadata=_META,
)
"""One row per keypoint of every detected person."""

ANGLES = pa.schema(
    [
        pa.field("session_id", pa.string(), nullable=False),
        pa.field("camera_id", pa.string(), nullable=False),
        pa.field("frame_id", pa.int64(), nullable=False),
        pa.field("track_id", pa.int32(), nullable=False),
        pa.field("angle", pa.string(), nullable=False),
        pa.field("timestamp_ns", pa.int64(), nullable=False),
        pa.field("value_deg", pa.float64()),
        pa.field("valid", pa.bool_(), nullable=False),
        pa.field("reason", pa.string()),
        pa.field("space", pa.string(), nullable=False),
        pa.field("convention_version", pa.string(), nullable=False),
        pa.field("smoothed", pa.bool_(), nullable=False),
    ],
    metadata=_META,
)
"""One row per angle of the main subject per frame, raw (`smoothed = false`) and smoothed."""

MONOCULAR3D = pa.schema(
    [
        pa.field("session_id", pa.string(), nullable=False),
        pa.field("camera_id", pa.string(), nullable=False),
        pa.field("frame_id", pa.int64(), nullable=False),
        pa.field("track_id", pa.int32(), nullable=False),
        pa.field("joint", pa.string(), nullable=False),
        pa.field("timestamp_ns", pa.int64(), nullable=False),
        pa.field("x_m", pa.float32(), nullable=False),
        pa.field("y_m", pa.float32(), nullable=False),
        pa.field("z_m", pa.float32(), nullable=False),
        pa.field("space", pa.string(), nullable=False),
        pa.field("skeleton", pa.string(), nullable=False),
        pa.field("focal_px", pa.float64(), nullable=False),
        pa.field("model_id", pa.string(), nullable=False),
        pa.field("inference_ms", pa.float32(), nullable=False),
    ],
    metadata=_META,
)
"""One row per 3D joint of the main subject, estimated by a model from one camera.

Camera axes: x right, y down, z forward. `space` is always `monocular_estimate`; these
joints are not measurements and never go into `JOINTS3D` (decision 0003)."""

JOINTS3D = pa.schema(
    [
        pa.field("session_id", pa.string(), nullable=False),
        pa.field("frame_id", pa.int64(), nullable=False),
        pa.field("track_id", pa.int32(), nullable=False),
        pa.field("joint", pa.string(), nullable=False),
        pa.field("x_m", pa.float64(), nullable=False),
        pa.field("y_m", pa.float64(), nullable=False),
        pa.field("z_m", pa.float64(), nullable=False),
        pa.field("reference_frame", pa.string(), nullable=False),
        pa.field("confidence", pa.float32(), nullable=False),
        pa.field("reprojection_error_px", pa.float32(), nullable=False),
        pa.field("calibration_id", pa.string(), nullable=False),
        pa.field("n_views", pa.int32(), nullable=False),
    ],
    metadata=_META,
)
"""Reserved for calibrated 3D joints in Phase 3; never written in Phases 1 and 2."""
