"""Model registry: manifests committed in `models/`, weights kept outside Git.

Each manifest is `models/<name>-<version>.json` in the format described in
`models/README.md`. The weights file it names is downloaded separately and
checked against the manifest's SHA-256 before use (SRS-DATA-003).
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kinematics_lab.geometry.conventions import SKELETONS, SkeletonName

_SKELETON_BY_FORMAT: dict[str, SkeletonName] = {
    "COCO-17": "coco17",
    "Halpe-26": "halpe26",
    "MHR-70": "mhr70",
}
_REQUIRED_TEXT = (
    "name",
    "version",
    "task",
    "source_url",
    "license",
    "license_url",
    "sha256",
    "file_name",
    "notes",
)
_POSE_TASKS = ("2d-pose", "monocular-3d-pose")
_TASKS = (*_POSE_TASKS, "person-detection", "body-model")


class ModelManifestError(Exception):
    """A manifest is malformed or its weights file does not match it."""


@dataclass(frozen=True)
class ModelManifest:
    """Provenance and format of one model.

    Attributes:
        name: Model name, for example `yolo11n-pose`.
        version: Version of the weights, as published by the source.
        task: Task, for example `2d-pose`.
        source_url: Where the weights file is downloaded from.
        license: SPDX identifier of the weights' license.
        license_url: Link to the license text.
        sha256: Checksum of the weights file, 64 lowercase hex characters.
        file_name: Name of the weights file.
        skeleton: Named skeleton of the keypoints a pose model emits; `None` for other tasks.
        input_size: Model input (width, height) in pixels; (0, 0) for a body model, which takes
            no image.
        notes: Training data and its restrictions.
    """

    name: str
    version: str
    task: str
    source_url: str
    license: str
    license_url: str
    sha256: str
    file_name: str
    skeleton: SkeletonName | None
    input_size: tuple[int, int]
    notes: str

    @property
    def pose_skeleton(self) -> SkeletonName:
        """Skeleton of a pose model.

        Raises:
            ModelManifestError: The model is not a pose model.
        """
        if self.skeleton is None:
            raise ModelManifestError(f"{self.key} is a {self.task} model, not a pose model")
        return self.skeleton

    @property
    def key(self) -> str:
        """Registry key without the runtime, `<name>-<version>`."""
        return f"{self.name}-{self.version}"

    def model_id(self, runtime: str) -> str:
        """ID stored with every result, for example `yolo11n-pose-8.3.0@torch-cpu`."""
        return f"{self.key}@{runtime}"


def load_manifest(path: Path) -> ModelManifest:
    """Read and validate one manifest.

    Raises:
        ModelManifestError: A field is missing or has the wrong type or value.
    """
    data: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ModelManifestError(f"{path}: expected a JSON object")
    for field in _REQUIRED_TEXT:
        if not isinstance(data.get(field), str) or not data[field]:
            raise ModelManifestError(f"{path}: {field} must be a non-empty string")
    sha256 = data["sha256"]
    if len(sha256) != 64 or any(c not in "0123456789abcdef" for c in sha256):
        raise ModelManifestError(f"{path}: sha256 must be 64 lowercase hex characters")
    if data["task"] not in _TASKS:
        raise ModelManifestError(f"{path}: task must be one of {_TASKS}")
    keypoint_format = data.get("keypoint_format")
    skeleton: SkeletonName | None = None
    if data["task"] in _POSE_TASKS:
        skeleton = _SKELETON_BY_FORMAT.get(keypoint_format)  # type: ignore[arg-type]
        if skeleton is None or skeleton not in SKELETONS:
            raise ModelManifestError(
                f"{path}: keypoint_format {keypoint_format!r} is not one of "
                f"{sorted(_SKELETON_BY_FORMAT)}"
            )
    elif keypoint_format is not None:
        raise ModelManifestError(f"{path}: a {data['task']} model has no keypoint_format")
    size = data.get("input_size")
    if data["task"] == "body-model":
        if size is not None:
            raise ModelManifestError(f"{path}: a body-model has no input_size")
        size = [0, 0]
    elif (
        not isinstance(size, list)
        or len(size) != 2
        or not all(isinstance(v, int) and v > 0 for v in size)
    ):
        raise ModelManifestError(f"{path}: input_size must be [width, height] in pixels")
    expected_name = f"{data['name']}-{data['version']}.json"
    if path.name != expected_name:
        raise ModelManifestError(f"{path}: file must be named {expected_name}")
    return ModelManifest(
        name=data["name"],
        version=data["version"],
        task=data["task"],
        source_url=data["source_url"],
        license=data["license"],
        license_url=data["license_url"],
        sha256=sha256,
        file_name=data["file_name"],
        skeleton=skeleton,
        input_size=(size[0], size[1]),
        notes=data["notes"],
    )


def load_registry(models_dir: Path) -> dict[str, ModelManifest]:
    """Load every manifest in `models_dir`, keyed by `<name>-<version>`."""
    manifests = (load_manifest(path) for path in sorted(models_dir.glob("*.json")))
    return {manifest.key: manifest for manifest in manifests}


def sha256_file(path: Path) -> str:
    """Return the SHA-256 of a file as lowercase hex."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_weights(manifest: ModelManifest, weights_dir: Path) -> Path:
    """Return the path of the manifest's weights file after checking its SHA-256.

    Raises:
        ModelManifestError: The file is missing or its checksum differs.
    """
    path = weights_dir / manifest.file_name
    if not path.is_file():
        raise ModelManifestError(
            f"{manifest.key}: weights file {path} not found; download it from {manifest.source_url}"
        )
    actual = sha256_file(path)
    if actual != manifest.sha256:
        raise ModelManifestError(
            f"{manifest.key}: {path} has SHA-256 {actual}, manifest expects {manifest.sha256}"
        )
    return path
