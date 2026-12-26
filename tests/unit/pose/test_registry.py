import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from kinematics_lab.pose.registry import (
    ModelManifestError,
    load_manifest,
    load_registry,
    verify_weights,
)

WEIGHTS = b"not really weights"


def manifest_data(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "name": "tiny-pose",
        "version": "1.0.0",
        "task": "2d-pose",
        "source_url": "https://example.invalid/tiny-pose.pt",
        "license": "MIT",
        "license_url": "https://example.invalid/LICENSE",
        "sha256": hashlib.sha256(WEIGHTS).hexdigest(),
        "file_name": "tiny-pose.pt",
        "keypoint_format": "Halpe-26",
        "input_size": [192, 256],
        "notes": "Synthetic.",
    }
    data.update(overrides)
    return data


def write_manifest(directory: Path, data: dict[str, Any]) -> Path:
    path = directory / f"{data['name']}-{data['version']}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_valid_manifest_loads_with_its_skeleton_and_model_id(tmp_path: Path) -> None:
    path = write_manifest(tmp_path, manifest_data())

    manifest = load_manifest(path)

    assert manifest.skeleton == "halpe26"
    assert manifest.input_size == (192, 256)
    assert manifest.model_id("onnx-cpu") == "tiny-pose-1.0.0@onnx-cpu"
    assert load_registry(tmp_path) == {"tiny-pose-1.0.0": manifest}


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"license": ""}, "license must be a non-empty string"),
        ({"sha256": "ABC"}, "sha256 must be 64 lowercase hex"),
        ({"keypoint_format": "OpenPose-25"}, "keypoint_format"),
        ({"input_size": [192]}, "input_size"),
    ],
)
def test_malformed_manifest_is_rejected_with_the_field_name(
    tmp_path: Path, overrides: dict[str, Any], message: str
) -> None:
    path = write_manifest(tmp_path, manifest_data(**overrides))

    with pytest.raises(ModelManifestError, match=message):
        load_manifest(path)


def test_person_detector_manifest_has_no_skeleton(tmp_path: Path) -> None:
    data = manifest_data(task="person-detection")
    del data["keypoint_format"]

    manifest = load_manifest(write_manifest(tmp_path, data))

    assert manifest.skeleton is None
    with pytest.raises(ModelManifestError, match="not a pose model"):
        _ = manifest.pose_skeleton


def test_person_detector_manifest_with_keypoints_is_rejected(tmp_path: Path) -> None:
    path = write_manifest(tmp_path, manifest_data(task="person-detection"))

    with pytest.raises(ModelManifestError, match="has no keypoint_format"):
        load_manifest(path)


def test_a_monocular_model_and_its_body_model_load(tmp_path: Path) -> None:
    network = manifest_data(task="monocular-3d-pose", keypoint_format="MHR-70")
    body = manifest_data(name="tiny-body", task="body-model")
    del body["keypoint_format"], body["input_size"]
    write_manifest(tmp_path, network)
    write_manifest(tmp_path, body)

    registry = load_registry(tmp_path)

    assert registry["tiny-pose-1.0.0"].pose_skeleton == "mhr70"
    assert registry["tiny-body-1.0.0"].skeleton is None


def test_manifest_file_must_be_named_after_model_and_version(tmp_path: Path) -> None:
    path = tmp_path / "renamed.json"
    path.write_text(json.dumps(manifest_data()), encoding="utf-8")

    with pytest.raises(ModelManifestError, match=r"tiny-pose-1\.0\.0\.json"):
        load_manifest(path)


def test_weights_with_the_manifest_checksum_are_accepted(tmp_path: Path) -> None:
    manifest = load_manifest(write_manifest(tmp_path, manifest_data()))
    (tmp_path / "tiny-pose.pt").write_bytes(WEIGHTS)

    assert verify_weights(manifest, tmp_path) == tmp_path / "tiny-pose.pt"


def test_weights_with_a_different_checksum_are_rejected(tmp_path: Path) -> None:
    manifest = load_manifest(write_manifest(tmp_path, manifest_data()))
    (tmp_path / "tiny-pose.pt").write_bytes(WEIGHTS + b"!")

    with pytest.raises(ModelManifestError, match="manifest expects"):
        verify_weights(manifest, tmp_path)


def test_missing_weights_point_to_the_download_source(tmp_path: Path) -> None:
    manifest = load_manifest(write_manifest(tmp_path, manifest_data()))

    with pytest.raises(ModelManifestError, match=r"download it from https://example\.invalid"):
        verify_weights(manifest, tmp_path)
