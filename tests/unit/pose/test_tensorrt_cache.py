import json
from pathlib import Path

from kinematics_lab.pose.tensorrt import cached_engine, engine_path, write_build_record
from tests.support.fakes import make_manifest


def build(tmp_path: Path, version: str = "11.4.1") -> Path:
    manifest = make_manifest()
    path = engine_path(tmp_path, manifest, version)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"engine")
    write_build_record(path, manifest, version, "Orin")
    return path


def test_engine_built_from_the_same_weights_and_tensorrt_version_is_reused(
    tmp_path: Path,
) -> None:
    path = build(tmp_path)

    assert cached_engine(tmp_path, make_manifest(), "11.4.1") == path
    assert path == tmp_path / "engines" / "trt-11.4.1" / "fake-pose-0.0.1.engine"


def test_build_record_names_the_source_weights_and_tensorrt_version(tmp_path: Path) -> None:
    path = build(tmp_path)

    record = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))

    assert record["model"] == "fake-pose-0.0.1"
    assert record["source_sha256"] == make_manifest().sha256
    assert record["tensorrt"] == "11.4.1"
    assert record["gpu"] == "Orin"


def test_engine_from_other_weights_is_not_reused(tmp_path: Path) -> None:
    build(tmp_path)
    changed = make_manifest()
    object.__setattr__(changed, "sha256", "1" * 64)

    assert cached_engine(tmp_path, changed, "11.4.1") is None


def test_engine_from_another_tensorrt_version_is_not_found(tmp_path: Path) -> None:
    build(tmp_path, version="10.13.2")

    assert cached_engine(tmp_path, make_manifest(), "11.4.1") is None


def test_engine_without_a_build_record_is_not_reused(tmp_path: Path) -> None:
    path = build(tmp_path)
    path.with_suffix(".json").unlink()

    assert cached_engine(tmp_path, make_manifest(), "11.4.1") is None
