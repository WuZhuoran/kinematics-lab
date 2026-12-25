from pathlib import Path

from kinematics_lab.pose.registry import load_registry


def test_every_committed_model_manifest_is_valid(manifests_dir: Path) -> None:
    registry = load_registry(manifests_dir)

    assert registry, "no manifests found in models/"
    for key, manifest in registry.items():
        assert key == manifest.key
        assert manifest.license
        assert manifest.file_name.startswith(manifest.name)
