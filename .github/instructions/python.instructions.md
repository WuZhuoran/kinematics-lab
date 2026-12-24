---
applyTo: "**/*.py"
description: Python conventions for the kinematics_lab package, scripts and tests.
---

# Python conventions

The package skeleton was added in [#17](https://github.com/WuZhuoran/kinematics-lab/issues/17).
Apply these conventions to all new code.

## Project setup

- Support Python 3.12 and newer ([decision 0008](../../docs/decisions/0008-jetpack-7-python-3-12-container.md));
  develop on 3.14.
  Write current syntax: `X | None`, built-in generics such as `list[int]`, and
  `type` aliases. Python 3.12 evaluates annotations eagerly, so refer to the
  enclosing class with `typing.Self` and to later names with quotes. Don't add
  `from __future__ import annotations`.
- Manage the environment with `uv`, declare dependencies only in
  `pyproject.toml` with `requires-python = ">=3.12"`, and commit `uv.lock`.
  Set `target-version = "py312"` for ruff and `python_version = "3.12"` for
  mypy.
- Format with `ruff format`, lint with `ruff check` and type-check with `mypy`.
  Don't argue in review about style the tools settle.
- Keep one package, `kinematics_lab`, organized by subsystem: `capture`,
  `recording`, `pose`, `tracking`, `geometry`, `analysis`, `storage`, `viewer`,
  `monitoring` and `config`, with the `kinlab` command in `cli.py`.

## Write direct code

- Add type hints to every public function. Use frozen dataclasses for values
  such as `FramePacket`.
- Prefer module-level functions. Use a class when it owns state or a resource.
- Don't add factories, plugin systems or dependency-injection frameworks until
  two real implementations exist.
- Document array shapes, data types and units, for example
  `keypoints: (K, 2) float32, image pixels`.
- Use `pathlib.Path`, f-strings and `logging`. Only the CLI prints.
- Load configuration once at startup into a typed object and pass it down.
  Don't read environment variables or config files deep inside modules.
- Comments explain *why*, not *what*. Give public modules, classes and
  functions Google-style docstrings; skip them for obvious private helpers.

## Validate at the boundary and trust the inside

Validate data once where it enters: configuration and camera profiles, files
and recordings, device and SDK calls, and network messages. Inside the
package, trust type hints and contracts.

Avoid these patterns:

- `except:` or `except Exception:` that logs and carries on, or passes
- defaults that hide a missing required value, such as `cfg.get("fps", 30)`
- `None` or `isinstance` checks on values the types already guarantee
- validating the same value again in every layer
- returning `None` or `False` to signal failure instead of raising

```python
# Avoid: hides a missing setting and any bug in the caller.
def exposure_us(profile: dict) -> int:
    try:
        return int(profile.get("exposure_us", 5000))
    except Exception:
        return 5000


# Prefer: validate when the profile is loaded, then trust the type.
@dataclass(frozen=True)
class CameraSettings:
    exposure_us: int


def load_settings(path: Path) -> CameraSettings:
    data = yaml.safe_load(path.read_text())
    exposure = data.get("exposure_us")
    if not isinstance(exposure, int) or exposure <= 0:
        raise ConfigError(f"{path}: exposure_us must be a positive integer, got {exposure!r}")
    return CameraSettings(exposure_us=exposure)
```

## Errors

- Raise specific exceptions, such as `ConfigError` or
  `CameraDisconnectedError`. Catch them only where the program can recover or
  must release a resource.
- Let unexpected exceptions reach the top level, which logs them and exits
  with a non-zero status.
- Put the failing value and where it came from in the message.
- Follow the documented behaviour for camera disconnects, full disks and
  inference failures. For example, an inference error marks the frame
  `pose_failed` and the pipeline continues.

## Logging

- Create one logger per module with `logging.getLogger(__name__)`, and include
  context such as `session_id`, `camera_id` and `frame_id`.
- Never log participant names, images or frames.
- Count dropped frames and failures and write the counts to the session
  metadata. Nothing is dropped silently.

## Network and third-party code

- Services listen on `127.0.0.1` by default; listening on the local network is
  an explicit setting.
- Put copied third-party code in `third_party/<project>/` with its license
  file, and list it in a top-level `NOTICE` file.
