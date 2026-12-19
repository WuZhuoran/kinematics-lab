---
applyTo: "tests/**,**/test_*.py,**/conftest.py"
description: How to write and organize tests for Kinematics Lab.
---

# Tests

A test is documentation. A reader should understand the behaviour from the
test's name and body without opening the implementation.

## Levels

| Level | Location | Runs on | Marker |
| --- | --- | --- | --- |
| Unit | `tests/unit/` | CI on x86, no GPU or camera | none |
| Replay integration | `tests/integration/` | Recorded or synthetic clips; CI where CPU is enough, otherwise the Jetson | `hardware` if it needs the Jetson GPU |
| Hardware | `tests/hardware/` | Jetson with a real camera, run manually | `hardware` |
| Soak | `tests/hardware/` | Jetson, 10 minutes or longer | `hardware` and `soak` |

CI runs `pytest -m "not hardware"`. Hardware tests skip when the device is
missing and give the reason, for example
`pytest.skip("No FLIR camera detected")`. The pull request says which
hardware tests ran and on which device.

## Write readable tests

- Name the behaviour, not the function:
  `test_inference_drops_stale_frames_when_it_falls_behind`, not
  `test_dispatcher_2`.
- Each test has one reason to fail. Arrange, act and assert in that order,
  separated by blank lines.
- Use `pytest.mark.parametrize` for cases that differ only in data. Add a
  helper only after the same setup appears three times.
- Assert on outcomes, not on calls made inside the code under test.

```python
def test_recording_keeps_every_frame_when_inference_is_slow():
    source = FakeCameraSource(frame_count=300, fps=30)
    pipeline = Pipeline(source, pose=SlowPoseEstimator(delay_frames=5))

    session = pipeline.run()

    assert session.recorded_frame_ids == list(range(300))
    assert session.dropped_inference_frames > 0
```

## Fakes, not mock chains

- Use small fakes, such as a `FakeCameraSource` that yields synthetic
  `FramePacket`s with known IDs and timestamps, instead of chains of
  `mock.patch`.
- Mock only at process or SDK boundaries, and only when no fake exists.

## Deterministic tests

- Fix random seeds. Generate timestamps instead of reading the clock; pass a
  clock into code that needs one.
- Don't `sleep` to wait for threads. Wait on an event or queue with a timeout.

## Test data

- Commit only small synthetic fixtures in `tests/data/`, a few hundred kB at
  most, that show no participants.
- Tests that need real clips read them from the local dataset directory set in
  the configuration, and skip if it is missing. Never commit recordings.

## Bugs and performance

- Every fixed bug gets a regression test that fails without the fix. There is
  no coverage target.
- Performance tests run only on the Jetson, with explicit thresholds such as
  minimum frame rate and maximum memory growth, and log the power mode.
