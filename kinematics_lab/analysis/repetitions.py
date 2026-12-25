"""Find front-kick repetitions with an explicit state machine (SRS-SEG-001, SRS-SEG-002).

Each leg runs through these states on its hip and knee flexion:

    rest -> chamber -> extension -> retraction -> rest

- rest: hip and knee flexion are both at most `REST_DEG`.
- chamber: the leg left rest. It becomes an extension once the knee has folded to at
  least `CHAMBER_KNEE_DEG` and straightened to at most `EXTENDED_KNEE_DEG` while the hip
  stays raised by at least `RAISED_HIP_DEG`. Back at rest before that is a partial kick,
  which is rejected.
- extension: the knee still straightens. It ends when the knee folds by `REFOLD_DEG`.
- retraction: until the leg is back at rest.

The thresholds were set on side-on projections of motion-capture front kicks. They apply
to recordings of front kicks only: other kicks need their own rules, and a squat with a
forward lean can look like a kick.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum, auto
from typing import Literal

from kinematics_lab.geometry.angles import AngleValue

SEGMENTATION_VERSION = "front_kick-v0.1"

REST_DEG = 45.0
CHAMBER_KNEE_DEG = 60.0
EXTENDED_KNEE_DEG = 45.0
RAISED_HIP_DEG = 45.0
REFOLD_DEG = 20.0
MAX_GAP_S = 0.25
"""A longer run of invalid angles abandons the repetition in progress."""

type Side = Literal["L", "R"]

SIDE_NAMES: tuple[Side, ...] = ("L", "R")
KEY_FRAME_NAMES = ("start", "chamber", "peak", "end")


@dataclass(frozen=True)
class KeyFrames:
    """Frame IDs that delimit one repetition, in order.

    Attributes:
        start: Last frame at rest before the kick.
        chamber: Deepest knee flexion before the extension.
        peak: Straightest knee with the hip raised: the full kick.
        end: First frame back at rest.
    """

    start: int
    chamber: int
    peak: int
    end: int

    def __post_init__(self) -> None:
        if not self.start < self.chamber < self.peak < self.end:
            raise ValueError(f"key frames must be in order, got {self}")


@dataclass(frozen=True)
class Repetition:
    """One front kick of one leg.

    Attributes:
        side: Kicking leg.
        frames: Key frames found by the state machine.
        max_hip_flexion_deg: Highest smoothed hip flexion between start and end.
        chamber_knee_flexion_deg: Knee flexion at the chamber frame.
        peak_knee_flexion_deg: Knee flexion at the peak frame; 0° is a straight leg.
        corrected: Key frames set by a person, or `None`. They never replace `frames`.
    """

    side: Side
    frames: KeyFrames
    max_hip_flexion_deg: float
    chamber_knee_flexion_deg: float
    peak_knee_flexion_deg: float
    corrected: KeyFrames | None = None

    @property
    def key_frames(self) -> KeyFrames:
        """The corrected key frames if there are any, else the automatic ones."""
        return self.corrected or self.frames


@dataclass(frozen=True)
class AngleSample:
    """The subject's smoothed angles in one frame; `angles` is empty without a subject."""

    frame_id: int
    timestamp_ns: int
    angles: Sequence[AngleValue]


class _State(Enum):
    UNKNOWN = auto()
    REST = auto()
    CHAMBER = auto()
    EXTENSION = auto()
    RETRACTION = auto()


def segment_front_kicks(samples: Sequence[AngleSample]) -> list[Repetition]:
    """Return the complete front kicks of both legs, ordered by start frame.

    When the kicks of both legs overlap, only the one with the higher hip is kept: pose
    models sometimes place the hidden leg on the kicking leg.

    Args:
        samples: Every analysed frame in frame order, with smoothed angles.
    """
    found = [rep for side in SIDE_NAMES for rep in _segment_leg(samples, side)]
    kept: list[Repetition] = []
    for rep in sorted(found, key=lambda r: -r.max_hip_flexion_deg):
        if all(
            rep.frames.end <= other.frames.start or rep.frames.start >= other.frames.end
            for other in kept
        ):
            kept.append(rep)
    return sorted(kept, key=lambda r: r.frames.start)


def _segment_leg(samples: Sequence[AngleSample], side: Side) -> list[Repetition]:
    hips = _series(samples, f"hip_flexion_{side}")
    knees = _series(samples, f"knee_flexion_{side}")
    reps: list[Repetition] = []
    state = _State.UNKNOWN
    start = chamber = peak = 0  # positions in `samples`
    chamber_knee = peak_knee = max_hip = 0.0
    last_valid_ns: int | None = None
    for i, (sample, hip, knee) in enumerate(zip(samples, hips, knees, strict=True)):
        if hip is None or knee is None:
            continue
        if last_valid_ns is not None and sample.timestamp_ns - last_valid_ns > MAX_GAP_S * 1e9:
            state = _State.UNKNOWN
        last_valid_ns = sample.timestamp_ns
        if hip <= REST_DEG and knee <= REST_DEG:
            if state in (_State.EXTENSION, _State.RETRACTION):
                reps.append(
                    Repetition(
                        side=side,
                        frames=KeyFrames(*(samples[k].frame_id for k in (start, chamber, peak, i))),
                        max_hip_flexion_deg=max_hip,
                        chamber_knee_flexion_deg=chamber_knee,
                        peak_knee_flexion_deg=peak_knee,
                    )
                )
            state = _State.REST
            start = i
            continue
        if state is _State.REST:
            state = _State.CHAMBER
            chamber, chamber_knee, max_hip = i, knee, hip
        if state is _State.UNKNOWN:
            continue
        max_hip = max(max_hip, hip)
        if state is _State.CHAMBER:
            if knee > chamber_knee:
                chamber, chamber_knee = i, knee
            elif (
                chamber_knee >= CHAMBER_KNEE_DEG
                and knee <= EXTENDED_KNEE_DEG
                and hip >= RAISED_HIP_DEG
            ):
                state = _State.EXTENSION
                peak, peak_knee = i, knee
        elif state is _State.EXTENSION:
            if knee < peak_knee and hip >= RAISED_HIP_DEG:
                peak, peak_knee = i, knee
            elif knee >= peak_knee + REFOLD_DEG:
                state = _State.RETRACTION
    return reps


def _series(samples: Sequence[AngleSample], name: str) -> list[float | None]:
    return [
        next((a.value_deg for a in sample.angles if a.name == name), None) for sample in samples
    ]
