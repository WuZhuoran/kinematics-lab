"""Turn the largest differences from a reference into improvement hints (SRS-CMP-009).

Hints come from fixed templates and measurements only. They describe how to get closer to
the reference, not what is healthy or correct, and stay experimental until an instructor
approves the wording and the tolerances.
"""

from dataclasses import dataclass
from typing import Literal

from kinematics_lab.analysis.scoring import (
    Measurement,
    MetricRule,
    RepetitionScore,
    ScoringProfile,
)

MAX_HINTS = 3

type BodyPart = Literal["hip", "knee", "whole leg"]

_ANGLES: dict[str, tuple[str, BodyPart]] = {
    "hip_flexion at chamber": ("Chamber", "hip"),
    "knee_flexion at chamber": ("Chamber", "knee"),
    "hip_flexion at peak": ("Full kick", "hip"),
    "knee_flexion at peak": ("Full kick", "knee"),
    "hip_flexion during retraction": ("Retraction", "hip"),
    "knee_flexion during retraction": ("Retraction", "knee"),
}
"""Measurements that give an angle hint. The path up to the chamber and the peak is covered
by those positions, and the foot path follows from the hip and knee."""

_PHASES = {
    "chamber share of the repetition": "Lift to the chamber",
    "extension share of the repetition": "Extension",
    "retraction share of the repetition": "Retraction",
}


@dataclass(frozen=True)
class Hint:
    """One thing to change to get closer to the reference.

    Attributes:
        text: Sentence for the user.
        phase: Where in the kick, for example `Chamber`.
        body_part: What to move.
        amount: Size of the change, always positive.
        unit: `deg`, or `%` of the repetition's duration.
        lost_score: Estimated points of the repetition score lost to this difference.
        measurement: Name of the measurement behind the hint.
        reference_frames: Frame IDs of the reference to look at.
        attempt_frames: Frame IDs of the attempt to look at.
    """

    text: str
    phase: str
    body_part: BodyPart
    amount: float
    unit: str
    lost_score: float
    measurement: str
    reference_frames: tuple[int, ...]
    attempt_frames: tuple[int, ...]


def improvement_hints(score: RepetitionScore, profile: ScoringProfile) -> list[Hint]:
    """Up to three hints for one repetition, largest loss first.

    A repetition without a score gets none, and neither does a missing measurement or a
    difference within the tolerance of its metric. The phases share one duration, so only
    the phase with the largest timing difference is mentioned.
    """
    if score.score is None:
        return []
    side = "left" if score.side == "L" else "right"
    hints = []
    for name in ("joint_angle_path", "key_positions"):
        rule, measurements = profile.rules[name], score.metrics[name].measurements
        for m in measurements:
            if m.name in _ANGLES and abs(m.difference) > rule.tolerance:
                hints.append(_angle_hint(m, side, _lost(m, rule, len(measurements))))
    rule, measurements = profile.rules["phase_timing"], score.metrics["phase_timing"].measurements
    largest = max(measurements, key=lambda m: abs(m.difference))
    if abs(largest.difference) > rule.tolerance:
        hints.append(_timing_hint(largest, _lost(largest, rule, len(measurements))))
    # Differences beyond the limit all lose the same, so the larger one comes first.
    return sorted(hints, key=lambda hint: (-hint.lost_score, -hint.amount))[:MAX_HINTS]


def _lost(measurement: Measurement, rule: MetricRule, count: int) -> float:
    """Points lost if this difference alone were scored, as its share of the metric."""
    return rule.weight * (100.0 - rule.score(abs(measurement.difference))) / count


def _angle_hint(m: Measurement, side: str, lost_score: float) -> Hint:
    phase, part = _ANGLES[m.name]
    degrees = f"{abs(m.difference):.0f}°"
    too_little = m.difference < 0
    if part == "knee":
        action = f"{'bend' if too_little else 'straighten'} the {side} knee {degrees} more"
    elif too_little:
        action = f"lift the {side} thigh {degrees} higher"
    else:
        action = f"keep the {side} thigh {degrees} lower"
    return Hint(
        f"{phase}: {action}",
        phase,
        part,
        abs(m.difference),
        m.unit,
        lost_score,
        m.name,
        m.reference_frames,
        m.attempt_frames,
    )


def _timing_hint(m: Measurement, lost_score: float) -> Hint:
    phase = _PHASES[m.name]
    action = "be quicker" if m.difference > 0 else "take more time"
    return Hint(
        f"{phase}: {action}. It takes {m.attempt:.0f} % of your kick and {m.reference:.0f} % "
        "of the reference",
        phase,
        "whole leg",
        abs(m.difference),
        m.unit,
        lost_score,
        m.name,
        m.reference_frames,
        m.attempt_frames,
    )
