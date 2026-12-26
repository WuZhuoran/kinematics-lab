"""Score a repetition against a reference repetition, 0-100 % (SRS-CMP-004..008).

The method is decision 0010: every metric gets 100 % up to its tolerance, 0 % from its
limit and a straight line in between, and the score is the weighted mean. It measures how
closely two image-plane movements match. It is not the accuracy of the pose measurement
and not an instructor's grade, and it stays experimental until BM-06 is accepted.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from kinematics_lab.analysis.comparison import CURVE_POINTS, JOINTS, Track
from kinematics_lab.analysis.repetitions import KEY_FRAME_NAMES, Repetition, Side

PHASES = ("chamber", "extension", "retraction")
"""Phases between consecutive key frames."""


@dataclass(frozen=True)
class MetricRule:
    """How a difference becomes a metric score.

    Attributes:
        weight: Share of the repetition score; the weights of a profile add up to 1.
        tolerance: Differences up to this score 100 %.
        limit: Differences from this score 0 %.
        unit: Unit of the difference.
    """

    weight: float
    tolerance: float
    limit: float
    unit: str

    def score(self, difference: float) -> float:
        """Metric score in percent."""
        share = (self.limit - difference) / (self.limit - self.tolerance)
        return 100.0 * min(1.0, max(0.0, share))


@dataclass(frozen=True)
class ScoringProfile:
    """Versioned scoring rules for one movement; scores from different versions don't compare."""

    version: str
    movement: str
    min_coverage: float
    rules: dict[str, MetricRule]


FRONT_KICK_PROFILE = ScoringProfile(
    version="front_kick-v1",
    movement="front_kick",
    min_coverage=0.8,
    rules={
        "joint_angle_path": MetricRule(0.40, 5.0, 30.0, "deg"),
        "key_positions": MetricRule(0.30, 5.0, 30.0, "deg"),
        "phase_timing": MetricRule(0.15, 3.0, 20.0, "percentage points"),
        "foot_path": MetricRule(0.15, 0.05, 0.40, "leg lengths"),
    },
)
"""Starting values from decision 0010, not yet checked against instructor ratings."""


@dataclass(frozen=True)
class Measurement:
    """One compared value and the frames it comes from.

    For a path, the values are those at its largest difference. For a phase, they are means.

    Attributes:
        name: For example `knee_flexion at chamber`.
        unit: Unit of the values and the difference.
        reference: Value in the reference repetition.
        attempt: Value in the attempt repetition.
        difference: Attempt minus reference, or the distance between two positions.
        reference_frames: Frame IDs the reference value comes from.
        attempt_frames: Frame IDs the attempt value comes from.
    """

    name: str
    unit: str
    reference: float | tuple[float, float]
    attempt: float | tuple[float, float]
    difference: float
    reference_frames: tuple[int, ...]
    attempt_frames: tuple[int, ...]


@dataclass(frozen=True)
class MetricResult:
    """One metric of one repetition; `difference` and `score` are `None` without valid samples."""

    difference: float | None
    score: float | None
    unit: str
    valid_samples: int
    samples: int
    measurements: tuple[Measurement, ...]


@dataclass(frozen=True)
class RepetitionScore:
    """Result for one attempt repetition.

    Attributes:
        repetition: Number in the attempt session, from 1.
        side: Kicking leg, before mirroring.
        score: Movement accuracy score in percent, or `None`.
        reason: Why there is no score, or `None`.
        coverage: Share of the needed samples that are valid in both repetitions.
        duration_s: Duration of the attempt; reported, not scored.
        metrics: Results by metric name; empty if the repetitions can't be compared.
    """

    repetition: int
    side: Side
    score: float | None
    reason: str | None
    coverage: float
    duration_s: float
    metrics: dict[str, MetricResult]


def score_repetitions(
    reference: Track,
    reference_rep: Repetition,
    attempt: Track,
    attempt_reps: Sequence[Repetition],
    profile: ScoringProfile = FRONT_KICK_PROFILE,
    *,
    mirror: bool = False,
) -> list[RepetitionScore]:
    """Score every attempt repetition against one reference repetition.

    Args:
        reference: Reference session, analysed with the same model as the attempt.
        reference_rep: Repetition of `reference` that shows the right movement.
        attempt: Attempt session.
        attempt_reps: Repetitions of `attempt`.
        profile: Scoring rules.
        mirror: Compare a left kick with a right one, or the other way round.
    """
    return [
        _score(reference, reference_rep, attempt, rep, number, profile, mirror)
        for number, rep in enumerate(attempt_reps, start=1)
    ]


def session_score(scores: Sequence[RepetitionScore]) -> float | None:
    """Mean score of the scored repetitions, or `None` if there are none."""
    values = [s.score for s in scores if s.score is not None]
    return float(np.mean(values)) if values else None


def _score(
    reference: Track,
    reference_rep: Repetition,
    attempt: Track,
    rep: Repetition,
    number: int,
    profile: ScoringProfile,
    mirror: bool,
) -> RepetitionScore:
    duration = attempt.time_of(rep.key_frames.end) - attempt.time_of(rep.key_frames.start)
    reason = _mismatch(reference, reference_rep, attempt, rep, mirror)
    if reason is not None:
        return RepetitionScore(number, rep.side, None, reason, 0.0, duration, {})
    pair = AlignedRepetitions(reference, reference_rep, attempt, rep)
    metrics = {
        "joint_angle_path": pair.joint_angle_path(profile.rules["joint_angle_path"]),
        "key_positions": pair.key_positions(profile.rules["key_positions"]),
        "phase_timing": pair.phase_timing(profile.rules["phase_timing"]),
        "foot_path": pair.foot_path(profile.rules["foot_path"]),
    }
    coverage = sum(m.valid_samples for m in metrics.values()) / sum(
        m.samples for m in metrics.values()
    )
    if coverage < profile.min_coverage:
        return RepetitionScore(number, rep.side, None, "low_coverage", coverage, duration, metrics)
    scored = {name: m.score for name, m in metrics.items() if m.score is not None}
    weight = sum(profile.rules[name].weight for name in scored)
    score = sum(profile.rules[name].weight * value for name, value in scored.items()) / weight
    return RepetitionScore(number, rep.side, score, None, coverage, duration, metrics)


def _mismatch(
    reference: Track, reference_rep: Repetition, attempt: Track, rep: Repetition, mirror: bool
) -> str | None:
    if (reference_rep.side != rep.side) != mirror:
        return "side_mismatch"
    expected, seen = _facing(reference, reference_rep), _facing(attempt, rep)
    if expected == 0 or seen == 0:
        return "facing_unknown"
    # From the side, facing right in the image means that the camera sees the right side.
    if (expected != seen) != mirror:
        return "visible_side_mismatch"
    return None


def _facing(track: Track, rep: Repetition) -> int:
    values = track.facing[_inside(track, rep)]
    values = values[np.isfinite(values)]
    return int(np.sign(np.sum(values))) if values.size else 0


def _inside(track: Track, rep: Repetition) -> np.ndarray:
    frames = rep.key_frames
    result: np.ndarray = (track.frame_ids >= frames.start) & (track.frame_ids <= frames.end)
    return result


class AlignedRepetitions:
    """A reference and an attempt repetition, sampled at the same points of the movement.

    The reference is sampled evenly from 0 to 100 % of its time. The attempt is sampled at
    the times that lie at the same share of the same phase.

    Attributes:
        times: (N,) seconds in the reference and in the attempt, for the same points.
    """

    def __init__(
        self, reference: Track, reference_rep: Repetition, attempt: Track, rep: Repetition
    ) -> None:
        self.tracks = (reference, attempt)
        self.reps = (reference_rep, rep)
        self.key_frames = [
            [getattr(r.key_frames, name) for name in KEY_FRAME_NAMES] for r in self.reps
        ]
        self.key_times = [
            np.array([track.time_of(frame) for frame in frames])
            for track, frames in zip(self.tracks, self.key_frames, strict=True)
        ]
        reference_times = np.linspace(self.key_times[0][0], self.key_times[0][-1], CURVE_POINTS)
        self.times = (
            reference_times,
            np.interp(reference_times, self.key_times[0], self.key_times[1]),
        )

    def joint_angles(self, joint: str) -> tuple[np.ndarray, np.ndarray]:
        """Angle of the kicking leg in the reference and the attempt, (N,) degrees each."""
        expected, seen = (
            track.at(track.angles[f"{joint}_{rep.side}"], times)
            for track, rep, times in zip(self.tracks, self.reps, self.times, strict=True)
        )
        return expected, seen

    def joint_angle_path(self, rule: MetricRule) -> MetricResult:
        differences, measurements = [], []
        retraction = self.times[0] >= self.key_times[0][2]
        for joint in JOINTS:
            expected, seen = self.joint_angles(joint)
            difference = seen - expected
            differences.append(np.abs(difference))
            if np.isfinite(difference).any():
                i = int(np.nanargmax(np.abs(difference)))
                measurements.append(
                    Measurement(
                        f"{joint} path",
                        rule.unit,
                        float(expected[i]),
                        float(seen[i]),
                        float(difference[i]),
                        *self._frames_at(i),
                    )
                )
            # The retraction has no key position of its own, so its mean is measured here.
            valid = retraction & np.isfinite(difference)
            if valid.any():
                measurements.append(
                    Measurement(
                        f"{joint} during retraction",
                        rule.unit,
                        float(expected[valid].mean()),
                        float(seen[valid].mean()),
                        float(difference[valid].mean()),
                        (self.key_frames[0][2], self.key_frames[0][3]),
                        (self.key_frames[1][2], self.key_frames[1][3]),
                    )
                )
        return _result(rule, np.concatenate(differences), measurements)

    def key_positions(self, rule: MetricRule) -> MetricResult:
        differences, measurements = [], []
        for k, position in ((1, "chamber"), (2, "peak")):
            for joint in JOINTS:
                expected, seen = (
                    float(track.at(track.angles[f"{joint}_{rep.side}"], times[k : k + 1])[0])
                    for track, rep, times in zip(
                        self.tracks, self.reps, self.key_times, strict=True
                    )
                )
                differences.append(abs(seen - expected))
                if np.isfinite(seen - expected):
                    measurements.append(
                        Measurement(
                            f"{joint} at {position}",
                            rule.unit,
                            expected,
                            seen,
                            seen - expected,
                            (self.key_frames[0][k],),
                            (self.key_frames[1][k],),
                        )
                    )
        return _result(rule, np.array(differences), measurements)

    def phase_timing(self, rule: MetricRule) -> MetricResult:
        expected, seen = (100 * np.diff(t) / (t[-1] - t[0]) for t in self.key_times)
        measurements = [
            Measurement(
                f"{phase} share of the repetition",
                "%",
                float(expected[i]),
                float(seen[i]),
                float(seen[i] - expected[i]),
                (self.key_frames[0][i], self.key_frames[0][i + 1]),
                (self.key_frames[1][i], self.key_frames[1][i + 1]),
            )
            for i, phase in enumerate(PHASES)
        ]
        return _result(rule, np.abs(seen - expected), measurements)

    def foot_path(self, rule: MetricRule) -> MetricResult:
        expected, seen = (
            _foot_positions(track, rep, times)
            for track, rep, times in zip(self.tracks, self.reps, self.times, strict=True)
        )
        distance = np.linalg.norm(seen - expected, axis=1)
        measurements = []
        if np.isfinite(distance).any():
            i = int(np.nanargmax(distance))
            measurements.append(
                Measurement(
                    "foot path",
                    rule.unit,
                    (float(expected[i, 0]), float(expected[i, 1])),
                    (float(seen[i, 0]), float(seen[i, 1])),
                    float(distance[i]),
                    *self._frames_at(i),
                )
            )
        return _result(rule, distance, measurements)

    def _frames_at(self, i: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        nearest = [
            (int(track.frame_ids[np.argmin(np.abs(track.t_s - times[i]))]),)
            for track, times in zip(self.tracks, self.times, strict=True)
        ]
        return nearest[0], nearest[1]


def _foot_positions(track: Track, rep: Repetition, times: np.ndarray) -> np.ndarray:
    """Ankle relative to the hips, (N, 2) forward and up, in leg lengths."""
    lengths = track.leg_px[rep.side][_inside(track, rep)]
    lengths = lengths[np.isfinite(lengths)]
    if lengths.size == 0:
        return np.full((len(times), 2), np.nan)
    forward_up = np.array([_facing(track, rep), -1.0])
    result: np.ndarray = track.at(track.ankle_px[rep.side], times) * forward_up / np.median(lengths)
    return result


def _result(
    rule: MetricRule, differences: np.ndarray, measurements: Sequence[Measurement]
) -> MetricResult:
    valid = differences[np.isfinite(differences)]
    mean = float(valid.mean()) if valid.size else None
    return MetricResult(
        difference=mean,
        score=None if mean is None else rule.score(mean),
        unit=rule.unit,
        valid_samples=int(valid.size),
        samples=int(differences.size),
        measurements=tuple(measurements),
    )
