# Datasets

Everything in this folder except this file is ignored by Git. Follow the
[data policy](../DATA_POLICY.md) before adding anything here.

## Layout

```text
datasets/
├── reference/      # Instructor demonstrations, e.g. martial_arts/front_kick/
├── experiments/    # Test captures by camera setup: nicla/, flir_single/, flir_stereo/
└── annotations/    # movement_labels/, phase_labels/, instructor_feedback/
```

Keep raw video, annotations and derived poses in separate folders. School
phone recordings belong in `reference/`; they are demonstrations, not 3D
ground truth.

Application sessions are written under a data root outside the repository,
`~/kinlab` on the Jetson. `recordings/` and `sessions/` are ignored too, in case
one ends up in a checkout.

## Public datasets

Public pose and motion-capture datasets, such as Halpe-FullBody, MADS and the
Kyokushin karate recordings, are kept on the Jetson under `~/kinlab/datasets`,
not in this folder. [Specification 08](../docs/specs/08-public-datasets.md)
lists them, explains how to fetch them and says which one to use for each
check.

## Reference annotations

For each reference movement, record the movement name, instructor
demonstration ID, start and end times, phases, expected posture and joint
angles, common mistakes, a quality label and instructor comments. Link the
consent record for the recording.
