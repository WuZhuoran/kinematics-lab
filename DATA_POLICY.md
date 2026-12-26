# Data policy

Kinematics Lab analyzes video of people, often students and sometimes minors.
This policy applies to everyone who records, stores, processes or shares data
for the project. When in doubt, do not record, upload or share.

## Data categories

| Category | Examples | Where it lives |
| --- | --- | --- |
| Raw recordings | Camera video, phone footage from schools | Local storage only |
| Annotations | Instructor labels, phase boundaries, quality ratings | Local storage only |
| Derived data | 2D/3D poses, joint angles, analysis results | Local storage only |
| Session metadata | Manifests, camera settings, calibration IDs | Local storage; synthetic examples may go in Git |
| Model weights | Pretrained or fine-tuned checkpoints, TensorRT engines | Local storage; manifests go in Git |

Derived pose data can still identify a person through body shape and movement.
Treat it with the same care as the source video.

## Consent

Obtain permission before recording. Record each kind of use separately:

- **Recording:** capturing video of the participant.
- **Analysis:** running pose estimation and motion analysis on it.
- **Training:** using it to train or fine-tune models.
- **Sharing:** showing it outside the people who recorded it, including in
  reports, presentations or publications.

For minors, obtain consent from the school and from a parent or guardian.
Existing school recordings need the same permissions before processing.
Never store consent records in Git. The [consent process](docs/consent/README.md)
has the forms and explains the consent register; each session manifest holds the
consent ID.

Participants can withdraw consent. Delete their raw and derived data and note
the deletion in the affected manifests. Models already trained on that data
must be listed in the deletion record so they can be reviewed.

## Storage, access and retention

- Process data locally, by default on the Jetson SSD. Do not upload recordings
  to cloud services without explicit consent for that use.
- Restrict access to people working on the analysis.
- Set a retention period before recording and store it in the session manifest.
  For adults it is [one year from signing the consent form](docs/consent/README.md#how-long-data-is-kept).
  Delete data when it expires.
- Keep raw recordings, annotations and derived data in separate folders, as
  described in [datasets/README.md](datasets/README.md).

## What never goes on GitHub

Do not put recordings, frames, screenshots showing participants, names, student
IDs, NFC tag IDs or derived pose data of real participants in:

- Git commits, including history on any branch
- Issues, pull requests, discussions, releases or comments
- Gists, wikis or GitHub Actions artifacts and logs

Use measurements, synthetic data or recordings of consenting adult
contributors in examples and tests. For model weights, commit a manifest as
described in [models/README.md](models/README.md).

## If data is exposed

1. Do not try to fix it with a new commit; the data stays in Git history.
2. Report it privately using
   [GitHub private vulnerability reporting](https://github.com/WuZhuoran/kinematics-lab/security/advisories/new).
   Do not open a public issue.
3. The maintainer removes the content, rewrites history if needed, asks GitHub
   Support to purge cached views and informs the affected people or their
   guardians.
