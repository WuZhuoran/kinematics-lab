# 0011: Record raw frames in chunk files and transcode afterwards

- Status: Accepted
- Date: 2026-12-25

## Context

The recorder must keep every frame while inference runs
([SRS-REC-001 to 004](../specs/04-srs.md#22-recording-rec)). It has to work for
the Nicla Vision (640 × 480 at 18 FPS, 17 MB/s) and later for a FLIR camera
(1920 × 1080 raw Bayer at 60 FPS, 124 MB/s). This record settles the proposed
`ADR-003` and `ADR-005` ([#24](https://github.com/WuZhuoran/kinematics-lab/issues/24)).

The Jetson Orin Nano has no hardware video encoder: JetPack 7.2.2 offers only a
decoder (`nvv4l2decoder`), and `/dev/v4l2-nvenc` doesn't exist. Options considered:

- **Encode H.264 or MPEG-4 while recording.** Small files, but lossy, and the
  encoder competes with inference for six CPU cores.
- **Lossless video (FFV1) while recording.** Smaller than raw, but needs the
  CPU too, and a cut-short file is harder to recover.
- **One image file per frame.** Simple to open, but 36,000 files for a
  10-minute session at 60 FPS.
- **Raw pixels in chunk files.** Almost no CPU, exact pixels and easy random
  access, at the cost of disk space.

Measured at 1920 × 1080 on the Jetson Orin Nano Super in MAXN SUPER mode, with
FFmpeg 6.1.1 on six cores and frames of a local clip scaled up
([#12](https://github.com/WuZhuoran/kinematics-lab/issues/12)):

| Format | Fastest rate | CPU cores needed for 30 FPS | Size per frame |
| --- | --- | --- | --- |
| H.264, x264 `ultrafast` (lossy) | 205 FPS | 0.7 | 32 kB |
| H.264, x264 `medium` (lossy) | 26 FPS | 6.0 | 13 kB |
| MPEG-4 (lossy) | 191 FPS | 0.5 | 21 kB |
| FFV1, BGR (lossless) | 51 FPS | 2.5 | 361 kB |
| Raw BGR | 323 FPS | 0.05 | 6,221 kB |

Lossless video needs about five of the six cores at 60 FPS and leaves too little
for inference. A scaled-up clip compresses better than real sensor noise, so
these sizes are optimistic.

## Decision

- The recorder runs in its own process, started with `spawn` because CUDA
  doesn't survive a fork. The capture loop copies each frame into a
  shared-memory ring of 256 MB and never waits.
- Frames are written uncompressed, back to back, in chunk files of about
  256 MB. `frames.parquet` maps each frame's identity to its chunk and byte
  offset. It is written when the recording ends.
- When the buffer is half full, an alarm is logged. When it is full, recording
  stops with an error and keeps everything stored so far. A frame is never
  discarded silently.
- `kinlab record` makes an MPEG-4 copy for viewing after the session and checks
  that it has the same number of frames. The raw frames stay.

## Consequences

- Recordings are large: 10 GB for 10 minutes of Nicla video and 75 GB for
  10 minutes at 124 MB/s. The disk-space check runs before every recording, and
  the retention date limits how long recordings stay.
- Replay is pixel-identical, so analysis results can be reproduced.
- Compressing old sessions losslessly would save space. It can be added later
  without changing how frames are identified.
- The recorder keeps up with the planned FLIR rate: 36,001 synthetic frames of
  1920 × 1080 at 60 FPS (124 MB/s) in 10 minutes, with at most 2 of 129 buffered
  frames. A stall of the SSD of up to 30 s
  ([#114](https://github.com/WuZhuoran/kinematics-lab/issues/114)) could still
  fill the buffer at that rate.
- If the whole machine loses power, the chunks remain but the index of that
  session is lost.
