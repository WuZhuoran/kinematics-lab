# Record a session

Status: Verified on the Jetson Orin Nano Super, JetPack 7.2.2, 2026-12-25, with a
Nicla Vision over USB for 10 minutes
([#42](https://github.com/WuZhuoran/kinematics-lab/issues/42)). The camera images
were replaced by a clip before they were stored, because no consent was on file.

`kinlab record` stores every frame of a camera with its identity and
timestamps, so poses and angles can always be traced back to the original image.

## Prerequisites

- The project Docker image and data directory from the
  [Jetson guide](jetson.md#run-kinematics-lab-in-docker), and a camera, such as
  the [Nicla Vision](nicla-vision.md).
- **Consent.** Nobody may be recorded without it, including the developer. The
  data steward adds a row to `~/kinlab/consent/consent_register.csv` once the
  form is signed. The file holds IDs, never names; its columns are described in
  the [architecture](../specs/05-architecture.md#64-consent-register-retention-and-access):

  ```text
  consent_id,subject_is_minor,uses,retention_until,guardian_consent_id,school_consent_id,withdrawn_on
  C-0001,no,recording analysis,2027-12-31,,,
  ```

- Free disk space. Frames are stored uncompressed: about 17 MB/s for the Nicla
  at 640 × 480 and 18 FPS, or 10 GB for 10 minutes.

## Steps

1. Record. Press Ctrl+C to stop before the time is up:

   ```sh
   scripts/jetson/kinlab-docker.sh run kinlab record --camera nicla \
     --data-root /data --consent-id C-0001 --label front_kick --planned-reps 5 \
     --seconds 60
   ```

   To estimate poses at the same time, add a model. Live inference may skip
   frames to stay current; the recording never does:

   ```sh
     --model rtmpose-m-halpe26-4d3e73dd --detector yolox-tiny-humanart-6f3252f9 \
     --weights-dir /data/models --device cuda:0 --tensorrt
   ```

   To watch the recording, add `--show` and run the command in a terminal on the
   Jetson's own desktop, not over SSH. A window shows the newest analysed frame
   with its skeleton and 2D angles, and for the last 2 seconds the frame rates of
   the camera and of inference and the latency. Next to them are the frames that the
   camera dropped and that inference skipped so far. Press `q` to stop recording.
   Closing the window doesn't stop it.

2. Check the recording. This reads every frame and prints the frame IDs and the
   drops; add `--realtime` for the original pace:

   ```sh
   scripts/jetson/kinlab-docker.sh run kinlab replay /data/sessions/<session>
   ```

3. Estimate poses and angles on every recorded frame. The results go into the
   session, and the run is added to its manifest. The consent must cover
   `analysis`:

   ```sh
   scripts/jetson/kinlab-docker.sh run kinlab analyze /data/sessions/<session> \
     --model rtmpose-m-halpe26-4d3e73dd --detector yolox-tiny-humanart-6f3252f9 \
     --weights-dir /data/models --device cuda:0 --tensorrt
   ```

4. Review the session. `render` writes a video with the skeleton and the
   angles of the latest offline run. `kinlab view` takes the same session and
   steps through it in a window, on a computer with a display:

   ```sh
   scripts/jetson/kinlab-docker.sh run kinlab render /data/sessions/<session> \
     --out /data/sessions/<session>/derived/review.mp4
   ```

5. Check that the whole body stayed in the picture, including a raised foot.
   Do this with a short trial kick before a long session. The command lists the
   body parts and frames at the image border:

   ```sh
   scripts/jetson/kinlab-docker.sh run kinlab framing /data/sessions/<session>
   ```

   Add `--camera-distance-m` and `--camera-height-m` to `kinlab record` to store
   where the camera stood.

6. After each training day, check for sessions past their retention date, and
   add `--delete` to remove them:

   ```sh
   scripts/jetson/kinlab-docker.sh run kinlab retention --data-root /data
   ```

## Expected result

The command prints where the session is, how many frames were received, stored
and dropped, and how full the recording buffer became. The session directory
follows the [storage layout](../specs/05-architecture.md#6-storage-layout-and-schemas):

```text
~/kinlab/sessions/2027-02-20T10-15-03Z_taekwondo-front_kick/
  manifest.json                    consent, camera, software, checksums, drops
  raw/nicla-01/chunk-000000.raw    original pixels
  raw/nicla-01/frames.parquet      identity and timestamps of each frame
  derived/nicla-01/video.mp4       copy for viewing
  derived/nicla-01/*__live.parquet poses and angles of live inference, if used
  logs/performance.json            frame rates, latency, drops and skipped frames
  logs/health.jsonl                load, temperatures, throttling and disk, once per second
  logs/app.jsonl                   application log
```

`performance.json` reports capture and inference separately. Latency runs from
the arrival of a frame to its finished pose and angles. It is null when
recording from a video, because the video's timestamps come from another clock.
In `health.jsonl`, `power_mode` is the `nvpmodel` number (2 is MAXN SUPER on the
Orin Nano Super), and `throttled` names the kernel's cooling measures in effect.

The MP4 plays at the mean frame rate. Measure on the raw frames, not on the MP4.

## Troubleshooting

| Message | Cause and fix |
| --- | --- |
| `not recorded: DISPLAY is not set ...` | `--show` needs a screen. Run the command on the Jetson's desktop, or leave out `--show`. |
| `not recorded: consent ...` | The register has no valid row for this ID. The message gives the reason; the data steward corrects the register. |
| `not recorded: recording needs ... GB` | The planned duration doesn't fit. Free some space or lower `--seconds`. |
| `recording overrun: ... frames wait for the disk` | The disk is slower than the camera. No frame is lost yet. Stop other programs that write to the disk. |
| `failed (recording_overrun: ...)` | The buffer filled up and recording stopped. All earlier frames are stored. |
| `failed (capture_error: ...)` | The camera stopped. All earlier frames are stored. |

## How it works

```mermaid
flowchart LR
    camera[Camera] --> capture[Capture loop]
    capture --> buffer[Shared-memory buffer, never drops]
    buffer --> recorder[Recorder process]
    recorder --> disk[Chunks and frames.parquet]
    capture --> live[Live queue, keeps the newest 2]
    live --> inference[Pose estimation]
    inference -.->|newest result, --show| window[Window]
```

The recorder runs in its own process and doesn't share Python's global lock with
inference ([decision 0011](../decisions/0011-raw-frames-in-chunk-files.md)). If
the main program crashes, the recorder still writes the frames it has and their
index; the manifest then keeps the status `recording`.
