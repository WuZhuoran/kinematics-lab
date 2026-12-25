# Stream from the Arduino Nicla Vision

Status: Verified on the Jetson Orin Nano Super, JetPack 7.2.2, with an Arduino
Nicla Vision (ABX00051) on OpenMV firmware 4.3.3 over USB, 2026-12-24
([#26](https://github.com/WuZhuoran/kinematics-lab/issues/26)). Wi-Fi streaming
is not built yet; it is tracked in
[#16](https://github.com/WuZhuoran/kinematics-lab/issues/16).

The Nicla Vision sends JPEG frames to the Jetson over its USB cable. On the
Jetson, `NiclaSource` in
[`kinematics_lab/capture/nicla_source.py`](../../kinematics_lab/capture/nicla_source.py)
receives them through the same `CameraSource` interface as video files, so
pose code doesn't change with the camera.

## Prerequisites

- An Arduino Nicla Vision on a Jetson USB port, with a USB data cable. The
  board needs OpenMV firmware. With it, the board shows up as a small USB
  drive containing `main.py`, `README.txt` and `.openmv_disk`, and blinks the
  LED blue until a program opens its serial port. If the drive is missing,
  install the firmware with [OpenMV IDE](https://openmv.io/pages/download).
- The project Docker image, built as described in the
  [Jetson guide](jetson.md#run-kinematics-lab-in-docker).

No extra software is needed on the Jetson. OpenMV IDE is optional, for
previewing the camera or updating its firmware.

## Steps

1. Check that the Jetson sees the board:

   ```sh
   lsusb | grep -i nicla
   ls -l /dev/serial/by-id/ | grep -i nicla
   ```

   Expected output, with your board's serial number:

   ```text
   Bus 001 Device 010: ID 2341:045f Arduino SA Nicla Vision Virtual Comm Port in HS Mode
   lrwxrwxrwx 1 root root 13 Dec 24 22:14 usb-Arduino_Nicla_Vision_Virtual_Comm_Port_in_HS_Mode_377E36583532-if00 -> ../../ttyACM0
   ```

2. Copy the stream script to the board's drive as `main.py`, from the
   repository root:

   ```sh
   drive="$(dirname "$(ls /media/"$USER"/*/.openmv_disk)")"
   cp scripts/nicla/main.py "$drive/main.py" && sync
   ```

3. Press the board's reset button, or unplug it and plug it back in. The
   board runs `main.py` when it starts. The LED blinks blue at an even pace
   while no program has the port open, and turns green while one does.

4. Stream for 10 seconds inside the Docker image. The wrapper passes the
   board's serial port into the container:

   ```sh
   scripts/jetson/kinlab-docker.sh run kinlab nicla --seconds 10 \
     --snapshot /data/sessions/nicla-check/snapshot.jpg
   ```

5. Run the hardware test:

   ```sh
   scripts/jetson/kinlab-docker.sh run python -m pytest -m hardware tests/hardware/test_nicla_source.py
   ```

To run `kinlab nicla` outside Docker, add your user to the `dialout` group
once with `sudo usermod -aG dialout "$USER"`, log out and back in, and then
run `uv run kinlab nicla`.

## Expected result

`kinlab nicla` prints the applied settings and a summary like this one, from
the Jetson in an evenly lit room:

```text
Arduino Nicla Vision on /dev/ttyACM1: 640x480, OpenMV 4.3.3, 17.3 fps on the board
frames: 180 in 9.9 s, 18.0 fps
frame interval: p50 55.6 ms, p95 55.8 ms, max 56.1 ms
dropped: 0, undecodable: 0, reconnects: 0
wrote frame 179 to /data/sessions/nicla-check/snapshot.jpg
```

The snapshot is written to `~/kinlab/sessions/nicla-check/` on the Jetson.
It can show people, so keep it out of Git as the
[data policy](../../DATA_POLICY.md) requires. The hardware test ends with
`1 passed`.

The frame rate depends on image size, JPEG quality and light. The sensor slows
down in dim light, and large JPEG frames take longer to send over USB. Measured
on 2026-12-24 under indoor lighting, 8 to 10 s per row:

| Size | JPEG quality | Frame rate | Frame interval p50 / p95 |
| --- | --- | --- | --- |
| 640 × 480 | 50 (default) | 18.0 fps | 55.6 / 57.6 ms |
| 640 × 480 | 65 | 16.9 fps | 55.9 / 106.1 ms |
| 640 × 480 | 80 | 9.0 fps | 111.3 / 114.5 ms |
| 320 × 240 | 50 | 21.6 fps | 46.3 / 48.1 ms |

Choose the size with `--size` and the quality with `--quality`. A 10-minute
run at 640 × 480 and quality 50, in the MAXN SUPER power mode, delivered
10,773 frames at 18.0 fps, with frame intervals of 55.6 ms (p50), 56.0 ms (p95)
and 109.8 ms at most, and no dropped frames or reconnects.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `cannot open /dev/ttyACM0: [Errno 13] Permission denied` | Outside Docker, your user isn't in `dialout`; see the end of [Steps](#steps). |
| `cannot open ...: [Errno 16] Device or resource busy` | Another program, such as OpenMV IDE or a second `kinlab`, has the port open. Close it. |
| `cannot open /dev/ttyACM0: [Errno 2] No such file or directory` | The port number changed when the board reset. Outside Docker, `kinlab nicla` finds the board through `/dev/serial/by-id`; in Docker, start a new container so the wrapper passes the new port. |
| `no answer on ... check that scripts/nicla/main.py is installed` | The board is running another script. Repeat steps 2 and 3. |
| `the Nicla speaks stream protocol ...` | The board's `main.py` is older or newer than the checked-out code. Repeat steps 2 and 3. |
| LED blinks blue in pairs with a pause | OpenMV's default `main.py` is still running. Repeat steps 2 and 3. |
| The frame rate halves | Frames are too large for USB. Lower `--quality`, choose `--size 320x240`, or add light. |
| No drive appears on the Jetson | Drives are mounted automatically only for the user logged in at the Jetson's desktop. Otherwise run `sudo mount /dev/sda1 /mnt`, using the device that `lsblk` shows with `TRAN` `usb`, then `sudo cp scripts/nicla/main.py /mnt/main.py && sudo umount /mnt` instead of step 2. |

To use OpenMV IDE again, close `kinlab` first; the IDE stops the script when
it connects.

## How it works

`scripts/nicla/main.py` is MicroPython that runs on the board. It waits for
the host to send the image size and JPEG quality, then answers each frame
request with one JPEG frame and a header that holds its frame counter and
millisecond clock. The protocol is described at the top of
[`nicla_source.py`](../../kinematics_lab/capture/nicla_source.py).

`NiclaSource` keeps one request ahead of the frame it is decoding, so the
board captures while the Jetson decodes. If the program reading frames
pauses, the board waits with its next frame until reading resumes. Following
[decision 0007](../decisions/0007-host-monotonic-frame-contract.md), each
frame gets the host monotonic time at which it arrived, and the board's
counter and clock go into `device_frame_id` and `device_timestamp_ns`. A frame
that fails to decode leaves a gap in `frame_id` that is recorded as a drop
event. If the board stops sending, disconnects or reports an error, the source
reconnects up to five times with doubling delays, and records the frames
missed meanwhile as a drop event.

The Nicla's GC2145 sensor has a rolling shutter, and this firmware can't read
back or set its exposure or gain, so fast kicks may look skewed. The Nicla is
for bringing up the pipeline; measurements come from the FLIR cameras in
Phase 2.
