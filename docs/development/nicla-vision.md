# Stream from the Arduino Nicla Vision

Status: Verified on the Jetson Orin Nano Super, JetPack 7.2.2, with an Arduino
Nicla Vision (ABX00051) on OpenMV firmware 4.3.3 over USB, 2026-12-24
([#26](https://github.com/WuZhuoran/kinematics-lab/issues/26)).
[Wi-Fi](#use-wi-fi-as-a-backup) is a backup for when a cable isn't possible.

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

2. Install the stream script from the repository root. Your user needs access to
   the serial port, through the `dialout` group:

   ```sh
   python3 scripts/nicla/install.py
   ```

   It writes `main.py` on the board, checks it and restarts the board. The LED
   then blinks blue at an even pace while no program is connected, and turns green
   while one is. Run it again after `scripts/nicla/main.py` changes.

3. Stream for 10 seconds inside the Docker image. The wrapper passes the
   board's serial port into the container:

   ```sh
   scripts/jetson/kinlab-docker.sh run kinlab nicla --seconds 10 \
     --snapshot /data/sessions/nicla-check/snapshot.jpg
   ```

4. Run the hardware test:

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

## Use Wi-Fi as a backup

USB is the default: it is faster, needs no password and isn't affected by the
radio. Use Wi-Fi only when a cable can't reach. The board still needs power, for
example from a USB power bank.

**Privacy.** The video is sent unencrypted, and anyone on the same network can
connect to the board. Use a network that you control, not a school's or a
club's. The password is stored on the board as plain text.

**Prerequisites:** the Jetson and the board on the same network, which must offer
2.4 GHz, because the Nicla doesn't support 5 GHz.

1. Connect the board by USB and enter the network and its password:

   ```sh
   python3 scripts/nicla/install.py --wifi
   ```

2. Read the board's address, still over USB. If it says `not connected`, wait 20 s
   and try again:

   ```sh
   scripts/jetson/kinlab-docker.sh run kinlab nicla --seconds 5
   ```

   ```text
   Wi-Fi: connected, use --wifi 192.168.1.50:5600
   ```

3. Stream or record over Wi-Fi with that address:

   ```sh
   scripts/jetson/kinlab-docker.sh run kinlab nicla --wifi 192.168.1.50 --seconds 10
   ```

   `kinlab record` takes `--wifi` too.

The router may give the board another address later. Reserve one for it in the
router, or repeat step 2.

The board accepts one connection at a time. If a program opens its USB port, USB
takes over and the Wi-Fi connection ends. `python3 scripts/nicla/install.py
--no-wifi` removes the settings.

Status: Not yet verified on a real network
([#16](https://github.com/WuZhuoran/kinematics-lab/issues/16)). Checked so far: the
stream script and `NiclaSource` work together over a local TCP connection, the
board finds a 2.4 GHz network, and a wrong network or damaged settings don't affect
USB, which stayed at 18.0 fps. Frame rate and drops over Wi-Fi are not measured.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `cannot open /dev/ttyACM0: [Errno 13] Permission denied` | Outside Docker, your user isn't in `dialout`; see the end of [Steps](#steps). |
| `cannot open ...: [Errno 16] Device or resource busy` | Another program, such as OpenMV IDE or a second `kinlab`, has the port open. Close it. |
| `cannot open /dev/ttyACM0: [Errno 2] No such file or directory` | The port number changed when the board reset. Outside Docker, `kinlab nicla` finds the board through `/dev/serial/by-id`; in Docker, start a new container so the wrapper passes the new port. |
| `no answer on ... check that scripts/nicla/install.py was run` | The board is running another script. Repeat step 2. |
| `the Nicla speaks stream protocol ...` | The board's `main.py` is older or newer than the checked-out code. Repeat step 2. |
| LED blinks blue in pairs with a pause | OpenMV's default `main.py` is still running. Repeat step 2. |
| The LED is also red | Wi-Fi is set up but not connected. Check the network and password with `install.py --wifi`, and that the network offers 2.4 GHz. USB keeps working. |
| `cannot open 192.168.1.50:5600: timed out` | The address changed, the board has no power, or another program is connected. Read the address again over USB. |
| The frame rate halves | Frames are too large for USB. Lower `--quality`, choose `--size 320x240`, or add light. |

To use OpenMV IDE again, close `kinlab` first; the IDE stops the script when
it connects.

## How it works

`scripts/nicla/main.py` is MicroPython that runs on the board. It waits for
the host to send the image size and JPEG quality, over USB or a TCP connection, then answers each frame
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
