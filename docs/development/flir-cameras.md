# Record from the FLIR cameras

Status: Proposed. The commands are being checked on the Jetson Orin Nano Super
with two Grasshopper3 GS3-U3-51S5M cameras
([#45](https://github.com/WuZhuoran/kinematics-lab/issues/45)).

One FLIR camera is recorded at a time. The cameras are monochrome. The
[design](../specs/11-flir-camera-source.md) explains how the source works, and the
[hardware inventory](../hardware.md#flir-cameras) lists the measurements.

## Prerequisites

- The project image on the Jetson: `scripts/jetson/setup.sh`.
- The cameras on the Jetson's USB 3 ports, one in each stacked pair.
- A free Teledyne account.

## Steps

1. Allow access to the cameras and raise the USB buffer limit. Do this once:

   ```sh
   sudo bash scripts/jetson/setup-flir-usb.sh
   ```

2. Download Spinnaker 4.4 from
   [Teledyne](https://www.teledynevisionsolutions.com/products/spinnaker-sdk/) and
   put both files in `~/kinlab/flir-sdk`:

   ```text
   spinnaker-4.4.0.246-noble-arm64-pkg.tar.gz
   spinnaker_python-4.4.0.246-cp312-cp312-linux_aarch64.tar.gz
   ```

3. Build the image with Spinnaker. It shows FLIR's licence and asks you to accept
   it. Usage data collection is turned off.

   ```sh
   scripts/jetson/kinlab-docker.sh build-flir
   ```

   **Never push this image to a registry.** The licence forbids passing the
   software on ([decision 0013](../decisions/0013-spinnaker-in-a-local-image.md)).
   Run the command again after rebuilding the project image. To rebuild without the
   question, once you have accepted the licence, set `KINLAB_FLIR_LICENSE=accept`.

4. Check a camera. With two connected, add `--serial`; without it, the error lists
   the serial numbers:

   ```sh
   scripts/jetson/kinlab-docker.sh flir kinlab flir --serial <number> --seconds 10
   ```

5. Record a session. This needs a signed consent in the register, as with any
   camera:

   ```sh
   scripts/jetson/kinlab-docker.sh flir kinlab record --camera flir --serial <number> \
     --data-root /data --consent-id C-0007 --label front_kick --exposure-us 2000
   ```

## Settings

| Option | Default | Values |
| --- | --- | --- |
| `--size` | `1224x1024` | `1224x1024` or `2448x2048`; both show the full field of view |
| `--fps` | 60 | Up to about 150 at `1224x1024` and 75 at `2448x2048` |
| `--exposure-us` | Automatic | Use a short time, such as 2000, for fast kicks. It needs bright light |
| `--gain-db` | Automatic | 0 to 47.9; more gain adds noise |

The default needs 75 MB/s, or 45 GB for 10 minutes.

## Troubleshooting

| Problem | Solution |
| --- | --- |
| `No FLIR camera found on USB` | Check the cable and that `lsusb` lists `1e10:3300` |
| `no FLIR camera found; check the USB cable and permissions` | Run step 1, then plug the camera in again |
| `several FLIR cameras found` | Add `--serial` with one of the listed numbers |
| `dropped` is above 0 | The camera, USB or the reader fell behind. Lower `--fps` or use `1224x1024` |
| The picture is dark or noisy | Add light, open the aperture, or use a longer exposure |
