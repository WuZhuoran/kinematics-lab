# Record from the FLIR cameras

Status: Verified on the Jetson Orin Nano Super, JetPack 7.2.2, with two
Grasshopper3 GS3-U3-51S5M cameras, 2026-12-26
([#45](https://github.com/WuZhuoran/kinematics-lab/issues/45)): settings, one minute at
60 FPS without losses, and reconnecting after a camera restart. Unplugging the cable
and recording a person with `kinlab record` are not checked yet.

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

The `flir` command shares the Jetson's network with the container. Without that, a
camera that was unplugged isn't found again.

## Settings

| Option | Default | Values |
| --- | --- | --- |
| `--size` | `1224x1024` | `1224x1024` or `2448x2048`; both show the full field of view |
| `--fps` | 60 | Up to about 150 at `1224x1024` and 75 at `2448x2048` |
| `--exposure-us` | Automatic | Use a short time, such as 2000, for fast kicks. It needs bright light |
| `--gain-db` | Automatic | 0 to 47.9; more gain adds noise |

The default needs 75 MB/s, or 45 GB for 10 minutes.

## Reuse settings

Once a camera is set up well, save what it applied, and use the file for the next sessions:

```sh
scripts/jetson/kinlab-docker.sh flir kinlab flir --serial <number> --seconds 5 \
  --exposure-us 2000 --gain-db 12 --save-profile /data/camera-profiles/side_v1.yaml
scripts/jetson/kinlab-docker.sh flir kinlab record --camera flir --serial <number> \
  --profile /data/camera-profiles/side_v1.yaml \
  --data-root /data --consent-id C-0007 --label front_kick
```

The file can also be written or changed by hand:

```yaml
profile: side_v1        # name stored in the session manifest
camera: flir
pixel_format: Mono8
width: 1224
height: 1024
frame_rate: 60.0
exposure_us: 2000.0     # or auto
gain_db: 12.0           # or auto
```

The session manifest stores the profile's name in `settings_profile` and the values that the
camera really applied in `applied_settings`. `--save-profile` never overwrites a file, because
earlier sessions refer to it by name. Use a new version instead. A profile doesn't hold the serial
number, so both cameras can use it.

## Troubleshooting

| Problem | Solution |
| --- | --- |
| `No FLIR camera found on USB` | Check the cable and that `lsusb` lists `1e10:3300` |
| `no FLIR camera found; check the USB cable and permissions` | Run step 1, then plug the camera in again |
| `several FLIR cameras found` | Add `--serial` with one of the listed numbers |
| The log says `reconnecting` | The camera was lost. It is opened again up to five times, and the missed frames count as `dropped` |
| `dropped` is above 0 | The camera, USB or the reader fell behind. Lower `--fps` or use `1224x1024` |
| The picture is dark or noisy | Add light, open the aperture, or use a longer exposure |
