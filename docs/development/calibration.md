# Calibrate a camera

Status: Verified on synthetic images only
([#57](https://github.com/WuZhuoran/kinematics-lab/issues/57)). No real camera has been
calibrated with it yet.

`kinlab calibrate` measures a camera's focal length, optical centre and lens distortion from
images of a printed board. The result holds for one image size, focus and aperture. Calibrate
again after changing any of them.

## Prerequisites

- A camera with its focus and aperture locked.
- A flat, stiff plate for the print, such as foam board or aluminium. A bent board gives wrong
  results.

## Steps

1. Draw a board and print it without scaling. The default is 9 x 6 squares of 30 mm. Make it
   large enough to fill about half of the picture at the working distance:

   ```sh
   uv run kinlab board --out board.png
   ```

   ```text
   wrote board.png: print it 270 x 180 mm large, without scaling
   ```

2. Glue the print to the plate. Measure a square and a marker with a caliper.

3. Record the board three times for about 30 s each. Move it slowly through the whole
   picture, including the corners, and tilt it by up to about 40 degrees in every direction.
   Use a short exposure so that the image isn't blurred:

   ```sh
   scripts/jetson/kinlab-docker.sh run kinlab record --camera nicla --data-root /data \
     --consent-id C-0001 --discipline calibration --label charuco --seconds 30
   ```

   You appear in the picture while you hold the board, so the recording needs your consent.

4. Calibrate from the three sessions, with the sizes that you measured:

   ```sh
   scripts/jetson/kinlab-docker.sh run kinlab calibrate /data/sessions/<first> \
     /data/sessions/<second> /data/sessions/<third> \
     --square-mm 30.1 --marker-mm 22.1 --data-root /data
   ```

## Expected result

The command prints the parameters of each recording and their mean and standard deviation, and
writes one file per recording to `~/kinlab/calibrations/`. These files stay out of Git.

- **The spread** shows how repeatable the calibration is. Look at it first.
- **The reprojection error** only shows how well the model fits the images. It says nothing about
  the accuracy of later measurements, which needs an independent reference.

## Troubleshooting

| Message or symptom | Cause and fix |
| --- | --- |
| `not calibrated: ... the board was found in 4 images` | The board was blurred, too small or mostly out of the picture. At least half of its inner corners must be visible in 10 images. |
| The spread of `fx` is large | The board was hardly tilted. Tilt it more and repeat. |
| The board is never found | The number of columns or rows doesn't match the print. |
