# Hardware inventory

This inventory records the equipment Kinematics Lab is developed and tested
on. Only mark an item as verified with a linked experiment issue. Results
from replayed recordings do not verify hardware.

Status values: **Not verified**, **Verified** (link the issue) or
**Blocked** (link the issue describing the blocker).

## Equipment

| Item | Role | Exact model or version | Status | Evidence |
| --- | --- | --- | --- | --- |
| NVIDIA Jetson Orin Nano | AI inference and main application | Jetson Orin Nano Super Developer Kit, 8 GB (7.4 GiB usable), 6 CPU cores; fan fitted | Verified | [#10](https://github.com/WuZhuoran/kinematics-lab/issues/10) |
| 500 GB SSD | Recordings, datasets and models | SanDisk Optimus 5100 500 GB NVMe, firmware 3530M0WD, PCIe Gen 3 x4, root file system (ext4); see [storage and encoding](#storage-and-encoding) | Verified, with an open defect | [#10](https://github.com/WuZhuoran/kinematics-lab/issues/10), [#11](https://github.com/WuZhuoran/kinematics-lab/issues/11), [#114](https://github.com/WuZhuoran/kinematics-lab/issues/114) |
| Arduino Nicla Vision | First single-camera experiments | Nicla Vision ABX00051, GC2145 sensor (ID `0x21`); USB ID `2341:045f`; streams over USB ([guide](development/nicla-vision.md)) | Not verified | [#26](https://github.com/WuZhuoran/kinematics-lab/issues/26) (USB bring-up) |
| Teledyne FLIR camera A | Front view | Grasshopper3 GS3-U3-51S5M, firmware 2.25.3.00, USB 3 (5 Gbit/s); see [FLIR cameras](#flir-cameras) | Verified in runs of up to 12 s | [#13](https://github.com/WuZhuoran/kinematics-lab/issues/13), [#14](https://github.com/WuZhuoran/kinematics-lab/issues/14) |
| Teledyne FLIR camera B | Side view | Same model and firmware as camera A | Verified in runs of up to 12 s | [#13](https://github.com/WuZhuoran/kinematics-lab/issues/13), [#14](https://github.com/WuZhuoran/kinematics-lab/issues/14) |
| Edmund Optics 50 mm lenses (2) | FLIR bench tests and close-ups; too narrow for a full body, see [FLIR lens coverage](#flir-lens-coverage) | TECHSPEC C Series #59-873: 50 mm, f/2 to f/22, C-mount, sensors up to 2/3" | Not verified | [#13](https://github.com/WuZhuoran/kinematics-lab/issues/13) (model read from the lenses) |
| Full-body lenses for the FLIR cameras | Front and side views | None; no purchase planned for now ([#126](https://github.com/WuZhuoran/kinematics-lab/issues/126)) | Not verified | [#13](https://github.com/WuZhuoran/kinematics-lab/issues/13), [#15](https://github.com/WuZhuoran/kinematics-lab/issues/15) |
| Industrial monitor | Development and dashboard | To record | Not verified | |
| Raspberry Pi 4 | Optional remote controller (later) | To record | Not verified | |
| Elgato Stream Deck | Practice controls (later) | To record | Not verified | |
| NFC tags | Student identification (later) | To record | Not verified | |

## Software

| Component | Version | Verified with | Evidence |
| --- | --- | --- | --- |
| JetPack | 7.2.2 (L4T R39.2.2), Ubuntu 24.04.5, kernel 6.8.12-tegra | Jetson Orin Nano Super | [#10](https://github.com/WuZhuoran/kinematics-lab/issues/10) |
| CUDA | 13.2 (host); 13.0 in the PyTorch container | Jetson Orin Nano Super | [#10](https://github.com/WuZhuoran/kinematics-lab/issues/10) |
| cuDNN | 9.20.0 (host) | Jetson Orin Nano Super | [#10](https://github.com/WuZhuoran/kinematics-lab/issues/10) |
| TensorRT | 11.4.1 (host, with Python 3.12 bindings); 10.13.2 in the PyTorch container | Jetson Orin Nano Super | [#10](https://github.com/WuZhuoran/kinematics-lab/issues/10) |
| Docker and NVIDIA container runtime | Docker 29.10.2, nvidia-container-toolkit 1.19.1, default runtime `nvidia` | Jetson Orin Nano Super | [#10](https://github.com/WuZhuoran/kinematics-lab/issues/10) |
| PyTorch container | `nvcr.io/nvidia/pytorch:25.08-py3`: Python 3.12.3, PyTorch 2.8.0 (CUDA 13.0), NumPy 1.26.4; its TensorRT 10.13 can't build for SM 8.7, so JetPack's is mounted | Jetson Orin Nano Super, GPU available | [#10](https://github.com/WuZhuoran/kinematics-lab/issues/10) |
| FLIR Spinnaker SDK | 4.4.0.246 for Ubuntu 24.04 ARM64, with PySpin 4.4.0.246 for Python 3.12; USB buffer limit (`usbfs_memory_mb`) 1000 MB | Both GS3-U3-51S5M cameras; PySpin also imports and captures in the project container with NumPy 1.26.4, although it asks for NumPy 2 | [#14](https://github.com/WuZhuoran/kinematics-lab/issues/14) |
| OpenMV IDE and Nicla firmware | Firmware OpenMV 4.3.3 (MicroPython v1.18-omv-r13, board `NICLAV-STM32H747`); OpenMV IDE not used | Jetson Orin Nano Super over USB | [#26](https://github.com/WuZhuoran/kinematics-lab/issues/26) |

## Storage and encoding

Measured on 2026-12-25 on the Jetson Orin Nano Super, JetPack 7.2.2, MAXN SUPER
([#11](https://github.com/WuZhuoran/kinematics-lab/issues/11),
[#12](https://github.com/WuZhuoran/kinematics-lab/issues/12)):

| Check | Result |
| --- | --- |
| `kinlab` recorder, 124 MB/s for 10 min | 36,001 of 36,001 frames stored, at most 2 of 129 buffered |
| `fio` sequential write, 1 MB blocks, capped at 524 MB/s, 10 min | 427 MB/s on average, no errors. The cap held for about 100 s (52 GB); after that the rate varied, 57 MB/s in the slowest second and 173 MB/s over the last 90 s |
| SSD temperature during `fio` | 44 °C at the start, 59 °C at most |
| Kernel log | 45 NVMe requests timed out between 2026-12-23 and 2026-12-25 ([#114](https://github.com/WuZhuoran/kinematics-lab/issues/114)) |
| Hardware video encoder | None: no `/dev/v4l2-nvenc`, only the decoder `nvv4l2decoder` |
| Software encoding | See [decision 0011](decisions/0011-raw-frames-in-chunk-files.md) |

## Camera measurements

For each camera, record interface, sensor format, shutter type, trigger
support, resolution and frame rate combinations, and measured full-body
coverage at the working distance. Add a row per tested configuration:

| Camera | Lens | Resolution | Measured FPS | Distance | Full body in frame | Evidence |
| --- | --- | --- | --- | --- | --- | --- |

## FLIR cameras

Both cameras are the same model. From the
[datasheet](https://www.teledynevisionsolutions.com/products/grasshopper3-usb3/?model=GS3-U3-51S5M-C&vertical=machine%20vision&segment=iis):

| Property | Value |
| --- | --- |
| Sensor | Sony IMX250, 2/3", 2448 × 2048 pixels of 3.45 µm, global shutter |
| Colour | Monochrome, so there is no white balance and no Bayer data |
| Maximum rate | 75 FPS at full size |
| Mount | C-mount |
| Trigger inputs and outputs | 1 isolated input, 1 isolated output, 2 bidirectional (8-pin Hirose HR25) |
| Power | 4.5 W at most, over USB or 8–24 V on the trigger connector; Teledyne recommends external power |

Measured on 2026-12-25 on the Jetson Orin Nano Super, JetPack 7.2.2, MAXN SUPER
([#13](https://github.com/WuZhuoran/kinematics-lab/issues/13), [#14](https://github.com/WuZhuoran/kinematics-lab/issues/14)). Each
driver ran in a test container. Images were Mono8 with 5 ms exposure. Runs lasted
6 to 12 s and nothing was written to the SSD.

| Cameras | Image size | Rate set | Spinnaker 4.4.0.246 | Aravis 0.8.30 |
| --- | --- | --- | --- | --- |
| Either one | 2448 × 2048 | 75 FPS | 75 FPS | 75 FPS |
| Both | 2448 × 2048 | 30 FPS | 30 FPS each | 30 FPS each |
| Both | 2448 × 2048 | 60 FPS | Only 30 FPS each | Only 36 FPS each |
| Both | 2448 × 1024 | 75 FPS | 75 FPS each | 75 FPS each |
| Both | 1224 × 1024 (`Mode1`, full view) | 60 and 120 FPS | Rate reached on each | Not tested |
| Both | 1216 × 2048 | 60 and 75 FPS | Not tested | Rate reached on each |
| Both | 2448 × 1536 | 60 FPS | 57–60 FPS each; about 5 % of one camera's frames lost | Unstable: one camera stopped sending in 8 of 9 runs |

**The frame ID doesn't show lost frames.** Neither the SDK's ID nor the camera's counter
had a gap when frames were lost; only the camera's timestamps did. With Spinnaker the
timestamps confirm no losses for one camera at 60 FPS and for both at 2448 × 2048 and
30 FPS, 2448 × 1024 and 75 FPS, and 1224 × 1024 and 120 FPS. The other runs were judged
by frame rate only.

- **Use Spinnaker for two cameras.** It kept both running at 451 MB/s, where Aravis
  lost one and the kernel logged USB transfer errors. Raising the USB buffer limit
  from 16 to 1000 MB did not help Aravis.
- **Two cameras can't reach 60 FPS at full size.** Use 1224 × 1024 or 2448 × 1024.
- **Identify cameras by serial number.** The two drivers list them in opposite order.
- **Read settings back.** Exposure and gain read back within 0.3 %. In Aravis, a
  width of 1224 pixels left the frame rate unchanged; 1216 worked.
- **Triggering:** 20 software triggers gave 20 frames on each camera. A wired
  trigger is not tested ([#47](https://github.com/WuZhuoran/kinematics-lab/issues/47)).

## FLIR lens coverage

Status: Proposed. Calculated from datasheets on 2026-12-25, not measured
([#13](https://github.com/WuZhuoran/kinematics-lab/issues/13)).
[#15](https://github.com/WuZhuoran/kinematics-lab/issues/15) measures the coverage with a camera.

**The 50 mm lenses can't frame a full body at the planned 3–4 m.** The target is
at least 2.4 m of vertical coverage, enough for a raised kicking foot. On the
largest sensor they support (2/3"), the
[datasheet](https://www.edmundoptics.com/p/50mm-c-series-fixed-focal-length-lens/16530/)
gives a field of view of 10.0° × 7.5°:

| Distance | Coverage, width × height |
| --- | --- |
| 3 m | 0.52 × 0.39 m |
| 4 m | 0.70 × 0.52 m |
| 13.7 m | 2.4 m high with the camera turned to portrait |
| 18.3 m | 2.4 m high in landscape |

This holds for every camera model. The lens projects an image circle of 11 mm,
so no sensor can see 2.4 m from closer than about 10.9 m. Smaller sensors see
less.

### Choosing replacement lenses

No purchase is planned for now ([#126](https://github.com/WuZhuoran/kinematics-lab/issues/126)). This section is for when one is.

The right focal length depends on the sensor. Coverage is about sensor size ×
distance ÷ focal length. Our cameras have the 2/3" sensor; the other rows are for
comparison. A shorter lens than the limit also works and leaves more margin.

| Sensor format (example) | Sensor size | Longest lens for 2.4 m at 4 m, landscape | At 3 m, landscape | Example lens |
| --- | --- | --- | --- | --- |
| 1/2.9" (Sony IMX273) | 4.97 × 3.73 mm | 6.2 mm | 4.7 mm | 6 mm at 4 m: 2.5 m high |
| 1/1.8" (Sony IMX265) | 7.07 × 5.30 mm | 8.8 mm | 6.6 mm | 8.5 mm at 4 m: 2.5 m high |
| **2/3" (Sony IMX250, our cameras)** | 8.45 × 7.07 mm | 11.8 mm | 8.8 mm | 8.5 mm at 3 m: 2.5 m high |

Before ordering, check that:

- the lens covers a 2/3" sensor (11 mm image circle) and has a C-mount.
- the distortion is acceptable. The Edmund 8.5 mm C Series
  ([#58-000](https://www.edmundoptics.com/p/85mm-c-series-fixed-focal-length-lens/14947/))
  lists up to 18.4 %, the 12 mm
  ([#58-001](https://www.edmundoptics.com/p/12mm-c-series-fixed-focal-length-lens/14949/))
  2.2 %. Distortion bends image-plane angles until it is corrected. The 12 mm
  needs at least 4.1 m of distance to see 2.4 m.

### What the 50 mm lenses are still good for

| Work | 50 mm lens |
| --- | --- |
| Identify the cameras, install Spinnaker, set exposure and gain ([#13](https://github.com/WuZhuoran/kinematics-lab/issues/13), [#14](https://github.com/WuZhuoran/kinematics-lab/issues/14)) | Yes |
| Spinnaker source, settings profiles, hardware trigger ([#45](https://github.com/WuZhuoran/kinematics-lab/issues/45), [#46](https://github.com/WuZhuoran/kinematics-lab/issues/46), [#47](https://github.com/WuZhuoran/kinematics-lab/issues/47)) | Yes |
| Close-ups of a foot or knee, about 0.5 m high at 4 m | Yes, but not for whole-body pose |
| Full-body coverage, reference clips, camera comparison, kick blur sweep ([#15](https://github.com/WuZhuoran/kinematics-lab/issues/15), [#51](https://github.com/WuZhuoran/kinematics-lab/issues/51), [#52](https://github.com/WuZhuoran/kinematics-lab/issues/52), [#53](https://github.com/WuZhuoran/kinematics-lab/issues/53)) | No |
| Camera calibration ([#57](https://github.com/WuZhuoran/kinematics-lab/issues/57)) | No. A calibration is only valid for the lens and focus it was made with |

Use the Jetson's USB 3.2 Type-A ports and put one camera in each stacked pair,
because each pair
[shares 3 A](https://docs.nvidia.com/jetson/orin-nano-devkit/user-guide/latest/hardware_layout.html).

## Compatibility by release

Each release adds a row for the configuration it was verified on. Only list
configurations with an `evidence:hardware` issue.

| Release | JetPack | Python | Cameras and SDKs | Power mode | Evidence |
| --- | --- | --- | --- | --- | --- |
