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
| Teledyne FLIR camera A | Front view | To record | Not verified | |
| Teledyne FLIR camera B | Side view | To record | Not verified | |
| Edmund Optics 50 mm lenses (2) | FLIR bench tests and close-ups; too narrow for a full body, see [FLIR lens coverage](#flir-lens-coverage) | TECHSPEC C Series #59-873: 50 mm, f/2 to f/22, C-mount, sensors up to 2/3" | Not verified | [#13](https://github.com/WuZhuoran/kinematics-lab/issues/13) (model read from the lenses) |
| Full-body lenses for the FLIR cameras | Front and side views | To choose once the camera models are known ([#126](https://github.com/WuZhuoran/kinematics-lab/issues/126)) | Not verified | [#13](https://github.com/WuZhuoran/kinematics-lab/issues/13), [#15](https://github.com/WuZhuoran/kinematics-lab/issues/15) |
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
| FLIR Spinnaker SDK | To record | | |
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

The right focal length depends on the sensor. Coverage is about sensor size ×
distance ÷ focal length. The rows below are common FLIR sensors used as
examples; our camera models are not recorded yet. A shorter lens than the limit
also works and leaves more margin.

| Sensor format (example) | Sensor size | Longest lens for 2.4 m at 4 m, landscape | At 3 m, landscape | Example lens |
| --- | --- | --- | --- | --- |
| 1/2.9" (Sony IMX273) | 4.97 × 3.73 mm | 6.2 mm | 4.7 mm | 6 mm at 4 m: 2.5 m high |
| 1/1.8" (Sony IMX265) | 7.07 × 5.30 mm | 8.8 mm | 6.6 mm | 8.5 mm at 4 m: 2.5 m high |
| 2/3" (Sony IMX250) | 8.45 × 7.07 mm | 11.8 mm | 8.8 mm | 8.5 mm at 3 m: 2.5 m high |

Before ordering, check that:

- the lens covers the sensor format and matches the mount. A C-mount lens needs
  a 5 mm spacer on a CS-mount camera.
- the distortion is acceptable. The Edmund 8.5 mm C Series
  ([#58-000](https://www.edmundoptics.com/p/85mm-c-series-fixed-focal-length-lens/14947/))
  lists up to 18.4 %, the 12 mm
  ([#58-001](https://www.edmundoptics.com/p/12mm-c-series-fixed-focal-length-lens/14949/))
  2.2 %. Distortion bends image-plane angles until it is corrected.

### What the 50 mm lenses are still good for

| Work | 50 mm lens |
| --- | --- |
| Identify the cameras, install Spinnaker, set exposure and gain ([#13](https://github.com/WuZhuoran/kinematics-lab/issues/13), [#14](https://github.com/WuZhuoran/kinematics-lab/issues/14)) | Yes |
| Spinnaker source, settings profiles, hardware trigger ([#45](https://github.com/WuZhuoran/kinematics-lab/issues/45), [#46](https://github.com/WuZhuoran/kinematics-lab/issues/46), [#47](https://github.com/WuZhuoran/kinematics-lab/issues/47)) | Yes |
| Close-ups of a foot or knee, about 0.5 m high at 4 m | Yes, but not for whole-body pose |
| Full-body coverage, reference clips, camera comparison, kick blur sweep ([#15](https://github.com/WuZhuoran/kinematics-lab/issues/15), [#51](https://github.com/WuZhuoran/kinematics-lab/issues/51), [#52](https://github.com/WuZhuoran/kinematics-lab/issues/52), [#53](https://github.com/WuZhuoran/kinematics-lab/issues/53)) | No |
| Camera calibration ([#57](https://github.com/WuZhuoran/kinematics-lab/issues/57)) | No. A calibration is only valid for the lens and focus it was made with |

Connect both cameras to identify them. Phase 2 then uses one camera at a time;
running two at once is Phase 3 and its bandwidth has not been measured. For USB
cameras, use the Jetson's USB 3.2 Type-A ports and put one camera in each
stacked pair, because each pair
[shares 3 A](https://docs.nvidia.com/jetson/orin-nano-devkit/user-guide/latest/hardware_layout.html).

## Compatibility by release

Each release adds a row for the configuration it was verified on. Only list
configurations with an `evidence:hardware` issue.

| Release | JetPack | Python | Cameras and SDKs | Power mode | Evidence |
| --- | --- | --- | --- | --- | --- |
