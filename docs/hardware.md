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
| Edmund 50 mm lenses | Close-up and field-of-view tests | To record | Not verified | |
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

## Compatibility by release

Each release adds a row for the configuration it was verified on. Only list
configurations with an `evidence:hardware` issue.

| Release | JetPack | Python | Cameras and SDKs | Power mode | Evidence |
| --- | --- | --- | --- | --- | --- |
