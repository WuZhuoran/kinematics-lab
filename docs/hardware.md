# Hardware inventory

This inventory records the equipment Kinematics Lab is developed and tested
on. Only mark an item as verified with a linked experiment issue. Results
from replayed recordings do not verify hardware.

Status values: **Not verified**, **Verified** (link the issue) or
**Blocked** (link the issue describing the blocker).

## Equipment

| Item | Role | Exact model or version | Status | Evidence |
| --- | --- | --- | --- | --- |
| NVIDIA Jetson Orin Nano | AI inference and main application | To record | Not verified | |
| 500 GB SSD | Recordings, datasets and models | To record | Not verified | |
| Arduino Nicla Vision | First single-camera experiments | To record | Not verified | |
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
| JetPack | To record | | |
| CUDA | To record | | |
| TensorRT | To record | | |
| FLIR Spinnaker SDK | To record | | |
| OpenMV IDE and Nicla firmware | To record | | |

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
