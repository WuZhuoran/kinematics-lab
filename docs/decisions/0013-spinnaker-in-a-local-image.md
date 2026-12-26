# 0013: Add Spinnaker in an image built only on the Jetson

- Status: Accepted
- Date: 2026-12-26
- Decided in: [#132](https://github.com/WuZhuoran/kinematics-lab/issues/132)

## Context

The FLIR cameras need Teledyne's Spinnaker SDK and its Python package PySpin.
`kinlab` runs in a container on the Jetson
([decision 0008](0008-jetpack-7-python-3-12-container.md)). The SDK's licence
forbids giving it to others, so it can't be in Git, on a package index or in a
published image. PySpin asks for NumPy 2 and the project image has NumPy 1.26.4,
but it captured a frame there on 2026-12-25
([#14](https://github.com/WuZhuoran/kinematics-lab/issues/14)).

These options were not chosen:

- **Install Spinnaker on the Jetson and mount it into the container.** It needs
  sudo on every Jetson and changes the system.
- **Use the open-source Aravis driver.** Its licence is free, but one camera
  stopped in 8 of 9 two-camera runs at a high data rate.

## Decision

An extra image, `kinlab:jetson-flir`, adds Spinnaker and PySpin to
`kinlab:jetson`. It is built on the Jetson from the files the user downloaded.
The build asks the user to accept the licence and turns usage data collection
off. The repository holds the Dockerfile and no FLIR files.

## Consequences

- The project image, CI and people without a FLIR camera are unaffected. The code
  imports PySpin only when a FLIR camera is opened.
- **Never push `kinlab:jetson-flir` to a registry.**
- The extra image has to be rebuilt after the project image changes.
- PySpin is installed without its NumPy requirement. Check image capture again when
  either version changes.
