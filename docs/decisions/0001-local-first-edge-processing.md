# 0001: Process data locally on the Jetson

- Status: Accepted
- Date: 2026-12-18

## Context

Recordings show students, including minors. Practice spaces may have
unreliable networks, and live feedback needs low latency.

## Decision

Capture, inference, storage and analysis run on a local NVIDIA Jetson Orin
Nano. The first prototype is a single modular Python application, without
cloud services, microservices or container orchestration.

## Consequences

- Participant data stays on local storage by default.
- Models must fit Jetson memory and compute limits; performance is measured
  on the Jetson, not a desktop GPU.
- Any cloud feature needs a new decision record and explicit consent for that
  use.
