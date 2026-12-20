---
name: jetson-validation
description: Validate Kinematics Lab behaviour on the Jetson Orin Nano and cameras, capture the exact environment and resource use, and report the results in an experiment issue. Use for hardware tests, benchmarks, soak runs and equipment checks.
---

# Validate on the Jetson

Results from a laptop, CI or replayed clips don't verify hardware. This
procedure produces `evidence:hardware` results. See the
[Jetson development guide](../../../docs/development/jetson.md) for power,
cooling and long-run expectations.

1. **Record the environment.**

   ```sh
   cat /etc/nv_tegra_release
   dpkg-query -W -f='${Package} ${Version}\n' nvidia-jetpack 'tensorrt*' 'libcudnn*' 2>/dev/null
   /usr/local/cuda/bin/nvcc --version | tail -n 1
   sudo nvpmodel -q
   sudo jetson_clocks --show
   uv run python --version
   python3 --version
   df -h
   git rev-parse HEAD
   ```

   Also record each camera's model, firmware, connection (USB 3, GigE or
   Wi-Fi), lens and distance, and the SDK version (Spinnaker, OpenMV).

2. **Log resource use for the whole run.**

   ```sh
   sudo tegrastats --interval 1000 --logfile tegrastats-<run>.log &
   # run the test or benchmark
   sudo tegrastats --stop
   ```

   Summarize the RAM used, the GPU load (`GR3D_FREQ`), the peak CPU, GPU and
   junction temperatures, and whether clocks dropped during the run.

3. **Run the tests or experiment.**
   - Hardware tests: `uv run pytest -m hardware -v`.
   - Soak runs of 10 minutes or more: `uv run pytest -m soak -v`, or the
     experiment's procedure.
   - Benchmarks: state the model manifest, input clip IDs, warm-up and number
     of frames.

4. **Report the results** on the experiment issue, using the
   [experiment template](../../ISSUE_TEMPLATE/experiment.md):
   - the environment from step 1 and the power mode
   - measurements with units and duration: frame rate, latency, dropped frames
     with their cause, memory growth and peak temperatures
   - pass or fail against the acceptance criteria, and what remains uncertain
   - the label `evidence:hardware`, or `evidence:replay` if no live camera was
     used

   Attach logs as text summaries. Never attach recordings or frames that show
   participants.

5. **Update the [hardware inventory](../../../docs/hardware.md)** with the
   verified versions and a link to the issue.
