"""Build, cache and run TensorRT engines on the Jetson (decision 0008).

Engines depend on the GPU and the TensorRT version, so they are built on the
device, never committed, and cached under `<weights_dir>/engines/trt-<version>/`.
A JSON build record next to each engine names the model and the SHA-256 of the
weights it was built from; an engine whose record doesn't match is rebuilt.

TensorRT 11 builds strongly typed networks, so ONNX models build at the
precision they were exported in. FP32 layers may use TF32.

`tensorrt` and `torch` are imported only when an engine is built or run.
"""

import json
import logging
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from kinematics_lab.pose.registry import ModelManifest

logger = logging.getLogger(__name__)

PRECISION = "tf32"


class EngineBuildError(Exception):
    """TensorRT could not parse a model or build an engine from it."""


@dataclass(frozen=True)
class EngineBuild:
    """What a cached engine was built from.

    Attributes:
        model: Manifest key of the source model.
        source_sha256: SHA-256 of the source weights.
        tensorrt: TensorRT version that built the engine.
        gpu: GPU name reported by CUDA.
        precision: Precision the engine was built for.
        built_utc: Build time, ISO 8601.
    """

    model: str
    source_sha256: str
    tensorrt: str
    gpu: str
    precision: str
    built_utc: str


def engine_path(weights_dir: Path, manifest: ModelManifest, tensorrt_version: str) -> Path:
    """Where the engine for `manifest` built with `tensorrt_version` is cached."""
    return weights_dir / "engines" / f"trt-{tensorrt_version}" / f"{manifest.key}.engine"


def cached_engine(weights_dir: Path, manifest: ModelManifest, tensorrt_version: str) -> Path | None:
    """Return the cached engine if it was built from these weights, else `None`."""
    path = engine_path(weights_dir, manifest, tensorrt_version)
    record_path = path.with_suffix(".json")
    if not (path.is_file() and record_path.is_file()):
        return None
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record.get("source_sha256") != manifest.sha256 or record.get("tensorrt") != tensorrt_version:
        logger.warning("%s: cached engine %s is stale and will be rebuilt", manifest.key, path)
        return None
    return path


def write_build_record(
    path: Path, manifest: ModelManifest, tensorrt_version: str, gpu: str
) -> EngineBuild:
    """Write the build record next to an engine at `path` and return it."""
    build = EngineBuild(
        model=manifest.key,
        source_sha256=manifest.sha256,
        tensorrt=tensorrt_version,
        gpu=gpu,
        precision=PRECISION,
        built_utc=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    path.with_suffix(".json").write_text(json.dumps(asdict(build), indent=2) + "\n", "utf-8")
    return build


def tensorrt_version() -> str:
    """Version of the TensorRT Python bindings in use."""
    import tensorrt as trt

    version: str = trt.__version__
    return version


def gpu_name() -> str:
    """Name of CUDA device 0."""
    import torch

    name: str = torch.cuda.get_device_name(0)
    return name


def ensure_engine(
    manifest: ModelManifest,
    weights_dir: Path,
    build: Callable[[Path], None],
) -> Path:
    """Return the cached engine for `manifest`, building it with `build(path)` if needed."""
    version = tensorrt_version()
    cached = cached_engine(weights_dir, manifest, version)
    if cached is not None:
        return cached
    path = engine_path(weights_dir, manifest, version)
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("%s: building TensorRT %s engine at %s", manifest.key, version, path)
    build(path)
    write_build_record(path, manifest, version, gpu_name())
    return path


def build_onnx_engine(onnx_path: Path, engine_path: Path) -> None:
    """Build a TensorRT engine from an ONNX model for batch size 1.

    Dynamic input dimensions are fixed to 1: the backends run one image or one
    person at a time.

    Raises:
        EngineBuildError: The model doesn't parse or the build fails.
    """
    import tensorrt as trt

    trt_logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(trt_logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, trt_logger)
    if not parser.parse_from_file(str(onnx_path)):
        errors = "; ".join(parser.get_error(i).desc() for i in range(parser.num_errors))
        raise EngineBuildError(f"{onnx_path}: TensorRT cannot parse the model: {errors}")
    config = builder.create_builder_config()
    profile = builder.create_optimization_profile()
    dynamic = False
    for i in range(network.num_inputs):
        tensor = network.get_input(i)
        if any(d < 0 for d in tensor.shape):
            shape = tuple(1 if d < 0 else d for d in tensor.shape)
            profile.set_shape(tensor.name, shape, shape, shape)
            dynamic = True
    if dynamic:
        config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise EngineBuildError(f"{onnx_path}: TensorRT could not build an engine; see its log")
    engine_path.write_bytes(bytes(plan))


class TensorRtEngine:
    """Runs a serialized engine on the GPU, with buffers allocated by PyTorch.

    Buffers of a known shape are allocated once, in pinned host memory and on the
    GPU, and reused. Outputs whose shape depends on the data, such as detections
    after NMS, are allocated when TensorRT reports their size.
    """

    def __init__(self, path: Path) -> None:
        import tensorrt as trt
        import torch

        self._torch = torch
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self._engine = runtime.deserialize_cuda_engine(path.read_bytes())
        if self._engine is None:
            raise EngineBuildError(f"{path}: TensorRT cannot load the engine")
        self._context = self._engine.create_execution_context()
        names = [self._engine.get_tensor_name(i) for i in range(self._engine.num_io_tensors)]
        self.input_names = [n for n in names if self._is_input(trt, n)]
        self.output_names = [n for n in names if not self._is_input(trt, n)]
        self._dtypes = {n: np.dtype(trt.nptype(self._engine.get_tensor_dtype(n))) for n in names}
        self._allocator = _output_allocator(trt, torch)
        self._stream = torch.cuda.Stream()
        self._buffers: dict[tuple[str, tuple[int, ...]], tuple[Any, Any]] = {}

    def _is_input(self, trt: Any, name: str) -> bool:
        return bool(self._engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT)

    def _buffer(self, name: str, shape: tuple[int, ...]) -> tuple[Any, Any]:
        """Pinned host tensor and GPU tensor for one input or output."""
        buffer = self._buffers.get((name, shape))
        if buffer is None:
            torch = self._torch
            dtype = _torch_dtype(torch, self._dtypes[name])
            buffer = (
                torch.empty(shape, dtype=dtype, pin_memory=True),
                torch.empty(shape, dtype=dtype, device="cuda"),
            )
            self._buffers[name, shape] = buffer
        return buffer

    def __call__(self, *inputs: np.ndarray) -> list[np.ndarray]:
        """Run the engine on host arrays, in input order; return outputs in output order."""
        fixed: dict[str, tuple[Any, Any]] = {}
        # Copies and execution share one stream, so they run in this order on the GPU.
        with self._torch.cuda.stream(self._stream):
            for name, array in zip(self.input_names, inputs, strict=True):
                host, device = self._buffer(name, array.shape)
                host.numpy()[...] = array
                device.copy_(host, non_blocking=True)
                self._context.set_input_shape(name, array.shape)
                self._context.set_tensor_address(name, device.data_ptr())
            for name in self.output_names:
                shape = tuple(self._context.get_tensor_shape(name))
                if any(d < 0 for d in shape):
                    self._context.set_output_allocator(name, self._allocator)
                else:
                    fixed[name] = self._buffer(name, shape)
                    self._context.set_tensor_address(name, fixed[name][1].data_ptr())
            if not self._context.execute_async_v3(self._stream.cuda_stream):
                raise RuntimeError("TensorRT execution failed")
            for host, device in fixed.values():
                host.copy_(device, non_blocking=True)
        self._stream.synchronize()
        results = []
        for name in self.output_names:
            if name in fixed:
                # The next call overwrites the pinned buffer.
                results.append(fixed[name][0].numpy().copy())
                continue
            shape = self._allocator.shapes[name]
            dtype = self._dtypes[name]
            count = math.prod(shape)
            raw = self._allocator.buffers[name][: count * dtype.itemsize].cpu().numpy()
            results.append(raw.view(dtype).reshape(shape))
        return results


def named_inference(
    engine: TensorRtEngine,
) -> Callable[[dict[str, np.ndarray]], dict[str, np.ndarray]]:
    """Adapt an engine to take its inputs and return its outputs by tensor name."""

    def inference(inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        outputs = engine(*(inputs[name] for name in engine.input_names))
        return dict(zip(engine.output_names, outputs, strict=True))

    return inference


def _torch_dtype(torch: Any, dtype: np.dtype) -> Any:
    return torch.from_numpy(np.empty(0, dtype=dtype)).dtype


def _output_allocator(trt: Any, torch: Any) -> Any:
    class OutputAllocator(trt.IOutputAllocator):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.buffers: dict[str, Any] = {}
            self.shapes: dict[str, tuple[int, ...]] = {}

        def reallocate_output_async(
            self, name: str, memory: int, size: int, alignment: int, stream: int
        ) -> int:
            buffer = self.buffers.get(name)
            if buffer is None or buffer.numel() < size:
                buffer = torch.empty(max(size, 1), dtype=torch.uint8, device="cuda")
                self.buffers[name] = buffer
            pointer: int = buffer.data_ptr()
            return pointer

        def reallocate_output(self, name: str, memory: int, size: int, alignment: int) -> int:
            return self.reallocate_output_async(name, memory, size, alignment, 0)

        def notify_shape(self, name: str, shape: Any) -> None:
            self.shapes[name] = tuple(shape)

    return OutputAllocator()


def rtmlib_inference(engine: TensorRtEngine) -> Callable[[np.ndarray], list[np.ndarray]]:
    """Adapt an engine to rtmlib's `inference(img)`: (H, W, C) image in, outputs out."""

    def inference(image: np.ndarray) -> list[np.ndarray]:
        return engine(image.transpose(2, 0, 1)[None])

    return inference
