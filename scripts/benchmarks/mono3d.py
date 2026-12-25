"""Monocular 3D pose models and 3D scoring for the benchmarks (#99).

Wraps the candidates of docs/specs/07-3d-pose-options.md so every method returns the
same 12 joints (``NAMES``) in camera axes (x right, y down, z forward), root-relative:

- 2D-to-3D lifters on our COCO-17 keypoints: FMPose3D (one frame) and MotionAGFormer-XS
  (27-frame window), both on the H36M-17 skeleton made by FMPose3D's own converter;
- image models on a person box: InstantHMR (kinematic-fit graph, run as a TensorRT
  engine) and RTMW3D-x (TensorRT engine through rtmlib).

The upstream code is checked out under ``$KINLAB_SRC`` (``/data/src`` in the container;
docs/specs/10-monocular-3d-benchmarks.md lists the commits) and the weights under
``$KINLAB_WEIGHTS/candidates``. None of this is project code: these are benchmark
wrappers, and ``kinematics_lab`` does not depend on them.
"""

import functools
import importlib.util
import os
import sys
import types
from pathlib import Path

import cv2
import numpy as np
from common import WEIGHTS, hip_flexion_3d, image_plane_angles, knee_flexion, procrustes

SRC = Path(os.environ.get("KINLAB_SRC", "/data/src"))
CANDIDATES = WEIGHTS / "candidates"

NAMES = (
    "left_hip",
    "left_knee",
    "left_ankle",
    "right_hip",
    "right_knee",
    "right_ankle",
    "left_shoulder",
    "left_elbow",
    "left_wrist",
    "right_shoulder",
    "right_elbow",
    "right_wrist",
)
COCO_IDX = [11, 13, 15, 12, 14, 16, 5, 7, 9, 6, 8, 10]  # also COCO-WholeBody and Halpe-26
H36M_IDX = [4, 5, 6, 1, 2, 3, 11, 12, 13, 14, 15, 16]
MHR_IDX = [9, 11, 13, 10, 12, 14, 5, 7, 62, 6, 8, 41]
H36M_LEFT, H36M_RIGHT = [4, 5, 6, 11, 12, 13], [1, 2, 3, 14, 15, 16]
# Typical adult segment lengths in metres between COCO keypoints, used only to place
# RTMW3D's root depth (its x and y are pixels, its z metres): thigh, shank, upper arm,
# forearm, shoulder width, hip width.
BONES = [(11, 13), (13, 15), (12, 14), (14, 16), (5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12)]
BONE_M = np.array([0.44, 0.42, 0.44, 0.42, 0.29, 0.26, 0.29, 0.26, 0.34, 0.22])


def _load_file_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def coco_to_h36m(xy: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(T, 17, 2) COCO pixels and (T, 17) scores to H36M-17, with FMPose3D's converter.

    MotionAGFormer's demo uses the same conversion (both derive from the MHFormer code).
    """
    pre = _preprocess()
    kp, sc, _ = pre.h36m_coco_format(xy[None].astype(np.float32), score[None].astype(np.float32))
    return kp[0], sc[0]


@functools.cache
def _preprocess() -> types.ModuleType:
    return _load_file_module("fmpose3d_preprocess", SRC / "FMPose3D/fmpose3d/lib/preprocess.py")


def _normalize(xy: np.ndarray, width: int, height: int) -> np.ndarray:
    return xy / width * 2 - np.array([1, height / width])


def _flip(x, left=H36M_LEFT, right=H36M_RIGHT):
    x = x.clone()
    x[..., 0] *= -1
    x[..., left + right, :] = x[..., right + left, :]
    return x


class FMPose3D:
    """FMPose3D human model: 3 Euler steps with flip averaging, as its `pose_3d` API."""

    name = "fmpose3d"

    def __init__(self) -> None:
        import torch

        root = SRC / "FMPose3D" / "fmpose3d"
        if "fmpose3d" not in sys.modules:  # skip the package __init__, which fetches HRNet
            package = types.ModuleType("fmpose3d")
            package.__path__ = [str(root)]
            sys.modules["fmpose3d"] = package
        from fmpose3d.common.config import FMPose3DConfig
        from fmpose3d.common.utils import euler_sample
        from fmpose3d.models import get_model

        self._torch, self._sample = torch, euler_sample
        config = FMPose3DConfig()
        self._model = get_model(config.model_type)(config)
        path = CANDIDATES / "pose3d-lifting/fmpose3d-humans/fmpose3d_humans.pth"
        self._model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self._model.cuda().eval()

    def lift(self, xy: np.ndarray, score: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        """(T, 17, 2) COCO pixels and (T, 17) scores; returns (T, 12, 3) in NAMES order."""
        torch = self._torch
        h36m, _ = coco_to_h36m(xy, score)
        c = torch.from_numpy(_normalize(h36m, *size).astype(np.float32))[:, None].cuda()
        torch.manual_seed(0)
        out = []
        with torch.no_grad():
            for i in range(0, len(c), 512):
                b = c[i : i + 512]
                y = torch.randn(*b.shape[:-1], 3, device="cuda")
                plain = self._sample(b, y, 3, self._model)
                y = torch.randn(*b.shape[:-1], 3, device="cuda")
                flipped = _flip(self._sample(_flip(b), y, 3, self._model))
                out.append(((plain + flipped) / 2)[:, 0].cpu().numpy())
        p = np.concatenate(out)
        return (p - p[:, :1])[:, H36M_IDX]


class MotionAGFormer:
    """MotionAGFormer-XS on a centred 27-frame window, flip averaged, as its demo."""

    name = "motionagformer-xs"

    def __init__(self) -> None:
        import torch

        sys.path.insert(0, str(SRC / "MotionAGFormer"))
        from model.MotionAGFormer import MotionAGFormer as Net

        self._torch = torch
        self._model = Net(
            n_layers=12, dim_in=3, dim_feat=64, dim_rep=512, dim_out=3, mlp_ratio=4,
            act_layer=torch.nn.GELU, attn_drop=0.0, drop=0.0, drop_path=0.0,
            use_layer_scale=True, layer_scale_init_value=1e-5, use_adaptive_fusion=True,
            num_heads=8, qkv_bias=False, qkv_scale=None, hierarchical=False, num_joints=17,
            use_temporal_similarity=True, temporal_connection_len=1, use_tcn=False,
            graph_only=False, neighbour_num=2, n_frames=27,
        )  # fmt: skip
        path = CANDIDATES / "pose3d-lifting/motionagformer-xs-h36m/motionagformer-xs-h36m.pth.tr"
        state = torch.load(path, map_location="cpu", weights_only=False)["model"]
        self._model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
        self._model.cuda().eval()

    def lift(self, xy: np.ndarray, score: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        """(T, 17, 2) COCO pixels and (T, 17) scores; returns (T, 12, 3) in NAMES order.

        Frame t uses frames t-13 to t+13 (edges repeated): an offline result, with 13
        frames of look-ahead.
        """
        torch = self._torch
        h36m, s36 = coco_to_h36m(xy, score)
        x = np.concatenate([_normalize(h36m, *size), s36[..., None]], -1).astype(np.float32)
        pad = np.concatenate([np.repeat(x[:1], 13, 0), x, np.repeat(x[-1:], 13, 0)])
        windows = np.stack([pad[i : i + 27] for i in range(len(x))])
        out = []
        with torch.no_grad():
            for i in range(0, len(windows), 64):
                b = torch.from_numpy(windows[i : i + 64]).cuda()
                y = (self._model(b) + _flip(self._model(_flip(b)))) / 2
                out.append(y[:, 13].cpu().numpy())
        p = np.concatenate(out)
        return (p - p[:, :1])[:, H36M_IDX]


def _engine(onnx: Path):
    """Build once and load a TensorRT engine for a candidate ONNX file (not registered)."""
    from kinematics_lab.pose.tensorrt import TensorRtEngine, build_onnx_engine, tensorrt_version

    path = WEIGHTS / "engines" / f"trt-{tensorrt_version()}" / "candidates" / f"{onnx.stem}.engine"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"building {path} (several minutes)", flush=True)
        build_onnx_engine(onnx, path)
    return TensorRtEngine(path)


class _SessionShim:
    """Lets InstantHMR call a TensorRT engine through ONNX Runtime's `run(names, feeds)`."""

    def __init__(self, engine) -> None:
        self._engine = engine

    def run(self, names, feeds):
        # TensorRtEngine takes inputs and returns outputs in the engine's tensor order.
        outputs = self._engine(*(feeds[n] for n in self._engine._inputs))
        by_name = dict(zip(self._engine._outputs, outputs, strict=True))
        return [by_name[n] for n in names]


class InstantHMR:
    """InstantHMR with its one-crop kinematic fit; MHR body graph on the CPU."""

    def __init__(self, variant: str = "medium-commercial") -> None:
        for stub in ("rerun", "rfdetr"):  # imported by the demo pipeline only
            sys.modules.setdefault(stub, types.ModuleType(stub))
        sys.path.insert(0, str(SRC / "InstantHMR"))
        from instanthmr.inference import InstantHMR as Model

        self.name = f"instanthmr-{variant}-fit1"
        onnx = CANDIDATES / f"mesh/instanthmr-{variant}-fit1-v1.1/instanthmr-{variant}-fit1.onnx"
        body = CANDIDATES / "mesh/instanthmr-mhr-body-v1.1/mhr-body.onnx"
        self._hmr = Model(onnx, body_path=body, device="cpu", max_batch=1)
        self._hmr.network = _SessionShim(_engine(onnx))

    def predict(self, image: np.ndarray, box: np.ndarray, focal: float) -> np.ndarray:
        """(12, 3) joints in metres, camera frame, for one person box (x1, y1, x2, y2)."""
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        p = self._hmr.predict(rgb, [np.asarray(box, np.float32)], focal=focal)[0]
        return p.joints_3d_cam[MHR_IDX]


class RTMW3D:
    """RTMW3D-x through rtmlib, back-projected to metres with the camera intrinsics.

    The model gives image keypoints in pixels and root-relative depth in metres. The
    root depth is chosen so the limb lengths best match typical adult lengths
    (``BONE_M``), which is an assumption of this benchmark, not of the model.
    """

    name = "rtmw3d-x"

    def __init__(self) -> None:
        from rtmlib import RTMPose3d

        from kinematics_lab.pose.tensorrt import rtmlib_inference

        onnx = CANDIDATES / "pose3d/rtmw3d-x-b0a0eab7/rtmw3d-x_384x288.onnx"
        self._tool = RTMPose3d(str(onnx), model_input_size=(288, 384), backend="onnxruntime")
        self._tool.inference = rtmlib_inference(_engine(onnx))

    def predict(self, image: np.ndarray, box: np.ndarray, K: np.ndarray) -> np.ndarray:
        """(12, 3) joints in metres, camera frame, for one person box (x1, y1, x2, y2)."""
        keypoints, _, _, keypoints_2d = self._tool(image, bboxes=[list(map(float, box))])
        uv, dz = keypoints_2d[0][:17], keypoints[0][:17, 2]
        rays = np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1]], -1)
        roots = np.linspace(1.0, 20.0, 381)[:, None]  # candidate root depths, metres
        Z = roots + dz[None]  # (R, 17)
        X = np.concatenate([rays[None] * Z[..., None], Z[..., None]], -1)  # (R, 17, 3)
        a, b = np.array(BONES).T
        lengths = np.linalg.norm(X[:, a] - X[:, b], axis=-1)
        best = np.argmin(((lengths - BONE_M) ** 2).sum(-1))
        return X[best][COCO_IDX]


# ----------------------------------------------------------------------------- scoring


def image_plane_flexion(points: dict[str, np.ndarray]) -> np.ndarray:
    """[[knee L, knee R], [hip L, hip R]] image-plane flexion from COCO points; NaN if invalid.

    Uses the package's ``compute_angles`` (angles-v0.1); hip flexion is taken unsigned.
    """
    angles = image_plane_angles(points)
    out = np.full((2, 2), np.nan)
    for i, joint in enumerate(("knee", "hip")):
        for j, side in enumerate("LR"):
            value = angles.get(f"{joint}_flexion_{side}")
            if value is not None:
                out[i, j] = abs(value)
    return out


def knees(joints: np.ndarray) -> np.ndarray:
    """(..., 2) left and right knee flexion of (..., 12, 3) joints in NAMES order."""
    return knee_flexion(joints[..., [0, 3], :], joints[..., [1, 4], :], joints[..., [2, 5], :])


def hips(joints: np.ndarray) -> np.ndarray:
    """(..., 2) left and right 3D hip flexion (trunk to thigh) in NAMES order."""
    shoulders, pelvis = joints[..., [6, 9], :], joints[..., [0, 3], :]
    return np.stack(
        [
            hip_flexion_3d(shoulders, pelvis, joints[..., h, :], joints[..., k, :])
            for h, k in ((0, 1), (3, 4))
        ],
        -1,
    )


def score(pred: np.ndarray, gt: np.ndarray, align: bool = True) -> dict[str, np.ndarray]:
    """Errors of (F, 12, 3) predictions against (F, 12, 3) ground truth over one group.

    Returns per-knee and per-hip absolute angle errors (degrees), raw and with each
    joint's mean offset over the group removed, and PA-MPJPE per frame (ground-truth
    units). With ``align`` (monocular methods, camera frame) the offsets are taken after
    a per-frame similarity alignment to the ground truth, which doesn't change angles;
    without it (triangulation, world frame) they are taken directly, as in mads.py.
    """
    ok = ~np.isnan(pred).any((-1, -2)) & ~np.isnan(gt).any((-1, -2))
    pred, gt = pred[ok], gt[ok]
    if not len(pred):
        return {}
    aligned = np.stack([procrustes(p, g) for p, g in zip(pred, gt, strict=True)])
    base = aligned if align else pred
    corrected = base - np.mean(base - gt, axis=0)
    return {
        "knee_deg": np.abs(knees(pred) - knees(gt)).ravel(),
        "knee_offset_removed_deg": np.abs(knees(corrected) - knees(gt)).ravel(),
        "hip_deg": np.abs(hips(pred) - hips(gt)).ravel(),
        "hip_offset_removed_deg": np.abs(hips(corrected) - hips(gt)).ravel(),
        "pa_mpjpe": np.linalg.norm(aligned - gt, axis=-1).mean(-1),
    }
