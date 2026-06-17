#!/usr/bin/env python3
import argparse
import os
import pickle
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    from dx_engine import InferenceEngine, InferenceOption
except ImportError as exc:
    raise SystemExit(
        "dx_engine is not importable. Run this with the DeepX runtime Python environment."
    ) from exc


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FACE_MODEL = PROJECT_ROOT / "models/face_detection/YOLOV5S_Face-1.dxnn"
DEFAULT_LANDMARK_MODEL = PROJECT_ROOT / "models/face_landmark_detection/3ddfa_v2_mobilnet0.5_120x120.dxnn"
DEFAULT_BFM_DIR = PROJECT_ROOT / "models/face_landmark_detection/Code"
DEFAULT_EMOTION_MODEL = (
    PROJECT_ROOT / "models/expression_recognition/facial_expression_recognition_mobilefacenet_2022july.dxnn"
)

FACE_ANCHORS_BY_STRIDE = {
    8: np.array([[4, 5], [8, 10], [13, 16]], dtype=np.float32),
    16: np.array([[23, 29], [43, 55], [73, 105]], dtype=np.float32),
    32: np.array([[146, 217], [231, 300], [335, 433]], dtype=np.float32),
}
FER_LABELS = ("angry", "disgust", "fearful", "happy", "neutral", "sad", "surprised")
ARC_FACE_TEMPLATE_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


@dataclass
class FaceDetection:
    bbox: Tuple[int, int, int, int]
    score: float
    landmarks5: Optional[np.ndarray]


@dataclass
class EmotionResult:
    label: str
    score: float
    happy: float
    probs: np.ndarray


@dataclass
class WarpState:
    frame_index: int = 0
    last_detect_frame: int = -1_000_000
    profile: str = "natural"
    variant: str = "balanced"
    strength: float = 0.0
    face: Optional[FaceDetection] = None
    landmarks: Optional[np.ndarray] = None
    last_before: Optional[EmotionResult] = None
    last_after: Optional[EmotionResult] = None
    last_search_frame: int = -1


@dataclass
class WarpResult:
    crop: np.ndarray
    emotion: EmotionResult
    strength: float
    profile: str
    variant: str
    searched: bool


@dataclass
class SearchUpdate:
    before: EmotionResult
    after: EmotionResult
    strength: float
    profile: str
    variant: str
    frame_index: int
    elapsed_ms: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DeepX happy-face live pipeline.")
    parser.add_argument(
        "--preset",
        choices=["smooth", "balanced", "quality", "manual"],
        default="smooth",
        help="Runtime preset. smooth favors stable FPS, quality favors higher happy-score search, manual keeps raw options.",
    )
    parser.add_argument("--camera", default="0", help="OpenCV camera index or device path, e.g. 0 or /dev/video0.")
    parser.add_argument("--image", type=Path, default=None, help="Run one image instead of camera input.")
    parser.add_argument("--output", type=Path, default=None, help="Save output image/video path.")
    parser.add_argument("--no-window", action="store_true", help="Do not open an OpenCV window.")
    parser.add_argument(
        "--force-window",
        action="store_true",
        help="Force cv2.imshow even on SSH/X11-forwarded displays.",
    )
    parser.add_argument("--show-debug", action="store_true", help="Draw bbox, landmarks, scores, and FPS.")
    parser.add_argument("--face-model", type=Path, default=DEFAULT_FACE_MODEL)
    parser.add_argument("--landmark-model", type=Path, default=DEFAULT_LANDMARK_MODEL)
    parser.add_argument("--bfm-dir", type=Path, default=DEFAULT_BFM_DIR)
    parser.add_argument("--emotion-model", type=Path, default=DEFAULT_EMOTION_MODEL)
    parser.add_argument("--face-threshold", type=float, default=0.25)
    parser.add_argument("--iou-threshold", type=float, default=0.4)
    parser.add_argument("--crop-margin", type=float, default=0.24)
    parser.add_argument(
        "--no-emotion-align",
        action="store_true",
        help="Score emotion on the raw face crop instead of the detector's 5-point aligned face.",
    )
    parser.add_argument("--width", type=int, default=640, help="Requested camera width.")
    parser.add_argument("--height", type=int, default=480, help="Requested camera height.")
    parser.add_argument("--fps", type=float, default=30.0, help="Requested camera FPS.")
    parser.add_argument("--strength", type=float, default=0.55, help="Maximum deformation strength, 0.0-1.0.")
    parser.add_argument(
        "--fixed-strength",
        type=float,
        default=None,
        help="Use this deformation strength directly instead of adapting from happy score.",
    )
    parser.add_argument("--target-happy", type=float, default=0.80, help="Happy score where deformation fades out.")
    parser.add_argument(
        "--candidate-scales",
        default="0.7,1.0,1.5",
        help="Comma-separated warp strength multipliers. Best happy-score candidate is selected.",
    )
    parser.add_argument(
        "--min-improvement",
        type=float,
        default=0.005,
        help="Keep the original crop unless a candidate improves happy by this amount.",
    )
    parser.add_argument(
        "--allow-score-drop",
        action="store_true",
        help="Allow visible deformation even when the emotion model score does not improve.",
    )
    parser.add_argument(
        "--warp-profile",
        choices=["auto", "natural", "strong", "extreme"],
        default="auto",
        help="Deformation profile. Auto evaluates all profiles and selects the highest happy score.",
    )
    parser.add_argument(
        "--expression-variant",
        choices=["auto", "balanced", "eye-smile", "cheek-smile", "broad-smile", "soft-broad-smile"],
        default="auto",
        help="Smile deformation variant. Auto evaluates several variants and selects the highest happy score.",
    )
    parser.add_argument(
        "--search-every",
        type=int,
        default=30,
        help="Run full happy-score candidate search every N frames; reuse the last best warp between searches.",
    )
    parser.add_argument(
        "--async-search",
        action="store_true",
        help="Run happy-score candidate search in a background thread in camera mode to reduce frame stalls.",
    )
    parser.add_argument(
        "--sync-search",
        action="store_true",
        help="Disable background happy search even when the selected preset enables it.",
    )
    parser.add_argument(
        "--profile-timing",
        action="store_true",
        help="Print slow-frame timing breakdowns for diagnosing periodic stalls.",
    )
    parser.add_argument(
        "--profile-threshold-ms",
        type=float,
        default=50.0,
        help="Only print frame timing when processing exceeds this many milliseconds.",
    )
    parser.add_argument(
        "--search-yield-ms",
        type=float,
        default=0.0,
        help="Sleep this many milliseconds between happy-search candidates to reduce CPU contention.",
    )
    parser.add_argument(
        "--detect-every",
        type=int,
        default=5,
        help="Run face detection every N frames; reuse the previous bbox between detections.",
    )
    parser.add_argument(
        "--no-face-detect-every",
        type=int,
        default=5,
        help="When no face is tracked, retry face detection every N frames instead of every frame.",
    )
    parser.add_argument(
        "--landmark-every",
        type=int,
        default=5,
        help="Run TDDFA landmark inference every N frames; reuse previous landmarks between updates.",
    )
    parser.add_argument("--npu-bound", type=int, default=0, help="DeepX bound option. 0 means NPU_ALL.")
    parser.add_argument("--devices", default="all", help="Device IDs: all, 0, 0,1, or count:2.")
    args = parser.parse_args()
    apply_preset(args, cli_flags(sys.argv[1:]))
    return args


PRESETS = {
    "smooth": {
        "async_search": True,
        "search_every": 120,
        "detect_every": 10,
        "landmark_every": 10,
        "no_face_detect_every": 10,
        "candidate_scales": "1.0",
        "warp_profile": "strong",
        "expression_variant": "soft-broad-smile",
        "search_yield_ms": 2.0,
    },
    "balanced": {
        "async_search": True,
        "search_every": 90,
        "detect_every": 10,
        "landmark_every": 10,
        "no_face_detect_every": 10,
        "candidate_scales": "0.7,1.0,1.5",
        "warp_profile": "auto",
        "expression_variant": "auto",
        "search_yield_ms": 1.0,
    },
    "quality": {
        "async_search": True,
        "search_every": 30,
        "detect_every": 5,
        "landmark_every": 5,
        "no_face_detect_every": 5,
        "candidate_scales": "0.7,1.0,1.5",
        "warp_profile": "auto",
        "expression_variant": "auto",
        "search_yield_ms": 0.0,
    },
}

PRESET_FLAGS = {
    "async_search": "--async-search",
    "search_every": "--search-every",
    "detect_every": "--detect-every",
    "landmark_every": "--landmark-every",
    "no_face_detect_every": "--no-face-detect-every",
    "candidate_scales": "--candidate-scales",
    "warp_profile": "--warp-profile",
    "expression_variant": "--expression-variant",
    "search_yield_ms": "--search-yield-ms",
}


def cli_flags(argv: Sequence[str]) -> set:
    return {arg.split("=", 1)[0] for arg in argv if arg.startswith("--")}


def apply_preset(args: argparse.Namespace, explicit_flags: set):
    preset = PRESETS.get(args.preset)
    if preset is not None:
        for name, value in preset.items():
            if PRESET_FLAGS.get(name) not in explicit_flags:
                setattr(args, name, value)
    if args.sync_search:
        args.async_search = False


def require_file(path: Path, description: str):
    if not path.exists():
        raise FileNotFoundError(f"{description} not found: {path}")


def resolve_bfm_dir(raw_dir: Path) -> Path:
    raw_dir = raw_dir.expanduser()
    required = ("bfm_noneck_v3.pkl", "param_mean_std_62d_120x120.pkl")
    candidates = [raw_dir]
    if raw_dir.name.lower() == "code":
        candidates.append(raw_dir.parent)
    else:
        candidates.append(raw_dir / "Code")

    for candidate in candidates:
        if all((candidate / name).exists() for name in required):
            return candidate

    expected = []
    for candidate in candidates:
        expected.extend(f"  - {candidate / name}" for name in required)
    raise FileNotFoundError(
        "TDDFA BFM decoder assets are missing. Download/copy these files next to the TDDFA model:\n"
        + "\n".join(expected)
    )


def parse_devices(raw: str) -> List[int]:
    value = raw.strip().lower()
    if value in ("", "all"):
        return []
    if value.startswith("count:"):
        return list(range(int(value.split(":", 1)[1])))
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def parse_float_list(raw: str) -> List[float]:
    values = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        values.append(float(part))
    return values or [1.0]


def make_inference_option(args: argparse.Namespace) -> InferenceOption:
    option = InferenceOption()
    option.use_ort = False
    option.bound_option = InferenceOption.BOUND_OPTION(args.npu_bound)
    option.devices = parse_devices(args.devices)
    return option


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -88.0, 88.0)
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32).reshape(-1)
    x = x - np.max(x)
    exp = np.exp(x)
    denom = float(np.sum(exp))
    return exp / denom if denom > 0.0 else np.zeros_like(exp)


def letterbox(
    image: np.ndarray,
    new_shape: Tuple[int, int],
    fill_color=(114, 114, 114),
    convert: Optional[int] = cv2.COLOR_BGR2RGB,
):
    src_h, src_w = image.shape[:2]
    new_h, new_w = new_shape
    ratio = min(new_h / src_h, new_w / src_w)
    resized_w = int(round(src_w * ratio))
    resized_h = int(round(src_h * ratio))
    pad_w = (new_w - resized_w) / 2.0
    pad_h = (new_h - resized_h) / 2.0

    if (src_w, src_h) != (resized_w, resized_h):
        image = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)

    top = int(round(pad_h - 0.1))
    bottom = int(round(pad_h + 0.1))
    left = int(round(pad_w - 0.1))
    right = int(round(pad_w + 0.1))
    out = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=fill_color)
    if convert is not None:
        out = cv2.cvtColor(out, convert)
    return out, (ratio, ratio), (pad_w, pad_h)


def nms_xyxy(dets: np.ndarray, iou_threshold: float) -> List[int]:
    if len(dets) == 0:
        return []
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        idx = int(order[0])
        keep.append(idx)
        xx1 = np.maximum(x1[idx], x1[order[1:]])
        yy1 = np.maximum(y1[idx], y1[order[1:]])
        xx2 = np.minimum(x2[idx], x2[order[1:]])
        yy2 = np.minimum(y2[idx], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[idx] + areas[order[1:]] - inter
        iou = inter / np.maximum(union, 1e-6)
        order = order[1:][iou <= iou_threshold]
    return keep


def yolo_face_decode(outputs: Sequence[np.ndarray], input_size: int = 640) -> np.ndarray:
    if len(outputs) == 1 and np.asarray(outputs[0]).shape[-1] == 16:
        return np.asarray(outputs[0], dtype=np.float32)

    batch = outputs[0].shape[0]
    processed = []
    for output in outputs:
        output = np.asarray(output)
        if output.ndim == 4 and output.shape[1] == 48:
            output = np.transpose(output, (0, 2, 3, 1))
        h, w = output.shape[1], output.shape[2]
        stride_value = int(round(float(input_size) / float(h)))
        anchors = FACE_ANCHORS_BY_STRIDE.get(stride_value)
        if anchors is None:
            continue
        stride = np.float32(stride_value)
        output = output.astype(np.float32).reshape(batch, h, w, anchors.shape[0], 16)

        output[..., 0:2] = sigmoid_np(output[..., 0:2])
        output[..., 2:4] = sigmoid_np(output[..., 2:4])
        output[..., 4] = sigmoid_np(output[..., 4])
        output[..., 15] = sigmoid_np(output[..., 15])

        grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        grid = np.stack((grid_x, grid_y), axis=-1)
        xy = ((output[..., 0:2] * 2.0) - 0.5 + grid[None, ..., None, :]) * stride
        wh = ((output[..., 2:4] * 2.0) ** 2) * anchors[None, None, None, :, :]
        landmarks = output[..., 5:15].reshape(batch, h, w, anchors.shape[0], 5, 2)
        landmarks = landmarks * anchors[None, None, None, :, None, :]
        landmarks = landmarks + grid[None, :, :, None, None, :] * stride
        boxes = np.concatenate(
            (xy, wh, output[..., 4:5], landmarks.reshape(batch, h, w, anchors.shape[0], 10), output[..., 15:16]),
            axis=-1,
        )
        processed.append(boxes.reshape(batch, -1, 16).astype(np.float32))

    if not processed:
        return np.empty((batch, 0, 16), dtype=np.float32)
    return np.concatenate(processed, axis=1).astype(np.float32)


def square_crop_with_bounds(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    margin: float,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    side = max(bw, bh) * (1.0 + margin * 2.0)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    nx1 = int(max(0, round(cx - side / 2.0)))
    ny1 = int(max(0, round(cy - side / 2.0)))
    nx2 = int(min(w, round(cx + side / 2.0)))
    ny2 = int(min(h, round(cy + side / 2.0)))
    return frame[ny1:ny2, nx1:nx2], (nx1, ny1, nx2, ny2)


class YoloV5FaceDetector:
    def __init__(self, model_path: Path, option: InferenceOption, threshold: float, iou_threshold: float):
        require_file(model_path, "Face detection DXNN")
        self.ie = InferenceEngine(model_path.as_posix(), option)
        self.threshold = threshold
        self.iou_threshold = iou_threshold
        self.input_size = int(np.sqrt(self.ie.get_input_size() / 3))

    def detect(self, frame: np.ndarray) -> List[FaceDetection]:
        model_input, ratio, pad = letterbox(
            frame,
            (self.input_size, self.input_size),
            fill_color=(114, 114, 114),
            convert=cv2.COLOR_BGR2RGB,
        )
        outputs = self.ie.run([model_input])
        decoded = yolo_face_decode(outputs, self.input_size)
        detections = []
        arr = np.squeeze(decoded)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

        for det in arr:
            if det.shape[0] < 16:
                continue
            score = float(det[4] * det[15])
            if score < self.threshold:
                continue
            cx, cy, bw, bh = det[:4]
            x1, y1 = cx - bw / 2.0, cy - bh / 2.0
            x2, y2 = cx + bw / 2.0, cy + bh / 2.0
            detections.append([x1, y1, x2, y2, score, *det[5:15]])

        if not detections:
            return []

        candidates = np.asarray(detections, dtype=np.float32)
        keep = nms_xyxy(candidates[:, :5], self.iou_threshold)
        frame_h, frame_w = frame.shape[:2]
        faces = []
        for det in candidates[keep]:
            x1, y1, x2, y2, score = det[:5]
            points = det[5:].reshape(5, 2)
            x1 = int(np.clip((x1 - pad[0]) / ratio[0], 0, frame_w - 1))
            y1 = int(np.clip((y1 - pad[1]) / ratio[1], 0, frame_h - 1))
            x2 = int(np.clip((x2 - pad[0]) / ratio[0], 0, frame_w - 1))
            y2 = int(np.clip((y2 - pad[1]) / ratio[1], 0, frame_h - 1))
            fixed_points = np.empty_like(points, dtype=np.float32)
            fixed_points[:, 0] = np.clip((points[:, 0] - pad[0]) / ratio[0], 0, frame_w - 1)
            fixed_points[:, 1] = np.clip((points[:, 1] - pad[1]) / ratio[1], 0, frame_h - 1)
            if x2 > x1 and y2 > y1:
                faces.append(FaceDetection((x1, y1, x2, y2), float(score), fixed_points))
        return faces


class EmotionClassifier:
    def __init__(self, model_path: Path, option: InferenceOption):
        require_file(model_path, "Expression recognition DXNN")
        self.ie = InferenceEngine(model_path.as_posix(), option)

    def classify(self, face_bgr: np.ndarray) -> EmotionResult:
        if face_bgr.size == 0:
            raise ValueError("empty face crop")
        resized = cv2.resize(face_bgr, (112, 112), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        arr = rgb.astype(np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        model_input = np.clip((arr + 1.0) * 127.5, 0, 255).astype(np.uint8)
        logits = np.asarray(self.ie.run([model_input])[0], dtype=np.float32).reshape(-1)[: len(FER_LABELS)]
        probs = softmax(logits)
        idx = int(np.argmax(probs))
        happy_idx = FER_LABELS.index("happy")
        return EmotionResult(FER_LABELS[idx], float(probs[idx]), float(probs[happy_idx]), probs)


class BFMDecoder:
    def __init__(self, bfm_dir: Path):
        bfm_dir = resolve_bfm_dir(bfm_dir)
        bfm_path = bfm_dir / "bfm_noneck_v3.pkl"
        param_path = bfm_dir / "param_mean_std_62d_120x120.pkl"

        with bfm_path.open("rb") as handle:
            bfm = pickle.load(handle, encoding="latin1")
        with param_path.open("rb") as handle:
            param_mean_std = pickle.load(handle, encoding="latin1")

        self.param_mean = param_mean_std["mean"]
        self.param_std = param_mean_std["std"]
        keypoints = bfm["keypoints"].astype(np.int64)
        self.u_base = bfm["u"][keypoints].reshape(-1, 1).astype(np.float32)
        self.w_shp_base = bfm["w_shp"][keypoints].astype(np.float32)[:, :40]
        self.w_exp_base = bfm["w_exp"][keypoints].astype(np.float32)[:, :10]

    def __call__(self, params: np.ndarray, size: int = 120) -> np.ndarray:
        params = params.flatten().astype(np.float64)
        params = params * self.param_std + self.param_mean
        matrix = params[:12].reshape(3, -1)
        rotation = matrix[:, :3]
        offset = matrix[:, -1:].reshape(3, 1)
        alpha_shp = params[12:52].reshape(-1, 1)
        alpha_exp = params[52:62].reshape(-1, 1)

        vertex = self.u_base + self.w_shp_base @ alpha_shp + self.w_exp_base @ alpha_exp
        vertex = vertex.reshape(3, -1, order="F")
        pts = rotation @ vertex + offset
        pts[0, :] -= 1
        pts[1, :] = size - pts[1, :]
        return pts[:2, :].T.astype(np.float32)


class TddfaLandmarker:
    def __init__(self, model_path: Path, bfm_dir: Path, option: InferenceOption):
        require_file(model_path, "TDDFA landmark DXNN")
        self.ie = InferenceEngine(model_path.as_posix(), option)
        self.decoder = BFMDecoder(bfm_dir)

    def landmarks_for_crop(self, crop_bgr: np.ndarray) -> np.ndarray:
        if crop_bgr.size == 0:
            raise ValueError("empty TDDFA crop")
        resized = cv2.resize(crop_bgr, (120, 120), interpolation=cv2.INTER_LINEAR)
        model_input = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        params = np.asarray(self.ie.run([model_input])[0], dtype=np.float32)
        landmarks = self.decoder(params, size=120)
        crop_h, crop_w = crop_bgr.shape[:2]
        landmarks[:, 0] = landmarks[:, 0] * (crop_w / 120.0)
        landmarks[:, 1] = landmarks[:, 1] * (crop_h / 120.0)
        return landmarks


def inside_rect(point: Tuple[float, float], width: int, height: int) -> bool:
    x, y = point
    return 0.0 <= x < width and 0.0 <= y < height


def add_boundary_points(points: List[Tuple[float, float]], width: int, height: int):
    max_x = float(width - 1)
    max_y = float(height - 1)
    points.extend(
        [
            (0.0, 0.0),
            (max_x * 0.5, 0.0),
            (max_x, 0.0),
            (0.0, max_y * 0.5),
            (max_x, max_y * 0.5),
            (0.0, max_y),
            (max_x * 0.5, max_y),
            (max_x, max_y),
        ]
    )


def triangulate(points: np.ndarray, width: int, height: int) -> List[Tuple[int, int, int]]:
    rect = (0, 0, width, height)
    subdiv = cv2.Subdiv2D(rect)
    for point in points:
        x = float(np.clip(point[0], 0, width - 1))
        y = float(np.clip(point[1], 0, height - 1))
        try:
            subdiv.insert((x, y))
        except cv2.error:
            continue

    triangles = []
    for tri in subdiv.getTriangleList():
        coords = [(tri[0], tri[1]), (tri[2], tri[3]), (tri[4], tri[5])]
        if not all(inside_rect(point, width, height) for point in coords):
            continue
        indices = []
        for point in coords:
            dists = np.sum((points - np.asarray(point, dtype=np.float32)) ** 2, axis=1)
            idx = int(np.argmin(dists))
            if dists[idx] > 4.0:
                break
            indices.append(idx)
        if len(indices) == 3 and len(set(indices)) == 3:
            triangles.append(tuple(indices))
    return triangles


def warp_triangle(src: np.ndarray, dst: np.ndarray, src_tri: np.ndarray, dst_tri: np.ndarray):
    r1 = cv2.boundingRect(src_tri.astype(np.float32))
    r2 = cv2.boundingRect(dst_tri.astype(np.float32))
    x1, y1, w1, h1 = r1
    x2, y2, w2, h2 = r2
    if w1 <= 0 or h1 <= 0 or w2 <= 0 or h2 <= 0:
        return

    src_offset = src_tri - np.array([x1, y1], dtype=np.float32)
    dst_offset = dst_tri - np.array([x2, y2], dtype=np.float32)
    src_patch = src[y1 : y1 + h1, x1 : x1 + w1]
    if src_patch.size == 0:
        return

    matrix = cv2.getAffineTransform(src_offset.astype(np.float32), dst_offset.astype(np.float32))
    warped = cv2.warpAffine(
        src_patch,
        matrix,
        (w2, h2),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    mask = np.zeros((h2, w2, 3), dtype=np.float32)
    cv2.fillConvexPoly(mask, np.int32(np.round(dst_offset)), (1.0, 1.0, 1.0), lineType=cv2.LINE_AA)
    roi = dst[y2 : y2 + h2, x2 : x2 + w2]
    if roi.shape[:2] != mask.shape[:2]:
        return
    dst[y2 : y2 + h2, x2 : x2 + w2] = roi * (1.0 - mask) + warped.astype(np.float32) * mask


def profile_gain(profile: str) -> float:
    if profile == "extreme":
        return 2.1
    if profile == "strong":
        return 1.35
    return 1.0


def candidate_profiles(profile: str) -> List[str]:
    if profile == "auto":
        return ["strong", "extreme"]
    return [profile]


def candidate_variants(variant: str) -> List[str]:
    if variant == "auto":
        return ["balanced", "cheek-smile", "soft-broad-smile"]
    return [variant]


def variant_weights(variant: str) -> dict:
    weights = {
        "mouth": 1.0,
        "mouth_width": 1.0,
        "mouth_open": 0.7,
        "cheek": 1.0,
        "eye": 1.0,
        "eye_corner": 1.0,
        "brow": 0.45,
        "naso": 0.65,
        "jaw": 0.25,
    }
    if variant == "eye-smile":
        weights.update(
            {
                "mouth": 0.75,
                "mouth_width": 0.75,
                "mouth_open": 0.35,
                "cheek": 1.25,
                "eye": 1.55,
                "eye_corner": 1.7,
                "brow": 0.85,
                "naso": 0.85,
                "jaw": 0.15,
            }
        )
    elif variant == "cheek-smile":
        weights.update(
            {
                "mouth": 0.85,
                "mouth_width": 0.9,
                "mouth_open": 0.45,
                "cheek": 1.65,
                "eye": 1.20,
                "eye_corner": 1.15,
                "brow": 0.55,
                "naso": 1.25,
                "jaw": 0.20,
            }
        )
    elif variant == "broad-smile":
        weights.update(
            {
                "mouth": 1.25,
                "mouth_width": 1.45,
                "mouth_open": 1.20,
                "cheek": 1.15,
                "eye": 0.85,
                "eye_corner": 0.85,
                "brow": 0.35,
                "naso": 0.75,
                "jaw": 0.45,
            }
        )
    elif variant == "soft-broad-smile":
        weights.update(
            {
                "mouth": 1.25,
                "mouth_width": 1.45,
                "mouth_open": 0.20,
                "cheek": 1.15,
                "eye": 0.85,
                "eye_corner": 0.85,
                "brow": 0.35,
                "naso": 0.75,
                "jaw": 0.10,
            }
        )
    return weights


def affine_mesh_warp(
    crop_bgr: np.ndarray,
    landmarks: np.ndarray,
    strength: float,
    profile: str = "natural",
    variant: str = "balanced",
) -> np.ndarray:
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 1e-4:
        return crop_bgr.copy()

    h, w = crop_bgr.shape[:2]
    source_points = [tuple(point) for point in landmarks.astype(np.float32)]

    left_eye = landmarks[36:42].mean(axis=0)
    right_eye = landmarks[42:48].mean(axis=0)
    left_mouth = landmarks[48]
    right_mouth = landmarks[54]
    mouth_center = (left_mouth + right_mouth) * 0.5
    interocular = max(float(np.linalg.norm(right_eye - left_eye)), 1.0)

    left_cheek = left_eye * 0.28 + left_mouth * 0.50 + mouth_center * 0.22
    right_cheek = right_eye * 0.28 + right_mouth * 0.50 + mouth_center * 0.22
    left_naso = landmarks[31] * 0.45 + left_mouth * 0.35 + mouth_center * 0.20
    right_naso = landmarks[35] * 0.45 + right_mouth * 0.35 + mouth_center * 0.20
    left_under_eye = left_eye * 0.68 + left_cheek * 0.32
    right_under_eye = right_eye * 0.68 + right_cheek * 0.32
    left_temple = landmarks[36] + np.array([-0.30 * interocular, -0.03 * interocular], dtype=np.float32)
    right_temple = landmarks[45] + np.array([0.30 * interocular, -0.03 * interocular], dtype=np.float32)
    source_points.extend(
        [
            tuple(left_cheek),
            tuple(right_cheek),
            tuple(left_naso),
            tuple(right_naso),
            tuple(left_under_eye),
            tuple(right_under_eye),
            tuple(left_temple),
            tuple(right_temple),
        ]
    )
    add_boundary_points(source_points, w, h)

    src = np.asarray(source_points, dtype=np.float32)
    src[:, 0] = np.clip(src[:, 0], 0, w - 1)
    src[:, 1] = np.clip(src[:, 1], 0, h - 1)
    dst = src.copy()

    scale = interocular
    gain = profile_gain(profile)
    weights = variant_weights(variant)
    corner_lift = 0.18 * scale * strength * gain * weights["mouth"]
    corner_out = 0.055 * scale * strength * gain * weights["mouth_width"]
    lip_soft_lift = 0.055 * scale * strength * gain * weights["mouth"]
    cheek_lift = 0.070 * scale * strength * gain * weights["cheek"]
    eye_squint = 0.040 * scale * strength * gain * weights["eye"]
    eye_corner_lift = 0.045 * scale * strength * gain * weights["eye_corner"]
    brow_lift = 0.032 * scale * strength * gain * weights["brow"]
    naso_lift = 0.040 * scale * strength * gain * weights["naso"]
    jaw_lift = 0.020 * scale * strength * gain * weights["jaw"]
    mouth_open = 0.030 * scale * strength * max(gain - 0.7, 0.0) * weights["mouth_open"]

    dst[48] += np.array([-corner_out, -corner_lift], dtype=np.float32)
    dst[54] += np.array([corner_out, -corner_lift], dtype=np.float32)
    for idx in (49, 50, 52, 53):
        side = -1.0 if idx in (49, 50) else 1.0
        dst[idx] += np.array([side * 0.015 * scale * strength, -lip_soft_lift], dtype=np.float32)
    for idx in (59, 60, 64, 55):
        side = -1.0 if idx in (59, 60) else 1.0
        dst[idx] += np.array([side * 0.010 * scale * strength, -0.035 * scale * strength], dtype=np.float32)
    if mouth_open > 0:
        for idx in (56, 57, 58):
            dst[idx, 1] += mouth_open
        for idx in (51, 62, 66):
            dst[idx, 1] -= 0.40 * mouth_open

    for idx in (40, 41, 46, 47):
        dst[idx, 1] -= eye_squint
    for idx in (37, 38, 43, 44):
        dst[idx, 1] += 0.25 * eye_squint
    dst[36, 1] -= 0.30 * eye_squint
    dst[45, 1] -= 0.30 * eye_squint
    dst[36] += np.array([-0.018 * scale * strength * gain, -eye_corner_lift], dtype=np.float32)
    dst[45] += np.array([0.018 * scale * strength * gain, -eye_corner_lift], dtype=np.float32)
    for idx in (17, 18, 25, 26):
        dst[idx, 1] -= brow_lift
    for idx in (19, 24):
        dst[idx, 1] -= 0.45 * brow_lift

    cheek_start = 68
    dst[cheek_start] += np.array([-0.035 * scale * strength, -cheek_lift], dtype=np.float32)
    dst[cheek_start + 1] += np.array([0.035 * scale * strength, -cheek_lift], dtype=np.float32)
    dst[cheek_start + 2] += np.array([-0.018 * scale * strength, -naso_lift], dtype=np.float32)
    dst[cheek_start + 3] += np.array([0.018 * scale * strength, -naso_lift], dtype=np.float32)
    dst[cheek_start + 4] += np.array([-0.020 * scale * strength, -0.75 * cheek_lift], dtype=np.float32)
    dst[cheek_start + 5] += np.array([0.020 * scale * strength, -0.75 * cheek_lift], dtype=np.float32)
    dst[cheek_start + 6] += np.array([-0.015 * scale * strength, -0.45 * eye_corner_lift], dtype=np.float32)
    dst[cheek_start + 7] += np.array([0.015 * scale * strength, -0.45 * eye_corner_lift], dtype=np.float32)
    for idx in (3, 4):
        dst[idx, 1] -= jaw_lift
    for idx in (12, 13):
        dst[idx, 1] -= jaw_lift

    dst[:, 0] = np.clip(dst[:, 0], 0, w - 1)
    dst[:, 1] = np.clip(dst[:, 1], 0, h - 1)

    triangles = triangulate(src, w, h)
    warped = crop_bgr.astype(np.float32).copy()
    for i, j, k in triangles:
        warp_triangle(crop_bgr, warped, src[[i, j, k]], dst[[i, j, k]])

    mask = face_mask(landmarks, w, h)
    blended = crop_bgr.astype(np.float32) * (1.0 - mask) + warped * mask
    return np.clip(blended, 0, 255).astype(np.uint8)


def face_mask(landmarks: np.ndarray, width: int, height: int) -> np.ndarray:
    points = landmarks.astype(np.float32).copy()
    eye_y = float(min(points[36:42, 1].mean(), points[42:48, 1].mean()))
    chin_y = float(points[8, 1])
    brow_y = float(min(points[17:22, 1].mean(), points[22:27, 1].mean()))
    forehead_y = max(0.0, brow_y - 0.30 * (chin_y - eye_y))
    forehead = np.array(
        [
            [points[17, 0], forehead_y],
            [points[19, 0], forehead_y],
            [points[24, 0], forehead_y],
            [points[26, 0], forehead_y],
        ],
        dtype=np.float32,
    )
    hull_points = np.vstack([points[:17], points[17:27], forehead])
    hull = cv2.convexHull(hull_points.astype(np.int32))
    mask = np.zeros((height, width), dtype=np.float32)
    cv2.fillConvexPoly(mask, hull, 1.0, lineType=cv2.LINE_AA)
    kernel = max(5, int(round(min(width, height) * 0.035)) | 1)
    mask = cv2.GaussianBlur(mask, (kernel, kernel), 0)
    return mask[..., None]


def paste_crop(frame: np.ndarray, crop: np.ndarray, bounds: Tuple[int, int, int, int]):
    x1, y1, x2, y2 = bounds
    if x2 <= x1 or y2 <= y1:
        return
    if crop.shape[1] != x2 - x1 or crop.shape[0] != y2 - y1:
        crop = cv2.resize(crop, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
    frame[y1:y2, x1:x2] = crop


def choose_primary_face(faces: Sequence[FaceDetection]) -> Optional[FaceDetection]:
    if not faces:
        return None
    return max(faces, key=lambda face: (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1]) * face.score)


def align_face_112(frame: np.ndarray, landmarks5: np.ndarray) -> np.ndarray:
    src = np.asarray(landmarks5, dtype=np.float32).reshape(5, 2)
    matrix, _ = cv2.estimateAffinePartial2D(src, ARC_FACE_TEMPLATE_112)
    if matrix is None:
        raise ValueError("failed to estimate face alignment transform")
    return cv2.warpAffine(frame, matrix, (112, 112), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def make_emotion_scorer(
    frame: np.ndarray,
    face: FaceDetection,
    bounds: Tuple[int, int, int, int],
    emotion: EmotionClassifier,
    use_alignment: bool,
) -> Callable[[np.ndarray], EmotionResult]:
    if not use_alignment or face.landmarks5 is None:
        return emotion.classify

    def score_crop(candidate_crop: np.ndarray) -> EmotionResult:
        candidate_frame = frame.copy()
        paste_crop(candidate_frame, candidate_crop, bounds)
        try:
            return emotion.classify(align_face_112(candidate_frame, face.landmarks5))
        except (cv2.error, ValueError):
            return emotion.classify(candidate_crop)

    return score_crop


def effective_strength(max_strength: float, target_happy: float, happy_score: float) -> float:
    max_strength = float(np.clip(max_strength, 0.0, 1.0))
    target_happy = max(float(target_happy), 1e-3)
    gap = np.clip((target_happy - float(happy_score)) / target_happy, 0.0, 1.0)
    return max_strength * gap


def select_happy_warp(
    crop: np.ndarray,
    landmarks: np.ndarray,
    baseline: EmotionResult,
    score_crop: Callable[[np.ndarray], EmotionResult],
    args: argparse.Namespace,
    state: WarpState,
    force_search: bool,
) -> WarpResult:
    if not force_search and state.strength <= 1e-4:
        return WarpResult(crop, baseline, 0.0, "none", "none", searched=False)

    if not force_search and state.strength > 1e-4:
        candidate = affine_mesh_warp(crop, landmarks, state.strength, state.profile, state.variant)
        result = score_crop(candidate)
        if result.happy >= baseline.happy:
            return WarpResult(candidate, result, state.strength, state.profile, state.variant, searched=False)
        return WarpResult(crop, baseline, 0.0, "none", "none", searched=False)

    if args.fixed_strength is None:
        base_strength = effective_strength(args.strength, args.target_happy, baseline.happy)
    else:
        base_strength = float(np.clip(args.fixed_strength, 0.0, 1.0))
    best_crop = crop
    best_emotion = baseline
    best_strength = 0.0
    best_profile = "none"
    best_variant = "none"

    for profile in candidate_profiles(args.warp_profile):
        for variant in candidate_variants(args.expression_variant):
            for scale in parse_float_list(args.candidate_scales):
                strength = float(np.clip(base_strength * scale, 0.0, 1.0))
                if strength <= 1e-4:
                    continue
                candidate = affine_mesh_warp(crop, landmarks, strength, profile, variant)
                result = score_crop(candidate)
                if result.happy > best_emotion.happy:
                    best_crop = candidate
                    best_emotion = result
                    best_strength = strength
                    best_profile = profile
                    best_variant = variant
                search_yield_ms = max(float(getattr(args, "search_yield_ms", 0.0)), 0.0)
                if search_yield_ms > 0.0:
                    time.sleep(search_yield_ms / 1000.0)

    if args.allow_score_drop and args.fixed_strength is not None:
        strength = float(np.clip(base_strength * max(parse_float_list(args.candidate_scales)), 0.0, 1.0))
        if strength > 1e-4:
            profile = candidate_profiles(args.warp_profile)[-1]
            variant = candidate_variants(args.expression_variant)[-1]
            candidate = affine_mesh_warp(crop, landmarks, strength, profile, variant)
            result = score_crop(candidate)
            state.profile = profile
            state.variant = variant
            state.strength = strength
            return WarpResult(candidate, result, strength, profile, variant, searched=True)

    if args.allow_score_drop and best_strength <= 1e-4:
        strength = float(np.clip(base_strength, 0.0, 1.0))
        if strength > 1e-4:
            profile = candidate_profiles(args.warp_profile)[-1]
            variant = candidate_variants(args.expression_variant)[-1]
            candidate = affine_mesh_warp(crop, landmarks, strength, profile, variant)
            result = score_crop(candidate)
            state.profile = profile
            state.variant = variant
            state.strength = strength
            return WarpResult(candidate, result, strength, profile, variant, searched=True)

    if not args.allow_score_drop and best_emotion.happy < baseline.happy + max(args.min_improvement, 0.0):
        state.strength = 0.0
        state.variant = "none"
        return WarpResult(crop, baseline, 0.0, "none", "none", searched=True)
    if args.show_debug and best_profile != "none":
        print(
            f"[debug] selected profile={best_profile} variant={best_variant} strength={best_strength:.2f} "
            f"happy={baseline.happy:.3f}->{best_emotion.happy:.3f}",
            file=sys.stderr,
        )
    state.profile = best_profile
    state.variant = best_variant
    state.strength = best_strength
    return WarpResult(best_crop, best_emotion, best_strength, best_profile, best_variant, searched=True)


def copy_face_detection(face: FaceDetection) -> FaceDetection:
    landmarks5 = None if face.landmarks5 is None else face.landmarks5.copy()
    return FaceDetection(tuple(face.bbox), face.score, landmarks5)


class AsyncSearchController:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.result: Optional[SearchUpdate] = None
        self.error: Optional[str] = None
        self.thread: Optional[threading.Thread] = None

    def start(
        self,
        frame: np.ndarray,
        face: FaceDetection,
        bounds: Tuple[int, int, int, int],
        crop: np.ndarray,
        landmarks: np.ndarray,
        emotion: EmotionClassifier,
        args: argparse.Namespace,
        frame_index: int,
    ) -> bool:
        with self.lock:
            if self.running:
                return False
            self.running = True
            self.error = None

        thread = threading.Thread(
            target=self._run,
            args=(
                frame.copy(),
                copy_face_detection(face),
                tuple(bounds),
                crop.copy(),
                landmarks.copy(),
                emotion,
                args,
                frame_index,
            ),
            daemon=True,
        )
        self.thread = thread
        thread.start()
        return True

    def _run(
        self,
        frame: np.ndarray,
        face: FaceDetection,
        bounds: Tuple[int, int, int, int],
        crop: np.ndarray,
        landmarks: np.ndarray,
        emotion: EmotionClassifier,
        args: argparse.Namespace,
        frame_index: int,
    ):
        update = None
        error = None
        started = time.perf_counter()
        try:
            score_crop = make_emotion_scorer(
                frame,
                face,
                bounds,
                emotion,
                use_alignment=not args.no_emotion_align,
            )
            baseline = score_crop(crop)
            temp_state = WarpState(frame_index=frame_index)
            warp = select_happy_warp(crop, landmarks, baseline, score_crop, args, temp_state, force_search=True)
            update = SearchUpdate(
                before=baseline,
                after=warp.emotion,
                strength=warp.strength,
                profile=warp.profile,
                variant=warp.variant,
                frame_index=frame_index,
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            with self.lock:
                self.running = False
                self.result = update
                self.error = error

    def consume(self) -> Tuple[Optional[SearchUpdate], bool, Optional[str]]:
        with self.lock:
            result = self.result
            error = self.error
            running = self.running
            self.result = None
            self.error = None
        return result, running, error

    def join(self, timeout: float = 2.0):
        thread = self.thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)


def add_timing(events: List[Tuple[str, float]], name: str, started: float):
    events.append((name, (time.perf_counter() - started) * 1000.0))


def print_frame_timing(
    args: argparse.Namespace,
    frame_index: int,
    total_ms: float,
    events: Sequence[Tuple[str, float]],
    status: str,
):
    if not args.profile_timing or total_ms < max(args.profile_threshold_ms, 0.0):
        return
    parts = " ".join(f"{name}={value:.1f}ms" for name, value in events)
    print(f"[profile] frame={frame_index} total={total_ms:.1f}ms {parts} status='{status}'", file=sys.stderr)


def draw_pane_label(frame: np.ndarray, pane_x: int, pane_width: int, title: str, emotion: Optional[EmotionResult]):
    happy = "--" if emotion is None else f"{emotion.happy:.2f}"
    text = f"{title} happy {happy}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.58
    thickness = 1
    (_, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)
    pad = 6
    x = pane_x + 10
    y = 10
    header_bottom = min(frame.shape[0] - 1, y + text_h + baseline + pad * 2)
    cv2.rectangle(frame, (pane_x, 0), (pane_x + pane_width - 1, header_bottom), (0, 0, 0), -1)
    cv2.putText(
        frame,
        text,
        (x + pad, y + pad + text_h),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def compose_compare_view(
    original: np.ndarray,
    transformed: np.ndarray,
    before: Optional[EmotionResult],
    after: Optional[EmotionResult],
) -> np.ndarray:
    if original.shape != transformed.shape:
        original = cv2.resize(original, (transformed.shape[1], transformed.shape[0]), interpolation=cv2.INTER_LINEAR)
    h, w = transformed.shape[:2]
    split_x = w
    output = np.empty((h, w * 2, transformed.shape[2]), dtype=transformed.dtype)
    output[:, :split_x] = original
    output[:, split_x:] = transformed
    cv2.line(output, (split_x, 0), (split_x, h - 1), (255, 255, 255), 2, cv2.LINE_AA)
    cv2.line(output, (split_x - 2, 0), (split_x - 2, h - 1), (0, 0, 0), 1, cv2.LINE_AA)
    cv2.line(output, (split_x + 2, 0), (split_x + 2, h - 1), (0, 0, 0), 1, cv2.LINE_AA)
    draw_pane_label(output, 0, split_x, "before", before)
    draw_pane_label(output, split_x, w, "after", after)
    return output


def process_frame(
    frame: np.ndarray,
    detector: YoloV5FaceDetector,
    landmarker: TddfaLandmarker,
    emotion: EmotionClassifier,
    args: argparse.Namespace,
    fps: float,
    state: WarpState,
    async_search: Optional[AsyncSearchController] = None,
) -> np.ndarray:
    frame_started = time.perf_counter()
    timing_events: List[Tuple[str, float]] = []
    output = frame.copy()
    if state.face is None:
        run_detect = state.frame_index - state.last_detect_frame >= max(args.no_face_detect_every, 1)
    else:
        run_detect = state.frame_index % max(args.detect_every, 1) == 0
    if run_detect:
        stage_started = time.perf_counter()
        faces = detector.detect(frame)
        add_timing(timing_events, "detect", stage_started)
        state.last_detect_frame = state.frame_index
        face = choose_primary_face(faces)
        state.face = face
        state.landmarks = None
    else:
        face = state.face

    status = "no face"
    before = None
    after = None
    landmarks = None
    bounds = None
    async_running = False
    async_error = None

    if async_search is not None:
        update, async_running, async_error = async_search.consume()
        if update is not None:
            timing_events.append(("async_done", update.elapsed_ms))
            state.profile = update.profile
            state.variant = update.variant
            state.strength = update.strength
            state.last_before = update.before
            state.last_after = update.after
            state.last_search_frame = update.frame_index

    if face is not None:
        crop, bounds = square_crop_with_bounds(frame, face.bbox, args.crop_margin)
        run_landmark = (
            state.landmarks is None
            or state.frame_index % max(args.landmark_every, 1) == 0
            or run_detect
        )
        if run_landmark:
            stage_started = time.perf_counter()
            landmarks = landmarker.landmarks_for_crop(crop)
            add_timing(timing_events, "landmark", stage_started)
            state.landmarks = landmarks
        else:
            landmarks = state.landmarks
        force_search = state.frame_index % max(args.search_every, 1) == 0

        if async_search is not None:
            started = False
            if force_search:
                stage_started = time.perf_counter()
                started = async_search.start(frame, face, bounds, crop, landmarks, emotion, args, state.frame_index)
                add_timing(timing_events, "async_start", stage_started)
                async_running = async_running or started

            before = state.last_before
            after = state.last_after
            strength = state.strength
            if strength > 1e-4:
                stage_started = time.perf_counter()
                warped_crop = affine_mesh_warp(crop, landmarks, strength, state.profile, state.variant)
                add_timing(timing_events, "reuse_warp", stage_started)
            else:
                warped_crop = crop
            if before is not None and after is not None:
                mode = "async-search" if async_running else "async-reuse"
                status = f"happy {before.happy:.2f}->{after.happy:.2f} {mode} {state.variant}:{strength:.2f}"
            else:
                status = "happy searching async"
        else:
            score_crop = make_emotion_scorer(
                frame,
                face,
                bounds,
                emotion,
                use_alignment=not args.no_emotion_align,
            )
            stage_started = time.perf_counter()
            before = score_crop(crop)
            add_timing(timing_events, "score", stage_started)
            stage_started = time.perf_counter()
            warp = select_happy_warp(crop, landmarks, before, score_crop, args, state, force_search)
            add_timing(timing_events, "select_warp", stage_started)
            warped_crop = warp.crop
            after = warp.emotion
            strength = warp.strength
            mode = "search" if warp.searched else "reuse"
            status = f"happy {before.happy:.2f}->{after.happy:.2f} {mode} {warp.variant}:{strength:.2f}"
        paste_crop(output, warped_crop, bounds)
    else:
        state.landmarks = None
        state.strength = 0.0
        state.last_before = None
        state.last_after = None

    if args.show_debug:
        if async_error is not None:
            print(f"[warn] async search failed: {async_error}", file=sys.stderr)
        stage_started = time.perf_counter()
        draw_debug(output, face, bounds, landmarks, before, after, status, fps)
        add_timing(timing_events, "draw", stage_started)
    stage_started = time.perf_counter()
    output = compose_compare_view(frame, output, before, after)
    add_timing(timing_events, "compare", stage_started)
    print_frame_timing(
        args,
        state.frame_index,
        (time.perf_counter() - frame_started) * 1000.0,
        timing_events,
        status,
    )
    state.frame_index += 1
    return output


def draw_debug(
    frame: np.ndarray,
    face: Optional[FaceDetection],
    bounds: Optional[Tuple[int, int, int, int]],
    landmarks: Optional[np.ndarray],
    before: Optional[EmotionResult],
    after: Optional[EmotionResult],
    status: str,
    fps: float,
):
    if face is not None:
        x1, y1, x2, y2 = face.bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 220, 80), 2)
        if face.landmarks5 is not None:
            for x, y in face.landmarks5:
                cv2.circle(frame, (int(x), int(y)), 2, (0, 200, 255), -1)

    if bounds is not None and landmarks is not None:
        bx1, by1, _, _ = bounds
        for x, y in landmarks:
            cv2.circle(frame, (int(round(bx1 + x)), int(round(by1 + y))), 1, (255, 180, 60), -1)

    lines = [status, f"fps {fps:.1f}"]
    if before is not None and after is not None:
        lines.append(f"before {before.label}:{before.score:.2f}")
        lines.append(f"after  {after.label}:{after.score:.2f}")
    y = 26
    for line in lines:
        cv2.putText(frame, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        y += 24


def open_video_writer(path: Optional[Path], frame: np.ndarray, fps: float):
    if path is None:
        return None
    suffix = path.suffix.lower()
    if suffix in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
        return None
    fourcc = cv2.VideoWriter_fourcc(*("mp4v" if suffix == ".mp4" else "XVID"))
    h, w = frame.shape[:2]
    return cv2.VideoWriter(path.as_posix(), fourcc, max(fps, 1.0), (w, h))


def should_show_window(args: argparse.Namespace) -> bool:
    if args.no_window:
        return False
    display = os.environ.get("DISPLAY", "")
    if not display:
        print("[warn] DISPLAY is not set; disabling OpenCV window. Use --output to save video.", file=sys.stderr)
        return False
    if not args.force_window and (display.startswith("127.0.0.1:") or display.startswith("localhost:")):
        print(
            f"[warn] DISPLAY={display} looks like SSH X11 forwarding; disabling OpenCV window to avoid Qt xcb abort. "
            "Use --force-window if X forwarding is configured, or run with --output.",
            file=sys.stderr,
        )
        return False
    return True


def parse_camera_source(raw: str):
    value = str(raw).strip()
    if value.isdigit():
        return int(value)
    return value


def open_capture(args: argparse.Namespace) -> cv2.VideoCapture:
    source = parse_camera_source(args.camera)
    cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(source)
    if cap.isOpened():
        if args.width > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(args.width))
        if args.height > 0:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(args.height))
        if args.fps > 0:
            cap.set(cv2.CAP_PROP_FPS, float(args.fps))
    return cap


def run_image(args: argparse.Namespace, detector, landmarker, emotion):
    image = cv2.imread(args.image.as_posix())
    if image is None:
        raise FileNotFoundError(f"failed to read image: {args.image}")
    output = process_frame(image, detector, landmarker, emotion, args, fps=0.0, state=WarpState())
    if args.output is not None:
        cv2.imwrite(args.output.as_posix(), output)
        print(f"[info] wrote {args.output}")
    if should_show_window(args):
        cv2.imshow("happy-face", output)
        cv2.waitKey(0)


def run_camera(args: argparse.Namespace, detector, landmarker, emotion):
    cap = open_capture(args)
    if not cap.isOpened():
        raise RuntimeError(
            f"failed to open camera {args.camera}. Check `ls -l /dev/video*` and try `--camera /dev/video0`."
        )

    ok, frame = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError(
            f"failed to read first camera frame from {args.camera}. "
            "Check `v4l2-ctl --list-devices` and camera permissions."
        )

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    print(
        "[info] camera "
        f"source={args.camera} size={int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
        f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} fps={source_fps:.1f}"
    )
    writer = None
    writer_fps = source_fps if source_fps > 0 else 20.0
    show_window = should_show_window(args)
    if not show_window and args.output is None:
        print("[warn] running without display or output file; press Ctrl+C to stop.", file=sys.stderr)
    prev = time.perf_counter()
    fps = 0.0
    state = WarpState()
    async_search = AsyncSearchController() if args.async_search else None
    if async_search is not None:
        print("[info] async happy search enabled")

    try:
        while True:
            loop_started = time.perf_counter()
            stage_started = time.perf_counter()
            ok, frame = cap.read()
            capture_ms = (time.perf_counter() - stage_started) * 1000.0
            if not ok:
                break
            now = time.perf_counter()
            dt = max(now - prev, 1e-6)
            prev = now
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0.0 else 1.0 / dt
            frame_index = state.frame_index
            stage_started = time.perf_counter()
            output = process_frame(
                frame,
                detector,
                landmarker,
                emotion,
                args,
                fps=fps,
                state=state,
                async_search=async_search,
            )
            process_ms = (time.perf_counter() - stage_started) * 1000.0
            write_ms = 0.0
            if args.output is not None and writer is None:
                writer = open_video_writer(args.output, output, writer_fps)
            if writer is not None:
                stage_started = time.perf_counter()
                writer.write(output)
                write_ms = (time.perf_counter() - stage_started) * 1000.0
            if show_window:
                cv2.imshow("happy-face", output)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            loop_ms = (time.perf_counter() - loop_started) * 1000.0
            if args.profile_timing and loop_ms >= max(args.profile_threshold_ms, 0.0):
                print(
                    f"[profile-loop] frame={frame_index} total={loop_ms:.1f}ms "
                    f"capture={capture_ms:.1f}ms process={process_ms:.1f}ms write={write_ms:.1f}ms",
                    file=sys.stderr,
                )
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show_window:
            cv2.destroyAllWindows()
        if async_search is not None:
            async_search.join()


def print_model_info(detector, landmarker, emotion):
    print(f"[info] face input={detector.ie.get_input_tensors_info()} output={detector.ie.get_output_tensors_info()}")
    print(f"[info] tddfa input={landmarker.ie.get_input_tensors_info()} output={landmarker.ie.get_output_tensors_info()}")
    print(f"[info] emotion input={emotion.ie.get_input_tensors_info()} output={emotion.ie.get_output_tensors_info()}")


def main():
    args = parse_args()
    if args.image is None and args.no_window and args.output is None:
        print("[warn] --no-window without --output will run camera processing without visible output.", file=sys.stderr)
    if args.preset != "manual":
        print(
            f"[info] preset={args.preset} async={args.async_search} "
            f"search_every={args.search_every} detect_every={args.detect_every} "
            f"landmark_every={args.landmark_every} candidates={args.candidate_scales} "
            f"profile={args.warp_profile} variant={args.expression_variant}"
        )

    option = make_inference_option(args)
    detector = YoloV5FaceDetector(args.face_model.expanduser(), option, args.face_threshold, args.iou_threshold)
    landmarker = TddfaLandmarker(args.landmark_model.expanduser(), args.bfm_dir.expanduser(), option)
    emotion = EmotionClassifier(args.emotion_model.expanduser(), option)
    print_model_info(detector, landmarker, emotion)

    if args.image is not None:
        run_image(args, detector, landmarker, emotion)
    else:
        run_camera(args, detector, landmarker, emotion)


if __name__ == "__main__":
    main()
