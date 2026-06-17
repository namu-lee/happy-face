#!/usr/bin/env python3
import argparse
import sys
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
        "dx_engine is not importable. Run this on the DeepX runtime environment "
        "or activate the dx-runtime Python environment."
    ) from exc


DEFAULT_FACE_MODEL = Path.home() / "deepx_sdk/dx_app/assets/models/YOLOV5S_Face-1.dxnn"
DEFAULT_YUNET_MODEL = (
    Path(__file__).resolve().parent
    / "models/onnx/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
DEFAULT_YUNET_DXNN_MODEL = (
    Path(__file__).resolve().parent
    / "models/dxnn/face_detection_yunet/face_detection_yunet_2023mar.dxnn"
)
DEFAULT_EMOTION_MODEL = (
    Path(__file__).resolve().parent
    / "models/dxnn/expression/facial_expression_recognition_mobilefacenet_2022july.dxnn"
)
DEFAULT_PARSING_MODEL = (
    Path(__file__).resolve().parent
    / "models/dxnn/face_parsing/resnet18.dxnn"
)

FACE_ANCHORS_BY_STRIDE = {
    8: np.array([[4, 5], [8, 10], [13, 16]], dtype=np.float32),
    16: np.array([[23, 29], [43, 55], [73, 105]], dtype=np.float32),
    32: np.array([[146, 217], [231, 300], [335, 433]], dtype=np.float32),
}

YUNET_STRIDES = (8, 16, 32)
YUNET_OUTPUT_ORDER = (
    "cls_8",
    "cls_16",
    "cls_32",
    "obj_8",
    "obj_16",
    "obj_32",
    "bbox_8",
    "bbox_16",
    "bbox_32",
    "kps_8",
    "kps_16",
    "kps_32",
)

OPENCV_FER_LABELS = ["angry", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]
XENOVA_VIT_LABELS = ["sad", "disgust", "angry", "neutral", "fear", "surprise", "happy"]
FACE_PARSING_LABELS = (
    "background",
    "skin",
    "l_brow",
    "r_brow",
    "l_eye",
    "r_eye",
    "eye_g",
    "l_ear",
    "r_ear",
    "ear_r",
    "nose",
    "mouth",
    "u_lip",
    "l_lip",
    "neck",
    "neck_l",
    "cloth",
    "hair",
    "hat",
)
FACE_PARSING_COLORS = np.array(
    [
        [0, 0, 0],
        [72, 190, 255],
        [80, 140, 255],
        [80, 140, 255],
        [255, 160, 70],
        [255, 160, 70],
        [210, 210, 210],
        [80, 220, 160],
        [80, 220, 160],
        [210, 120, 255],
        [70, 220, 255],
        [90, 90, 255],
        [70, 70, 230],
        [70, 70, 230],
        [150, 210, 90],
        [180, 120, 220],
        [190, 190, 80],
        [60, 120, 220],
        [120, 120, 120],
    ],
    dtype=np.uint8,
)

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
    landmarks: Optional[np.ndarray]


@dataclass
class EmotionResult:
    label: str
    score: float
    probs: np.ndarray
    labels: Tuple[str, ...]


@dataclass(frozen=True)
class FaceDeformParams:
    mouth_corner_lift: float = 0.0
    mouth_corner_curve: float = 0.0
    cheek_lift: float = 0.0
    eye_outer_lift: float = 0.0
    eye_squint: float = 0.0


@dataclass
class AutotuneResult:
    crop_bgr: np.ndarray
    emotion: EmotionResult
    happy_score: float
    baseline_score: float
    params: FaceDeformParams
    plateau: bool
    saved_path: Optional[Path]
    original_saved_path: Optional[Path]


@dataclass
class AutotuneProgress:
    status: str
    step: int
    candidate_index: int
    original_crop_bgr: np.ndarray
    candidate_crop_bgr: np.ndarray
    best_crop_bgr: np.ndarray
    candidate_score: float
    best_score: float
    baseline_score: float
    params: FaceDeformParams
    best_params: FaceDeformParams
    saved_path: Optional[Path] = None
    original_saved_path: Optional[Path] = None


def parse_args():
    parser = argparse.ArgumentParser(description="DeepX camera face detection + emotion visualization demo.")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index. Default: 0")
    parser.add_argument("--image", type=Path, default=None, help="Optional image input for offline test.")
    parser.add_argument("--face-model", type=Path, default=DEFAULT_FACE_MODEL)
    parser.add_argument(
        "--face-kind",
        choices=["auto", "yolov5-face", "yolov11-face", "yunet", "yunet-dxnn"],
        default="auto",
    )
    parser.add_argument("--emotion-model", type=Path, default=DEFAULT_EMOTION_MODEL)
    parser.add_argument("--emotion-kind", choices=["opencv-fer", "xenova-vit"], default="opencv-fer")
    parser.add_argument("--emotion-layout", choices=["auto", "hwc", "nhwc", "nchw"], default="auto")
    parser.add_argument("--parsing-model", type=Path, default=DEFAULT_PARSING_MODEL)
    parser.add_argument("--no-parsing", action="store_true", help="Disable face parsing mask overlay.")
    parser.add_argument("--parsing-alpha", type=float, default=0.36, help="Face parsing overlay alpha.")
    parser.add_argument("--parsing-margin", type=float, default=0.35, help="Face parsing crop margin.")
    parser.add_argument("--debug-parsing", action="store_true", help="Print face parsing input/output statistics.")
    parser.add_argument(
        "--autotune-happy",
        action="store_true",
        help="Enable landmark/local-warp search for happy score.",
    )
    parser.add_argument("--autotune-iters", type=int, default=8, help="Maximum happy autotune search steps per face.")
    parser.add_argument("--autotune-patience", type=int, default=1, help="Plateau patience for happy autotune.")
    parser.add_argument("--autotune-min-delta", type=float, default=0.003, help="Minimum happy-score improvement.")
    parser.add_argument(
        "--autotune-min-steps",
        type=int,
        default=4,
        help="Minimum happy autotune steps before plateau can stop the search.",
    )
    parser.add_argument(
        "--autotune-low-score-threshold",
        type=float,
        default=0.02,
        help="Keep probing while best happy score is at or below this value.",
    )
    parser.add_argument("--autotune-save-dir", type=Path, default=Path("autotune_best"))
    parser.add_argument("--autotune-save-interval", type=float, default=5.0, help="Minimum seconds between saved PNGs.")
    parser.add_argument(
        "--autotune-visualize-delay",
        type=int,
        default=80,
        help="Delay in milliseconds between happy autotune visualization frames.",
    )
    parser.add_argument("--debug-autotune", action="store_true", help="Print happy autotune search progress.")
    parser.add_argument("--face-threshold", type=float, default=0.25)
    parser.add_argument(
        "--yunet-dxnn-score-mode",
        choices=["sqrt", "obj"],
        default="sqrt",
        help="YuNet DXNN score merge mode. Default: sqrt.",
    )
    parser.add_argument("--emotion-threshold", type=float, default=0.0)
    parser.add_argument("--iou-threshold", type=float, default=0.4)
    parser.add_argument("--crop-margin", type=float, default=0.18)
    parser.add_argument("--no-align", action="store_true", help="Use bbox crop instead of landmark alignment.")
    parser.add_argument("--use-ort", action="store_true", help="Enable DXRT ONNX Runtime CPU tasks.")
    parser.add_argument("--npu-bound", type=int, default=0, help="DeepX bound option. 0 means NPU_ALL.")
    parser.add_argument("--devices", default="all", help="Device IDs, e.g. all, 0, 0,1, count:2.")
    parser.add_argument("--no-window", action="store_true", help="Do not call cv2.imshow.")
    parser.add_argument("--output", type=Path, default=None, help="Output image path for --image mode.")
    parser.add_argument("--debug-face", action="store_true", help="Print face model output tensor shapes once.")
    parser.add_argument("--debug-emotion", action="store_true", help="Print emotion input/output statistics.")
    parser.add_argument(
        "--exclude-neutral",
        action="store_true",
        help="Ignore neutral when selecting and displaying emotion probabilities.",
    )
    return parser.parse_args()


def make_inference_option(args, force_ort: bool = False) -> InferenceOption:
    option = InferenceOption()
    option.use_ort = bool(args.use_ort or force_ort)
    option.bound_option = InferenceOption.BOUND_OPTION(args.npu_bound)
    option.devices = parse_devices(args.devices)
    return option


def parse_devices(raw: str) -> List[int]:
    value = raw.strip().lower()
    if value in ("", "all"):
        return []
    if value.startswith("count:"):
        count = int(value.split(":", 1)[1])
        return list(range(count))
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def sigmoid_np(x):
    x = np.clip(x, -88.0, 88.0)
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32).reshape(-1)
    x = x - np.max(x)
    exp = np.exp(x)
    denom = np.sum(exp)
    return exp / denom if denom > 0 else np.zeros_like(exp)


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
    pad_w = (new_w - resized_w) / 2
    pad_h = (new_h - resized_h) / 2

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
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter
        iou = inter / np.maximum(union, 1e-6)
        order = order[1:][iou <= iou_threshold]

    return keep


def face_yolo_postprocess(outputs: Sequence[np.ndarray], input_size: int = 640) -> np.ndarray:
    batch = outputs[0].shape[0]
    processed = []

    for output in outputs:
        if output.ndim == 4 and output.shape[1] == 48:
            output = np.transpose(output, (0, 2, 3, 1))
        h, w = output.shape[1], output.shape[2]
        stride_value = int(round(float(input_size) / float(h)))
        anchors = FACE_ANCHORS_BY_STRIDE.get(stride_value)
        if anchors is None:
            continue
        stride = np.float32(stride_value)
        num_anchors = anchors.shape[0]
        output = output.astype(np.float32).reshape(batch, h, w, num_anchors, 16)

        output[..., 0:2] = sigmoid_np(output[..., 0:2])
        output[..., 2:4] = sigmoid_np(output[..., 2:4])
        output[..., 4] = sigmoid_np(output[..., 4])
        output[..., 15] = sigmoid_np(output[..., 15])

        grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        grid = np.stack((grid_x, grid_y), axis=-1)

        xy = ((output[..., 0:2] * 2.0) - 0.5 + grid[None, ..., None, :]) * stride
        wh = ((output[..., 2:4] * 2.0) ** 2) * anchors[None, None, None, :, :]
        landmarks = output[..., 5:15].reshape(batch, h, w, num_anchors, 5, 2)
        landmarks = landmarks * anchors[None, None, None, :, None, :]
        landmarks = landmarks + grid[None, :, :, None, None, :] * stride

        boxes = np.concatenate(
            (xy, wh, output[..., 4:5], landmarks.reshape(batch, h, w, num_anchors, 10), output[..., 15:16]),
            axis=-1,
        )
        processed.append(boxes.reshape(batch, -1, 16).astype(np.float32))

    if not processed:
        return np.empty((batch, 0, 16), dtype=np.float32)
    return np.concatenate(processed, axis=1).astype(np.float32)


def dfl_decode(reg: np.ndarray, reg_max: int = 16) -> np.ndarray:
    reg = reg.reshape(4, reg_max, *reg.shape[-2:]).transpose(2, 3, 0, 1)
    reg = reg - np.max(reg, axis=-1, keepdims=True)
    prob = np.exp(reg)
    prob = prob / np.maximum(np.sum(prob, axis=-1, keepdims=True), 1e-9)
    bins = np.arange(reg_max, dtype=np.float32)
    return np.sum(prob * bins, axis=-1).reshape(-1, 4)


def as_nchw(output: np.ndarray) -> Optional[np.ndarray]:
    arr = np.asarray(output)
    if arr.ndim != 4:
        return None
    if arr.shape[1] in (1, 64):
        return arr.astype(np.float32)
    if arr.shape[-1] in (1, 64):
        return np.transpose(arr, (0, 3, 1, 2)).astype(np.float32)
    return None


def yolov11_head_postprocess(outputs: Sequence[np.ndarray], input_size: int, threshold: float) -> np.ndarray:
    by_size = {}
    for output in outputs:
        arr = as_nchw(output)
        if arr is None:
            continue
        _, channels, h, w = arr.shape
        key = (h, w)
        by_size.setdefault(key, {})
        if channels == 64:
            by_size[key]["reg"] = arr
        elif channels == 1:
            by_size[key]["cls"] = arr

    candidates = []
    for h, w in sorted(by_size.keys(), reverse=True):
        pair = by_size[h, w]
        if "reg" not in pair or "cls" not in pair:
            continue

        stride = float(input_size) / float(h)
        reg = pair["reg"][0]
        cls = sigmoid_np(pair["cls"][0, 0]).reshape(-1)
        keep = cls >= threshold
        if not np.any(keep):
            continue

        dist = dfl_decode(reg)[keep]
        grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32) + 0.5, np.arange(h, dtype=np.float32) + 0.5)
        points = np.stack((grid_x.reshape(-1), grid_y.reshape(-1)), axis=1)[keep]

        x1 = (points[:, 0] - dist[:, 0]) * stride
        y1 = (points[:, 1] - dist[:, 1]) * stride
        x2 = (points[:, 0] + dist[:, 2]) * stride
        y2 = (points[:, 1] + dist[:, 3]) * stride
        candidates.append(np.stack((x1, y1, x2, y2, cls[keep]), axis=1))

    if not candidates:
        return np.empty((0, 5), dtype=np.float32)
    return np.concatenate(candidates, axis=0).astype(np.float32)


def yolov11_output_postprocess(outputs: Sequence[np.ndarray], input_size: int, threshold: float) -> np.ndarray:
    if len(outputs) != 1:
        return yolov11_head_postprocess(outputs, input_size, threshold)

    pred = np.asarray(outputs[0], dtype=np.float32)
    pred = np.squeeze(pred)
    if pred.ndim != 2:
        return np.empty((0, 5), dtype=np.float32)
    if pred.size == 0:
        return np.empty((0, 5), dtype=np.float32)
    if pred.shape[0] >= 5 and pred.shape[0] < pred.shape[1]:
        pred = pred.T
    if pred.shape[1] < 5:
        return np.empty((0, 5), dtype=np.float32)

    scores_raw = pred[:, 4:] if pred.shape[1] > 5 else pred[:, 4:5]
    nms_like = pred.shape[1] == 6 and np.nanmax(pred[:, 5]) > 1.0 and np.nanmin(pred[:, 4]) >= 0.0
    if nms_like:
        scores = pred[:, 4]
    else:
        scores = np.max(scores_raw, axis=1)
        if np.nanmax(scores) > 1.0 or np.nanmin(scores) < 0.0:
            scores = sigmoid_np(scores)

    keep = scores >= threshold
    if not np.any(keep):
        return np.empty((0, 5), dtype=np.float32)

    boxes = pred[keep, :4]
    if np.nanmax(boxes) <= 2.0:
        boxes = boxes * float(input_size)
    scores = scores[keep]
    if nms_like:
        return np.concatenate((boxes, scores[:, None]), axis=1).astype(np.float32)

    cx, cy, bw, bh = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1 = cx - bw / 2.0
    y1 = cy - bh / 2.0
    x2 = cx + bw / 2.0
    y2 = cy + bh / 2.0
    return np.stack((x1, y1, x2, y2, scores), axis=1).astype(np.float32)


def tensor_info_name(info) -> str:
    if not isinstance(info, dict):
        return ""
    for key in ("name", "tensor_name", "node_name"):
        value = info.get(key)
        if value is not None:
            return str(value)
    return ""


def match_tensor_name(actual: str, expected: str) -> bool:
    actual = actual.lower()
    expected = expected.lower()
    return actual == expected or actual.endswith("/" + expected) or actual.endswith(":" + expected) or actual.endswith(expected)


def infer_yunet_output_meta(output: np.ndarray, input_hw: Tuple[int, int]) -> Tuple[Optional[int], Optional[int]]:
    arr = np.asarray(output)
    arr = np.squeeze(arr)
    channels = None
    cells = None

    if arr.ndim == 3:
        if arr.shape[0] in (1, 4, 10):
            channels = int(arr.shape[0])
            cells = int(arr.shape[1] * arr.shape[2])
        elif arr.shape[-1] in (1, 4, 10):
            channels = int(arr.shape[-1])
            cells = int(arr.shape[0] * arr.shape[1])
    elif arr.ndim == 2:
        if arr.shape[1] in (1, 4, 10):
            channels = int(arr.shape[1])
            cells = int(arr.shape[0])
        elif arr.shape[0] in (1, 4, 10):
            channels = int(arr.shape[0])
            cells = int(arr.shape[1])
        else:
            channels = 1
            cells = int(arr.shape[0] * arr.shape[1])
    elif arr.ndim == 1:
        cells = int(arr.shape[0])

    stride = None
    input_h, input_w = input_hw
    for candidate in YUNET_STRIDES:
        rows = int(np.ceil(float(input_h) / float(candidate)))
        cols = int(np.ceil(float(input_w) / float(candidate)))
        if cells == rows * cols:
            stride = candidate
            break

    return channels, stride


def order_yunet_outputs_by_shape(outputs: Sequence[np.ndarray], input_hw: Tuple[int, int]) -> dict:
    ordered = {}
    single_channel = {stride: [] for stride in YUNET_STRIDES}

    for idx, output in enumerate(outputs):
        channels, stride = infer_yunet_output_meta(output, input_hw)
        if stride is None:
            continue
        if channels == 4:
            ordered[f"bbox_{stride}"] = np.asarray(output)
        elif channels == 10:
            ordered[f"kps_{stride}"] = np.asarray(output)
        elif channels == 1:
            single_channel[stride].append(idx)

    for stride, idxs in single_channel.items():
        if len(idxs) >= 2:
            ordered[f"cls_{stride}"] = np.asarray(outputs[idxs[0]])
            ordered[f"obj_{stride}"] = np.asarray(outputs[idxs[1]])

    return ordered


def order_yunet_outputs(
    outputs: Sequence[np.ndarray],
    output_infos: Sequence[dict],
    input_hw: Optional[Tuple[int, int]] = None,
) -> dict:
    ordered = {}
    used = set()

    for expected in YUNET_OUTPUT_ORDER:
        for idx, info in enumerate(output_infos):
            if idx in used:
                continue
            if match_tensor_name(tensor_info_name(info), expected):
                ordered[expected] = np.asarray(outputs[idx])
                used.add(idx)
                break

    if len(ordered) == len(YUNET_OUTPUT_ORDER):
        return ordered

    if input_hw is not None:
        shape_ordered = order_yunet_outputs_by_shape(outputs, input_hw)
        if len(shape_ordered) == len(YUNET_OUTPUT_ORDER):
            return shape_ordered

    if len(outputs) >= len(YUNET_OUTPUT_ORDER):
        return {name: np.asarray(outputs[idx]) for idx, name in enumerate(YUNET_OUTPUT_ORDER)}

    return ordered


def flatten_yunet_output(output: np.ndarray, channels: int, cells: int) -> np.ndarray:
    arr = np.asarray(output, dtype=np.float32)
    arr = np.squeeze(arr)

    if channels == 1:
        return arr.reshape(-1, 1)[:cells]

    if arr.ndim == 3:
        if arr.shape[-1] == channels:
            pass
        elif arr.shape[0] == channels:
            arr = np.transpose(arr, (1, 2, 0))
        elif arr.shape[-1] > channels and arr.shape[0] != channels:
            arr = arr[..., :channels]
        elif arr.shape[0] > channels:
            arr = np.transpose(arr[:channels], (1, 2, 0))
        else:
            arr = arr.reshape(-1, channels)
    elif arr.ndim == 2:
        if arr.shape[1] >= channels:
            arr = arr[:, :channels]
        elif arr.shape[0] >= channels:
            arr = arr[:channels].T
        else:
            arr = arr.reshape(-1, channels)
    else:
        arr = arr.reshape(-1, channels)

    return arr.reshape(-1, channels)[:cells]


def yunet_probability_output(output: np.ndarray, cells: int) -> np.ndarray:
    values = flatten_yunet_output(output, 1, cells).reshape(-1)
    if values.size == 0:
        return values
    if np.nanmin(values) < 0.0 or np.nanmax(values) > 1.0:
        values = sigmoid_np(values)
    return np.clip(values, 0.0, 1.0)


def yunet_merge_score(cls: np.ndarray, obj: np.ndarray, mode: str) -> np.ndarray:
    if mode == "obj":
        return obj
    return np.sqrt(cls * obj)


def yunet_output_postprocess(
    outputs: Sequence[np.ndarray],
    output_infos: Sequence[dict],
    input_hw: Tuple[int, int],
    threshold: float,
    score_mode: str = "sqrt",
    top_k: int = 5000,
) -> np.ndarray:
    by_name = order_yunet_outputs(outputs, output_infos, input_hw)
    if len(by_name) != len(YUNET_OUTPUT_ORDER):
        return np.empty((0, 15), dtype=np.float32)

    input_h, input_w = input_hw
    candidates = []

    for stride in YUNET_STRIDES:
        rows = int(np.ceil(float(input_h) / float(stride)))
        cols = int(np.ceil(float(input_w) / float(stride)))
        cells = rows * cols

        cls = yunet_probability_output(by_name[f"cls_{stride}"], cells)
        obj = yunet_probability_output(by_name[f"obj_{stride}"], cells)
        bbox = flatten_yunet_output(by_name[f"bbox_{stride}"], 4, cells)
        kps = flatten_yunet_output(by_name[f"kps_{stride}"], 10, cells)

        count = min(cells, cls.size, obj.size, bbox.shape[0], kps.shape[0])
        if count <= 0:
            continue

        score = yunet_merge_score(cls[:count], obj[:count], score_mode)
        keep = score >= threshold
        if not np.any(keep):
            continue

        idxs = np.nonzero(keep)[0]
        r = (idxs // cols).astype(np.float32)
        c = (idxs % cols).astype(np.float32)
        stride_f = float(stride)

        kept_bbox = bbox[idxs]
        cx = (c + kept_bbox[:, 0]) * stride_f
        cy = (r + kept_bbox[:, 1]) * stride_f
        width = np.exp(kept_bbox[:, 2]) * stride_f
        height = np.exp(kept_bbox[:, 3]) * stride_f
        x1 = cx - width / 2.0
        y1 = cy - height / 2.0
        x2 = x1 + width
        y2 = y1 + height

        kept_kps = kps[idxs].reshape(-1, 5, 2)
        points = kept_kps.copy()
        points[:, :, 0] = (points[:, :, 0] + c[:, None]) * stride_f
        points[:, :, 1] = (points[:, :, 1] + r[:, None]) * stride_f

        candidates.append(
            np.concatenate(
                (
                    x1[:, None],
                    y1[:, None],
                    x2[:, None],
                    y2[:, None],
                    score[idxs, None],
                    points.reshape(-1, 10),
                ),
                axis=1,
            )
        )

    if not candidates:
        return np.empty((0, 15), dtype=np.float32)

    detections = np.concatenate(candidates, axis=0).astype(np.float32)
    order = np.argsort(detections[:, 4])[::-1]
    if top_k > 0:
        order = order[:top_k]
    return detections[order]


def resolve_image_input_layout(input_info: dict, fallback_size: int = 320) -> Tuple[Tuple[int, int], str]:
    shape = input_info.get("shape") if isinstance(input_info, dict) else None
    if isinstance(shape, (list, tuple)):
        dims = []
        for dim in shape:
            try:
                dims.append(int(dim))
            except (TypeError, ValueError):
                dims.append(None)

        if len(dims) == 4:
            if dims[1] == 3 and dims[2] and dims[3]:
                return (dims[2], dims[3]), "nchw"
            if dims[3] == 3 and dims[1] and dims[2]:
                return (dims[1], dims[2]), "hwc"
        if len(dims) == 3:
            if dims[0] == 3 and dims[1] and dims[2]:
                return (dims[1], dims[2]), "chw"
            if dims[2] == 3 and dims[0] and dims[1]:
                return (dims[0], dims[1]), "hwc"

    return (fallback_size, fallback_size), "hwc"


def print_output_debug(prefix: str, outputs: Sequence[np.ndarray], output_infos: Optional[Sequence[dict]] = None):
    parts = []
    for idx, output in enumerate(outputs):
        arr = np.asarray(output)
        name = ""
        if output_infos is not None and idx < len(output_infos):
            info_name = tensor_info_name(output_infos[idx])
            if info_name:
                name = f" name={info_name}"
        if arr.size:
            parts.append(
                f"{idx}:{name} shape={tuple(arr.shape)} dtype={arr.dtype} "
                f"min={float(np.nanmin(arr)):.4f} max={float(np.nanmax(arr)):.4f}"
            )
        else:
            parts.append(f"{idx}:{name} shape={tuple(arr.shape)} dtype={arr.dtype} empty")
    print(f"[debug] {prefix} outputs: " + " | ".join(parts), file=sys.stderr)


def dtype_name(dtype) -> str:
    if isinstance(dtype, str):
        return dtype.lower()
    try:
        return np.dtype(dtype).name.lower()
    except TypeError:
        return str(dtype).lower()


def dtype_is_float(dtype) -> bool:
    return "float" in dtype_name(dtype)


def dtype_is_uint8(dtype) -> bool:
    name = dtype_name(dtype)
    return name == "uint8" or "uint8" in name


def get_square_crop(frame: np.ndarray, bbox: Tuple[int, int, int, int], margin: float) -> np.ndarray:
    crop, _ = get_square_crop_with_bounds(frame, bbox, margin)
    return crop


def get_square_crop_with_bounds(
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


def emotion_crop_for_face(frame: np.ndarray, face: FaceDetection, align: bool, margin: float) -> np.ndarray:
    if align and face.landmarks is not None:
        return align_face_112(frame, face.landmarks)
    return get_square_crop(frame, face.bbox, margin)


def align_face_112(frame: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    src = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)
    matrix, _ = cv2.estimateAffinePartial2D(src, ARC_FACE_TEMPLATE_112)
    if matrix is None:
        raise ValueError("failed to estimate face alignment transform")
    return cv2.warpAffine(frame, matrix, (112, 112))


class YoloV5FaceDetector:
    def __init__(self, model_path: Path, option: InferenceOption, threshold: float, iou_threshold: float, debug: bool = False):
        if not model_path.exists():
            raise FileNotFoundError(f"Face model not found: {model_path}")
        self.ie = InferenceEngine(model_path.as_posix(), option)
        self.threshold = threshold
        self.iou_threshold = iou_threshold
        self.debug = debug
        self._printed_debug = False
        self.input_size = int(np.sqrt(self.ie.get_input_size() / 3))

    def detect(self, frame: np.ndarray) -> List[FaceDetection]:
        model_input, ratio, pad = letterbox(
            frame, (self.input_size, self.input_size), fill_color=(114, 114, 114), convert=cv2.COLOR_BGR2RGB
        )
        outputs = self.ie.run([model_input])
        if self.debug and not self._printed_debug:
            print_output_debug("yolov5-face", outputs)
            self._printed_debug = True

        if len(outputs) == 1 and outputs[0].shape[-1] == 16:
            decoded = outputs[0]
        else:
            decoded = face_yolo_postprocess(outputs, self.input_size)

        candidates = []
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
            landmarks = det[5:15].reshape(5, 2)
            candidates.append([x1, y1, x2, y2, score, *landmarks.reshape(-1)])

        if not candidates:
            return []

        candidates = np.asarray(candidates, dtype=np.float32)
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

            fixed_points = []
            for px, py in points:
                fixed_points.append(
                    [
                        float(np.clip((px - pad[0]) / ratio[0], 0, frame_w - 1)),
                        float(np.clip((py - pad[1]) / ratio[1], 0, frame_h - 1)),
                    ]
                )

            if x2 <= x1 or y2 <= y1:
                continue
            faces.append(FaceDetection((x1, y1, x2, y2), float(score), np.asarray(fixed_points, dtype=np.float32)))

        return faces


class YoloV11FaceDetector:
    def __init__(self, model_path: Path, option: InferenceOption, threshold: float, iou_threshold: float, debug: bool = False):
        if not model_path.exists():
            raise FileNotFoundError(f"Face model not found: {model_path}")
        self.ie = InferenceEngine(model_path.as_posix(), option)
        self.threshold = threshold
        self.iou_threshold = iou_threshold
        self.debug = debug
        self._printed_debug = False
        self.input_size = int(np.sqrt(self.ie.get_input_size() / 3))

    def detect(self, frame: np.ndarray) -> List[FaceDetection]:
        model_input, ratio, pad = letterbox(
            frame, (self.input_size, self.input_size), fill_color=(114, 114, 114), convert=cv2.COLOR_BGR2RGB
        )
        outputs = self.ie.run([model_input])
        if self.debug and not self._printed_debug:
            print_output_debug("yolov11-face", outputs)
            self._printed_debug = True

        candidates = yolov11_output_postprocess(outputs, self.input_size, self.threshold)
        if len(candidates) == 0:
            return []

        keep = nms_xyxy(candidates[:, :5], self.iou_threshold)
        frame_h, frame_w = frame.shape[:2]
        faces = []

        for det in candidates[keep]:
            x1, y1, x2, y2, score = det[:5]

            x1 = int(np.clip((x1 - pad[0]) / ratio[0], 0, frame_w - 1))
            y1 = int(np.clip((y1 - pad[1]) / ratio[1], 0, frame_h - 1))
            x2 = int(np.clip((x2 - pad[0]) / ratio[0], 0, frame_w - 1))
            y2 = int(np.clip((y2 - pad[1]) / ratio[1], 0, frame_h - 1))

            if x2 <= x1 or y2 <= y1:
                continue
            faces.append(FaceDetection((x1, y1, x2, y2), float(score), None))

        return faces


class YuNetFaceDetector:
    def __init__(self, model_path: Path, threshold: float, iou_threshold: float, debug: bool = False):
        if not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError(
                "cv2.FaceDetectorYN is not available. Install an OpenCV build with YuNet support."
            )
        if not model_path.exists():
            raise FileNotFoundError(
                f"YuNet model not found: {model_path}\n"
                "Download it first with:\n"
                "  python3 scripts/download_models.py --model yunet-face"
            )

        self.model_path = model_path
        self.threshold = threshold
        self.iou_threshold = iou_threshold
        self.debug = debug
        self._printed_debug = False
        self.detector = cv2.FaceDetectorYN.create(
            model_path.as_posix(),
            "",
            (320, 320),
            float(threshold),
            float(iou_threshold),
            5000,
        )

    def detect(self, frame: np.ndarray) -> List[FaceDetection]:
        frame_h, frame_w = frame.shape[:2]
        self.detector.setInputSize((frame_w, frame_h))
        _, detections = self.detector.detect(frame)

        if detections is None or len(detections) == 0:
            if self.debug and not self._printed_debug:
                print("[debug] yunet detections: none", file=sys.stderr)
                self._printed_debug = True
            return []

        if self.debug and not self._printed_debug:
            arr = np.asarray(detections)
            print(
                f"[debug] yunet detections: shape={arr.shape} "
                f"min={float(np.nanmin(arr)):.4f} max={float(np.nanmax(arr)):.4f}",
                file=sys.stderr,
            )
            self._printed_debug = True

        faces = []
        for det in detections:
            x, y, w, h = det[:4]
            score = float(det[-1])
            if score < self.threshold:
                continue

            x1 = int(np.clip(round(x), 0, frame_w - 1))
            y1 = int(np.clip(round(y), 0, frame_h - 1))
            x2 = int(np.clip(round(x + w), 0, frame_w - 1))
            y2 = int(np.clip(round(y + h), 0, frame_h - 1))
            if x2 <= x1 or y2 <= y1:
                continue

            landmarks = np.asarray(det[4:14], dtype=np.float32).reshape(5, 2)
            landmarks[:, 0] = np.clip(landmarks[:, 0], 0, frame_w - 1)
            landmarks[:, 1] = np.clip(landmarks[:, 1], 0, frame_h - 1)
            faces.append(FaceDetection((x1, y1, x2, y2), score, landmarks))

        return faces


class YuNetDXNNFaceDetector:
    def __init__(
        self,
        model_path: Path,
        option: InferenceOption,
        threshold: float,
        iou_threshold: float,
        score_mode: str = "sqrt",
        debug: bool = False,
    ):
        if not model_path.exists():
            raise FileNotFoundError(
                f"YuNet DXNN model not found: {model_path}\n"
                "Compile or copy it first, for example:\n"
                "  python3 scripts/download_models.py --model yunet-face\n"
                "  python3 scripts/compile_deepx_models.py --model yunet-face"
            )

        self.ie = InferenceEngine(model_path.as_posix(), option)
        self.threshold = threshold
        self.iou_threshold = iou_threshold
        self.score_mode = score_mode
        self.debug = debug
        self._printed_debug = False

        self.input_info = self.ie.get_input_tensors_info()[0]
        self.output_infos = self.ie.get_output_tensors_info()
        self.input_hw, self.layout = resolve_image_input_layout(self.input_info, fallback_size=320)
        self.dtype = self.input_info.get("dtype")
        print(
            f"[info] yunet dxnn input: dtype={self.dtype}, shape={self.input_info.get('shape')}, "
            f"layout={self.layout}, size={self.input_hw[1]}x{self.input_hw[0]}"
        )

    def detect(self, frame: np.ndarray) -> List[FaceDetection]:
        model_input, ratio, pad = letterbox(frame, self.input_hw, fill_color=(0, 0, 0), convert=None)
        model_input = self._format_input(model_input)
        outputs = self.ie.run([model_input])

        should_debug = self.debug and not self._printed_debug
        if should_debug:
            print_output_debug("yunet-dxnn", outputs, self.output_infos)

        candidates = yunet_output_postprocess(
            outputs,
            self.output_infos,
            self.input_hw,
            self.threshold,
            score_mode=self.score_mode,
        )
        if len(candidates) == 0:
            if should_debug:
                print(
                    f"[debug] yunet-dxnn postprocess: score_mode={self.score_mode} "
                    f"threshold={self.threshold:.3f} candidates=0",
                    file=sys.stderr,
                )
                self._printed_debug = True
            return []

        keep = nms_xyxy(candidates[:, :5], self.iou_threshold)
        if should_debug:
            scores = candidates[:, 4]
            print(
                f"[debug] yunet-dxnn postprocess: score_mode={self.score_mode} "
                f"threshold={self.threshold:.3f} candidates={len(candidates)} "
                f"nms={len(keep)} score_min={float(np.min(scores)):.4f} "
                f"score_max={float(np.max(scores)):.4f}",
                file=sys.stderr,
            )
            self._printed_debug = True

        frame_h, frame_w = frame.shape[:2]
        faces = []

        for det in candidates[keep]:
            x1, y1, x2, y2, score = det[:5]
            points = det[5:15].reshape(5, 2)

            x1 = int(np.clip((x1 - pad[0]) / ratio[0], 0, frame_w - 1))
            y1 = int(np.clip((y1 - pad[1]) / ratio[1], 0, frame_h - 1))
            x2 = int(np.clip((x2 - pad[0]) / ratio[0], 0, frame_w - 1))
            y2 = int(np.clip((y2 - pad[1]) / ratio[1], 0, frame_h - 1))

            fixed_points = []
            for px, py in points:
                fixed_points.append(
                    [
                        float(np.clip((px - pad[0]) / ratio[0], 0, frame_w - 1)),
                        float(np.clip((py - pad[1]) / ratio[1], 0, frame_h - 1)),
                    ]
                )

            if x2 <= x1 or y2 <= y1:
                continue
            faces.append(FaceDetection((x1, y1, x2, y2), float(score), np.asarray(fixed_points, dtype=np.float32)))

        return faces

    def _format_input(self, image_bgr: np.ndarray) -> np.ndarray:
        arr = image_bgr.astype(np.float32) if dtype_is_float(self.dtype) else image_bgr.astype(np.uint8)

        if self.layout == "hwc":
            return np.ascontiguousarray(arr)
        if self.layout == "chw":
            return np.ascontiguousarray(np.transpose(arr, (2, 0, 1)))
        if self.layout == "nchw":
            return np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[None, ...])

        raise ValueError(f"unsupported YuNet DXNN input layout: {self.layout}")


class FaceParser:
    def __init__(
        self,
        model_path: Path,
        option: InferenceOption,
        alpha: float,
        margin: float,
        debug: bool = False,
    ):
        if not model_path.exists():
            raise FileNotFoundError(
                f"Face parsing model not found: {model_path}\n"
                "Download and compile it first:\n"
                "  python3 scripts/download_models.py --model face-parsing\n"
                "  python3 scripts/compile_deepx_models.py --model face-parsing"
            )

        self.ie = InferenceEngine(model_path.as_posix(), option)
        self.alpha = float(np.clip(alpha, 0.0, 1.0))
        self.margin = margin
        self.debug = debug
        self._debug_count = 0

        input_info = self.ie.get_input_tensors_info()[0]
        self.dtype = input_info.get("dtype")
        self.input_shape = input_info.get("shape")
        self.input_hw, self.layout = resolve_image_input_layout(input_info, fallback_size=512)
        self.output_infos = self.ie.get_output_tensors_info()
        print(
            f"[info] face parsing model: dtype={self.dtype}, shape={self.input_shape}, "
            f"layout={self.layout}, size={self.input_hw[1]}x{self.input_hw[0]}, alpha={self.alpha:.2f}"
        )

    def parse(self, crop_bgr: np.ndarray) -> np.ndarray:
        model_input = self._preprocess(crop_bgr)
        outputs = self.ie.run([model_input])
        logits = self._as_logits(outputs[0])
        class_map = np.argmax(logits, axis=0).astype(np.uint8)

        if self.debug and self._debug_count < 3:
            unique = np.unique(class_map)
            labels = [FACE_PARSING_LABELS[idx] for idx in unique if idx < len(FACE_PARSING_LABELS)]
            print(
                "[debug] face-parsing "
                f"input shape={model_input.shape} dtype={model_input.dtype} "
                f"output shape={np.asarray(outputs[0]).shape} "
                f"logits min={float(np.nanmin(logits)):.4f} max={float(np.nanmax(logits)):.4f} "
                f"labels={labels}",
                file=sys.stderr,
            )
            self._debug_count += 1

        return class_map

    def _preprocess(self, crop_bgr: np.ndarray) -> np.ndarray:
        if crop_bgr.size == 0:
            raise ValueError("empty face parsing crop")

        input_h, input_w = self.input_hw
        resized = cv2.resize(crop_bgr, (input_w, input_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        if dtype_is_float(self.dtype):
            arr = rgb.astype(np.float32) / 255.0
            arr = (arr - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
                [0.229, 0.224, 0.225], dtype=np.float32
            )
        else:
            arr = rgb.astype(np.uint8)

        if self.layout == "hwc":
            return np.ascontiguousarray(arr)
        if self.layout == "chw":
            return np.ascontiguousarray(np.transpose(arr, (2, 0, 1)))
        if self.layout == "nchw":
            return np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[None, ...])

        raise ValueError(f"unsupported face parsing layout: {self.layout}")

    @staticmethod
    def _as_logits(output: np.ndarray) -> np.ndarray:
        arr = np.asarray(output, dtype=np.float32)
        arr = np.squeeze(arr)
        if arr.ndim != 3:
            raise ValueError(f"unsupported face parsing output shape: {np.asarray(output).shape}")

        if arr.shape[0] == len(FACE_PARSING_LABELS):
            return arr
        if arr.shape[-1] == len(FACE_PARSING_LABELS):
            return np.transpose(arr, (2, 0, 1))
        if arr.shape[0] < arr.shape[-1]:
            return arr
        return np.transpose(arr, (2, 0, 1))


class EmotionClassifier:
    def __init__(
        self,
        model_path: Path,
        option: InferenceOption,
        kind: str,
        layout: str,
        threshold: float,
        debug: bool = False,
        exclude_neutral: bool = False,
    ):
        if not model_path.exists():
            raise FileNotFoundError(
                f"Emotion model not found: {model_path}\n"
                "Download and compile it first, for example:\n"
                "  python3 scripts/download_models.py --model opencv-fer\n"
                "  python3 scripts/compile_deepx_models.py --model opencv-fer"
            )
        self.ie = InferenceEngine(model_path.as_posix(), option)
        self.kind = kind
        self.threshold = threshold
        self.debug = debug
        self.exclude_neutral = exclude_neutral
        self._debug_count = 0
        self.labels = XENOVA_VIT_LABELS if kind == "xenova-vit" else OPENCV_FER_LABELS
        self.size = (224, 224) if kind == "xenova-vit" else (112, 112)
        input_info = self.ie.get_input_tensors_info()[0]
        self.dtype = input_info["dtype"]
        self.input_shape = input_info.get("shape")
        self.layout = self._resolve_layout(layout)
        print(
            f"[info] emotion model: {kind}, dtype={self.dtype}, shape={self.input_shape}, "
            f"layout={self.layout}, exclude_neutral={self.exclude_neutral}"
        )

    def classify(self, face_bgr: np.ndarray) -> EmotionResult:
        model_input = self._preprocess(face_bgr)
        outputs = self.ie.run([model_input])
        logits = np.asarray(outputs[0]).reshape(-1)[: len(self.labels)]
        raw_probs = softmax(logits)
        probs = self._filter_probs(raw_probs)
        idx = int(np.argmax(probs))
        score = float(probs[idx])
        label = self.labels[idx] if score >= self.threshold else "uncertain"
        if self.debug and self._debug_count < 5:
            print(
                "[debug] emotion "
                f"input shape={model_input.shape} dtype={model_input.dtype} "
                f"min={float(np.min(model_input)):.4f} max={float(np.max(model_input)):.4f} "
                f"logits={np.array2string(logits, precision=3)} "
                f"raw_probs={np.array2string(raw_probs, precision=3)} "
                f"probs={np.array2string(probs, precision=3)}",
                file=sys.stderr,
            )
            self._debug_count += 1
        return EmotionResult(label=label, score=score, probs=probs, labels=tuple(self.labels))

    def _filter_probs(self, probs: np.ndarray) -> np.ndarray:
        if not self.exclude_neutral:
            return probs

        filtered = probs.copy()
        for idx, label in enumerate(self.labels):
            if label.lower() == "neutral":
                filtered[idx] = 0.0
                break

        total = float(np.sum(filtered))
        if total <= 0.0:
            return probs
        return filtered / total

    def _resolve_layout(self, requested: str) -> str:
        if requested != "auto":
            return requested

        shape = self.input_shape if isinstance(self.input_shape, (list, tuple)) else []
        if len(shape) == 4:
            if shape[-1] == 3:
                return "hwc"
            if shape[1] == 3:
                return "nchw"

        if self.kind == "xenova-vit":
            return "nchw"
        if dtype_is_uint8(self.dtype):
            return "hwc"
        return "nchw"

    def _preprocess(self, face_bgr: np.ndarray) -> np.ndarray:
        if face_bgr.size == 0:
            raise ValueError("empty face crop")

        resized = cv2.resize(face_bgr, self.size, interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        if dtype_is_float(self.dtype):
            arr = rgb.astype(np.float32) / 255.0
            arr = (arr - 0.5) / 0.5
        else:
            if self.kind in ("opencv-fer", "xenova-vit"):
                arr = rgb.astype(np.float32) / 255.0
                arr = (arr - 0.5) / 0.5
                arr = np.clip((arr + 1.0) * 127.5, 0, 255).astype(np.uint8)
            else:
                arr = rgb.astype(np.uint8)

        if self.layout == "hwc":
            return np.ascontiguousarray(arr)
        if self.layout == "nhwc":
            return np.ascontiguousarray(arr[None, ...])
        if self.layout == "nchw":
            return np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[None, ...])

        raise ValueError(f"unsupported emotion layout: {self.layout}")


def emotion_topk_lines(emotion: EmotionResult, k: int = 3) -> List[str]:
    count = min(k, len(emotion.probs), len(emotion.labels))
    if count <= 0:
        return []

    indices = np.argsort(emotion.probs)[::-1][:count]
    return [f"{rank + 1}. {emotion.labels[idx]} {emotion.probs[idx]:.2f}" for rank, idx in enumerate(indices)]


def happy_score_from_emotion(emotion: EmotionResult) -> float:
    for idx, label in enumerate(emotion.labels):
        if label.lower() == "happy":
            return float(emotion.probs[idx])
    return 0.0


def clamp_deform_params(params: FaceDeformParams) -> FaceDeformParams:
    return FaceDeformParams(
        mouth_corner_lift=float(np.clip(params.mouth_corner_lift, 0.0, 0.14)),
        mouth_corner_curve=float(np.clip(params.mouth_corner_curve, -0.10, 0.14)),
        cheek_lift=float(np.clip(params.cheek_lift, 0.0, 0.11)),
        eye_outer_lift=float(np.clip(params.eye_outer_lift, 0.0, 0.08)),
        eye_squint=float(np.clip(params.eye_squint, 0.0, 0.08)),
    )


def deform_params_key(params: FaceDeformParams) -> Tuple:
    return (
        round(params.mouth_corner_lift, 4),
        round(params.mouth_corner_curve, 4),
        round(params.cheek_lift, 4),
        round(params.eye_outer_lift, 4),
        round(params.eye_squint, 4),
    )


def deform_params_magnitude(params: FaceDeformParams) -> float:
    return (
        params.mouth_corner_lift / 0.14
        + abs(params.mouth_corner_curve) / 0.14
        + params.cheek_lift / 0.11
        + params.eye_outer_lift / 0.08
        + params.eye_squint / 0.08
    )


def deform_param_neighbors(params: FaceDeformParams) -> List[FaceDeformParams]:
    candidates = [
        FaceDeformParams(**{**params.__dict__, "mouth_corner_lift": params.mouth_corner_lift + 0.025}),
        FaceDeformParams(**{**params.__dict__, "mouth_corner_curve": params.mouth_corner_curve + 0.020}),
        FaceDeformParams(**{**params.__dict__, "mouth_corner_curve": params.mouth_corner_curve - 0.020}),
        FaceDeformParams(**{**params.__dict__, "cheek_lift": params.cheek_lift + 0.020}),
        FaceDeformParams(**{**params.__dict__, "eye_outer_lift": params.eye_outer_lift + 0.015}),
        FaceDeformParams(**{**params.__dict__, "eye_squint": params.eye_squint + 0.015}),
        FaceDeformParams(
            **{
                **params.__dict__,
                "mouth_corner_lift": params.mouth_corner_lift + 0.020,
                "mouth_corner_curve": params.mouth_corner_curve + 0.015,
            }
        ),
        FaceDeformParams(
            **{
                **params.__dict__,
                "mouth_corner_lift": params.mouth_corner_lift + 0.020,
                "cheek_lift": params.cheek_lift + 0.015,
            }
        ),
        FaceDeformParams(
            **{
                **params.__dict__,
                "eye_outer_lift": params.eye_outer_lift + 0.012,
                "eye_squint": params.eye_squint + 0.012,
            }
        ),
    ]
    unique = {}
    for candidate in candidates:
        clamped = clamp_deform_params(candidate)
        if deform_params_key(clamped) != deform_params_key(params):
            unique[deform_params_key(clamped)] = clamped
    return list(unique.values())


def resized_class_map(class_map: np.ndarray, width: int, height: int) -> np.ndarray:
    return cv2.resize(class_map, (width, height), interpolation=cv2.INTER_NEAREST)


def class_mask(class_map: np.ndarray, labels: Sequence[int]) -> np.ndarray:
    return np.isin(class_map, np.asarray(labels, dtype=np.uint8))


def mask_center(mask: np.ndarray) -> Optional[np.ndarray]:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return np.array([float(xs.mean()), float(ys.mean())], dtype=np.float32)


def mask_bounds(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def crop_landmarks(face: FaceDetection, bounds: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
    if face.landmarks is None:
        return None
    points = np.asarray(face.landmarks, dtype=np.float32).reshape(5, 2).copy()
    points[:, 0] -= float(bounds[0])
    points[:, 1] -= float(bounds[1])
    return points


def fallback_feature_points(class_map: np.ndarray, crop_w: int, crop_h: int) -> Optional[dict]:
    labels = resized_class_map(class_map, crop_w, crop_h)
    mouth_bounds = mask_bounds(class_mask(labels, [11, 12, 13]))
    left_eye_center = mask_center(class_mask(labels, [4]))
    right_eye_center = mask_center(class_mask(labels, [5]))
    if mouth_bounds is None or left_eye_center is None or right_eye_center is None:
        return None

    mx1, my1, mx2, my2 = mouth_bounds
    left_mouth = np.array([float(mx1), float((my1 + my2) * 0.5)], dtype=np.float32)
    right_mouth = np.array([float(mx2), float((my1 + my2) * 0.5)], dtype=np.float32)
    nose = np.array([float((mx1 + mx2) * 0.5), float(my1 - max(8, (my2 - my1)))], dtype=np.float32)
    return {
        "left_eye": left_eye_center,
        "right_eye": right_eye_center,
        "nose": nose,
        "left_mouth": left_mouth,
        "right_mouth": right_mouth,
    }


def feature_points_for_deform(
    crop_bgr: np.ndarray,
    class_map: np.ndarray,
    face: FaceDetection,
    bounds: Tuple[int, int, int, int],
) -> Optional[dict]:
    crop_h, crop_w = crop_bgr.shape[:2]
    points = crop_landmarks(face, bounds)
    if points is not None:
        return {
            "left_eye": points[0],
            "right_eye": points[1],
            "nose": points[2],
            "left_mouth": points[3],
            "right_mouth": points[4],
        }
    return fallback_feature_points(class_map, crop_w, crop_h)


def face_deform_scale(features: dict, crop_bgr: np.ndarray) -> float:
    eye_dist = float(np.linalg.norm(features["right_eye"] - features["left_eye"]))
    mouth_dist = float(np.linalg.norm(features["right_mouth"] - features["left_mouth"]))
    crop_h, crop_w = crop_bgr.shape[:2]
    return max(eye_dist * 2.4, mouth_dist * 2.0, min(crop_w, crop_h) * 0.45, 1.0)


def apply_local_translations(
    image: np.ndarray,
    controls: Sequence[Tuple[float, float, float, float, float]],
    protected_points: Optional[Sequence[Tuple[float, float, float]]] = None,
    mouth_curve: Optional[Tuple[np.ndarray, np.ndarray, float, float]] = None,
) -> np.ndarray:
    if image.size == 0 or (not controls and mouth_curve is None):
        return image

    h, w = image.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    disp_x = np.zeros((h, w), dtype=np.float32)
    disp_y = np.zeros((h, w), dtype=np.float32)

    for cx, cy, dx, dy, radius in controls:
        radius = max(1.0, float(radius))
        dist2 = (grid_x - float(cx)) ** 2 + (grid_y - float(cy)) ** 2
        weight = np.exp(-dist2 / (2.0 * radius * radius)).astype(np.float32)
        disp_x += float(dx) * weight
        disp_y += float(dy) * weight

    if mouth_curve is not None:
        left_mouth, right_mouth, corner_dy, radius = mouth_curve
        left = np.asarray(left_mouth, dtype=np.float32)
        right = np.asarray(right_mouth, dtype=np.float32)
        center = (left + right) * 0.5
        axis = right - left
        length = float(np.linalg.norm(axis))
        if length > 1.0 and abs(corner_dy) > 1e-6:
            unit = axis / length
            rel_x = grid_x - float(center[0])
            rel_y = grid_y - float(center[1])
            t = (rel_x * float(unit[0]) + rel_y * float(unit[1])) / max(length * 0.5, 1.0)
            t_clipped = np.clip(t, -1.0, 1.0)
            outside = np.maximum(np.abs(t) - 1.0, 0.0)
            x_window = np.exp(-(outside**2) / (2.0 * 0.28 * 0.28)).astype(np.float32)
            dist_to_mouth_line = np.abs(rel_x * float(-unit[1]) + rel_y * float(unit[0]))
            band = np.exp(-(dist_to_mouth_line**2) / (2.0 * max(float(radius), 1.0) ** 2)).astype(np.float32)
            # A single even quadratic curve: center remains fixed, both corners move coherently.
            disp_y += float(corner_dy) * (t_clipped**2) * x_window * band

    if protected_points:
        protection = np.ones((h, w), dtype=np.float32)
        for px, py, radius in protected_points:
            radius = max(1.0, float(radius))
            dist2 = (grid_x - float(px)) ** 2 + (grid_y - float(py)) ** 2
            protection *= 1.0 - np.exp(-dist2 / (2.0 * radius * radius)).astype(np.float32)
        protection = np.clip(protection, 0.0, 1.0)
        disp_x *= protection
        disp_y *= protection

    map_x = np.clip(grid_x - disp_x, 0, w - 1).astype(np.float32)
    map_y = np.clip(grid_y - disp_y, 0, h - 1).astype(np.float32)
    return cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)


def apply_face_deformation(
    crop_bgr: np.ndarray,
    class_map: np.ndarray,
    face: FaceDetection,
    bounds: Tuple[int, int, int, int],
    params: FaceDeformParams,
) -> np.ndarray:
    if crop_bgr.size == 0:
        return crop_bgr

    params = clamp_deform_params(params)
    if deform_params_key(params) == deform_params_key(FaceDeformParams()):
        return crop_bgr.copy()

    features = feature_points_for_deform(crop_bgr, class_map, face, bounds)
    if features is None:
        return crop_bgr.copy()

    left_eye = features["left_eye"]
    right_eye = features["right_eye"]
    nose = features["nose"]
    left_mouth = features["left_mouth"]
    right_mouth = features["right_mouth"]
    face_center_x = float((left_eye[0] + right_eye[0] + nose[0]) / 3.0)
    scale = face_deform_scale(features, crop_bgr)
    eye_dist = max(1.0, float(np.linalg.norm(right_eye - left_eye)))
    mouth_center = ((left_mouth + right_mouth) * 0.5).astype(np.float32)

    mouth_lift_px = params.mouth_corner_lift * scale
    mouth_curve_px = params.mouth_corner_curve * scale
    cheek_lift_px = params.cheek_lift * scale
    eye_outer_lift_px = params.eye_outer_lift * scale
    eye_squint_px = params.eye_squint * scale

    controls = []
    mouth_corner_dy = -(mouth_lift_px + mouth_curve_px)
    mouth_curve_field = None
    if abs(mouth_corner_dy) > 0:
        mouth_curve_field = (left_mouth, right_mouth, mouth_corner_dy, 0.11 * scale)

    if cheek_lift_px > 0:
        left_cheek = (left_eye * 0.42 + left_mouth * 0.58).astype(np.float32)
        right_cheek = (right_eye * 0.42 + right_mouth * 0.58).astype(np.float32)
        controls.append((left_cheek[0], left_cheek[1], -0.18 * cheek_lift_px, -cheek_lift_px, 0.22 * scale))
        controls.append((right_cheek[0], right_cheek[1], 0.18 * cheek_lift_px, -cheek_lift_px, 0.22 * scale))

    if eye_outer_lift_px > 0:
        left_outer = np.array([left_eye[0] - 0.42 * eye_dist, left_eye[1]], dtype=np.float32)
        right_outer = np.array([right_eye[0] + 0.42 * eye_dist, right_eye[1]], dtype=np.float32)
        controls.append((left_outer[0], left_outer[1], 0.0, -eye_outer_lift_px, 0.10 * scale))
        controls.append((right_outer[0], right_outer[1], 0.0, -eye_outer_lift_px, 0.10 * scale))

    if eye_squint_px > 0:
        for eye in (left_eye, right_eye):
            outward = -1.0 if eye[0] < face_center_x else 1.0
            lower_eye = np.array([eye[0], eye[1] + 0.11 * scale], dtype=np.float32)
            upper_eye = np.array([eye[0], eye[1] - 0.08 * scale], dtype=np.float32)
            controls.append((lower_eye[0], lower_eye[1], outward * 0.05 * eye_squint_px, -eye_squint_px, 0.12 * scale))
            controls.append((upper_eye[0], upper_eye[1], 0.0, 0.45 * eye_squint_px, 0.09 * scale))

    protected_points = [
        (float(mouth_center[0]), float(mouth_center[1]), 0.085 * scale),
        (float(nose[0]), float(nose[1]), 0.180 * scale),
        (float(nose[0] - 0.060 * scale), float(nose[1]), 0.120 * scale),
        (float(nose[0] + 0.060 * scale), float(nose[1]), 0.120 * scale),
    ]
    return apply_local_translations(crop_bgr, controls, protected_points, mouth_curve_field)


def paste_crop(frame: np.ndarray, crop: np.ndarray, bounds: Tuple[int, int, int, int]):
    x1, y1, x2, y2 = bounds
    if x2 <= x1 or y2 <= y1:
        return
    if crop.shape[1] != x2 - x1 or crop.shape[0] != y2 - y1:
        crop = cv2.resize(crop, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
    frame[y1:y2, x1:x2] = crop


class HappyAutotuner:
    def __init__(
        self,
        max_iters: int,
        patience: int,
        min_delta: float,
        min_steps: int,
        low_score_threshold: float,
        save_dir: Path,
        save_interval: float,
        debug: bool = False,
    ):
        self.max_iters = max(0, max_iters)
        self.patience = max(1, patience)
        self.min_delta = max(0.0, min_delta)
        self.min_steps = max(0, min_steps)
        self.low_score_threshold = max(0.0, low_score_threshold)
        self.save_dir = save_dir.expanduser()
        self.save_interval = max(0.0, save_interval)
        self.debug = debug
        self._last_save_time = 0.0
        self._save_index = 0

    def optimize(
        self,
        frame: np.ndarray,
        face: FaceDetection,
        class_map: np.ndarray,
        bounds: Tuple[int, int, int, int],
        emotion_model: EmotionClassifier,
        align: bool,
        margin: float,
        progress_callback: Optional[Callable[[AutotuneProgress], bool]] = None,
    ) -> AutotuneResult:
        x1, y1, x2, y2 = bounds
        original_crop = frame[y1:y2, x1:x2].copy()
        baseline_emotion = emotion_model.classify(emotion_crop_for_face(frame, face, align, margin))
        baseline_score = happy_score_from_emotion(baseline_emotion)

        best_params = FaceDeformParams()
        best_crop = original_crop.copy()
        best_emotion = baseline_emotion
        best_score = baseline_score
        search_params = best_params
        visited = {deform_params_key(best_params)}
        no_improve = 0
        plateau = self.max_iters <= 0
        interrupted = False
        candidate_index = 0

        def emit(
            status: str,
            step: int,
            candidate_crop: np.ndarray,
            candidate_score: float,
            params: FaceDeformParams,
            saved_path: Optional[Path] = None,
            original_saved_path: Optional[Path] = None,
        ) -> bool:
            if progress_callback is None:
                return True
            progress = AutotuneProgress(
                status=status,
                step=step,
                candidate_index=candidate_index,
                original_crop_bgr=original_crop,
                candidate_crop_bgr=candidate_crop,
                best_crop_bgr=best_crop,
                candidate_score=candidate_score,
                best_score=best_score,
                baseline_score=baseline_score,
                params=params,
                best_params=best_params,
                saved_path=saved_path,
                original_saved_path=original_saved_path,
            )
            return progress_callback(progress)

        if not emit("baseline", 0, original_crop, baseline_score, best_params):
            interrupted = True

        for step in range(self.max_iters):
            if interrupted:
                break
            step_best_params = best_params
            step_best_crop = best_crop
            step_best_emotion = best_emotion
            step_best_score = best_score
            probe_params = None
            probe_crop = None
            probe_score = -1.0

            for candidate_params in deform_param_neighbors(search_params):
                key = deform_params_key(candidate_params)
                if key in visited:
                    continue
                visited.add(key)
                candidate_crop = apply_face_deformation(
                    original_crop,
                    class_map,
                    face,
                    bounds,
                    candidate_params,
                )
                candidate_frame = frame.copy()
                paste_crop(candidate_frame, candidate_crop, bounds)
                candidate_emotion = emotion_model.classify(
                    emotion_crop_for_face(candidate_frame, face, align, margin)
                )
                candidate_score = happy_score_from_emotion(candidate_emotion)
                candidate_index += 1

                if not emit("candidate", step + 1, candidate_crop, candidate_score, candidate_params):
                    interrupted = True
                    break

                probe_rank = (candidate_score, deform_params_magnitude(candidate_params))
                current_probe_rank = (
                    probe_score,
                    deform_params_magnitude(probe_params) if probe_params is not None else -1.0,
                )
                if probe_params is None or probe_rank > current_probe_rank:
                    probe_params = candidate_params
                    probe_crop = candidate_crop
                    probe_score = candidate_score

                if candidate_score > step_best_score:
                    step_best_params = candidate_params
                    step_best_crop = candidate_crop
                    step_best_emotion = candidate_emotion
                    step_best_score = candidate_score

            if interrupted:
                break

            effective_min_delta = 0.0 if best_score <= self.low_score_threshold else self.min_delta
            if step_best_score > best_score + effective_min_delta:
                best_params = step_best_params
                best_crop = step_best_crop
                best_emotion = step_best_emotion
                best_score = step_best_score
                search_params = best_params
                no_improve = 0
                if self.debug:
                    print(
                        f"[debug] happy-autotune step={step + 1} "
                        f"score={best_score:.4f} delta={best_score - baseline_score:+.4f} "
                        f"params={best_params}",
                        file=sys.stderr,
                    )
                if not emit("accepted", step + 1, best_crop, best_score, best_params):
                    interrupted = True
                    break
            else:
                no_improve += 1
                keep_probing = (
                    probe_params is not None
                    and step + 1 < self.max_iters
                    and (step + 1 < self.min_steps or best_score <= self.low_score_threshold)
                )
                if self.debug:
                    print(
                        f"[debug] happy-autotune plateau-check step={step + 1} "
                        f"best={best_score:.4f} no_improve={no_improve}/{self.patience} "
                        f"keep_probing={keep_probing}",
                        file=sys.stderr,
                    )
                if keep_probing:
                    search_params = probe_params
                    if not emit("probe", step + 1, probe_crop, probe_score, probe_params):
                        interrupted = True
                        break
                    continue
                if not emit("plateau-check", step + 1, step_best_crop, step_best_score, step_best_params):
                    interrupted = True
                    break
                if no_improve >= self.patience:
                    plateau = True
                    break

        if self.max_iters > 0 and not plateau and not interrupted:
            plateau = True

        saved_path, original_saved_path = (
            self._save_best_png(original_crop, best_crop, best_score) if plateau and not interrupted else (None, None)
        )
        if not interrupted:
            emit("done", self.max_iters, best_crop, best_score, best_params, saved_path, original_saved_path)
        return AutotuneResult(
            crop_bgr=best_crop,
            emotion=best_emotion,
            happy_score=best_score,
            baseline_score=baseline_score,
            params=best_params,
            plateau=plateau,
            saved_path=saved_path,
            original_saved_path=original_saved_path,
        )

    def _save_best_png(
        self,
        original_crop_bgr: np.ndarray,
        best_crop_bgr: np.ndarray,
        score: float,
    ) -> Tuple[Optional[Path], Optional[Path]]:
        now = time.time()
        if self.save_interval > 0 and now - self._last_save_time < self.save_interval:
            return None, None

        self.save_dir.mkdir(parents=True, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        stem = f"happy_best_{timestamp}_{self._save_index:04d}_{score:.3f}"
        original_path = self.save_dir / f"{stem}_before.png"
        best_path = self.save_dir / f"{stem}_after.png"
        if not cv2.imwrite(original_path.as_posix(), original_crop_bgr):
            return None, None
        if not cv2.imwrite(best_path.as_posix(), best_crop_bgr):
            return None, original_path
        self._last_save_time = now
        self._save_index += 1
        print(f"[ok] saved happy autotune faces: before={original_path} after={best_path}")
        return best_path, original_path


def draw_label_block(frame: np.ndarray, x: int, y: int, lines: List[str], color: Tuple[int, int, int]):
    if not lines:
        return

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.48
    thickness = 1
    padding_x = 6
    padding_y = 4
    line_gap = 4

    sizes = [cv2.getTextSize(line, font, scale, thickness)[0] for line in lines]
    block_w = max(width for width, _ in sizes) + padding_x * 2
    block_h = sum(height for _, height in sizes) + line_gap * (len(lines) - 1) + padding_y * 2

    frame_h, frame_w = frame.shape[:2]
    x1 = int(np.clip(x, 0, max(0, frame_w - block_w - 1)))
    y1 = int(np.clip(y, 0, max(0, frame_h - block_h - 1)))
    x2 = min(frame_w - 1, x1 + block_w)
    y2 = min(frame_h - 1, y1 + block_h)

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)

    text_y = y1 + padding_y
    for line, (_, text_h) in zip(lines, sizes):
        text_y += text_h
        cv2.putText(frame, line, (x1 + padding_x, text_y), font, scale, (0, 0, 0), thickness)
        text_y += line_gap


def overlay_face_parsing(
    frame: np.ndarray,
    class_map: np.ndarray,
    bounds: Tuple[int, int, int, int],
    alpha: float,
):
    x1, y1, x2, y2 = bounds
    if x2 <= x1 or y2 <= y1:
        return

    target_w = x2 - x1
    target_h = y2 - y1
    resized = cv2.resize(class_map, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
    clipped = np.clip(resized, 0, len(FACE_PARSING_COLORS) - 1)
    color_mask = FACE_PARSING_COLORS[clipped]
    valid = resized > 0
    if not np.any(valid):
        return

    roi = frame[y1:y2, x1:x2]
    blended = cv2.addWeighted(roi, 1.0 - alpha, color_mask, alpha, 0.0)
    roi[valid] = blended[valid]


def draw_result(
    frame: np.ndarray,
    face: FaceDetection,
    emotion: Optional[EmotionResult],
    extra_lines: Optional[List[str]] = None,
):
    x1, y1, x2, y2 = face.bbox
    color = (40, 220, 120)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    if face.landmarks is not None:
        for px, py in face.landmarks:
            cv2.circle(frame, (int(px), int(py)), 2, (0, 200, 255), -1)

    lines = [f"face {face.score:.2f}"]
    if emotion is not None:
        lines.extend(emotion_topk_lines(emotion, k=3))
    if extra_lines:
        lines.extend(extra_lines)

    label_y = y1 - 82 if y1 >= 82 else y2 + 4
    draw_label_block(frame, x1, label_y, lines, color)


def resize_to_fit(image: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    if image.size == 0:
        return np.zeros((max_h, max_w, 3), dtype=np.uint8)
    h, w = image.shape[:2]
    scale = min(max_w / max(1, w), max_h / max(1, h))
    out_w = max(1, int(round(w * scale)))
    out_h = max(1, int(round(h * scale)))
    return cv2.resize(image, (out_w, out_h), interpolation=cv2.INTER_LINEAR)


def put_small_text(
    canvas: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: Tuple[int, int, int] = (235, 235, 235),
    scale: float = 0.48,
):
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_score_bar(
    canvas: np.ndarray,
    x: int,
    y: int,
    width: int,
    score: float,
    color: Tuple[int, int, int],
):
    score = float(np.clip(score, 0.0, 1.0))
    cv2.rectangle(canvas, (x, y), (x + width, y + 10), (70, 70, 70), -1)
    cv2.rectangle(canvas, (x, y), (x + int(round(width * score)), y + 10), color, -1)
    cv2.rectangle(canvas, (x, y), (x + width, y + 10), (120, 120, 120), 1)


def deform_params_summary(params: FaceDeformParams) -> str:
    parts = []
    defaults = FaceDeformParams()
    for name in params.__dataclass_fields__:
        value = getattr(params, name)
        if value != getattr(defaults, name):
            parts.append(f"{name}={value:.3f}")
    if not parts:
        return "params: none"
    return "params: " + ", ".join(parts[:4])


def draw_autotune_panel(
    canvas: np.ndarray,
    x: int,
    y: int,
    width: int,
    height: int,
    title: str,
    image: np.ndarray,
    score: float,
    lines: Sequence[str],
    accent: Tuple[int, int, int],
):
    cv2.rectangle(canvas, (x, y), (x + width, y + height), (38, 38, 38), -1)
    cv2.rectangle(canvas, (x, y), (x + width, y + height), accent, 1)
    put_small_text(canvas, title, x + 14, y + 26, accent, scale=0.62)

    image_x = x + 14
    image_y = y + 42
    image_w = width - 28
    image_h = 310
    cv2.rectangle(canvas, (image_x, image_y), (image_x + image_w, image_y + image_h), (18, 18, 18), -1)
    resized = resize_to_fit(image, image_w, image_h)
    rh, rw = resized.shape[:2]
    px = image_x + (image_w - rw) // 2
    py = image_y + (image_h - rh) // 2
    canvas[py : py + rh, px : px + rw] = resized

    text_y = image_y + image_h + 28
    put_small_text(canvas, f"happy {score:.3f}", x + 14, text_y, (245, 245, 245), scale=0.55)
    draw_score_bar(canvas, x + 112, text_y - 9, width - 136, score, accent)
    text_y += 24
    for line in lines[:5]:
        put_small_text(canvas, line[:58], x + 14, text_y, (210, 210, 210), scale=0.45)
        text_y += 22


def render_autotune_progress(progress: AutotuneProgress) -> np.ndarray:
    panel_w = 380
    panel_h = 470
    gap = 14
    top_h = 58
    bottom_h = 48
    canvas_w = panel_w * 3 + gap * 4
    canvas_h = top_h + panel_h + bottom_h
    canvas = np.full((canvas_h, canvas_w, 3), (24, 24, 24), dtype=np.uint8)

    delta = progress.best_score - progress.baseline_score
    title = (
        f"Happy autotune | status={progress.status} | "
        f"step={progress.step} | candidate={progress.candidate_index}"
    )
    put_small_text(canvas, title, gap, 30, (245, 245, 245), scale=0.68)
    put_small_text(
        canvas,
        f"baseline={progress.baseline_score:.3f} best={progress.best_score:.3f} delta={delta:+.3f}",
        gap,
        52,
        (190, 220, 255),
        scale=0.48,
    )

    y = top_h
    draw_autotune_panel(
        canvas,
        gap,
        y,
        panel_w,
        panel_h,
        "BEFORE",
        progress.original_crop_bgr,
        progress.baseline_score,
        ["frozen camera crop", "no filter"],
        (120, 170, 255),
    )
    draw_autotune_panel(
        canvas,
        gap * 2 + panel_w,
        y,
        panel_w,
        panel_h,
        "CANDIDATE",
        progress.candidate_crop_bgr,
        progress.candidate_score,
        [deform_params_summary(progress.params)],
        (80, 220, 220),
    )
    draw_autotune_panel(
        canvas,
        gap * 3 + panel_w * 2,
        y,
        panel_w,
        panel_h,
        "BEST",
        progress.best_crop_bgr,
        progress.best_score,
        [deform_params_summary(progress.best_params)],
        (90, 230, 130),
    )

    footer = "Press q to stop"
    if progress.saved_path is not None and progress.original_saved_path is not None:
        footer = f"saved before={progress.original_saved_path.name} after={progress.saved_path.name}"
    put_small_text(canvas, footer[:120], gap, canvas_h - 18, (210, 210, 210), scale=0.46)
    return canvas


def run_frame(
    frame: np.ndarray,
    detector,
    emotion_model: EmotionClassifier,
    face_parser: Optional[FaceParser],
    happy_autotuner: Optional[HappyAutotuner],
    align: bool,
    margin: float,
):
    vis = frame.copy()
    faces = detector.detect(frame)
    for face in faces:
        emotion = None
        extra_lines = []
        class_map = None
        parsing_bounds = None
        if face_parser is not None:
            try:
                parsing_crop, parsing_bounds = get_square_crop_with_bounds(frame, face.bbox, face_parser.margin)
                class_map = face_parser.parse(parsing_crop)
            except Exception as exc:
                print(f"[warn] face parsing skipped for one face: {exc}", file=sys.stderr)

        if happy_autotuner is not None and class_map is not None and parsing_bounds is not None:
            try:
                tuned = happy_autotuner.optimize(
                    frame,
                    face,
                    class_map,
                    parsing_bounds,
                    emotion_model,
                    align,
                    margin,
                )
                paste_crop(vis, tuned.crop_bgr, parsing_bounds)
                emotion = tuned.emotion
                extra_lines.append(f"happy {tuned.baseline_score:.2f}->{tuned.happy_score:.2f}")
            except Exception as exc:
                print(f"[warn] happy autotune skipped for one face: {exc}", file=sys.stderr)

        if class_map is not None and parsing_bounds is not None and face_parser is not None:
            overlay_face_parsing(vis, class_map, parsing_bounds, face_parser.alpha)

        if emotion is None:
            try:
                crop = emotion_crop_for_face(frame, face, align, margin)
                emotion = emotion_model.classify(crop)
            except Exception as exc:
                print(f"[warn] emotion inference skipped for one face: {exc}", file=sys.stderr)
        draw_result(vis, face, emotion, extra_lines)
    return vis, faces


def resolve_face_kind(raw_kind: str, model_path: Path) -> str:
    if raw_kind != "auto":
        return raw_kind
    stem = model_path.as_posix().lower()
    if "yunet" in stem:
        return "yunet-dxnn" if stem.endswith(".dxnn") else "yunet"
    if "yolov11" in stem or "yolo11" in stem:
        return "yolov11-face"
    return "yolov5-face"


def resolve_face_model_path(args, face_kind: str) -> Path:
    model_path = args.face_model.expanduser()
    if face_kind == "yunet-dxnn" and model_path == DEFAULT_FACE_MODEL:
        return DEFAULT_YUNET_DXNN_MODEL.expanduser()
    if face_kind == "yunet" and model_path == DEFAULT_FACE_MODEL:
        return DEFAULT_YUNET_MODEL.expanduser()
    return model_path


def init_models(args):
    requested_face_model_path = args.face_model.expanduser()
    face_kind = resolve_face_kind(args.face_kind, requested_face_model_path)
    face_model_path = resolve_face_model_path(args, face_kind)
    detector_option = make_inference_option(args, force_ort=face_kind == "yunet-dxnn")
    emotion_option = make_inference_option(args, force_ort=args.emotion_kind == "xenova-vit")
    parsing_option = make_inference_option(args, force_ort=not args.no_parsing)
    if face_kind == "yunet-dxnn":
        print("[info] yunet-dxnn: enabling ORT CPU tasks for DXNN cpu_0 subgraph")
        detector = YuNetDXNNFaceDetector(
            face_model_path,
            detector_option,
            args.face_threshold,
            args.iou_threshold,
            args.yunet_dxnn_score_mode,
            args.debug_face,
        )
    elif face_kind == "yunet":
        detector = YuNetFaceDetector(
            face_model_path, args.face_threshold, args.iou_threshold, args.debug_face
        )
    elif face_kind == "yolov11-face":
        detector = YoloV11FaceDetector(
            face_model_path, detector_option, args.face_threshold, args.iou_threshold, args.debug_face
        )
    else:
        detector = YoloV5FaceDetector(
            face_model_path, detector_option, args.face_threshold, args.iou_threshold, args.debug_face
        )
    emotion = EmotionClassifier(
        args.emotion_model.expanduser(),
        emotion_option,
        args.emotion_kind,
        args.emotion_layout,
        args.emotion_threshold,
        args.debug_emotion,
        args.exclude_neutral,
    )
    face_parser = None
    if not args.no_parsing:
        parsing_model_path = args.parsing_model.expanduser()
        if parsing_model_path.exists():
            face_parser = FaceParser(
                parsing_model_path,
                parsing_option,
                args.parsing_alpha,
                args.parsing_margin,
                args.debug_parsing,
            )
            print(f"[info] face parser: enabled ({parsing_model_path})")
        else:
            print(
                f"[warn] face parsing model not found: {parsing_model_path}. "
                "Continuing without parsing overlay.",
                file=sys.stderr,
            )
    happy_autotuner = None
    if args.autotune_happy:
        if face_parser is None:
            print(
                "[warn] --autotune-happy requires face parsing. Continuing without happy autotune.",
                file=sys.stderr,
            )
        else:
            happy_autotuner = HappyAutotuner(
                args.autotune_iters,
                args.autotune_patience,
                args.autotune_min_delta,
                args.autotune_min_steps,
                args.autotune_low_score_threshold,
                args.autotune_save_dir,
                args.autotune_save_interval,
                args.debug_autotune,
            )
            print(
                f"[info] happy autotune: enabled, iters={args.autotune_iters}, "
                f"patience={args.autotune_patience}, min_delta={args.autotune_min_delta:.4f}, "
                f"min_steps={args.autotune_min_steps}, "
                f"low_score_threshold={args.autotune_low_score_threshold:.4f}"
            )
    print(f"[info] face detector: {face_kind} ({face_model_path})")
    return detector, emotion, face_parser, happy_autotuner


def run_image(args):
    image = cv2.imread(args.image.expanduser().as_posix(), cv2.IMREAD_COLOR)
    if image is None:
        print(f"[error] failed to read image: {args.image}", file=sys.stderr)
        return 1

    detector, emotion, face_parser, happy_autotuner = init_models(args)
    vis, faces = run_frame(
        image,
        detector,
        emotion,
        face_parser,
        happy_autotuner,
        align=not args.no_align,
        margin=args.crop_margin,
    )
    output = args.output or Path("face_emotion_result.jpg")
    cv2.imwrite(output.as_posix(), vis)
    print(f"[ok] detected {len(faces)} face(s), saved {output}")

    if not args.no_window:
        cv2.imshow("face-emotion", vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


def face_selection_score(face: FaceDetection) -> float:
    x1, y1, x2, y2 = face.bbox
    area = max(0, x2 - x1) * max(0, y2 - y1)
    return float(face.score) * float(area)


def try_prepare_autotune_target(
    frame: np.ndarray,
    faces: Sequence[FaceDetection],
    face_parser: FaceParser,
    print_warnings: bool,
) -> Tuple[Optional[FaceDetection], Optional[np.ndarray], Optional[Tuple[int, int, int, int]], bool]:
    warned = False
    for face in sorted(faces, key=face_selection_score, reverse=True):
        try:
            parsing_crop, parsing_bounds = get_square_crop_with_bounds(frame, face.bbox, face_parser.margin)
            if parsing_crop.size == 0:
                continue
            class_map = face_parser.parse(parsing_crop)
            return face, class_map, parsing_bounds, warned
        except Exception as exc:
            warned = True
            if print_warnings:
                print(f"[warn] failed to prepare face parsing for autotune: {exc}", file=sys.stderr)
    return None, None, None, warned


def wait_for_autotune_window_close(window_name: str):
    while True:
        key = cv2.waitKey(50) & 0xFF
        if key in (ord("q"), 27):
            break
        try:
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break


def run_camera_autotune_once(
    args,
    cap: cv2.VideoCapture,
    detector,
    emotion_model: EmotionClassifier,
    face_parser: FaceParser,
    happy_autotuner: HappyAutotuner,
) -> int:
    window_name = "face-emotion"
    print("[info] waiting for the first detectable face")
    parse_warning_printed = False

    while True:
        ok, frame = cap.read()
        if not ok:
            print("[warn] failed to read camera frame. Stopping.")
            cap.release()
            cv2.destroyAllWindows()
            return 0

        faces = detector.detect(frame)
        if faces:
            face, class_map, parsing_bounds, warned = try_prepare_autotune_target(
                frame,
                faces,
                face_parser,
                print_warnings=not parse_warning_printed,
            )
            parse_warning_printed = parse_warning_printed or warned
            if face is not None and class_map is not None and parsing_bounds is not None:
                cap.release()
                print("[info] captured first face; camera released; starting happy autotune")
                break

        if not args.no_window:
            vis = frame.copy()
            for face_item in faces:
                draw_result(vis, face_item, None)
            cv2.putText(
                vis,
                "Waiting for first face...",
                (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 0, 0),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                vis,
                "Waiting for first face...",
                (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(window_name, vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                cap.release()
                cv2.destroyAllWindows()
                return 0

    progress_state = {"quit": False, "last_canvas": None}

    def show_progress(progress: AutotuneProgress) -> bool:
        if args.no_window:
            return True
        canvas = render_autotune_progress(progress)
        progress_state["last_canvas"] = canvas
        cv2.imshow(window_name, canvas)
        key = cv2.waitKey(max(1, args.autotune_visualize_delay)) & 0xFF
        if key in (ord("q"), 27):
            progress_state["quit"] = True
            return False
        return True

    result = happy_autotuner.optimize(
        frame,
        face,
        class_map,
        parsing_bounds,
        emotion_model,
        align=not args.no_align,
        margin=args.crop_margin,
        progress_callback=show_progress,
    )
    print(f"[ok] happy autotune finished: {result.baseline_score:.3f} -> {result.happy_score:.3f}")

    if not args.no_window and not progress_state["quit"]:
        print("[info] press q to close autotune visualization")
        if progress_state["last_canvas"] is not None:
            cv2.imshow(window_name, progress_state["last_canvas"])
        wait_for_autotune_window_close(window_name)

    cv2.destroyAllWindows()
    return 0


def run_camera(args):
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[warn] camera index {args.camera} is not available. Skipping runtime demo.")
        return 0

    detector, emotion, face_parser, happy_autotuner = init_models(args)
    if happy_autotuner is not None and face_parser is not None:
        return run_camera_autotune_once(args, cap, detector, emotion, face_parser, happy_autotuner)

    print("[info] press q to quit")
    last = time.time()
    fps = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("[warn] failed to read camera frame. Stopping.")
            break

        vis, _ = run_frame(
            frame,
            detector,
            emotion,
            face_parser,
            happy_autotuner,
            align=not args.no_align,
            margin=args.crop_margin,
        )
        now = time.time()
        dt = now - last
        last = now
        fps = 0.9 * fps + 0.1 * (1.0 / dt if dt > 0 else 0.0)
        cv2.putText(vis, f"FPS {fps:.1f}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)

        if not args.no_window:
            cv2.imshow("face-emotion", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    return 0


def main():
    args = parse_args()
    if args.image is not None:
        return run_image(args)
    return run_camera(args)


if __name__ == "__main__":
    raise SystemExit(main())
