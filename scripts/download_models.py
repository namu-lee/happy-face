#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path


MODELS = {
    "opencv-fer": {
        "repo_id": "opencv/facial_expression_recognition",
        "filename": "facial_expression_recognition_mobilefacenet_2022july.onnx",
        "target": "models/onnx/expression/facial_expression_recognition_mobilefacenet_2022july.onnx",
    },
    "yolov11n-face": {
        "repo_id": "AdamCodd/YOLOv11n-face-detection",
        "filename": "model.onnx",
        "target": "models/onnx/face_detection_yolo11n/model.onnx",
    },
    "yunet-face": {
        "repo_id": "opencv/face_detection_yunet",
        "filename": "face_detection_yunet_2023mar.onnx",
        "target": "models/onnx/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    },
    "face-parsing": {
        "repo_id": "PayamFard123/dermaintel-face-parsing",
        "filename": "resnet18.onnx",
        "target": "models/onnx/face_parsing/resnet18.onnx",
    },
    "xenova-vit-emotion": {
        "repo_id": "Xenova/facial_emotions_image_detection",
        "filename": "onnx/model.onnx",
        "target": "models/onnx/expression_vit/model.onnx",
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description="Download ONNX models from Hugging Face.")
    parser.add_argument(
        "--model",
        choices=[*MODELS.keys(), "all"],
        default="opencv-fer",
        help="Model to download. Default: opencv-fer",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Project directory. Default: parent of this script directory.",
    )
    return parser.parse_args()


def download_one(project_root: Path, key: str):
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print(
            "huggingface_hub is not installed. Install it with `python3 -m pip install huggingface_hub`.",
            file=sys.stderr,
        )
        return 2

    spec = MODELS[key]
    target = project_root / spec["target"]
    target.parent.mkdir(parents=True, exist_ok=True)

    print(f"[download] {key}: {spec['repo_id']} / {spec['filename']}")
    hf_hub_download(
        repo_id=spec["repo_id"],
        filename=spec["filename"],
        local_dir=target.parent,
        local_dir_use_symlinks=False,
    )

    downloaded = target.parent / spec["filename"]
    if downloaded != target and downloaded.exists():
        downloaded.rename(target)

    if not target.exists():
        print(f"[error] expected output not found: {target}", file=sys.stderr)
        return 1

    print(f"[ok] {target}")
    return 0


def main():
    args = parse_args()
    project_root = args.project_root.resolve()
    selected = MODELS.keys() if args.model == "all" else [args.model]

    rc = 0
    for key in selected:
        rc = max(rc, download_one(project_root, key))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
