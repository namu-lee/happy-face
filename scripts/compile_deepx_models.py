#!/usr/bin/env python3
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


MODEL_PRESETS = {
    "opencv-fer": {
        "onnx": "models/onnx/expression/facial_expression_recognition_mobilefacenet_2022july.onnx",
        "output": "models/dxnn/expression",
        "input_name": "data",
        "input_shape": [1, 3, 112, 112],
        "resize": [112, 112],
        "file_stem": "facial_expression_recognition_mobilefacenet_2022july",
        "preprocessings": [
            {"resize": {"width": 112, "height": 112}},
            {"convertColor": {"form": "BGR2RGB"}},
            {"div": {"x": 255.0}},
            {"normalize": {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]}},
            {"transpose": {"axis": [2, 0, 1]}},
            {"expandDim": {"axis": 0}},
        ],
    },
    "xenova-vit-emotion": {
        "onnx": "models/onnx/expression_vit/model.onnx",
        "output": "models/dxnn/expression_vit",
        "input_name": "pixel_values",
        "input_shape": [1, 3, 224, 224],
        "resize": [224, 224],
        "file_stem": "xenova_facial_emotions_vit",
        "static_onnx": "models/onnx_static/expression_vit/model.onnx",
        "preprocessings": [
            {"resize": {"width": 224, "height": 224}},
            {"convertColor": {"form": "BGR2RGB"}},
            {"div": {"x": 255.0}},
            {"normalize": {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]}},
            {"transpose": {"axis": [2, 0, 1]}},
            {"expandDim": {"axis": 0}},
        ],
    },
    "yolov11n-face": {
        "onnx": "models/onnx/face_detection_yolo11n/model.onnx",
        "output": "models/dxnn/face_detection_yolo11n",
        "input_name": "images",
        "input_shape": [1, 3, 640, 640],
        "resize": [640, 640],
        "file_stem": "yolov11n_face_detection",
        "preprocessings": [
            {"resize": {"mode": "pad", "size": 640, "pad_location": "edge", "pad_value": [114, 114, 114]}},
            {"convertColor": {"form": "BGR2RGB"}},
            {"transpose": {"axis": [2, 0, 1]}},
            {"div": {"x": 255.0}},
            {"expandDim": {"axis": 0}},
        ],
    },
    "yunet-face": {
        "onnx": "models/onnx/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "output": "models/dxnn/face_detection_yunet",
        "input_name": "input",
        "input_shape": [1, 3, 320, 320],
        "resize": [320, 320],
        "file_stem": "face_detection_yunet_2023mar",
        "static_onnx": "models/onnx_static/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "static_infer_shapes": False,
        "clear_value_info": True,
        "preprocessings": [
            {"resize": {"mode": "pad", "size": 320, "pad_location": "edge", "pad_value": [0, 0, 0]}},
            {"transpose": {"axis": [2, 0, 1]}},
            {"expandDim": {"axis": 0}},
        ],
    },
    "face-parsing": {
        "onnx": "models/onnx/face_parsing/resnet18.onnx",
        "output": "models/dxnn/face_parsing",
        "input_name": "input",
        "input_shape": [1, 3, 512, 512],
        "resize": [512, 512],
        "file_stem": "resnet18",
        "preprocessings": [
            {"resize": {"width": 512, "height": 512}},
            {"convertColor": {"form": "BGR2RGB"}},
            {"div": {"x": 255.0}},
            {"normalize": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}},
            {"transpose": {"axis": [2, 0, 1]}},
            {"expandDim": {"axis": 0}},
        ],
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description="Compile project ONNX models with DeepX DX-COM.")
    parser.add_argument("--model", choices=[*MODEL_PRESETS.keys(), "all"], default="opencv-fer")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--calib-dir", type=Path, default=None)
    parser.add_argument("--onnx", type=Path, default=None, help="Override ONNX path for single-model compile.")
    parser.add_argument("--output", type=Path, default=None, help="Override output directory for single-model compile.")
    parser.add_argument("--input-name", default=None, help="Override ONNX input name.")
    parser.add_argument("--input-shape", default=None, help="Override input shape, e.g. 1,3,112,112.")
    parser.add_argument("--calibration-num", type=int, default=32)
    parser.add_argument("--calibration-method", choices=["ema", "minmax"], default="ema")
    parser.add_argument("--opt-level", choices=["0", "1"], default="1")
    parser.add_argument("--aggressive-partitioning", action="store_true")
    parser.add_argument("--gen-log", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def find_dxcom():
    dxcom = shutil.which("dxcom")
    if dxcom:
        return dxcom

    candidates = [
        Path.home() / "dx-all-suite/dx-compiler/venv-dx-compiler-local/bin/dxcom",
        Path.home() / "dx-all-suite/dx-compiler/venv-dx-compiler/bin/dxcom",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.as_posix()
    return None


def parse_shape(raw: str):
    try:
        values = [int(x.strip()) for x in raw.split(",")]
    except ValueError as exc:
        raise ValueError(f"invalid --input-shape: {raw}") from exc
    if len(values) != 4:
        raise ValueError("--input-shape must have 4 integers, e.g. 1,3,112,112")
    return values


def inspect_onnx_input(onnx_path: Path):
    try:
        import onnx
    except ImportError:
        return None, None

    model = onnx.load(onnx_path.as_posix(), load_external_data=False)
    initializers = {init.name for init in model.graph.initializer}
    inputs = [value for value in model.graph.input if value.name not in initializers]
    if not inputs:
        return None, None

    tensor = inputs[0]
    dims = []
    for dim in tensor.type.tensor_type.shape.dim:
        if dim.dim_value > 0:
            dims.append(int(dim.dim_value))
        else:
            dims.append(None)
    if any(dim is None for dim in dims):
        return tensor.name, None
    return tensor.name, dims if len(dims) == 4 else None


def find_dxcom_python():
    dxcom = shutil.which("dxcom")
    candidates = [Path(dxcom)] if dxcom else []
    candidates.extend(
        [
            Path.home() / "dx-all-suite/dx-compiler/venv-dx-compiler-local/bin/dxcom",
            Path.home() / "dx-all-suite/dx-compiler/venv-dx-compiler/bin/dxcom",
        ]
    )

    for candidate in candidates:
        python = candidate.with_name("python")
        if python.exists():
            return python.as_posix()
    return None


def save_static_onnx_with_module(
    source: Path,
    target: Path,
    input_name: str,
    input_shape,
    infer_shapes: bool = True,
    clear_value_info: bool = False,
):
    import onnx

    model = onnx.load(source.as_posix(), load_external_data=True)
    matched = False
    for value_info in model.graph.input:
        if value_info.name != input_name:
            continue

        dims = value_info.type.tensor_type.shape.dim
        if len(dims) != len(input_shape):
            raise ValueError(
                f"Input '{input_name}' rank mismatch: model rank {len(dims)}, "
                f"requested shape {input_shape}"
            )

        for dim, value in zip(dims, input_shape):
            dim.ClearField("dim_param")
            dim.dim_value = int(value)
        matched = True
        break

    if not matched:
        raise ValueError(f"Input '{input_name}' was not found in {source}")

    target.parent.mkdir(parents=True, exist_ok=True)
    if clear_value_info:
        model.graph.ClearField("value_info")
    if infer_shapes:
        model = onnx.shape_inference.infer_shapes(model)
    onnx.save_model(model, target.as_posix())


def save_static_onnx_with_subprocess(
    source: Path,
    target: Path,
    input_name: str,
    input_shape,
    infer_shapes: bool = True,
    clear_value_info: bool = False,
):
    python = find_dxcom_python()
    if python is None:
        raise RuntimeError(
            "ONNX has symbolic input dimensions, but the `onnx` Python package is not "
            "available and a dx-compiler venv Python could not be found."
        )

    code = r"""
import json
import sys
from pathlib import Path

import onnx

source = Path(sys.argv[1])
target = Path(sys.argv[2])
input_name = sys.argv[3]
input_shape = json.loads(sys.argv[4])
infer_shapes = bool(int(sys.argv[5]))
clear_value_info = bool(int(sys.argv[6]))

model = onnx.load(source.as_posix(), load_external_data=True)
matched = False
for value_info in model.graph.input:
    if value_info.name != input_name:
        continue

    dims = value_info.type.tensor_type.shape.dim
    if len(dims) != len(input_shape):
        raise ValueError(
            f"Input '{input_name}' rank mismatch: model rank {len(dims)}, "
            f"requested shape {input_shape}"
        )

    for dim, value in zip(dims, input_shape):
        dim.ClearField("dim_param")
        dim.dim_value = int(value)
    matched = True
    break

if not matched:
    raise ValueError(f"Input '{input_name}' was not found in {source}")

target.parent.mkdir(parents=True, exist_ok=True)
if clear_value_info:
    model.graph.ClearField("value_info")
if infer_shapes:
    model = onnx.shape_inference.infer_shapes(model)
onnx.save_model(model, target.as_posix())
"""
    subprocess.run(
        [
            python,
            "-c",
            code,
            source.as_posix(),
            target.as_posix(),
            input_name,
            json.dumps(input_shape),
            "1" if infer_shapes else "0",
            "1" if clear_value_info else "0",
        ],
        check=True,
    )


def materialize_static_onnx(project_root: Path, model_key: str, preset: dict, onnx_path: Path, input_name: str, input_shape):
    static_onnx = preset.get("static_onnx")
    if not static_onnx:
        return onnx_path

    static_path = (project_root / static_onnx).resolve()
    infer_shapes = bool(preset.get("static_infer_shapes", True))
    clear_value_info = bool(preset.get("clear_value_info", False))
    try:
        save_static_onnx_with_module(
            onnx_path,
            static_path,
            input_name,
            input_shape,
            infer_shapes=infer_shapes,
            clear_value_info=clear_value_info,
        )
    except ImportError:
        save_static_onnx_with_subprocess(
            onnx_path,
            static_path,
            input_name,
            input_shape,
            infer_shapes=infer_shapes,
            clear_value_info=clear_value_info,
        )

    print(f"[prepare] wrote static-shape ONNX for {model_key}: {static_path}")
    return static_path


def ensure_calibration_dir(project_root: Path, calib_dir: Path):
    calib_dir.mkdir(parents=True, exist_ok=True)
    existing = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
        existing.extend(calib_dir.glob(ext))
    if existing:
        return

    source_dirs = [
        Path.home() / "deepx_sdk/dx_app/sample",
        Path.home() / "ai_examples/gallery",
        project_root,
    ]
    copied = 0
    for source_dir in source_dirs:
        if not source_dir.exists():
            continue
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
            for src in source_dir.glob(ext):
                dst = calib_dir / f"{src.stem}_{copied}{src.suffix.lower()}"
                shutil.copy2(src, dst)
                copied += 1
                if copied >= 64:
                    return

    if copied == 0:
        raise FileNotFoundError(
            f"No calibration images found. Put jpg/png files in {calib_dir} and rerun."
        )


def build_config(project_root: Path, model_key: str, preset: dict, args):
    onnx_path = (args.onnx if args.onnx and args.model != "all" else project_root / preset["onnx"]).resolve()
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX file not found: {onnx_path}")

    inferred_name, inferred_shape = inspect_onnx_input(onnx_path)
    input_name = args.input_name or inferred_name or preset.get("input_name")
    input_shape = parse_shape(args.input_shape) if args.input_shape else inferred_shape or preset["input_shape"]

    if input_name is None:
        raise RuntimeError(
            "Could not infer ONNX input name because `onnx` is not installed. "
            "Run inside the dx-compiler venv or pass --input-name explicitly."
        )

    onnx_path = materialize_static_onnx(project_root, model_key, preset, onnx_path, input_name, input_shape)

    calib_dir = args.calib_dir or project_root / "models/calibration"
    calib_dir = calib_dir.resolve()
    ensure_calibration_dir(project_root, calib_dir)

    config = {
        "inputs": {
            input_name: input_shape,
        },
        "calibration_method": args.calibration_method,
        "calibration_num": args.calibration_num,
        "default_loader": {
            "dataset_path": calib_dir.as_posix(),
            "file_extensions": ["jpg", "jpeg", "png", "JPG", "JPEG", "PNG"],
            "preprocessings": preset["preprocessings"],
        },
    }

    config_dir = project_root / "models/configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / f"{model_key}.dxcom.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    output_dir = (args.output if args.output and args.model != "all" else project_root / preset["output"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    return onnx_path, config_path, output_dir


def compile_one(project_root: Path, model_key: str, args):
    preset = MODEL_PRESETS[model_key]
    onnx_path, config_path, output_dir = build_config(project_root, model_key, preset, args)
    dxcom = find_dxcom()
    if dxcom is None:
        if args.dry_run:
            dxcom = "dxcom"
        else:
            raise RuntimeError(
                "dxcom was not found. Install/activate dx-compiler first, e.g. "
                "`~/dx-all-suite/getting-started/compiler-0_install_dx-compiler.sh`."
            )

    cmd = [
        dxcom,
        "-m",
        onnx_path.as_posix(),
        "-c",
        config_path.as_posix(),
        "-o",
        output_dir.as_posix(),
        "--opt_level",
        args.opt_level,
    ]
    if args.aggressive_partitioning:
        cmd.append("--aggressive_partitioning")
    if args.gen_log:
        cmd.append("--gen_log")

    print("[compile]", " ".join(cmd))
    if args.dry_run:
        return 0
    return subprocess.run(cmd, check=False).returncode


def main():
    args = parse_args()
    project_root = args.project_root.resolve()

    selected = MODEL_PRESETS.keys() if args.model == "all" else [args.model]
    rc = 0
    for model_key in selected:
        rc = max(rc, compile_one(project_root, model_key, args))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
