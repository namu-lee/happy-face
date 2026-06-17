# Happy Face Camera Pipeline

This is a DeepX runtime project that detects faces from a camera feed, warps the detected face crop toward a happier expression, and renders a side-by-side before/after video.

## Pipeline

`src/main.py` is the main entry point.

1. `YOLOV5S_Face-1.dxnn` detects the face bbox and 5-point landmarks.
2. `3ddfa_v2_mobilnet0.5_120x120.dxnn` and the BFM decoder produce 68-point landmarks.
3. Landmark-based mesh warping adjusts the mouth corners, cheeks, and eye area.
4. `facial_expression_recognition_mobilefacenet_2022july.dxnn` evaluates the aligned face `happy` score.
5. The output shows the original frame on the left and the transformed frame on the right, with happy scores on each pane.

## Required Model Files

The following files must exist:

```text
models/face_detection/YOLOV5S_Face-1.dxnn
models/face_landmark_detection/3ddfa_v2_mobilnet0.5_120x120.dxnn
models/face_landmark_detection/bfm_noneck_v3.pkl
models/face_landmark_detection/param_mean_std_62d_120x120.pkl
models/expression_recognition/facial_expression_recognition_mobilefacenet_2022july.dxnn
```

## Run

The project wrapper uses a fixed strength and the `balanced` preset.

```bash
./scripts/run.sh --camera /dev/video0 --output /tmp/happy_cam.avi --no-window --show-debug
```

`scripts/run.sh` adds these options:

```text
--fixed-strength 0.35 --allow-score-drop --preset balanced
```

Running `src/main.py` directly uses the `smooth` preset by default.

```bash
/home/orangepi/dx-all-suite/dx-runtime/venv-dx-runtime/bin/python src/main.py \
  --camera /dev/video0 \
  --output /tmp/happy_cam.avi \
  --no-window --show-debug
```

## Presets

- `--preset smooth`: default; prioritizes stable FPS.
- `--preset balanced`: searches more happy candidates while balancing speed and quality.
- `--preset quality`: searches happy candidates more often; may increase frame stalls.
- `--preset manual`: disables preset overrides.

Adjust deformation strength:

```bash
./scripts/run.sh --fixed-strength 0.5
```

Always apply the same visible deformation strength:

```bash
./scripts/run.sh --fixed-strength 0.35 --allow-score-drop
```

## Troubleshooting

If the camera does not open, check whether another process is using it.

```bash
fuser /dev/video0
ps -fp <PID>
```

To inspect periodic frame stalls:

```bash
./scripts/run.sh --profile-timing --profile-threshold-ms 80
```

See [docs/model_recommendation.md](docs/model_recommendation.md) for model-selection notes.
