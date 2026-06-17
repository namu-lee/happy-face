# Model Recommendation and Current Setup

Baseline date: 2026-06-17

## Goal

The project takes camera input, transforms the detected face toward a happier expression, and outputs a video showing the original and transformed result.

The current implementation uses landmark-based 2D mesh warping with expression-score feedback instead of segmentation-based masking or painting. Segmentation was excluded because the objective is to raise the `happy` score, not to segment facial regions. It would add latency and memory cost without being required for the current geometry-based transformation.

## Adopted Models

| Role | Current file | Execution location | Rationale |
| --- | --- | --- | --- |
| Face detection | `models/face_detection/YOLOV5S_Face-1.dxnn` | DeepX NPU | Provides both bbox and 5-point landmarks, which are useful for expression alignment. |
| Dense landmark | `models/face_landmark_detection/3ddfa_v2_mobilnet0.5_120x120.dxnn` | DeepX NPU | Outputs 62D 3DMM parameters; the BFM decoder converts them into 68-point landmarks for mesh-warp control points. |
| BFM decoder assets | `bfm_noneck_v3.pkl`, `param_mean_std_62d_120x120.pkl` | CPU decode | Required to recover 68-point landmarks from TDDFA output parameters. |
| Expression recognition | `models/expression_recognition/facial_expression_recognition_mobilefacenet_2022july.dxnn` | DeepX NPU | Provides fast 7-class emotion scoring; the `happy` probability is used as the optimization objective. |

## Current Pipeline

1. YOLOv5-face detects the face bbox and 5-point landmarks.
2. The face crop is passed to TDDFA, and the BFM decoder recovers 68-point landmarks.
3. Control points around the landmarks are generated, then a piecewise affine mesh warp is applied.
4. Original and candidate crops are aligned to a 112x112 face using 5-point landmarks and evaluated by the expression model.
5. The profile, variant, and strength with the highest `happy` score are selected.
6. Camera output is shown and saved as a double-width comparison view: original on the left, transformed result on the right.

## Warp Strategy

The current transformation is not generated from model-provided blendshape coefficients. It uses a control-point field built from TDDFA landmarks.

- `balanced`: adjusts mouth corners, cheeks, and eye area evenly.
- `cheek-smile`: applies stronger movement around the cheeks and nasolabial area.
- `soft-broad-smile`: widens the mouth and raises the mouth corners while reducing mouth-opening artifacts.

The `smooth` preset prioritizes stable FPS by using `soft-broad-smile` with a single candidate scale. The `quality` preset searches multiple profiles, variants, and scales to raise the happy score more aggressively.

## Excluded Models

### Face Segmentation / Parsing

Face parsing was part of the initial plan but is not used in the current implementation.

- Benefit: provides region masks for hair, skin, mouth, and other facial areas.
- Cost: adds NPU inference and postprocessing overhead.
- Decision: exclude it from the first real-time camera pipeline because 68-point landmarks are enough for smile geometry. Revisit it later if color, skin, or lip editing becomes necessary.

### ArcFace / MobileFaceNet Face Recognition

ArcFace MobileFaceNet is an identity-embedding model. It does not provide a happy score, so it does not fit the current objective.

### Blendshape Models

Blendshape-based control is the best long-term direction for natural expression editing, but no ready-to-use DXNN blendshape model was available from the DeepX model zoo. If an ONNX/DXNN model becomes available, the pipeline should move from TDDFA landmark warping to direct blendshape-coefficient control.

## Alternatives

| Alternative | Benefit | Drawback | Assessment |
| --- | --- | --- | --- |
| YuNet | Small model with 5-point landmarks | YOLOv5-face DXNN is already available | Low need to replace |
| YOLOv11n-face | Candidate for face detection | Does not provide landmarks, making alignment inconvenient | Not suitable for current structure |
| Xenova/ViT emotion | High reported accuracy | Large model with DXNN compilation and latency risk | Candidate for comparison experiments |
| Face parsing ResNet18 | Provides facial part masks | Unnecessary overhead for current geometry warp | Lower priority |
| Blendshape / FaceLandmarker family | More natural expression control | Requires DXNN availability or CPU fallback | Strong long-term candidate |

## Recommended Defaults

Project wrapper:

```bash
./scripts/run.sh --camera /dev/video0 --output /tmp/happy_cam.avi --no-window --show-debug
```

This script adds `--fixed-strength 0.35 --allow-score-drop --preset balanced`.

For a stability-first run with the `smooth` preset:

```bash
/home/orangepi/dx-all-suite/dx-runtime/venv-dx-runtime/bin/python src/main.py \
  --camera /dev/video0 \
  --output /tmp/happy_cam.avi \
  --no-window --show-debug \
  --preset smooth
```

To prioritize happy-score search:

```bash
./scripts/run.sh --preset quality
```

## Next Improvement Candidates

1. Optimize mesh warping into a lighter ROI-only implementation to reduce CPU/NPU contention.
2. Add pose gating to avoid weak or unstable happy-score gains on side-facing faces.
3. Switch from landmark warping to coefficient-based expression control when a blendshape ONNX/DXNN model is available.
4. Compare the current MobileFaceNet expression model against other candidates for happy-score stability.
