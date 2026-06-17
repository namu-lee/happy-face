# DeepX Face + Emotion Demo

이 디렉토리는 카메라 입력에서 얼굴을 찾고, 얼굴 부위별 parsing mask를 시각화한 뒤, 얼굴 crop을 감정 인식 모델에 넣어 결과를 화면에 그리는 최소 실행 구조다.

## 구성

- `face_emotion_demo.py`
  - DeepX `dx_engine.InferenceEngine`로 `.dxnn` 모델을 로드한다.
  - 기본 face detector는 SDK에 포함된 `~/deepx_sdk/dx_app/assets/models/YOLOV5S_Face-1.dxnn`를 쓴다.
  - `--face-kind yolov11-face`를 주면 `models/dxnn/face_detection_yolo11n/model.dxnn` 같은 Ultralytics YOLOv11 face 모델의 bbox 후처리를 사용한다.
  - `--face-kind yunet`을 주면 OpenCV YuNet ONNX 모델을 CPU/OpenCV DNN으로 실행하고 5-point landmark alignment를 사용한다.
  - `--face-kind yunet-dxnn`을 주면 DeepX NPU에서 실행된 YuNet DXNN 출력 12개를 후처리해 bbox와 5-point landmark를 만든다.
  - `models/dxnn/face_parsing/resnet18.dxnn`가 있으면 detection bbox 주변 crop에 face parsing을 실행하고 부위별 mask를 반투명 색상으로 오버레이한다.
  - 감정 모델은 `models/dxnn/expression/facial_expression_recognition_mobilefacenet_2022july.dxnn`를 기본값으로 찾는다.
  - 화면에는 얼굴 confidence와 감정 확률 상위 3개를 함께 표시한다.
  - 카메라가 없으면 warning을 출력하고 정상 종료한다.
- `scripts/download_models.py`
  - Hugging Face에서 ONNX 모델을 받는다.
- `scripts/compile_deepx_models.py`
  - ONNX와 calibration image를 이용해 DX-COM으로 `.dxnn`를 만든다.

## 1. 감정 ONNX 다운로드

```bash
cd ~/project
python3 scripts/download_models.py --model opencv-fer
```

선택 대안:

```bash
python3 scripts/download_models.py --model xenova-vit-emotion
python3 scripts/download_models.py --model yolov11n-face
python3 scripts/download_models.py --model yunet-face
python3 scripts/download_models.py --model face-parsing
```

## 2. DeepX DXNN 컴파일

DX-COM이 PATH에 있거나 `~/dx-all-suite/dx-compiler/venv-dx-compiler-local/bin/dxcom`에 있어야 한다.

```bash
cd ~/project
python3 scripts/compile_deepx_models.py --model opencv-fer
```

컴파일 스크립트는 `models/calibration`에 이미지가 없으면 아래 경로에서 calibration 이미지를 복사한다.

- `~/deepx_sdk/dx_app/sample`
- `~/ai_examples/gallery`
- `~/project`

YOLOv11n-face도 컴파일하려면:

```bash
python3 scripts/download_models.py --model yolov11n-face
python3 scripts/compile_deepx_models.py --model yolov11n-face
```

YOLOv11n-face를 실행할 때는 YOLOv5-face 후처리와 섞이지 않도록 `--face-kind yolov11-face`를 지정한다. `--face-kind auto`는 모델 경로에 `yolo11` 또는 `yolov11`이 들어 있으면 YOLOv11 후처리를 선택한다.

YuNet ONNX만 CPU/OpenCV DNN으로 쓸 수도 있다.

```bash
python3 scripts/download_models.py --model yunet-face
```

YuNet을 DeepX NPU에서 돌리려면 ONNX를 DXNN으로 컴파일한다.

```bash
python3 scripts/download_models.py --model yunet-face
python3 scripts/compile_deepx_models.py --model yunet-face
```

arm64 보드에서 DX-COM 컴파일이 불가능하면 외부 x86_64 컴퓨터에서 위 명령을 실행한 뒤 생성된 `.dxnn` 파일만 `~/project/models/dxnn/face_detection_yunet/` 아래로 복사한다.

Face parsing 모델을 DeepX NPU에서 돌리려면:

```bash
python3 scripts/download_models.py --model face-parsing
python3 scripts/compile_deepx_models.py --model face-parsing
```

arm64 보드에서 컴파일이 불가능하면 외부 x86_64 컴퓨터에서 생성된 `resnet18.dxnn`을 `~/project/models/dxnn/face_parsing/` 아래로 복사한다.

## 3. 카메라 실행

```bash
cd ~/project
python3 face_emotion_demo.py
```

현재 카메라가 연결되어 있지 않으면 다음처럼 종료된다.

```text
[warn] camera index 0 is not available. Skipping runtime demo.
```

카메라 오류는 의도적으로 fatal error로 처리하지 않는다.

## 4. 이미지로 검증

카메라 없이 SDK sample image로 모델 경로와 postprocess를 확인하려면:

```bash
cd ~/project
python3 face_emotion_demo.py \
  --image ~/deepx_sdk/dx_app/sample/face_sample.jpg \
  --output face_emotion_result.jpg \
  --no-window
```

## 실행 모델 경로 변경

```bash
python3 face_emotion_demo.py \
  --face-model ~/project/models/dxnn/face_detection_yolo11n/model.dxnn \
  --face-kind yolov11-face \
  --emotion-model ~/project/models/dxnn/expression/facial_expression_recognition_mobilefacenet_2022july.dxnn \
  --emotion-kind opencv-fer \
  --debug-emotion
```

YOLOv11n-face DXNN을 가져온 경우:

```bash
python3 face_emotion_demo.py \
  --face-model ~/project/models/dxnn/face_detection_yolo11n/model.dxnn \
  --face-kind yolov11-face \
  --face-threshold 0.5 \
  --debug-face
```

Xenova ViT emotion 모델을 컴파일한 경우:

```bash
python3 face_emotion_demo.py \
  --face-model ~/project/models/dxnn/face_detection_yolo11n/model.dxnn \
  --face-kind yolov11-face \
  --emotion-model ~/project/models/dxnn/expression_vit/model.dxnn \
  --emotion-kind xenova-vit \
  --debug-emotion
```

YuNet face detector를 쓰는 경우:

```bash
python3 face_emotion_demo.py \
  --face-kind yunet \
  --emotion-model ~/project/models/dxnn/expression/facial_expression_recognition_mobilefacenet_2022july.dxnn \
  --emotion-kind opencv-fer \
  --debug-face
```

YuNet DXNN을 DeepX NPU에서 쓰는 경우:

```bash
python3 face_emotion_demo.py \
  --face-kind yunet-dxnn \
  --face-model ~/project/models/dxnn/face_detection_yunet/face_detection_yunet_2023mar.dxnn \
  --emotion-model ~/project/models/dxnn/expression/facial_expression_recognition_mobilefacenet_2022july.dxnn \
  --emotion-kind opencv-fer \
  --debug-face
```

Face parsing overlay까지 함께 보는 경우:

```bash
python3 face_emotion_demo.py \
  --face-kind yunet-dxnn \
  --face-model ~/project/models/dxnn/face_detection_yunet/face_detection_yunet_2023mar.dxnn \
  --parsing-model ~/project/models/dxnn/face_parsing/resnet18.dxnn \
  --emotion-model ~/project/models/dxnn/expression/facial_expression_recognition_mobilefacenet_2022july.dxnn \
  --emotion-kind opencv-fer \
  --debug-face \
  --debug-parsing
```

5-point landmark와 face parsing mask를 기준으로 입꼬리/눈꼬리/볼 영역을 변형하며 `happy` score를 높이는 feedback loop를 켜는 경우:

```bash
python3 face_emotion_demo.py \
  --face-kind yunet-dxnn \
  --face-model ~/project/models/dxnn/face_detection_yunet/face_detection_yunet_2023mar.dxnn \
  --parsing-model ~/project/models/dxnn/face_parsing/resnet18.dxnn \
  --emotion-model ~/project/models/dxnn/expression/facial_expression_recognition_mobilefacenet_2022july.dxnn \
  --emotion-kind opencv-fer \
  --autotune-happy \
  --autotune-save-dir ~/project/autotune_best \
  --debug-autotune
```

카메라 모드에서 `--autotune-happy`를 켜면 실시간 카메라 화면을 계속 처리하지 않는다. 첫 얼굴을 찾는 순간 카메라 capture를 닫고, 고정된 얼굴 crop에 대해 `before`, `candidate`, `best` 패널을 갱신하면서 auto-tuning 과정을 시각화한다. 화면 갱신 속도는 `--autotune-visualize-delay`로 조정한다.

YuNet 모델 경로를 직접 지정하려면:

```bash
python3 face_emotion_demo.py \
  --face-model ~/project/models/onnx/face_detection_yunet/face_detection_yunet_2023mar.onnx \
  --face-kind yunet
```

YuNet DXNN의 파일명이 compiler 버전에 따라 다르면 실제 파일명을 `--face-model`에 넘긴다.

## 주의사항

- `YOLOV5S_Face-1.dxnn`는 5-point landmark를 출력하므로 기본값은 landmark alignment를 수행한다.
- `YuNet`과 `YuNet DXNN`은 5-point landmark를 출력하므로 기본값은 landmark alignment를 수행한다.
- `YOLOv11n-face`는 bbox만 출력하므로 감정 모델 입력은 자동으로 bbox crop을 사용한다.
- `--no-align`을 주면 bbox crop만 사용한다.
- `--no-parsing`을 주면 face parsing overlay를 끈다. 기본 parsing 모델 경로가 없으면 warning만 출력하고 overlay 없이 계속 실행한다.
- Face parsing은 bbox 주변을 `--parsing-margin`만큼 넓힌 정사각 crop에 적용한다. 기본값은 `0.35`이며, 머리카락 mask가 잘리면 값을 올린다.
- `--parsing-alpha`로 부위별 mask 오버레이 투명도를 조정한다.
- `--autotune-happy`를 주면 색조 변경 대신 입 중앙을 고정한 입꼬리 올림/내림, 볼 올리기, 눈꼬리 올리기, 눈웃음 squint 같은 local warp 후보를 적용하고 감정 모델의 `happy` 확률이 높아지는 방향으로 greedy search를 수행한다. 입 변형은 좌우 입꼬리가 하나의 2차 곡선 필드로 함께 움직이도록 처리하며, 코 주변은 보호 anchor로 displacement를 억제한다.
- `--autotune-iters`, `--autotune-patience`, `--autotune-min-delta`로 feedback search 종료 조건을 조정한다.
- 기본 `--autotune-iters`는 `8`이다. `happy`가 `--autotune-low-score-threshold` 이하이면 plateau가 잡혀도 곧바로 멈추지 않고, `--autotune-min-steps` 이상까지 더 강한 표정 변형을 probe한다.
- 카메라 모드에서 `--autotune-happy`가 켜져 있으면 첫 얼굴 인식 후 frozen frame으로 전환하며, 카메라 입력을 계속 받지 않는다.
- `--autotune-visualize-delay`로 `candidate` 변형 결과를 보여주는 간격을 millisecond 단위로 조정한다.
- happy score가 더 이상 충분히 올라가지 않거나 search budget을 다 쓰면, 그 시점의 원본 얼굴 crop과 best 변형 얼굴 crop을 `--autotune-save-dir` 아래 `happy_best_*_before.png`, `happy_best_*_after.png` 쌍으로 저장한다. 카메라 모드에서는 `--autotune-save-interval`로 저장 간격을 제한한다.
- `yunet-dxnn`은 정적 320x320 입력을 기준으로 letterbox resize 후 NPU inference를 수행하고 결과 좌표를 원본 프레임으로 되돌린다.
- `yunet-dxnn`은 DX-COM 결과에 `cpu_0` 서브그래프가 남을 수 있어 코드에서 ORT CPU task를 자동 활성화한다. 이를 끄면 sigmoid/reshape 전 raw NPU 출력이 후처리되어 허공 검출이 생길 수 있다.
- `yunet-dxnn`은 기본 score 계산에 OpenCV YuNet 원본 방식인 `sqrt(cls * obj)`를 사용한다. DXNN에서 얼굴이 너무 많이 잡히면 `--face-threshold 0.30`부터 올려 본다. `obj` 점수만 쓰려면 `--yunet-dxnn-score-mode obj`를 지정한다.
- OpenCV FER ONNX 원본은 공식 wrapper 기준 RGB 변환 후 `(x / 255 - 0.5) / 0.5` 정규화와 NCHW blob 입력을 사용한다.
- DeepX로 컴파일된 OpenCV FER DXNN은 현재 `UINT8 [1,112,112,3]` 입력으로 노출되므로 기본 `--emotion-layout auto`가 HWC 입력을 선택한다.
- Xenova ViT는 `FLOAT32 NCHW` 정규화 입력을 사용한다. CPU subgraph가 포함되어 있어 코드에서 `--use-ort`를 자동 활성화한다.
- 감정 모델 입력 layout이 맞지 않으면 `--debug-emotion`으로 입력/출력 통계를 확인하고 `--emotion-layout hwc|nhwc|nchw`를 바꿔 비교한다.
- `--exclude-neutral`을 주면 neutral 확률을 제외하고 나머지 감정 확률을 재정규화해 top-1/top-3를 표시한다.
- DX-COM 컴파일 결과 파일명은 compiler 버전에 따라 ONNX stem을 따르는 경우가 많다. 실제 생성된 `.dxnn` 파일명을 확인한 뒤 `--emotion-model`에 넘긴다.

## YuNet 컴파일 참고

- YuNet ONNX는 입력 shape만 고정하고 중간 tensor shape metadata는 제거해서 static ONNX를 만든다. `onnx.shape_inference`가 중간 `value_info`를 잘못 채우면 DX-COM에서 `source:{1,16,160,160} target:{1,16,320,320}` 같은 shape merge 충돌이 날 수 있다.
- 이 경우 `scripts/compile_deepx_models.py --model yunet-face`를 다시 실행해 `models/onnx_static/face_detection_yunet/face_detection_yunet_2023mar.onnx`를 새로 생성한 뒤 컴파일한다.
