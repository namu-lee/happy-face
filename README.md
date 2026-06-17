# Happy Face Camera Pipeline

카메라 입력 얼굴을 감지하고, 표정 모델의 `happy` 점수가 올라가는 방향으로 얼굴 crop을 변형한 뒤 원본/적용 결과를 나란히 출력하는 DeepX 실행 프로젝트다.

## 현재 파이프라인

`src/main.py`가 메인 엔트리다.

1. `YOLOV5S_Face-1.dxnn`으로 얼굴 bbox와 5-point landmark를 찾는다.
2. `3ddfa_v2_mobilnet0.5_120x120.dxnn`과 BFM decoder로 68-point landmark를 만든다.
3. landmark 기반 mesh warp로 입꼬리, 볼, 눈 주변을 변형한다.
4. `facial_expression_recognition_mobilefacenet_2022july.dxnn`으로 aligned face의 `happy` 점수를 평가한다.
5. 왼쪽은 원본, 오른쪽은 변형 결과를 표시한다. 각 pane 상단에 happy score가 표시된다.

## 필요한 모델 파일

아래 파일이 있어야 한다.

```text
models/face_detection/YOLOV5S_Face-1.dxnn
models/face_landmark_detection/3ddfa_v2_mobilnet0.5_120x120.dxnn
models/face_landmark_detection/bfm_noneck_v3.pkl
models/face_landmark_detection/param_mean_std_62d_120x120.pkl
models/expression_recognition/facial_expression_recognition_mobilefacenet_2022july.dxnn
```

## 실행

프로젝트용 실행 스크립트는 고정 강도와 balanced preset을 사용한다.

```bash
./scripts/run.sh --camera /dev/video0 --output /tmp/happy_cam.avi --no-window --show-debug
```

`scripts/run.sh`는 내부적으로 다음 옵션을 붙인다.

```text
--fixed-strength 0.35 --allow-score-drop --preset balanced
```

`src/main.py`를 직접 실행하면 기본 preset은 `smooth`다.

```bash
/home/orangepi/dx-all-suite/dx-runtime/venv-dx-runtime/bin/python src/main.py \
  --camera /dev/video0 \
  --output /tmp/happy_cam.avi \
  --no-window --show-debug
```

## Presets

- `--preset smooth`: 기본값. FPS 안정성을 우선한다.
- `--preset balanced`: happy search 후보를 더 넓혀 품질과 속도를 절충한다.
- `--preset quality`: happy score 탐색을 더 자주 수행한다. 끊김이 늘 수 있다.
- `--preset manual`: preset 덮어쓰기를 사용하지 않는다.

강도만 조절하려면:

```bash
./scripts/run.sh --fixed-strength 0.5
```

항상 같은 강도로 변형하려면:

```bash
./scripts/run.sh --fixed-strength 0.35 --allow-score-drop
```

## 문제 확인

카메라가 열리지 않으면 점유 프로세스를 확인한다.

```bash
fuser /dev/video0
ps -fp <PID>
```

주기적 끊김을 확인하려면:

```bash
./scripts/run.sh --profile-timing --profile-threshold-ms 80
```

모델 선택 배경은 [docs/model_recommendation.md](docs/model_recommendation.md)를 참고한다.
