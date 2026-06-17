# 모델 추천 및 현재 구성

작성 기준: 2026-06-17

## 목표

카메라 입력을 받아 얼굴을 가장 `happy`하게 보이도록 변형하고, 원본/적용 결과를 영상으로 출력한다.

현재 구현은 segmentation 기반 색칠/마스크 접근을 버리고, landmark 기반 2D mesh warp와 expression feedback을 사용한다. 이유는 목표가 얼굴 부위 분할 자체가 아니라 `happy` 점수 상승이며, segmentation 모델은 latency와 메모리 복잡도를 늘리는 데 비해 현재 변형에는 필수적이지 않기 때문이다.

## 채택 모델

| 역할 | 현재 파일 | 실행 위치 | 이유 |
| --- | --- | --- | --- |
| Face detection | `models/face_detection/YOLOV5S_Face-1.dxnn` | DeepX NPU | bbox와 5-point landmark를 함께 제공한다. expression alignment에 바로 쓸 수 있다. |
| Dense landmark | `models/face_landmark_detection/3ddfa_v2_mobilnet0.5_120x120.dxnn` | DeepX NPU | 62D 3DMM param을 출력하고 BFM decoder로 68-point landmark를 만든다. mesh warp control point로 사용한다. |
| BFM decoder assets | `bfm_noneck_v3.pkl`, `param_mean_std_62d_120x120.pkl` | CPU decode | TDDFA 출력 param을 68-point landmark로 복원하는 데 필요하다. |
| Expression recognition | `models/expression_recognition/facial_expression_recognition_mobilefacenet_2022july.dxnn` | DeepX NPU | 7-class 감정 score를 빠르게 평가한다. `happy` 확률을 objective로 사용한다. |

## 현재 파이프라인

1. YOLOv5-face가 얼굴 bbox와 5-point landmark를 검출한다.
2. 얼굴 crop을 TDDFA에 넣고 BFM decoder로 68-point landmark를 복원한다.
3. landmark 주변 control point를 만들고 piecewise affine mesh warp를 적용한다.
4. 원본/후보 crop을 5-point aligned 112x112 face로 맞춘 뒤 expression 모델에 넣는다.
5. 후보 중 `happy` score가 가장 높은 profile/variant/strength를 선택한다.
6. 카메라 출력은 왼쪽 원본, 오른쪽 변형 결과의 두 배 너비 비교 화면으로 저장/표시한다.

## Warp 전략

현재 변형은 모델이 직접 제공하는 blendshape가 아니라, TDDFA landmark를 기준으로 직접 만든 control point field다.

- `balanced`: 입꼬리, 볼, 눈 주변을 균형 있게 조정한다.
- `cheek-smile`: 볼/팔자 주변 이동을 더 크게 준다.
- `soft-broad-smile`: 입 폭과 입꼬리를 올리되 입 벌림은 줄여 artifact를 낮춘다.

`smooth` preset은 `soft-broad-smile`과 단일 candidate scale을 사용해 FPS 안정성을 우선한다. `quality` preset은 여러 profile/variant/scale을 탐색해 happy score를 더 적극적으로 올린다.

## 제외한 모델

### Face segmentation / parsing

초기 계획에는 face parsing 모델이 있었지만 현재 구현에서는 제외했다.

- 장점: 부위별 마스크를 얻을 수 있어 hair/skin/mouth 영역 편집에 유리하다.
- 단점: 추가 NPU inference와 후처리 비용이 크고, 현재 목표인 smile geometry에는 68-point landmark만으로 충분하다.
- 결론: 1차 실시간 카메라 파이프라인에서는 제외한다. 추후 색조/피부/입술 편집이 필요할 때 다시 추가한다.

### ArcFace / MobileFaceNet face recognition

ArcFace MobileFaceNet은 얼굴 identity embedding 모델이다. happy score를 주는 모델이 아니므로 현재 목표에는 맞지 않는다.

### Blendshape 모델

Blendshape 기반 모델은 자연스러운 표정 제어에는 가장 좋지만, 현재 DeepX model zoo 기준으로 바로 사용할 수 있는 DXNN blendshape 모델을 확보하지 못했다. ONNX/DXNN 모델을 확보하면 TDDFA landmark warp 대신 blendshape coefficient를 직접 조정하는 구조로 바꾸는 것이 다음 단계다.

## 대안

| 대안 | 장점 | 단점 | 판단 |
| --- | --- | --- | --- |
| YuNet | 작고 5-point landmark 제공 | 현재 YOLOv5-face DXNN이 이미 준비되어 있음 | 교체 필요 낮음 |
| YOLOv11n-face | 검출 성능 후보 | landmark가 없어 alignment가 불편함 | 현재 구조에는 부적합 |
| Xenova/ViT emotion | 높은 reported accuracy | 모델이 크고 DXNN 컴파일/latency 리스크 큼 | 비교 실험 후보 |
| Face parsing ResNet18 | 부위별 mask 제공 | 현재 geometry warp에는 불필요한 부하 | 후순위 |
| Blendshape/FaceLandmarker 계열 | 자연스러운 표정 제어 | DXNN 확보 필요, CPU fallback 가능성 | 장기 개선 후보 |

## 권장 실행 기본값

프로젝트 기본 실행 스크립트:

```bash
./scripts/run.sh --camera /dev/video0 --output /tmp/happy_cam.avi --no-window --show-debug
```

이 스크립트는 `--fixed-strength 0.35 --allow-score-drop --preset balanced`를 기본으로 붙인다.

실시간 안정성만 우선해 `smooth` preset을 쓰려면:

```bash
/home/orangepi/dx-all-suite/dx-runtime/venv-dx-runtime/bin/python src/main.py \
  --camera /dev/video0 \
  --output /tmp/happy_cam.avi \
  --no-window --show-debug \
  --preset smooth
```

happy score 탐색 우선:

```bash
./scripts/run.sh --preset quality
```

## 다음 개선 후보

1. CPU/NPU 경합을 줄이기 위해 mesh warp를 더 가벼운 ROI-only 구현으로 최적화한다.
2. 얼굴 pose가 측면일 때 happy score가 거의 오르지 않는 문제를 pose gating으로 완화한다.
3. blendshape ONNX/DXNN을 확보하면 landmark warp 대신 coefficient 기반 표정 제어로 전환한다.
4. expression 모델을 MobileFaceNet 외 후보와 비교해 점수 안정성을 검증한다.
