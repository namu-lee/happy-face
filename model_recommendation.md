# 모델 추천 메모

작성일: 2026-05-21

## 기획보고서 기준 요구사항

`기획보고서-1.pdf`의 흐름은 다음과 같다.

- 얼굴을 부위별로 분할한다: 눈, 코, 입, 머리카락 등.
- 부위별 마스크와 landmark를 이용해 입꼬리, 눈꼬리, 볼 영역을 변형한다.
- 조정 전후의 facial expression recognition 결과를 비교한다.
- 최종적으로 happy score가 커지는 커스터마이징 조건을 autotuning한다.

따라서 모델은 `face detection -> face parsing -> landmark/local warp -> facial expression recognition` 순서로 붙이는 구성이 가장 자연스럽다. 이 프로젝트에서는 Rockchip RK3588 내장 NPU가 아니라 M.2에 장착된 DEEPX DX-M1 계열 NPU를 사용한다. 모델은 Hugging Face ONNX 파일을 기준으로 확보하고, DeepX `DX-COM`으로 `DXNN` 포맷으로 컴파일해 실행하는 흐름을 전제로 한다.

## DeepX NPU 4GB DRAM 기준

대상 NPU는 DX-M1 M.2 모듈 기준으로 전용 LPDDR5 4GB, 실사용 상태 출력 기준 약 3.92GiB NPU memory를 갖는다. DeepX 공식/문서 기준 DX-M1은 INT8 25TOPS, ONNX/PyTorch/TensorFlow/Keras 입력 모델을 지원하고, SDK는 ONNX와 설정 파일을 NPU 실행용 `DXNN` 모델로 컴파일한다.

파라미터 메모리만 단순 계산하면 다음과 같다.

| Precision | 파라미터 1개당 메모리 | 3.92GiB 이론상 최대 파라미터 |
| --- | ---: | ---: |
| FP32 | 4 bytes | 약 1.05B params |
| FP16 | 2 bytes | 약 2.10B params |
| INT8 | 1 byte | 약 4.21B params |

하지만 실제 NPU DRAM은 파라미터만 저장하는 공간이 아니다. activation tensor, input/output buffer, compiler가 생성하는 중간 buffer, runtime overhead가 같이 올라간다. 따라서 이 프로젝트에서는 다음 기준으로 제한한다.

- 기본 배포 precision: DeepX Q-Lite/Q-Pro INT8
- 단일 vision 모델 권장 상한: 100M params 이하
- 동시에 올리는 전체 모델 권장 상한: 200M params 이하
- 1차 구현 목표: 전체 20M params 이하

이 기준이면 4GB DRAM에서 파라미터 메모리 자체는 병목이 아니다. 실제 리스크는 `DX-COM` 컴파일 가능 여부, unsupported ONNX op, segmentation 모델의 큰 activation buffer, 후처리 출력 tensor 수다. 특히 불필요한 per-layer feature map output은 DeepX 쪽에서도 메모리 사용량과 copy 비용을 늘리는 패턴이므로, ONNX export 후 최종 output만 남기는지 확인해야 한다.

## 권장 모델 파라미터 예산

| 역할 | 권장 모델 | 추정 파라미터 | INT8 weight | FP16 weight | FP32 weight | 판정 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Face parsing | `PayamFard123/dermaintel-face-parsing` / `resnet18.onnx` | 약 11.2M | 약 11MB | 약 22MB | 약 45MB | 사용 권장 |
| Facial expression | `opencv/facial_expression_recognition` / MobileFaceNet ONNX | 약 1.2M 이하 추정 | 약 1-2MB | 약 2-3MB | 약 5MB | 사용 권장 |
| Facial expression 대안 | `Xenova/facial_emotions_image_detection` / ViT-base ONNX | 85.8M | 약 87MB | 약 172MB | 약 343MB | 품질 비교 후보 |
| Face detection | `opencv/face_detection_yunet` / YuNet ONNX | 약 0.1M 이하 추정 | 1MB 미만 | 1MB 미만 | 1MB 미만 | 사용 권장 |
| Face detection 대안 | `AdamCodd/YOLOv11n-face-detection` / YOLO11n ONNX | 약 2.6M | 약 3MB | 약 5MB | 약 10MB | 검출 성능 우선 시 후보 |
| 합계 | 3-model pipeline | 약 13M 내외 | 약 13-15MB | 약 25-30MB | 약 50-55MB | 4GB 대비 충분 |

정확한 파라미터 수는 모델 다운로드 후 ONNX initializer를 합산해서 확인한다. 현재 단계에서는 공개된 모델 크기와 원본 구현의 파라미터 정보를 기준으로 산정했다. 4GB NPU DRAM에 맞추는 관점에서는 기존 1순위 조합을 유지해도 충분히 작다. YuNet 대신 YOLOv11n-face를 써도 전체는 약 15M params 내외라 1차 구현 목표인 20M params 이하에 들어온다. OpenCV MobileFaceNet 대신 Xenova ViT emotion 모델을 쓰면 전체는 약 97M params 수준이므로 4GB DRAM에는 들어가지만, 1차 구현 목표인 20M params는 넘는다.

## 1순위 조합

### Face parsing: `PayamFard123/dermaintel-face-parsing`

- 다운로드 파일: `resnet18.onnx`
- 형식: ONNX
- 구조: BiSeNet + ResNet-18 backbone
- 입력: 512x512 RGB
- 클래스: 19개 얼굴 부위
- 라이선스: MIT
- 링크: https://huggingface.co/PayamFard123/dermaintel-face-parsing

이 모델을 추천하는 이유는 보고서에서 필요한 부위가 거의 그대로 들어 있기 때문이다. 주요 label은 `skin`, `l_brow`, `r_brow`, `l_eye`, `r_eye`, `nose`, `mouth`, `u_lip`, `l_lip`, `hair` 등이다. 현재 구현에서는 색조 변경보다 표정 확률에 직접 영향을 주는 입/눈/볼 local warp의 기준 영역을 잡는 데 사용한다.

주의할 점은 입력 전처리를 원본 BiSeNet 계열과 맞추는 것이다. 원본 구현은 BGR 이미지를 RGB로 바꾸고 512x512로 resize한 뒤, ImageNet mean/std로 normalize하는 ONNX Runtime 예제를 제공한다.

### Facial expression recognition: `opencv/facial_expression_recognition`

- 다운로드 파일: `facial_expression_recognition_mobilefacenet_2022july.onnx`
- 대체 파일: `facial_expression_recognition_mobilefacenet_2022july_int8.onnx`, `facial_expression_recognition_mobilefacenet_2022july_int8bq.onnx`
- 형식: ONNX
- 구조: MobileFaceNet backbone
- 입력: OpenCV Zoo 래퍼 기준 112x112 aligned face
- 출력 클래스: `angry`, `disgust`, `fearful`, `happy`, `neutral`, `sad`, `surprised`
- 평가: 모델 카드 기준 RAF-DB accuracy 88.27%
- 라이선스: Apache-2.0
- 링크: https://huggingface.co/opencv/facial_expression_recognition

이 프로젝트의 목적이 “얼굴 부위 변형 조건에 따라 happy 등 감정 분류가 어떻게 바뀌는지 측정”이므로, expression 모델은 정확도보다도 빠른 반복 inference와 안정적인 score 비교가 중요하다. OpenCV Zoo 모델은 YuNet face detector와 함께 쓰는 데모 코드가 있고, DeepX 배포 전 CPU/ONNX Runtime 기준 baseline을 잡기에도 단순하다.

초기 정확도 검증은 FP32 ONNX 파일로 하고, DeepX NPU 배포 단계에서는 `DX-COM`의 Q-Lite INT8을 기본값으로 둔다. accuracy drop이 크면 Q-Pro를 비교한다.

### Face detection 보조 모델: `opencv/face_detection_yunet`

- 다운로드 파일: `face_detection_yunet_2023mar.onnx`
- 대체 파일: `face_detection_yunet_2023mar_int8.onnx`, `face_detection_yunet_2023mar_int8bq.onnx`
- 형식: ONNX
- 크기: FP32 약 233KB
- 역할: 얼굴 bbox 및 5-point landmark 검출
- 라이선스: MIT
- 링크: https://huggingface.co/opencv/face_detection_yunet

표정 인식 모델은 얼굴 crop/alignment가 중요하다. YuNet은 OpenCV facial expression demo에서도 함께 사용되며, 5-point landmark를 제공하므로 112x112 aligned face를 만들기 쉽다.

YuNet을 쓰는 주된 이유는 파라미터 수가 아니라 landmark다. 아래 YOLOv11n-face 모델은 검출 AP가 더 높고 4GB DRAM에도 충분히 작지만, bbox만 출력하므로 표정 인식용 5-point alignment를 별도 landmark 모델이나 heuristic crop으로 해결해야 한다.

## 다운로드 명령 예시

아직 실제 다운로드는 하지 않았다. 적용 단계에서 아래처럼 `project/models` 아래에 받으면 된다.

```bash
mkdir -p models/face_parsing models/expression models/face_detection

huggingface-cli download PayamFard123/dermaintel-face-parsing \
  resnet18.onnx \
  --local-dir models/face_parsing

huggingface-cli download opencv/facial_expression_recognition \
  facial_expression_recognition_mobilefacenet_2022july.onnx \
  --local-dir models/expression

huggingface-cli download opencv/face_detection_yunet \
  face_detection_yunet_2023mar.onnx \
  --local-dir models/face_detection

# 선택 대안: YOLOv11n face detector
huggingface-cli download AdamCodd/YOLOv11n-face-detection \
  model.onnx \
  --local-dir models/face_detection_yolo
```

Python에서 바로 받는다면:

```python
from huggingface_hub import hf_hub_download

hf_hub_download(
    repo_id="PayamFard123/dermaintel-face-parsing",
    filename="resnet18.onnx",
    local_dir="models/face_parsing",
)
hf_hub_download(
    repo_id="opencv/facial_expression_recognition",
    filename="facial_expression_recognition_mobilefacenet_2022july.onnx",
    local_dir="models/expression",
)

# 선택 대안: ViT-base emotion classifier
hf_hub_download(
    repo_id="Xenova/facial_emotions_image_detection",
    filename="onnx/model.onnx",
    local_dir="models/expression_vit",
)
hf_hub_download(
    repo_id="opencv/face_detection_yunet",
    filename="face_detection_yunet_2023mar.onnx",
    local_dir="models/face_detection",
)

# 선택 대안: YOLOv11n face detector
hf_hub_download(
    repo_id="AdamCodd/YOLOv11n-face-detection",
    filename="model.onnx",
    local_dir="models/face_detection_yolo",
)
```

다운로드 후 파라미터 수는 아래 방식으로 확인한다.

```python
import onnx
from math import prod

model = onnx.load("models/face_parsing/resnet18.onnx", load_external_data=False)
params = sum(prod(t.dims) for t in model.graph.initializer)
print(f"{params / 1_000_000:.2f}M params")
print(f"INT8 weights: {params / 1024**2:.1f} MiB")
print(f"FP16 weights: {params * 2 / 1024**2:.1f} MiB")
print(f"FP32 weights: {params * 4 / 1024**2:.1f} MiB")
```

## 적용 파이프라인

1. YuNet으로 얼굴 bbox와 5개 landmark를 검출한다.
2. 같은 얼굴 영역을 face parsing 모델 입력용으로 512x512 변환한다.
3. parsing 결과에서 원하는 class mask를 뽑는다.
4. 5-point landmark와 parsing mask를 이용해 얼굴 crop에 local warp를 적용한다.
   - `mouth`, `u_lip`, `l_lip`: 입 중앙 고정, 입꼬리 올림/내림을 하나의 2차 곡선 필드로 적용
   - `l_eye`, `r_eye`: 눈꼬리 올리기, 눈웃음 squint
   - `skin`/볼 주변: cheek lift
5. 변형 결과를 YuNet landmark 기준으로 112x112 align한다.
6. OpenCV facial expression 모델로 7-class score를 얻는다.
7. 원본 score와 변형 score의 차이를 기록하고, `happy` score를 objective로 autotuning한다.

## 대안 모델

### `Xenova/facial_emotions_image_detection`

- 링크: https://huggingface.co/Xenova/facial_emotions_image_detection
- 원본 모델: https://huggingface.co/dima806/facial_emotions_image_detection
- 역할: face detector가 아니라 7-class image classification emotion 모델이다.
- 구조: `google/vit-base-patch16-224-in21k` 기반 ViT image classifier
- 입력: 224x224 RGB, rescale `1/255`, mean/std 각각 `[0.5, 0.5, 0.5]`
- 출력 label: `sad`, `disgust`, `angry`, `neutral`, `fear`, `surprise`, `happy`
- 파라미터: 원본 모델 카드 기준 85.8M params
- 파일: `onnx/model.onnx` 약 343MB, `onnx/model_fp16.onnx` 약 172MB, `onnx/model_uint8.onnx` 약 86.9MB, `onnx/model_quantized.onnx` 약 87.5MB, q4 계열 약 50-57MB
- 평가: 원본 모델 카드 기준 accuracy 약 90.92%
- 장점: reported accuracy가 높고, `happy` score를 포함한 7-class 감정 분류라 프로젝트 목적에는 맞는다. 4GB DRAM 기준으로도 파라미터 메모리는 문제가 되지 않는다.
- 단점: OpenCV MobileFaceNet FER보다 약 70배 이상 크고, ViT 구조라 `MatMul`, `Softmax`, `LayerNorm` 계열 패턴, `Erf` 기반 GELU 등이 DeepX compiler에서 걸릴 가능성이 더 크다. 입력도 112x112가 아니라 224x224라 preprocessing과 latency 비용이 늘어난다.
- 적용 메모: detector는 별도로 필요하다. YuNet이나 YOLOv11n-face로 얼굴 영역을 잡은 뒤 224x224로 crop/resize해서 넣는다.
- DeepX 적용 메모: DX-COM Q-Lite/Q-Pro 검증은 우선 FP32 `onnx/model.onnx`로 시도한다. `model_uint8.onnx`, `model_quantized.onnx`, q4 계열은 Transformers.js 배포용 양자화 파일이라 DX-COM 호환성은 별도 확인이 필요하다.
- 결론: 대체 사용은 가능하다. 다만 1차 NPU 구현 기본값으로는 MobileFaceNet이 더 안전하고, Xenova ViT 모델은 accuracy 비교용 또는 성능 여유가 확인된 후의 후보로 두는 편이 좋다.

### `AdamCodd/YOLOv11n-face-detection`

- 링크: https://huggingface.co/AdamCodd/YOLOv11n-face-detection
- 파일: `model.onnx` 약 10.6MB, `model_fp16.onnx` 약 5.36MB, `model_nms.onnx` 약 10.6MB
- 구조: Ultralytics YOLO11n 기반, 1-class face detector
- 입력: 640x640
- 학습 데이터: WIDER FACE
- 평가: Easy AP 0.942, Medium AP 0.921, Hard AP 0.810
- 라이선스: Apache-2.0
- 파라미터 예산: YOLO11n 계열 약 2.6M params로, INT8 weight는 약 3MB 수준이다.
- 장점: YuNet보다 WIDER FACE hard split AP가 높고, 여러 얼굴/작은 얼굴 검출에는 더 유리할 가능성이 크다.
- 단점: YuNet처럼 5-point landmark를 주지 않는다. OpenCV facial expression 모델에 넣을 112x112 aligned face를 만들려면 별도 face landmark 모델을 추가하거나 bbox 기반 crop으로 타협해야 한다.
- DeepX 적용 메모: `model_nms.onnx`는 NMS op가 NPU compiler에서 걸릴 수 있으므로 1차로는 `model.onnx` 또는 `model_fp16.onnx`를 컴파일하고, NMS는 CPU 후처리로 두는 편이 안전하다.
- 결론: 4GB NPU DRAM 관점에서는 충분히 작다. 검출 성능이 중요하면 좋은 대안이지만, 표정 인식 alignment까지 포함한 1차 구현에서는 YuNet이 더 단순하다.

### `sadzip/EasyPortrait-ONNX`

- 링크: https://huggingface.co/sadzip/EasyPortrait-ONNX
- 장점: 여러 face parsing/portrait segmentation ONNX 파일이 있고, `bisenet_fp.onnx`는 약 13.4MB로 가볍다.
- 단점: face parsing label이 `skin`, brow, eye, lips, teeth 중심이라 `nose`, `hair`가 빠진다.
- 결론: 피부/눈/입술 중심의 빠른 데모에는 좋지만, 보고서의 “코, 머리카락 포함 부위별 커스터마이징”에는 1순위로 두기 어렵다.

### `Xenova/face-parsing`

- 링크: https://huggingface.co/Xenova/face-parsing
- 장점: SegFormer 기반 ONNX/quantized 모델이 있고, 원 모델은 CelebAMask-HQ 기반 19-class label을 제공한다. 원 모델은 약 84.6M parameters로, INT8 weight만 보면 약 85MB 수준이라 4GB DRAM에는 들어간다.
- 단점: BiSeNet ResNet-18보다 훨씬 무겁고, transformer/segmentation 계열이라 activation buffer와 compiler op 호환성 리스크가 더 크다. 라이선스도 연구/교육 목적 쪽에 가깝다.
- 결론: 4GB DRAM에는 들어가지만 1차 구현 모델로는 과하다. BiSeNet 결과가 부족할 때 품질 비교 후보로만 둔다.

## 최종 선택

첫 구현은 아래 3개만 받는 것을 권장한다.

1. `PayamFard123/dermaintel-face-parsing`의 `resnet18.onnx`
2. `opencv/facial_expression_recognition`의 `facial_expression_recognition_mobilefacenet_2022july.onnx`
3. `opencv/face_detection_yunet`의 `face_detection_yunet_2023mar.onnx`

이 조합은 부위별 mask 실험과 happy score autotuning이라는 보고서 목적에 잘 맞고, 모두 Hugging Face에서 ONNX로 받을 수 있다.

## 현재 구현 상태

- `scripts/download_models.py --model face-parsing`으로 `PayamFard123/dermaintel-face-parsing`의 `resnet18.onnx`를 `models/onnx/face_parsing/resnet18.onnx`에 받는다.
- `scripts/compile_deepx_models.py --model face-parsing`으로 `models/dxnn/face_parsing/resnet18.dxnn` 생성을 시도한다.
- `face_emotion_demo.py`는 detection된 bbox 주변을 `--parsing-margin`만큼 넓혀 face parsing을 수행하고, 결과 class map을 기존 OpenCV 시각화 창에 반투명 mask로 오버레이한다.
- 기본 모델 경로에 parsing DXNN이 없으면 warning만 출력하고 기존 face detection + emotion 파이프라인은 계속 실행한다. 강제로 끄려면 `--no-parsing`을 사용한다.
- `--autotune-happy` 옵션을 켜면 색조/필터 후보 대신 입 중앙을 고정한 입꼬리 올림/내림, 볼 올리기, 눈꼬리 올리기, 눈웃음 squint 같은 local warp 후보를 적용하고, OpenCV FER 모델의 `happy` 확률이 올라가는 방향으로 greedy feedback search를 수행한다. 입 변형은 `~` 형태가 생기지 않도록 좌우 방향의 단일 2차 곡선 field로 만들고, 코 주변은 보호 anchor를 둬서 warp 영향이 번지는 것을 줄인다.
- `happy` score가 0에 가까운 구간에서는 조기 plateau를 막기 위해 별도 search cursor로 더 강한 변형을 계속 probe한다. 기본값은 `--autotune-iters 8`, `--autotune-min-steps 4`, `--autotune-low-score-threshold 0.02`다.
- 카메라 모드에서는 첫 얼굴을 인식한 뒤 카메라 입력을 닫고, frozen face crop의 `before`, `candidate`, `best` 패널을 갱신하면서 auto-tuning 과정을 보여준다.
- search가 plateau에 도달하거나 iteration budget을 모두 사용하면 원본 얼굴 crop과 best happy score를 만든 변형 얼굴 crop을 `autotune_best/happy_best_*_before.png`, `autotune_best/happy_best_*_after.png` 쌍으로 저장한다.
