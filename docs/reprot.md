# Happy Face Camera Pipeline 발표 요약

## 1. 프로젝트 목표

카메라 입력에서 얼굴을 실시간으로 감지하고, 해당 얼굴이 더 `happy`하게 보이도록 변형한 뒤 처리 결과를 영상으로 출력하는 시스템을 구현했다.

## 2. 현재 파이프라인

| 단계 | 실행 위치 | 설명 |
| --- | --- | --- |
| 입력/전처리 | CPU | 카메라 프레임을 읽고 모델 입력에 맞게 crop, resize, 정렬한다. |
| 얼굴 검출 | NPU | YOLOv5-face-s 계열 모델로 얼굴 bbox와 5-point landmark를 찾는다. |
| 검출 후처리 | CPU | decode, confidence filtering, NMS로 최종 얼굴을 선택한다. |
| 3D 얼굴 추정 | NPU | TDDFA_V2_MobileNet05가 3DMM parameter를 추론한다. |
| landmark 복원 | CPU | BFM decoder가 3DMM parameter를 68-point landmark로 변환한다. |
| 얼굴 변형 | CPU | landmark 기준으로 입꼬리, 볼, 눈 주변을 이동시켜 mesh warp를 적용한다. |
| happy score 평가 | NPU | Facial Expression Recognition MobileFaceNet이 감정 확률을 계산한다. |
| 후보 평가/선택 | CPU + NPU | CPU가 변형 후보를 만들고, NPU가 각 후보의 happy score를 평가한다. |
| 영상 출력 | CPU | 선택된 변형 결과를 프레임에 반영해 영상으로 출력한다. |

3DMM parameter는 얼굴의 3D 형태, 표정, 자세를 압축한 수치 벡터다. Landmark는 눈, 코, 입, 턱선 등 얼굴 구조를 대표하는 기준점이며, 5-point는 정렬, 68-point는 변형 기준으로 사용한다.

## 3. 구현한 기능

- 얼굴 검출과 landmark 추론 결과를 일정 프레임 동안 재사용해 NPU inference 호출 빈도를 줄였다.
- 여러 smile 변형 패턴과 강도 후보를 만들고, expression recognition 모델의 happy score로 최적 후보를 선택한다.
- 탐색이 없는 프레임에서는 직전 최적 변형값을 재사용해 처리 시간을 줄인다.
- 후보 탐색은 백그라운드 thread에서 수행해 프레임 출력 루프의 blocking을 줄였다.
- 후보 평가 사이에 짧은 yield를 두어 CPU 후처리와 NPU inference가 한 번에 몰리는 현상을 완화했다.
