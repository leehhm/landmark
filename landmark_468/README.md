# 468점 얼굴 랜드마크 추론

정사각형 얼굴 크롭 한 장에서 468점의 좌표와 미리보기 이미지를 만듭니다. 얼굴 검출이 필요한 원본 사진은 상위 폴더의 GNM 사진 모드 또는 BlazeFace29를 사용해 얼굴을 먼저 찾습니다.

[상위 설치 안내](../README.md)에서 사진용 의존성을 설치한 뒤 저장소 루트에서 실행하세요. 결과 경로에는 새 폴더를 지정합니다.

```bash
python landmark_468/predict.py --input "$HOME/work/input/crop.png" --output "$HOME/work/results/points"
```

- `landmarks.png`는 가시성 필터 없이 모든 예측을 그립니다. 화면 밖의 점은 그림에서 잘릴 수 있습니다.
- `points.csv`의 순서는 0~467입니다. `x_px`와 `y_px`는 EXIF 방향을 반영한 크롭의 왼쪽 위가 원점입니다. `z_model`은 모델이 낸 세 번째 성분이고 실제 거리 단위는 확인되지 않았습니다.
- GNM 사진 정합에는 앞의 두 성분만 사용합니다. CT에서 계산하는 68점은 별도의 GNM 표면 좌표입니다.

모델은 RGB 256×256 입력을 0~1로 정규화해 MobileNetV3-Large 특징 추출기, 1×1 합성곱, 다층 퍼셉트론을 거쳐 468×3 값을 출력합니다. 이 입력 규칙은 현재 정합 코드에서 사용한 방식입니다.

`model_best_pt.py`는 제공된 체크포인트와 ONNX 그래프에 맞춘 추론 구현입니다. 에포크 21의 가중치 텐서 318개를 그대로 유지하고 옵티마이저와 스케줄러 상태를 제거했습니다. 처음 실행할 때 두 조각을 `best.pt`로 복원합니다. 직접 로더를 호출하려면 먼저 저장소 루트에서 `python prepare_weights.py`를 실행하세요.

원래 학습 자료와 학습 코드, 별도의 가중치 라이선스 정보는 제공되지 않았습니다. 이 패키지에서는 468점 모델의 재학습을 지원하지 않습니다.

## 가시점만 따로 표시하기

예측 명령에 `--view left_half`를 추가하면 `visible.png`와 `visibility.csv`도 저장합니다. 선택할 수 있는 방향은 `front`, `left_half`, `left_profile`, `right_half`, `right_profile`, `up`입니다. 방향은 자세 추정의 초기값과 허용 범위를 정합니다. 전체 좌표와 원래 점 번호는 유지합니다.

[MediaPipe 표준 얼굴](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/cc/vision/face_geometry/data/canonical_face_model.obj)의 468개 점과 같은 순서를 가정하고 예측 XY에 평균 얼굴을 맞춥니다. 뒤를 향한 표면이나 다른 삼각형 뒤에 놓인 점을 숨깁니다. 실제 피부 형상과 개인차, 머리카락이나 안경에 의한 가림은 판별하지 않습니다. 정합용 원본 좌표에는 이 필터를 적용하지 않습니다. [MediaPipe 라이선스](../licenses/MediaPipe-LICENSE.txt)
