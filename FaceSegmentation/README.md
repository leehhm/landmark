# FGTBT 얼굴 영역 분할

[상위 설치 안내](../README.md)의 사진 모델 환경에서 실행합니다. 한 장의 얼굴 크롭이나 크롭 폴더를 입력할 수 있습니다. 원본 사진에서 얼굴을 자동 검출하는 기능은 상위 GNM 사진 모드에서 수행합니다.

```bash
python FaceSegmentation/predict.py --input "$HOME/work/input/crop.png" --output "$HOME/work/results/regions" --device cpu
```

`--device cuda`는 CUDA용 PyTorch가 필요합니다. 첫 실행 시 체크포인트 8개 조각의 결합 결과를 검증해 `checkpoints/best.pt`를 생성합니다. 다른 가중치는 `--checkpoint`로 지정하세요.

| 결과 | 읽는 방법 |
|---|---|
| `*_labels19.png` | 픽셀 값 0~18이 [클래스 번호](classes.json)인 원본 크기 마스크. 일반 이미지 뷰어에서는 거의 검게 보입니다. |
| `*_regions.png` | 클래스 색상으로 그린 지도 |
| `*_overlay.jpg` | 얼굴 사진과 색상 지도를 겹쳐 본 결과 |
| `overview.jpg` | 입력, 영역, 오버레이를 나란히 비교한 첫 페이지 |
| `metadata.json` | 각 이미지의 크기, 전처리 정보, 클래스별 픽셀 수 |

기본 미리보기에서는 목, 옷, 안경, 모자, 귀걸이, 목걸이를 배경에 합쳐 13가지 색으로 보여 줍니다. `--show-all`을 추가하면 19가지 색을 표시합니다. 원본 마스크에는 항상 19클래스의 ID 체계를 사용합니다. 출력 폴더에는 입력 사진 사본과 경로도 저장되므로 외부 공유에 주의하세요.

## 가중치와 출처

- LaPa 11클래스 모델의 공통 가중치로 초기화한 뒤 CelebAMask-HQ 19클래스로 학습한 에포크 47의 추론 모델입니다. 928개 모델 텐서를 보존했습니다. 학습 경로와 개인 예시 사진, 학습용 데이터, 재학습 스크립트는 포함하지 않았습니다.
- RGB 크롭의 비율을 유지하며 480×480 패딩과 ImageNet 정규화를 적용합니다. FGTBT의 고주파 특징과 MiT-B4 인코더를 사용하고 분할 디코더에서 19개 클래스 점수를 만듭니다.
- [FGTBT 출처와 라이선스](vendor/FGTBT/SOURCE_NOTICE.txt) 및 [NVIDIA SegFormer 라이선스](../licenses/SegFormer-LICENSE.txt)를 확인하세요. 해당 구성 요소는 비상업 연구와 평가에 사용하세요. 학습 데이터의 사용 조건은 [LaPa](https://github.com/JD-opensource/lapa-dataset)와 [CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ#dataset-agreement)에 있습니다.
