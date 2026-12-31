# BlazeFace29 검출과 학습

저장소 루트에서 [사진 환경](../../README.md)을 설치합니다. 아래 명령은 `mediapipe/blazeface29`에서 실행합니다.

```bash
cd mediapipe/blazeface29
python -m unittest test_epoch_resume test_mixed test_model
python predict.py --images "$HOME/work/input/photo.jpg" --output "$HOME/work/results/detector"
```

`predict.py`는 기본으로 [학습된 검출기](../../models/blazeface29.pt)를 사용합니다. 검출 점수 기본 임계값은 0.7입니다. 그림과 JSON에 얼굴 박스, 검출 점수, [순서가 고정된 29점](schema.py)을 기록합니다. `--numbers`로 점 번호를 표시할 수 있습니다.

## 학습 데이터 준비

학습용 이미지와 주석은 저장소에 포함하지 않습니다. 사용할 권한이 있는 데이터셋을 저장소 밖에 준비하세요. 파일 목록은 `prepare_multi.py`의 `all_records`에서 읽습니다.

| 데이터 폴더 | 필요한 항목 |
|---|---|
| `300W/` | `train.tsv`, `test.tsv`, `test_ibug.tsv`의 첫 열에 상대 이미지 경로, 해당 이미지와 같은 이름의 .pts |
| `300W_LP/` | AFW, HELEN, IBUG, LFPW 이미지와 `landmarks/<하위 폴더>/*_pts.mat` |
| `AFLW/AFLW2000/` | 이미지와 같은 이름의 .mat |
| `WFLW/` | `WFLW_images/` 및 `WFLW_annotations/list_98pt_rect_attr_train_test/`의 train, test 주석 |

300W는 원본 사진에서 파생된 그룹의 분할을 확인하는 데 사용하며, 최종 학습 대상에서 제외합니다. 얼굴 검출에 실패한 표본과 WFLW의 `occlusion=1` 표본도 제외합니다. 전체 준비 경로에서는 안경·수염에 대한 수동 검수를 생략합니다.

```bash
python prepare_multi.py catalog --data-root "$HOME/datasets"
python prepare_multi.py build --review-policy all --device cuda --output data/mixed29_all.json
python select_training_data.py
```

## 학습 시작

CUDA용 PyTorch 환경에서 실행합니다. 데이터 준비 결과를 재사용하며 기본 설정은 최대 1,000에포크, 학습 배치 512, 검증 배치 64, 데이터 로더 워커 8개입니다.

```bash
bash train_full_1000epochs.sh --run-name training_01
```

- `checkpoints/pretrained/original6.pt`는 6점 교사 모델이고 `initialized29.pt`는 29점 학습용 초기 가중치입니다. 둘 다 포함되어 있어 변환 과정을 생략할 수 있습니다. 원본 변환 재현에는 별도 MediaPipe 작업 파일과 TensorFlow가 필요합니다.
- 얼굴 박스, 분류 헤드, 백본은 고정하고 좌표 출력 헤드를 학습합니다. 300W-LP·AFLW2000은 26개 주석과 교사의 눈·입 중심 3개를 사용합니다. WFLW는 [98점 대응표](wflw_mapping.py)를 사용합니다.
- 체크포인트는 `checkpoints/<run-name>/`에, 평가 결과는 저장소 루트의 `RESULT/MediaPipe/blazeface29/<run-name>/`에 생성합니다. 재실행할 때는 새 실험 이름을 지정하세요.
- `prepare.py`는 별도 300W-LP 실험용입니다. 과거 수동 검수 목록은 배포하지 않습니다. 전체 학습은 위의 `prepare_multi.py` 절차를 따르세요.

기반 모델의 [MediaPipe 라이선스](../../licenses/MediaPipe-LICENSE.txt)를 함께 제공합니다.
