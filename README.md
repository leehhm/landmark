# 얼굴 랜드마크 · 영역 분할 · GNM 3D 정합

이 패키지는 **한 사람의 CBCT 한 시리즈를 읽어 GNM Head 4.0을 정합**합니다. CT만 있으면 3D 메쉬, 68점 좌표와 부위별 거리표를 만듭니다. 같은 사람의 사진을 추가하면 머리 윤곽과 468점 좌표를 이용해 사진 질감이 포함된 GLB도 만듭니다. GNM 정합은 로컬 CPU에서 실행합니다.

사진 한 장만 처리하려면 아래 표에서 원하는 작업을 선택하세요. 사진용 모델 세 개는 CBCT 없이도 개별 실행할 수 있습니다. 원본 CT·얼굴 사진 파일, 개인별 3D 파일과 학습 데이터는 포함하지 않습니다.

| 사진 작업 | 모델과 실행 안내 | 입력과 출력 |
|---|---|---|
| 얼굴 검출과 29점 학습 | [BlazeFace29](mediapipe/blazeface29/README.md) | 원본 이미지 → 얼굴 박스와 29점 |
| 468점 추론 | [MobileNetV3-Large](landmark_468/README.md) | 정사각형 얼굴 크롭 → 좌표 CSV와 표시 이미지 |
| 19클래스 얼굴 분할 | [FGTBT](FaceSegmentation/README.md) | 얼굴 크롭 → 마스크, 부위별 색상 지도와 오버레이 |

## ct_037 실행 결과

[사진 7장의 랜드마크·얼굴 분할과 3D 정합 결과 보기](docs/ct_037/README.md) · [부위별 오차 그래프](docs/ct_037/04_errors.png)

CBCT 단면 750장과 사진 7장을 사용했습니다. 27개 평가 항목 중 최대 표면 거리가 1 mm 이내인 항목은 9개, 초과한 항목은 17개였습니다. 이마 위 머리 표면은 CT 범위 밖이었습니다. 아래 그림은 공개 동의를 받은 사례의 3D 모형과 방향별로 보이는 GNM 랜드마크입니다.

[![ct_037의 좌우 50도 및 정면 3D 모형과 GNM 랜드마크](docs/ct_037/03_surface.png)](docs/ct_037/README.md)

## 시작하기

```bash
mkdir -p "$HOME/work"
git clone https://github.com/leehhm/landmark.git "$HOME/work/GNM_CT_runner"
cd "$HOME/work/GNM_CT_runner"
```

[ZIP으로 받기](https://github.com/leehhm/landmark/archive/refs/heads/main.zip)를 이용했다면 압축을 풀고 `landmark-main` 폴더를 `$HOME/work/GNM_CT_runner`로 옮기세요.

| 목적 | 실행 파일 | 결과 |
|---|---|---|
| CBCT만 정합 | [run.py](run.py) | 3D OBJ, 68개 점의 mm 좌표, 부위별 거리표 |
| CBCT와 사진 정합 | [run.py](run.py)의 `--photos` 옵션 | 기본 결과와 사진 질감이 포함된 GLB |
| 얼굴 중심부 추가 보정 | [refine_local.py](refine_local.py) | 국소 보정 후보와 보정 전후 비교표 |

### 모델 준비

CT만 사용할 때는 저장소의 파일로 실행할 수 있습니다. GNM Head 4.0 원본 가중치는 [models](models)에 `gnm_head.npz.part01`과 `gnm_head.npz.part02`로 나누어 담았습니다. [로더](engine/gnm_weights.py)가 실행할 때 메모리에서 두 부분을 합치고 원본의 SHA-256을 검증합니다. 수동으로 합치거나 모델을 따로 다운로드할 필요가 없습니다. 사진 모드에는 BlazeFace29, 468점 모델, FGTBT 분할 모델의 추론 가중치도 포함되어 있습니다.

처음 사용할 때 [prepare_weights.py](prepare_weights.py)가 468점 모델 2개 조각과 분할 모델 8개 조각을 각각 합치고 SHA-256을 검증한 후 두 모델 폴더에 `best.pt`를 만듭니다. 저장소에 쓰기 권한과 약 270 MB의 추가 공간이 필요합니다. `python prepare_weights.py`를 먼저 실행해 두 모델을 준비할 수도 있습니다. 기존 파일이 예상한 내용과 다르면 덮어쓰지 않고 멈춥니다.

### 기존 HU_1과의 관계

HU_1은 특정 촬영의 표면, 고정 대응점, 보정 이력을 사용해 최적화한 개인별 형상입니다. 이 저장소에서는 새 촬영마다 공통 모델로 정합을 시작합니다. 선택 명령으로 기존 H 단계의 국소 삼각형 분할과 H0 이동 제한을 새 CT에 적용할 수 있습니다. 이전 개인별 형상, 보정 배열, 수동 구조물 제거 마스크, 후속 HU 최적화와 4차 검사용 표본은 들어 있지 않습니다. 이전 실험의 형상이나 점수는 재현되지 않습니다.

## 1. 입력을 준비하기

예시에서 `$HOME/work`는 작업 경로입니다. CT만 처리할 때는 `photos/`를 생략하세요. 개인 입력과 결과는 저장소 밖에 두세요.

```text
work/
├── GNM_CT_runner/                 이 저장소를 받은 폴더
│   ├── run.py
│   ├── refine_local.py
│   ├── prepare_weights.py
│   ├── engine/
│   ├── models/                    GNM 및 BlazeFace29 추론 가중치
│   ├── landmark_468/              468점 모델과 가중치
│   ├── FaceSegmentation/          19클래스 분할 모델과 가중치
│   ├── mediapipe/blazeface29/     검출기 학습과 추론
│   └── README.md
└── input/
    └── subject_A/
        ├── DICOM/                  한 시리즈의 .dcm 파일만 배치
        └── photos/                 같은 사람의 원본 JPEG 6장 또는 7장
```

### 지원하는 CT 형식

| 가로 × 세로 | 단면 수 | 픽셀 간격과 단면 간격 |
|---|---:|---:|
| 600 × 600 | 500장 | 0.3 mm |
| 900 × 900 | 750장 | 0.2 mm |

- 가로·세로 범위 180 mm, 높이 150 mm인 축상 촬영을 지원합니다. DICOM 방향 벡터는 `[1, 0, 0, 0, 1, 0]`이고 픽셀은 비압축 리틀 엔디언, 부호 있는 16비트 단일 채널입니다.
- `ImagePositionPatient`의 Z좌표로 정렬합니다. 서로 다른 시리즈, 중복 UID, 누락된 단면, 불규칙한 간격이 있으면 중단합니다. 파일 이름 순서나 단순 장수만으로 간격을 결정하지 않습니다.
- 다른 촬영 규격은 전처리와 비교 범위를 조정하고 검증한 뒤 사용하세요. 장수를 맞추려고 단면을 임의로 복제하거나 삭제하지 마세요.

### 사진을 더할 때

원본 JPEG 6장 또는 7장을 사용합니다. 정면, 좌우 반측면, 좌우 측면과 아래에서 찍은 방향을 권장합니다. 한 사진에 대상 얼굴 하나만 넣으세요. 코드가 파일명 순으로 읽고 각 사진의 자세를 추정합니다. 위를 올려다본 사진을 제외하고도 두 방향 이상이 필요합니다.

현재 사진 전처리는 저장 크기 6720 × 4480, EXIF 회전 적용 후 4480 × 6720인 세로 사진에 맞춰져 있습니다. EXIF의 `FocalLength`, `FocalPlaneXResolution`, `FocalPlaneResolutionUnit=2`가 필요합니다. 메신저나 편집 프로그램에서 EXIF를 없앤 사진은 사용할 수 없습니다.

## 2. 설치와 자체 검사

Linux 또는 WSL2, Python 3.11~3.13 및 OpenMP를 지원하는 C++17 컴파일러가 필요합니다. 검증 환경은 Linux, Python 3.13.11, NumPy 2.4.6, SciPy 1.18.0, OpenCV 5.0.0.93, pydicom 3.0.2입니다. Python 3.11에서는 호환되는 SciPy를 따로 선택합니다. 아래는 Ubuntu 예시입니다. 첫 설치에는 패키지 다운로드가 필요할 수 있습니다.

```bash
cd "$HOME/work/GNM_CT_runner"
sha256sum -c SHA256SUMS
sudo apt-get install -y g++ python3-venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run.py --check
```

`--check`는 개인 데이터 없이 GNM의 정점 수와 랜드마크, C++ 모듈 로딩, 삼각형 거리 및 교차, 상하 표면, 국소 분할 등을 확인합니다. `-O` 옵션은 좌표 검사를 끄므로 사용하지 마세요.

사진도 처리한다면 같은 환경에서 추가로 실행합니다. 이미 호환되는 PyTorch와 torchvision이 설치돼 있다면 첫 명령은 생략할 수 있습니다.

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-photo.txt
python run.py --check --photos
```

`--check --photos`는 세 모델의 가중치 로딩도 검사합니다. 기본 실행은 저장소 안의 모델을 사용합니다. 별도 경로를 지정한다면 호환되는 추론 코드와 가중치를 갖춘 신뢰할 수 있는 폴더를 사용하세요.

## 3. 실행하기

`--out`에는 입력·프로그램·모델 폴더 밖에 아직 존재하지 않는 새 폴더를 지정합니다. 아래 두 예시 중 필요한 하나만 실행하면 됩니다. CT와 사진은 읽기만 합니다.

**CT만 사용**

```bash
python run.py --case "$HOME/work/input/subject_A" --out "$HOME/work/results/fit_ct"
```

**CT와 사진을 함께 사용**

```bash
python run.py --case "$HOME/work/input/subject_A" --out "$HOME/work/results/fit_rgb" --photos
```

폴더가 다른 위치에 있다면 아래처럼 경로를 직접 넘기세요. `--case`에 DICOM 폴더를 직접 지정해도 됩니다. `--landmark-dir`와 `--seg-dir`에는 각각의 모델 폴더를 지정합니다.

```bash
python run.py --case "$HOME/work/input/subject_A/DICOM" \
  --out "$HOME/work/results/fit_custom" --photos \
  --photo-dir "$HOME/work/input/subject_A/photos" \
  --landmark-dir "$HOME/models/landmark_468" \
  --seg-dir "$HOME/models/FaceSegmentation"
```

**선택 사항 · 얼굴 중심부 국소 보정**

앞에서 실제로 만든 결과 폴더를 `--run`에 넣습니다. CT만 사용했다면 `fit_rgb`를 `fit_ct`로 바꾸세요. 기본 결과를 유지하면서 `local/`에 별도 후보와 비교표를 저장합니다.

```bash
python refine_local.py --run "$HOME/work/results/fit_rgb"
```

## 4. 결과 확인하기

| 파일 | 확인할 내용 |
|---|---|
| `head_mm.obj` | 기본 3D 모형. 좌표 단위는 mm입니다. |
| `head.glb` | 사진을 쓴 경우에 생성됩니다. Blender에서 glTF 2.0으로 가져오세요. 질감을 내장하며 단위는 m입니다. |
| `model.npz` | `vertices_mm`, 전체 삼각형 `faces`, 외부 표시용 `render_faces`, UV, 고정 비교 범위 `gnm_roi`, 68점 좌표 |
| `landmarks68_mm.csv` | GNM 정점의 가중합으로 얻은 1~68번 3D 위치. 사진의 468점은 카메라 정합에 사용합니다. |
| `depth.npz`, `surface6.npz` | 4방향 깊이 격자와 상하 방향까지 포함한 6방향 CT 표면 |
| `evaluation/regions.csv` | 부위별 초기 정합과 최종 정합의 오차, 표본 수와 1 mm 초과 수 |
| `evaluation/summary.json` | 평가 범위, 측정 한계, 경계 부근 오차 |
| `camera_checks.json`, `shape_checks.json`, `texture_checks.json` | 사진을 쓴 경우의 자세, 윤곽, 질감 범위와 점검 표시 |
| `local/model.npz`, `local/head_mm.obj` | 국소 보정 후보. 사진 질감이 있으면 `local/head.glb`도 생성합니다. |
| `local/regions.csv`, `local/checks.json` | 같은 위치에서 비교한 보정 전후 거리, 정점 이동 및 삼각형 품질 |

모형의 원점은 촬영 범위 중심입니다. X 양의 방향은 피촬영자의 왼쪽, Y는 위, Z는 얼굴 앞쪽입니다. GLB와 OBJ를 한 장면에 겹칠 때는 단위와 축을 맞추세요. CT의 원래 DICOM 좌표계 중심은 `initial.npz`의 `meta` 안에 있는 `center_lps`로 확인할 수 있습니다.

## 5. 계산 과정과 평가 기준

1. `engine/volume.py`에서 DICOM 강도 보정을 적용하고 작은 고립 영역을 제거합니다. 네 수평 방향과 위·아래 방향에서 강도가 −400을 처음 지나는 표면을 구합니다. 이는 이 촬영 환경에서 사용한 설정입니다. 장치나 촬영 조건이 다르면 표면을 먼저 확인하세요. 피부에 붙은 구조물도 표면에 들어올 수 있습니다.
2. `engine/fit.py`가 4방향 격자로 회전·이동·축척과 GNM 형상 계수 170개를 맞춥니다. `engine/evaluate.py`가 6방향 표면으로 정점을 추가 보정합니다. GNM 기본 구조는 정점 17,821개와 삼각형 35,324개입니다.
3. 사진 모드에서는 동봉한 BlazeFace29가 얼굴 박스를 구합니다. 동봉한 468점 모델과 FGTBT 19클래스 분할 모델이 사진별 좌표와 머리 윤곽을 구합니다. 카메라를 맞춘 뒤 CT 비교 영역을 고정하고 머리 윗부분을 보완합니다. 보이지 않은 뒤통수나 머리카락 아래 두피에는 GNM의 추정 형상이 남습니다. 사진이 닿지 않은 질감은 주변 색 등으로 채웁니다.
4. 기본 평가는 초기 정합에서 반경 86 mm, 위아래 4 mm 여백 안에 들어오는 외부 피부 정점을 고정합니다. 모델 정점에서 CT 삼각형까지, 모델 삼각형당 4개 표본에서 CT까지, CT 격자 정점에서 모델 삼각형까지의 최근접 거리를 구합니다. 겹치는 방향의 CT 표면은 중복 표집될 수 있습니다. 부위도 서로 겹칠 수 있어 행별 표본 수를 더하면 전체와 다를 수 있습니다.
5. 선택 보정은 비교 범위의 얼굴 중심부 삼각형마다 7개 위치를 잡습니다. 이 중 최근접 거리가 0.982 mm를 넘는 곳을 분할 후보로 정하고, 기존 교차 부근은 분할에서 보호합니다. 원래 정점은 고정하고 새 정점만 최대 0.54 mm 안에서 조정합니다. 뒤집힘과 새 교차를 검사합니다. 귀와 CT 밖 머리는 이 단계에서 바뀌지 않습니다.

### 1 mm를 판독할 때

- 기본 표에서 `registered` 행의 `strict_max_mm`는 세 종류의 거리 중 가장 큰 측정값입니다. `above_1mm`는 초과 표본이 있다는 뜻입니다. `coverage_pct`는 해당 부위의 GNM 정점 중 비교 범위에 들어온 비율입니다. `no_ct`, `insufficient_support`, `partial_within_limit`은 부위 전체의 합격을 뜻하지 않습니다.
- 국소 표에서 `before`는 보정 시작 시의 거리입니다. `fixed_after`는 시작 시에 정한 상대 표면의 대응 위치를 유지하고, `nearest_after`는 보정 후 상대 표면에서 가장 가까운 위치를 다시 찾습니다. 역방향은 시작할 때 얼굴 중심부 삼각형에 대응한 CT 정점만 추적합니다. 기본 표와 국소 표는 표본과 범위가 다르므로 같은 표 안에서 비교하세요.
- 두 표 모두 **정합에 사용한 촬영의 표면 잔차**입니다. 같은 해부학적 위치의 실측 정확도, 전체 연속 표면, 미촬영 부위 또는 새 사람에 대한 정확도를 보장하지 않습니다. 시험 실행에서도 1 mm를 넘는 표본이 있었습니다. 연구용으로 사용하세요.

## 6. 문제 해결 및 공유 범위

- 정합 수치를 반복 비교하려면 같은 Python과 라이브러리 버전을 유지하세요. 한 시험에서 NumPy 2.5.2와 2.4.6 환경 간에 최종 CT 보정 정점의 개별 좌표 성분이 최대 약 0.232 mm 달랐습니다. 이 값은 두 실행 사이의 차이입니다. 같은 2.4.6 환경에서 압축 전후의 CT 보정 정점은 일치했습니다.
- 실행 중단 후에는 새 결과 폴더를 지정하세요. 기존 결과를 덮어쓰지 않습니다. 사진 관련 문제가 있으면 먼저 CT만 처리해 입력 규격부터 확인하세요.
- 임시 폴더에서 공유 라이브러리 실행이 차단되면 `mkdir -p "$HOME/.cache/gnm-tmp"`와 `export TMPDIR="$HOME/.cache/gnm-tmp"`를 실행한 뒤 다시 시작하세요.
- 저장소에는 GNM Head 4.0, 68점 정점 가중치 표와 세 가지 사진 모델이 들어 있습니다. [FGTBT 및 SegFormer 사용 조건](FaceSegmentation/README.md)을 참고하세요. SegFormer 관련 코드는 비상업 연구와 평가 용도입니다. `models/blazeface29.pt`에는 모델 상태와 점 개수만 보관했습니다. 원본 프로젝트와 고지 사항은 [Google GNM](https://github.com/google/GNM), [GNM 라이선스](licenses/GNM-LICENSE.txt), [MediaPipe 라이선스](licenses/MediaPipe-LICENSE.txt)에서 확인하세요.
- 실제 실행 후 **결과 폴더에는 식별 가능한 개인 정보가 생깁니다.** `photos/*.npz`에는 RGB 이미지가 들어가고 OBJ·GLB·NPZ·질감에도 개인 얼굴이 남습니다. 프로그램을 다시 공유할 때는 저장소 링크만 전달하세요. 입력과 결과는 저장소 밖에 두고 커밋 전에 파일 목록을 확인하세요.
