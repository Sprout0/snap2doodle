# snap2doodle

사진 한 장을 넣으면 **그게 무엇인지만 알아볼 수 있는 단순한 낙서 이모지**를 그려 주는 다이어리 꾸미기 도구입니다.
세종대학교 2026-2학기 생성형AI 프로그래밍 과제로 만들었습니다.

```
사진 ──► CLIP 제로샷 분류 ──► 범주 이름 (예: cat) ──► 조건부 생성 모델 ──► 28×28 낙서 ──► 투명 PNG
          (사전학습, 학습 안 함)    Quick, Draw! 345개 중 하나      CVAE 또는 CGAN (직접 학습)
```

## 과제의 비교 실험

생성 단계에서 같은 데이터, 같은 디코더/생성자 구조로 두 모델을 처음부터 학습해 비교합니다.

| | 조건 A: CVAE | 조건 B: CGAN |
|---|---|---|
| 구조 | 인코더 q(z\|x,y) + 디코더 p(x\|z,y), 잠재 차원 32 | 생성자 G(z,y) + 판별자 D(x,y), 잡음 차원 100 |
| 손실 | 픽셀 BCE 재구성 + KL (β = 1) | 적대 손실 (non-saturating, 진짜 라벨 0.9) |
| 옵티마이저 | Adam, lr 1e-3 | Adam, G 2e-4 / D 1e-4, β1 0.5 |
| 배치·에폭·시드 | 256 · 20 · 42 | 256 · 최대 20 (다양성 0.15 미만이면 자동 중단) · 42 |

**평가**: 진짜 Quick, Draw! 데이터로 따로 학습한 CNN 분류기가 생성된 낙서를 의도한 범주로 맞히는 비율(조건 충족률)을 핵심 지표로 삼고,
분류기 특징 기반 FID와 범주 내 다양성을 함께 봅니다. 범주마다 100장씩, 총 34,500장을 생성해 평가합니다.

## 결과

| | top-1 정확도 | top-5 정확도 | FID (낮을수록 좋음) | 범주 내 다양성 |
|---|---|---|---|---|
| 진짜 낙서 (기준선) | 66.7% | 88.0% | 0.31 | 20.15 |
| CVAE (20에폭) | 6.6% | 18.9% | 208.6 | 15.10 |
| CGAN (4에폭 선택) | 9.4% | 24.2% | 165.5 | 13.89 |

- CGAN이 정확도와 FID에서 앞섰고, 다양성은 CVAE가 높았습니다. CVAE는 픽셀 재구성 손실 때문에 흐린 선을, CGAN은 선명한 선을 그립니다.
- 범주별로는 CGAN이 156개, CVAE가 118개 범주에서 더 높았고, 30% 이상 맞힌 범주는 CGAN 32개, CVAE 15개였습니다.
- CGAN은 5~6에폭에 모드 붕괴가 일어나, 매 에폭 생성자를 저장하고 붕괴 전인 4에폭을 골랐습니다.
- CLIP 단계는 위키미디어 공용 사진 50장(10개 범주)에서 345개 범주 기준 top-1 72%, 다이어리용 50개 범주 기준 top-1 88%였습니다.

## 데이터

[Quick, Draw! 데이터셋](https://github.com/googlecreativelab/quickdraw-dataset) (Google Creative Lab, CC BY 4.0)의 28×28 흑백 비트맵을 씁니다.

- 345개 범주에서 범주당 3,300장을 받아 **학습 3,000 / 평가 300**으로 나눕니다 (학습 103.5만 장, 평가 10.35만 장).
- 범주별 `.npy`는 수십~수백 MB지만, HTTP 범위 요청으로 헤더와 앞쪽 3,300행(약 2.6MB)만 받아서 전체 다운로드가 약 0.9GB입니다.
- 결과는 `quickdraw_28.npz` 하나(압축 후 약 300MB)로 Google Drive에 저장하고, 이후 단계는 이 파일만 불러옵니다.
- 값은 uint8(획 255, 배경 0)로 저장하고, 학습할 때 `load_dataset()`이 [0, 1] 실수(획 1, 배경 0)로 바꿔 줍니다.

## 폴더 구조

```
snap2doodle/
├── snap2doodle/          # 노트북과 스크립트가 함께 쓰는 파이썬 패키지
│   ├── config.py         # 경로·데이터 분량·두 모델의 하이퍼파라미터 (공통 설정)
│   ├── data.py           # Quick, Draw! 범위 다운로드, 학습/평가 분할, 불러오기
│   ├── models/
│   │   ├── decoder.py    # CVAE 디코더와 CGAN 생성자가 함께 쓰는 낙서 디코더 (전치 합성곱 3층)
│   │   ├── cvae.py       # 조건 A: CVAE 인코더, 재매개변수화, 손실
│   │   ├── cgan.py       # 조건 B: CGAN 생성자(공유 디코더 사용)와 판별자
│   │   └── classifier.py # 평가용 CNN 분류기 (조건 충족률, 분류기 특징 FID)
│   ├── train.py          # 학습 루프, 체크포인트·재개, 에폭별 샘플 그리드, 손실 곡선
│   ├── evaluate.py       # 조건 충족률, 분류기 특징 FID, 범주 내 다양성
│   ├── demo.py           # CLIP 제로샷 범주 인식, 낙서 후처리(키우기·임계값·대표색·투명 PNG)
│   └── utils.py          # 시드 고정, 장치 선택, 낙서 그리드 그리기
├── notebooks/
│   ├── 01_data_preparation.ipynb   # 1단계: 데이터 준비 (Colab)
│   ├── 02_train_cvae.ipynb         # 2단계: CVAE 학습 (Colab, T4 GPU)
│   ├── 03_train_cgan.ipynb         # 3단계-1: CGAN 학습, 진짜·CVAE·CGAN 비교 그림
│   ├── 04_train_classifier.ipynb   # 3단계-2: 평가용 분류기 학습, 생성 낙서 정확도 미리 보기
│   ├── 05_evaluate.ipynb           # 5단계: CVAE vs CGAN 평가 표·그림
│   └── 06_clip_demo.ipynb          # 4단계: 사진 → 낙서 이모지 데모, CLIP 인식 정확도
├── scripts/
│   └── prepare_data.py   # 1단계를 명령줄로 실행
├── tests/
│   ├── test_data.py
│   ├── test_cvae.py
│   ├── test_cgan_classifier.py
│   └── test_evaluate_demo.py
├── requirements.txt
└── README.md
```


## 실행 방법

### Colab (권장)

1. Colab에서 `notebooks/01_data_preparation.ipynb`를 엽니다.
   GitHub 탭에서 `Sprout0/snap2doodle`을 검색하거나, 아래 주소를 씁니다.
   `https://colab.research.google.com/github/Sprout0/snap2doodle/blob/main/notebooks/01_data_preparation.ipynb`
2. 위에서부터 차례로 실행합니다. Drive 연결을 허락하면 `내 드라이브/snap2doodle/` 아래에 데이터와 그림이 저장됩니다.
3. 2단계부터는 `notebooks/02_train_cvae.ipynb`부터 `06_clip_demo.ipynb`까지 차례로 같은 방법으로 열고, **런타임 유형을 T4 GPU**로 바꾼 뒤 실행합니다.
   세션이 끊기면 처음부터 다시 실행하면 마지막 체크포인트에서 이어서 학습합니다.

Colab에는 필요한 라이브러리가 이미 설치되어 있어 따로 `pip install`할 필요가 없습니다.

### 로컬

```bash
pip install -r requirements.txt
python scripts/prepare_data.py                        # 345개 범주 전체
python scripts/prepare_data.py --categories cat dog   # 몇 개 범주만 빠르게 시험
```

저장 위치는 기본적으로 저장소 아래 `data/`이고, 환경 변수 `SNAP2DOODLE_ROOT` 또는 `--root`로 바꿀 수 있습니다.

### 테스트

```bash
pytest -q                                   # 오프라인 테스트
SNAP2DOODLE_NETWORK_TESTS=1 pytest -q       # 실제 다운로드까지 확인
```

## 저장 위치 (Colab 기준)

| 경로 | 내용 |
|---|---|
| `내 드라이브/snap2doodle/data/quickdraw_28.npz` | 1단계 데이터 |
| `내 드라이브/snap2doodle/checkpoints/` | 매 에폭 체크포인트 (세션이 끊기면 여기서 재개) |
| `내 드라이브/snap2doodle/outputs/` | 샘플 그리드, 학습 곡선, 평가 결과 그림 |
| `/content/snap2doodle_cache/` | 범주별 다운로드 캐시 (세션 로컬, Drive 용량을 쓰지 않음) |

## 진행 단계

- [x] 1. 데이터 준비
- [x] 2. 조건 A: CVAE 학습 (20에폭, 평가 손실 175.8, 라벨 효과 0.70)
- [x] 3. 조건 B: CGAN 학습 + 평가용 분류기 (CGAN 4에폭 선택: 다양성 0.185, 라벨 효과 1.18 / 분류기 진짜 평가 top-1 66.6%)
- [x] 4. CLIP 데모 연결 (사진 → 범주 → 낙서 → 투명 PNG)
- [x] 5. 평가
- [x] 6. 보고서

## 출처

- Quick, Draw! 데이터셋: Google Creative Lab, CC BY 4.0
- CLIP: `openai/clip-vit-base-patch32` (Hugging Face `transformers`)
- CLIP 정확도 측정 사진: 위키미디어 공용의 자유 라이선스 사진 (출처는 실행 시 Drive의 `photos/sources.csv`에 저장)
