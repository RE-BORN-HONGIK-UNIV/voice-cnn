# Re-born · voice-cnn

Re-born 1단계 음성 분석에 쓰는 말하기 습관 판별 CNN의 전처리·학습·시험 코드입니다.

Re-born은 고립·은둔 청년을 위한 단계별 면접 말하기 연습 서비스입니다. 이 저장소는 다섯 가지 말하기 습관 중 **소리 늘이기(연장)·떨림·말끝 작아짐(에너지)** 을 맡고, 채움말과 긴 멈춤은 backend의 규칙 기반 분석이 맡습니다.

## 한눈에 보기

- 습관마다 "있음/아님"을 가르는 작은 이진 CNN을 하나씩 학습합니다.
- 입력은 16 kHz 음성을 3초 조각으로 자른 로그-멜 배열(멜 64칸)입니다.
- 실제 음성이 적어 지인 녹음과 [tts-dataset](https://github.com/RE-BORN-HONGIK-UNIV/tts-dataset)의 합성 음성을 함께 씁니다.
- 같은 사람·같은 영상은 공부용·검증용·시험지 중 한 곳에만 넣고, 시험지는 실제 음성으로만 만듭니다.

## 처리 흐름

```text
목록 만들기       build_manifest · fetch_friend
  → 나누기        make_split (사람·영상 단위)
  → 확인·표시     check_friend · review_friend · find_tremor_youtube · review_tremor
  → 자르기·멜     build_prolongation_set · build_tremor_set · build_energy_set
  → 학습          train (시드 3개, 실제 검증 점수로 선택)
  → 시험          test_model (PR-AUC와 95% 구간)
  → backend       모델 파일 + 설정 JSON
```

## 폴더

| 경로 | 내용 |
|---|---|
| `src/audio_prep.py` | 음량 맞추기, 조각 자르기, 로그-멜 변환. backend도 같은 코드를 씁니다 |
| `src/model.py` | CNN 구조. backend도 같은 코드를 씁니다 |
| `src/build_*.py`, `src/make_split.py`, `src/fetch_friend.py` | 목록 표, 나누기, 학습 재료 만들기 |
| `src/review_*.py`, `src/check_friend.py`, `src/find_tremor_youtube.py` | 녹음 확인과 구간 표시 도구 |
| `src/train.py`, `src/test_model.py` | 학습과 시험 |
| `configs/` | 모델별 입력 설정(샘플레이트, 창 길이, 멜 설정) |
| `notebooks/train_colab.ipynb` | Colab GPU 학습 |
| `docs/설계노트.md` | 스크립트별 자세한 배경과 사용법 |
| `GLOSSARY.md` | 이 저장소에서 쓰는 용어 |

## 실행

Python 3에서 아래 패키지를 설치합니다. 녹음 변환과 영상 소리 받기에는 ffmpeg도 필요합니다.

```bash
pip install torch librosa soundfile pyloudnorm numpy pandas openpyxl scikit-learn matplotlib requests python-dotenv yt-dlp
```

```bash
python src/build_manifest.py
python src/make_split.py
python src/build_prolongation_set.py v2
python src/train.py prolongation v2 s4_long
python src/test_model.py prolongation v2 s4_long
```

음성 데이터와 모델 파일은 저장소에 없으므로, 데이터를 준비해야 실행할 수 있습니다.

## 결과

backend에 넣은 최종 모델을 학습에 쓰지 않은 음성으로 시험한 결과입니다.

| 습관 | 시험 클립 (있음) | PR-AUC (95% 구간) | 찍기 점수 | 균형 정확도 |
|---|---|---|---|---|
| 소리 늘이기 | 58개 (29개) | 0.94 (0.88~0.99) | 0.50 | 88% |
| 떨림 | 136개 (30개) | 0.77 (0.43~0.94) | 0.22 | 87% |
| 말끝 작아짐* | 58개 (14개) | 0.62 (0.48~0.90) | 0.24 | 85% |

- 찍기 점수는 아무것도 배우지 못한 모델의 PR-AUC입니다.
- 균형 정확도는 습관이 있는 것과 없는 것을 각각 맞힌 비율의 평균입니다.
- \* 말끝 작아짐은 CNN 판정에 음량 변화와 연장 조각 제외 규칙을 더한 앱의 최종 방식으로 잰 값입니다. CNN만의 PR-AUC는 0.51(0.40~0.76)입니다.

## 한계

- 시험 클립이 적어 구간이 넓고, 특히 떨림은 사람에 따라 차이가 클 수 있습니다.
- 여러 후보를 같은 시험지로 비교했기 때문에 점수가 실제보다 좋게 나왔을 수 있습니다.
- 고립·은둔 청년의 음성으로는 아직 시험하지 못했습니다.
- 말하기를 돌아보는 연습용 도구이며, 질병을 진단하지 않습니다.
