# LoRA 기반 LaBraM의 블록 압축과 비용·성능 변화 분석

사물인터넷 기말 프로젝트용 코드·집계 결과 포트폴리오입니다. 이미 TUAB에 적응된 LaBraM의 두 Transformer 블록을 가벼운 잔차 모듈로 대체하고, 실제 계산 비용과 정상·비정상 분류 성능의 변화를 비교했습니다.

**공개 저장소: [Kyeongbin28/IOT-2026-AutoSync-LaBraM](https://github.com/Kyeongbin28/IOT-2026-AutoSync-LaBraM)**

**팀원: 권경빈 · 김고운 · 엄예지**


## 공개 원본과 패치로 LaBraM 기본 구현 복원

원래 실험에서 사용한 LoRA 삽입·학습·자료 처리 기본 코드는 [portable-labram-code.patch](portable-labram-code.patch)로 복원할 수 있습니다. 아래 명령은 공개 공식 저장소의 기준 커밋을 받고 패치를 적용하며, EEG 자료나 가중치를 받거나 훈련을 시작하지 않습니다.

```bash
git clone --no-checkout https://github.com/935963004/LaBraM.git LaBraM
git -C LaBraM -c core.autocrlf=false checkout --detach c431221e6cfd23dbfa9950e0180682fb322b0548
git -C LaBraM -c core.autocrlf=false apply --check --whitespace=nowarn ../portable-labram-code.patch
git -C LaBraM -c core.autocrlf=false apply --whitespace=nowarn ../portable-labram-code.patch
```

패치는 Git이 생성한 원래 바이트 그대로 보관했습니다. 원래 실험의 파일별 LF/CRLF 줄바꿈까지 보존하므로 `core.autocrlf=false`를 유지합니다. 패치 SHA256은 `973bd6de0ed9883f6e0ca4dc48270a984a7fafc8b2f4a99415b9cd71233d5bf7`입니다. 공식 기준 커밋에 대한 적용 검사와 8개 파일의 바이트 해시 일치 결과는 [패치 검증 기록](docs/portable-labram-patch-validation.json)에 있습니다. 공식 MIT 라이선스를 유지합니다.

이 패치는 원래 native 구현의 공개 복원을 위한 것입니다. 원래 교사 가중치, 승인된 TUAB 자료, 고정 프로토콜·registries·`original-study`·`pilot-study` 증거는 여전히 별도이며, 이 폴더만으로 원래 18개 모델을 즉시 동일하게 재훈련할 수 있다는 뜻은 아닙니다. 복원한 `LaBraM/` 폴더는 공개 포트폴리오 저장소에 다시 올리지 않도록 `.gitignore`에 제외했습니다. 선택적 원래 모델 CPU 통합 검사에 필요한 라이브러리는 아래 단위 검사 절에 설명합니다.

## 서베이와 타깃 논문

- 서베이: Sen Qiu 등, *A review on semi-supervised learning for EEG-based emotion recognition*, **Information Fusion 104, 102190 (2024)**. [출판사 페이지](https://www.sciencedirect.com/science/article/abs/pii/S1566253523005067), [DOI](https://doi.org/10.1016/j.inffus.2023.102190). EEG 학습과 라벨 부족 문제를 이해하기 위한 출발점입니다. 본 프로젝트의 TUAB 실험은 감정 인식 실험이 아닙니다.
- 구현 타깃: Wei-Bang Jiang, Li-Ming Zhao, Bao-Liang Lu, *Large Brain Model for Learning Generic Representations with Tremendous EEG Data in BCI*, **ICLR 2024**. [논문](https://openreview.net/forum?id=QzTpTRVtrP), [원본 LaBraM 저장소](https://github.com/935963004/LaBraM).
- LoRA(저랭크 적응)는 기존 기법입니다. LoRA 자체나 Transformer 블록 삭제를 본 프로젝트가 처음 제안했다고 주장하지 않습니다. 또한 아래 공개 사본은 원본 LaBraM 전체 배포판이 아닙니다.

## 연구 질문과 직접 구현한 범위

학습 대상 파라미터를 줄이는 LoRA를 사용하더라도 모델의 모든 블록을 계산해야 합니다. 따라서 본 프로젝트는 이미 적응된 모델의 일부 블록을 대체하여 실제 계산 비용을 줄일 수 있는지, 같은 전극의 인접 시간 구간을 처리하는 구조가 점별 대체보다 성능 손실을 줄이는지 조사했습니다.

직접 구현·추가한 내용은 다음과 같습니다.

1. TRAIN 특징의 블록 입출력 변화량으로 두 교체 위치를 선택하고, LN → 저랭크 축소 → 전극별 시간축 깊이별 합성곱 → GELU → 확장의 잔차 대체 모듈을 구성했습니다. 전극을 섞지 않으며 CLS 경로를 구분합니다.
2. 단순 삭제, 시간 처리가 없는 점별 모듈, 같은 학습 파라미터 수의 고정 순열 시간축 모듈을 구현하여 원인을 비교했습니다. 기존 LoRA와 동일한 추가 복구 학습을 수행한 LoRA도 함께 평가했습니다.
3. 모듈별 300회 국소 학습과 조건별 800회 성공 복구 업데이트를 적용했습니다. 동일한 교사와 자료 순서를 사용하는 여섯 방법 × 세 원본 교사 모델을 비교했습니다.
4. 체크포인트 선택을 완료한 뒤 전체 검증·시험 자료를 평가하는 실행기, 환자 단위 대응 재표집, 반복 자원 측정 및 CPU 결과 재집계·그림 생성 코드를 추가했습니다.

`cross_task/temporal_block_replacement.py`, `replacement_ablation_controls.py`, `report_tuab_replacement_paper.py`는 실험에 사용한 해당 소스와 동일합니다. 공개용 실행기 사본에서는 원래 비공개 container 식별자를 가렸으며, 지원 모듈은 필요한 함수만 선별했습니다. 변경 내역은 [공개 사본 변경 기록](docs/public-copy-changes.json)에 있습니다. 원래 고정 실험 소스와 결과는 수정하지 않았습니다.

## 실제 시험 결과

TUAB v3.0.1의 정상·비정상 이진 분류를 평가했습니다. 입력은 23채널·10초·200 Hz이며 전체 검증 72,180구간, 시험 36,945구간을 사용했습니다. 아래 ±는 원래 교사 미세조정 시드 0·1·2의 세 모델 간 표준편차입니다.

| 방법 | 시험 균형 정확도(%) | AUROC | AP | 배치32 추론(ms) | 전체 파라미터 |
|---|---:|---:|---:|---:|---:|
| 기존 LoRA | 81.96 ± 0.07 | 0.8999 ± 0.0041 | 0.9023 ± 0.0022 | 28.458 | 5,896,937 |
| LoRA + 동일 추가 복구 학습 | 82.05 ± 0.13 | 0.9010 ± 0.0031 | 0.9030 ± 0.0009 | 28.607 | 5,896,937 |
| 단순 블록 삭제 | 81.44 ± 0.15 | 0.8959 ± 0.0016 | 0.8932 ± 0.0003 | 24.093 | 4,919,177 |
| 시간 처리 없는 점별 대체 | 81.43 ± 0.03 | 0.8967 ± 0.0013 | 0.8955 ± 0.0009 | 24.941 | 4,932,777 |
| 시간축 대체 | 81.49 ± 0.21 | 0.8969 ± 0.0031 | 0.8955 ± 0.0021 | 25.304 | 4,932,873 |
| 고정 순열 시간축 대조군 | 81.53 ± 0.19 | 0.8976 ± 0.0019 | 0.8963 ± 0.0013 | 25.494 | 4,932,873 |

추론 시간은 동일한 A6000·SDPA·FP16 조건에서 각 원본 모델별 반복 측정 중앙값을 세 모델에 걸쳐 평균했습니다. 시간축 대체는 동일 추가 학습 LoRA보다 전체 파라미터 약 16.3%, 배치32 추론 시간 약 11.5%, 별도 배치64 학습 프로파일의 최대 할당 메모리 약 12.7%를 줄였습니다. 그러나 단순 삭제와 점별 대체는 더 빠릅니다. 시간축 대체의 학습 대상 파라미터는 78,297개로 기존 LoRA의 77,401개보다 늘었으므로 학습 대상 파라미터의 추가 감소를 주장하지 않습니다.

주 비교인 시간축 대체 − 점별 대체의 시험 균형 정확도 차이는 **+0.068%p**, 환자 단위 재표집 95% 구간은 **[-0.080, +0.221]%p**입니다. 시간축 처리 자체의 특별한 이점은 입증되지 않았으며, 동일 추가 학습 LoRA보다 평균 시험 균형 정확도는 **0.560%p 낮았습니다**. 허용 성능 손실 한계를 사전에 정하지 않았으므로 **성능 유지·비열등성·새 방법의 우월성을 단정하지 않습니다**.

![전체 시험 성능과 계산 비용](results/01-full-TEST-quality-and-cost.png)

![시간축 대체의 대응 비교](results/02-temporal-module-paired-comparison.png)

전체 수치는 [성능 요약 CSV](results/full-split-summary.csv), [대응 차이 CSV](results/temporal-method-contrasts.csv), [자원 CSV](results/resource-summary.csv)에 있습니다. 성능이 불리한 조건도 제외하지 않았습니다.

## 폴더 구조

```text
cross_task/             핵심 대체 모듈, 연구 실행기 사본, CPU 집계·시각화 코드
cross_task/tests/       CPU 단위 검사와 선택적 원래 모델 통합 검사
results/               환자 식별자 없는 모델별·집계 CSV, 실제 결과 PNG/PDF
docs/                  공개 사본 변경 기록, 환경/검사/파일 해시 기록
LICENSE                원본 LaBraM MIT 라이선스 보존
```

## 재현 수준과 제외 자료

| 수준 | 이 공개 폴더만으로 가능 여부 |
|---|---|
| 결과 CSV 확인 및 같은 그래프 재생성 | 가능: CPU·공개 집계 CSV만 사용 |
| 핵심 대체 모듈의 순전파·형상·전극 경계 검사 | 가능: CPU·합성 텐서만 사용 |
| 저장 점수에서 모든 지표와 환자 재표집을 재계산 | 불가: 별도로 보관한 전체 training/evaluation 증거 번들이 필요 |
| 원래 LoRA 삽입·native 모델 기본 구현 복원 | 가능: 공개 공식 기준 커밋에 제공 패치를 적용하며 선택적 CPU 통합 검사 실행 가능 |
| 원래 18개 모델의 동일 훈련·전체 평가 재실행 | 불가: native 기본 구현은 패치로 복원할 수 있으나 승인 데이터, 원래 교사 가중치, 고정 프로토콜·registries·original-study·pilot-study 증거는 별도 필요 |

공개 폴더에는 EEG 원자료·전처리 파일, TUAB 구간별 예측 점수, 환자·기록 ID, 체크포인트, SSH 키, 접속 정보, 원래 GPU/container 식별자를 넣지 않았습니다. 공개 CSV는 모델별/모델군별 집계 값이며 환자별 행을 포함하지 않습니다. [공식 TUH EEG 안내](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/)에서 데이터 사용 승인을 별도로 받아야 합니다.

원래 실험의 교사는 이미 TUAB에 적응된 Q/V rank8 LoRA 모델입니다. 해당 모델의 최초 50에포크 학습 비용은 이미 발생하였으며 이번 압축으로 소급하여 감소하지 않습니다. 원본 교사 모델은 세 시드이지만 복구 학습 RNG는 공통 고정했으므로 세 독립 복구 시드 실험이 아닙니다. 모든 복구 조건은 선택된 체크포인트가 200/400회이더라도 총 800회 성공 업데이트를 수행했습니다. 시간·메모리 프로파일은 별도 BCE-only 측정이며 실제 교사 기반 복구 학습의 모든 준비 비용을 대신하지 않습니다.

전체 검증에는 체크포인트 선택용 부분집합이 포함되며, 기존 LoRA의 과거 시험 결과를 이미 확인한 이력이 있습니다. 새 대체 모델의 체크포인트와 평가 계획을 고정한 뒤 전체 시험을 수행했지만, 연구 전체가 처음 보는 독립 데이터라고 주장하지 않습니다. 환자 재표집 구간은 세 고정 모델에 조건부이며 독립 복구 난수의 불확실성까지 포함하지 않습니다.

## CPU에서 공개 결과 그림 재생성

프로젝트 루트에서 다음 순서로 실행합니다. 명령은 데이터 다운로드나 GPU 훈련을 시작하지 않습니다.

```bash
python -m venv .venv
```

Windows에서는 `.\.venv\Scripts\Activate.ps1`, Linux에서는 `source .venv/bin/activate`로 가상환경을 활성화한 다음 실행합니다.

```bash
python -m pip install -r requirements-cpu-report.txt
python cross_task/public_aggregate_figures.py --help
python cross_task/public_aggregate_figures.py --results results --outputdir public-figures
```

실제 CPU 집계 환경은 Python 3.11.14·NumPy 1.26.4·scikit-learn 1.4.2·Matplotlib 3.8.4입니다. 생성된 `public-figures/`에는 실제 공개 집계 CSV에서 다시 그린 PNG/PDF가 저장됩니다. 이는 구간별 점수의 지표 재계산이나 모델 재학습이 아닙니다.

## CPU 모듈 데모와 단위 검사

**추가 검증 결과:** 공식 기준 커밋과 제공 패치로 복원한 native 소스, 이 공개 폴더의 `cross_task` 사본을 함께 불러와 CPU 단위 검사 **34개 모두 통과(건너뜀 0개)**했습니다. 비공개 native 스냅샷을 import하지 않았으며, 기존 환경만 사용하고 GPU·EEG 원자료를 사용하지 않았습니다. 상세 환경과 검증 범위는 [패치 검증 기록](docs/portable-labram-patch-validation.json)에 있습니다.

```bash
python -m pip install -r requirements-cpu-core.txt
python cross_task/demo_bridge_cpu.py --help
python cross_task/demo_bridge_cpu.py
python -m unittest discover -s cross_task/tests -p "test_*.py" -v
```

실제 CPU 검사는 torch 2.7.1+cu128 빌드에서 CPU 장치만 사용했습니다. `requirements-cpu-core.txt`는 기본 버전을 고정하며 CPU/CUDA 휠 배포처를 선택하지는 않습니다. 데모 입력은 형상 검사용 합성 텐서이며 실제 뇌파·학습 결과가 아닙니다. 공개 원본과 패치를 적용하기 전에는 기본 검사 31개가 통과하고 선택적 native 통합 검사 3개가 건너뛰어집니다. 위의 패치를 적용한 `LaBraM/`을 함께 사용하면 통합 검사도 실행할 수 있습니다.

선택적 native 검사에 사용한 추가 라이브러리 버전은 timm 0.9.16, einops 0.8.1, torchvision 0.22.1+cu128입니다. 새 환경에서는 기존 가상환경·운영체제에 맞는 torch/torchvision 휠을 선택한 뒤 다음 참조 버전을 설치합니다. 공개 결과 그림만 재생성한다면 이 추가 설치는 필요하지 않습니다.

```bash
python -m pip install timm==0.9.16 einops==0.8.1 torchvision==0.22.1
python -m unittest discover -s cross_task/tests -p "test_*.py" -v
```

통합 검사는 비공개 교사나 EEG 없이 합성 텐서와 공개 원본+패치만 사용합니다. 원래 모델의 기본 구현 복원과 모듈 통합을 확인하는 검사이며, 전체 훈련·시험 결과의 공개 재현 성공을 뜻하지 않습니다.

## 전체 점수 증거가 별도로 있는 경우의 CPU 재집계

아래 명령은 승인된 비공개 증거 번들을 가진 경우에만 사용할 수 있습니다. `private-evidence/training`에는 고정 등록부·작업 결과·자원 측정이, `private-evidence/evaluation`에는 고정 평가 계획·전체 점수 NPZ·결과 JSON이 필요합니다. 이 자료는 공개 ZIP에 없습니다.

```bash
python cross_task/report_tuab_replacement_paper.py --help
python cross_task/report_tuab_replacement_paper.py --training-root private-evidence/training --evaluation-root private-evidence/evaluation --outputdir private-outputs/replayed-report
```

비공개 점수에서 모델별 지표와 집계를 다시 계산하고 계획·결과 해시를 확인합니다. 전체 2,000회 재표집 계산 자체를 이 집계 스크립트가 다시 실행하는 것은 아니며, 저장된 재표집 구간과 대응 점추정·공통 환자 추출 해시를 검사합니다. 해당 비공개 자료나 출력을 공개 저장소에 추가하지 마십시오.

## GPU 연구 실행기의 위치와 제한

GPU 실험은 Python 3.10.21·torch 2.5.1+cu118(컴파일 CUDA 런타임 11.8)에서 수행했습니다. 확인된 라이브러리 버전은 `requirements-gpu-reference.txt`와 `docs/verified-environments.json`에 별도 기록합니다. 이는 원래 Linux/A6000 환경의 참조 목록이며 임의의 CUDA/드라이버 환경에 대한 설치 보증이나 완전한 이식형 환경 잠금 파일이 아닙니다. 원본 LaBraM은 위 저장소와 MIT 라이선스를 참고하십시오.

```bash
python cross_task/run_tuab_temporal_replacement.py --help
python cross_task/run_tuab_replacement_ablation.py --help
python cross_task/evaluate_tuab_replacement_ablation.py --help
```

실행기에는 원래 자료·가중치·사전 실험·코드 해시를 엄격하게 확인하는 절차가 남아 있습니다. 공개 사본의 원래 GPU/container 식별자는 실행 불가능한 자리표시자로 치환했습니다. native 기본 구현은 위 공개 패치로 복원할 수 있으나, 원래 교사·승인 데이터·고정 프로토콜과 registries·original-study·pilot-study 증거는 포함하지 않았습니다. 따라서 도움말·핵심 로직 검토는 가능하지만, 이 ZIP만으로 `--train`/`--execute`를 켜면 동일 연구가 즉시 재실행되는 구조가 아닙니다. 새로운 환경으로 이식하는 경우 별도 데이터 준비와 새 출처·평가 계획이 필요하며, 기존 결과의 정확 재현으로 오인해서는 안 됩니다.

## 라이선스와 출처

원본 LaBraM의 MIT 라이선스와 저작권 표시를 `LICENSE`에 그대로 보존했습니다. LaBraM과 LoRA는 기존 연구이며 본 프로젝트는 해당 모델을 기반으로 구현·비교한 수업 프로젝트입니다. 관련 출처와 공개 사본 변경 사항은 [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES.md)에 정리했습니다.
