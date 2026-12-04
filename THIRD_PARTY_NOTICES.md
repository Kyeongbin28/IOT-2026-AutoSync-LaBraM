# 출처 및 공개 사본 안내

- 기반 모델: [935963004/LaBraM](https://github.com/935963004/LaBraM), Wei-Bang Jiang 등, ICLR 2024. 원본 MIT License(2024 Weibang Jiang)를 `LICENSE`에 변경 없이 보존했습니다.
- LoRA는 [Hu 등, Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)의 기존 적응 방법입니다. 본 프로젝트는 LoRA 자체의 신규성을 주장하지 않습니다.
- 서베이: [Qiu 등, Information Fusion 104, 102190 (2024)](https://doi.org/10.1016/j.inffus.2023.102190).
- 전체 LaBraM 소스, 사전학습 가중치, TUAB 데이터 또는 환자별 예측은 이 묶음에서 재배포하지 않습니다.
- 직접 추가한 대체 모듈과 집계 코드, 공개를 위해 선별한 연구 실행기/지원 함수 및 검사만 포함했습니다. 공개 사본의 machine 식별자 치환과 지원 함수 선별은 `docs/public-copy-changes.json`에 기록했습니다.
- CPU 단위 검사에 들어 있는 소규모 배열과 가짜 ID는 검사 입력일 뿐 실제 TUAB 자료·환자 식별자·성능 증거가 아닙니다.
