# NameClassfier

이름 문자열의 **한국어 작명·로마자 표기 패턴**을 분류하는 NLP 프로젝트의 Linear SVM 실험입니다.
추론 입력은 이름 문자열뿐이며, 실제 인물의 국적·민족을 판정하는 모델은 아닙니다.

| 라벨 | 패턴 |
|---|---|
| 0 | 비한국 패턴 |
| 1 | 한국 패턴 |
| 2 | 서양식 이름과 한국 성의 혼합 패턴 |

## 최종 기준과 완료 결과

최종 기준은 `svm_cost_diversity_20261206/cost200`입니다. 역할·표기 특징의 LinearSVC에서
train balanced class weight의 클래스 2 비용을 2배로 사용했습니다.
공통 테스트셋 `kr3-common-v1`은 30,000행이며 클래스별로 10,000행입니다.

| 완료 모델 | 공통 Macro F1 | 전체 오답 | 혼합→한국식(2→1) |
|---|---:|---:|---:|
| 최종 기준: 비용 2배 SVM | 99.5600% | 132 | 91 |
| 앞 성 후보 조건부 K-C 재학습 | 99.5500% | 135 | 94 |

조건부 K-C 후보는 validation에서도 기준보다 낮아 채택하지 않았습니다.
수치 원본은 [기준 집계](results/baseline.json), [조건부 K-C 집계](results/first_kc_gate.json)에 있습니다.

**마지막 위치 해시 충돌 제거 실험은 사용자 요청으로 학습 중단했습니다.**
저장 최종 모델이나 테스트 성능은 없으며 완료 결과에 포함하지 않습니다.
K-C 제거 후보는 범위 변경 전에 학습·validation까지만 끝났고 공통 테스트는 실행하지 않았습니다.
둘 다 적용하는 모델은 학습하지 않았습니다. [전체 실험 상태](results/experiment_status.json)를 확인하세요.

## 특징과 평가 원칙

- 전체 이름: `char_wb` 문자 1~4-gram TF-IDF.
- 이름 역할: 앞/뒤 성 후보 가설에 따른 이름 부분의 문자 2~4-gram, 위치·후보 표시.
- 표기 점수: train 기반 K/C/W backoff 문자 모델과 OOF 수치 특징.
- 분류기: native `LinearSVC`, raw margin argmax, 3분류.
- 학습은 train만, 선택은 validation Macro F1, 성능 보고는 공통 test에서 수행합니다.
- PCSS는 학습하지 않습니다. 외부 서양식 이름 사전과 test 오답의 학습 편입도 없습니다.
- 공통셋은 반복 오답 분석과 가설 수립에 사용됐으므로 새로운 블라인드 평가가 아닙니다.
- 성 후보·표기 프로필의 약한 감독, 합성 라벨과 같은 이름 변형의 상관을 보고서에 명시했습니다.

## 구성과 보고서

| 폴더 | 내용 |
|---|---|
| `others/svm` | 초기 이진 SVM, 보고서 공통 스타일 |
| `others/svm_kr3`, `svm_kr3_roles`, `svm_kr3_revision` | 3분류·역할 특징·수정 데이터 비교 |
| `others/svm_style_profiles` | K/C/W 표기 특징, OOF |
| `others/svm_component_scores`, `svm_gain_weights` | 성분 점수·블록 가중치 실험 |
| `others/svm_cost_diversity` | 최종 비용·성분 다양성 실험 |
| `others/svm_first_kc_gate` | 완료된 조건부 K-C 실험, 반복 오답 분석 |
| `others/svm_kc_position` | **중단된** 위치 충돌 제거 프로토타입 |
| `results` | 공개용 집계·실험 상태·데이터 해시 |

- [최종 비용·성분 다양성 보고서](others/svm_cost_diversity/svm_cost_diversity_report.pdf)
- [앞 K-C 조건부 재학습 보고서](others/svm_first_kc_gate/svm_first_kc_gate_report.pdf)
- [K/C/W 표기 특징 보고서](others/svm_style_profiles/svm_style_profiles_report.pdf)
- [수정 데이터와 역할 특징 보고서](others/svm_kr3_revision/svm_kr3_revision_report.pdf)

나머지 완료 보고서는 해당 실험 폴더에 있습니다.
`name_pattern_smoke.py`는 별도 초기 성씨 목록 smoke 실험이며 최종 3분류 모델이 아닙니다.

## 환경

실험 환경은 Python 3.12.14, scikit-learn 1.9.1입니다.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-repro.txt
```

Windows에서 검증했습니다. 일부 이전 자원 기록은 Windows API를 사용합니다.
PDF 생성은 `requirements-report.txt`와 맑은 고딕(`C:/Windows/Fonts/malgun*.ttf`)을 사용합니다.
보고서를 읽는 데 PDF 생성 패키지는 필요하지 않습니다.

## 데이터와 재현 범위

데이터·모델·캐시는 Git에 포함하지 않습니다. 내부 원본을 아래 경로에 배치하고
[데이터 행 수·SHA-256](results/dataset_fingerprints.json)과 대조하세요.

```text
data/names-v004-kr3/
  manifest.json
  train.jsonl
  validation.jsonl
  test.jsonl
  testsets/kr3-common-v1/
    manifest.json
    test.jsonl
    held_out_variants.jsonl
```

과거 실험은 수정 전 데이터·저장 모델 또는 별도 Wikidata/PCSS 입력을 요구할 수 있습니다.
동일 버전 이름의 데이터도 수정 전후 해시가 다르므로 각 하위 README를 확인하세요.
데이터를 자동 다운로드하거나 재배포하지 않습니다.

데이터 없이 특징 로직과 기존 단위 테스트만 확인할 수 있습니다. 아래 명령은 학습하지 않습니다.

```powershell
python -m others.svm_kr3_roles.features
python -m others.svm_style_profiles.features
python others/svm_first_kc_gate/experiment.py --self-check
python others/svm_kc_position/experiment.py --self-check
python -m unittest discover -s others/svm -p "test_*.py"
```

전체 학습은 수백만 행과 선행 실험의 캐시·저장 모델이 필요합니다.
빈 clone에서 마지막 스크립트만 실행하면 재현되지 않습니다. 각 폴더 README에 명시된
선행 데이터·산출물을 먼저 준비해야 합니다. 최종 비용 모델은 역할 캐시와 OOF 표기 특징을 재사용합니다.
공개 집계·PDF만으로 전체 학습과 행별 예측을 즉시 재검산할 수는 없습니다.

행별 오답 JSON과 교정·회귀는 로컬 `outputs/<실험>/<모델>/`에 보존했습니다.
공개 업로드에는 원본 데이터, 행별 이름·예측, 대용량 모델·캐시, 다른 팀원의 작업물을 제외했습니다.
