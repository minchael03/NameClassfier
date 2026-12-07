# 성·이름 역할 특징 + Linear SVM 통제 실험

`data/names-v004-kr3`의 train/validation/test 및 모든 라벨을 그대로 유지한다.
기존 3분류 모델 `outputs/svm_kr3`와 다음 두 모델을 비교한다.

| 모델 | 입력 특징 |
|---|---|
| baseline | 기존 char_wb 1–4 TF-IDF, 100,000차원 |
| position | baseline + 첫/끝 토큰의 접두·접미 2–4자 + 토큰 수·이니셜 비율, 32,768 해시 차원 |
| roles | position + 앞/뒤 성 후보별 나머지 이름 char_wb 2–4 TF-IDF 별도 공간 + 후보 상태 4개 |

성 후보는 **train의 aug_surname** 148,704행에서 얻은 145개 표기다.
이는 합성 생성기의 지식을 일부 공유하는 보조 정보이며 독립 검증 사전이 아니다.
성 후보 양끝에 모두 해당하면 두 가설을 함께 입력하고, 후보가 없으면 기존·위치 특징을 유지한다.
클래스를 강제로 지정하는 규칙이나 별도의 성 판별 SVM은 없다. 추론 입력은 이름 문자열 하나다.

기존 train 전역 어휘와 IDF를 재사용한다. 각 블록 및 결합 벡터를 L2 정규화한다.
역할 TF-IDF는 기존 IDF를 공유하며 역할별 IDF를 새로 학습하지 않는다.
모든 모델은 native LinearSVC, C=1, balanced, dual=False, tol=1e-4,
max_iter=10000, seed=42, raw-margin argmax를 사용한다.
추가 특징과 블록 정규화 및 train 유래 성 후보 정보가 함께 달라지는 실험이다.

validation macro-F1로 baseline/position/roles 중 선택을 고정한 후 test 전체를 평가한다.
보고하는 최종 성능은 test 값이며 validation 값은 선택 근거로만 기록한다.
기존 공통 Wikidata test와 PCSS는 이진 참고 평가만 한다. PCSS는 학습·선택에 쓰지 않는다.

## 실행

프로젝트 루트에서:

```powershell
& D:/src/NLP/.venv/Scripts/python.exe others/svm_kr3_roles/features.py
& D:/src/NLP/.venv/Scripts/python.exe -u others/svm_kr3_roles/experiment.py
& D:/src/NLP/.venv/Scripts/python.exe others/svm_kr3_roles/compare_predictions.py
```

`--reuse-caches`는 새 특징 캐시를 재사용하고 학습한다.
`--evaluate-only`는 저장 모델·선택 결과로 평가를 다시 실행한다.
모델 로딩 시 프로젝트 루트를 Python 경로에 포함해야 사용자 정의 RoleVectorizer를 찾을 수 있다.
PDF는 ReportLab이 있는 번들 Python에서 `others/svm_kr3_roles/build_report.py`로 생성한다.

## 산출물

`outputs/svm_kr3_roles/`:

- `protocol.json`, `surname_candidates.json`: 통제 설정, 성 후보와 출처·train 해시.
- `selection_frozen.json`: test 전에 고정한 validation 선택 결과.
- `comparison.json`: baseline과 두 변형의 전체 지표.
- `comparison_verification.json`: 모든 test 행 정렬, 오답 수·혼동행렬 재계산, 수정/회귀 수.
- `cache_verification.json`: 직접 변환과 학습 CSR 캐시 특징 일치 검사.
- `{position,roles}/model.joblib`: 변환기·SVM·설정.
- `{position,roles}/validation.json`, `metrics.json`, `verification.json`: 성능과 검증.
- `{position,roles}/test_errors.json`: **오답만 담은 JSON 배열**.
- `{position,roles}/test_predictions.jsonl`, `pcss_predictions.jsonl`: 전체 예측.
- `{position,roles}/cache/`: 전체 train의 memory-mapped CSR. 기존 baseline 캐시는 수정하지 않는다.

보고서: `others/svm_kr3_roles/svm_kr3_roles_report.pdf`.
test를 이용한 설정 재선택이나 후속 튜닝은 수행하지 않는다.
다만 특징 가설은 이전 test 오답 진단에서 출발했으므로 연구 전체의 test 독립성은 보장하지 않는다.
비합성 혼합 패턴 test는 33건뿐이며 전체 성능은 합성 데이터에 크게 좌우된다.
