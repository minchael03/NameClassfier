# 추가 특징 배율 × 반복 증강 가중치

기준은 `outputs/svm_style_profiles_20261204/both`의 결합 SVM이다.
기존 데이터·모델·OOF 분포·스케일을 보존하고 추가 6개 특징의 배율 및 주 SVM의 샘플 가중치만 바꾼다.

## 고정 후보와 선택

배율 0.125 / 0.25 / 0.5 × 반복 가중치 미적용 / 적용의 6조건이다.
기존 0.25·미적용 모델은 재사용하고 나머지 5개를 순차 학습한다.
기존 역할 특징에는 배율을 적용하지 않는다. 추가 특징의 기존 clip 이후 배율만 변경한다.
SVM은 C=1, class_weight=balanced, dual=False, tol=1e-4, max_iter=10000, seed=42로 유지한다.

반복 단위는 클래스 2 A2 합성에서 `aug_given`이 있으면 정규화한 해당 성분,
나머지에서는 (클래스, group_id)다. train에만 접근해 단위별 행 수 n을 센다.
샘플 가중치는 `a_class / sqrt(n)`, `a_class=N_class/sum_unit(sqrt(n))`이다.
클래스별 총 가중치는 원래 행 수와 같고, 기존 class_weight=balanced를 함께 유지한다.
이는 각 단위의 총 영향력을 같게 만드는 완전 역수 보정보다 완만한 보정이다.
성분 문자열의 사전 등재 여부를 추론 특징으로 추가하지 않는다.

validation macro-F1로 배율만 변경한 최적 후보, 가중치만 변경한 최적 후보, 전체 최적 후보를 선택한다.
각 선택에는 기준 모델도 포함한다. 정확히 동률이면 기준 → 미가중 → 0.25에 가까운 배율을 선호한다.
모든 선택을 저장한 뒤 기준 및 중복을 제거한 선택 모델들만 공통 test에서 평가한다.
테스트 결과로 후보·배율·선택을 재조정하지 않는다.

## 누수와 해석

기존 train 전용 TF-IDF/성 후보 및 그룹 교차 적합 표기 분포를 그대로 재사용한다.
반복 횟수·가중치는 train에서만 계산한다. validation/test는 표기 분포와 가중치 추정에 쓰지 않는다.
원본 해시와 기존 모델 해시, OOF 캐시 변환 대응, 전체 train 가중치, 공통 예측·오답을 검증한다.
공통셋과 그 오답은 이미 여러 차례 분석한 자료이므로 결과는 고정 벤치마크 후속 비교다.
같은 합성 이름 성분의 반복 행은 독립적인 새 이름 사례가 아니다.
외부 서양식 이름 사전은 사용하지 않으며, 메모리 비용도 측정하지 않는다.

## 실행

```powershell
D:/src/NLP/.venv/Scripts/python.exe -u others/svm_gain_weights/experiment.py --self-check
D:/src/NLP/.venv/Scripts/python.exe -u others/svm_gain_weights/experiment.py
D:/src/NLP/.venv/Scripts/python.exe -u others/svm_gain_weights/verify_results.py
```

결과: `outputs/svm_gain_weights_20261204/`.
모델별 `validation.json`, 선택 모델별 `common_metrics.json`, `common_errors.json`(오답 JSON 배열),
`common_changes_vs_reference.json`(교정·회귀 전부), `common_predictions.jsonl`.
설정·선택·가중치 감사·검증은 별도 JSON으로 저장한다.

검증 후 `build_report.py`를 ReportLab/pypdf가 포함된 Codex 번들 Python으로 실행한다.
보고서: `others/svm_gain_weights/svm_gain_weights_report.pdf`.
PDF 전 페이지를 렌더링해 표·한글·페이지 구성을 확인한다.

## 이번 실행 결과

validation 선택은 gain_only=g0500, weight_only=reference, overall=g0500이다.
반복 보정 세 조건 모두 기존 결합 모델의 validation Macro F1을 넘지 못했다.
선택 후 공통 test에서 기준 및 g0500을 비교했다.

| 공통 test | Macro F1 | 전체 오답 | 2→1 |
|---|---:|---:|---:|
| 기존 결합 SVM | 99.5500% | 135 | 92 |
| 배율 0.5 · 미보정 | 99.5467% | 136 | 93 |

교정 1건, 회귀 2건으로 실질적인 개선을 확인하지 못했다.
반복 보정은 혼합 클래스 원본 그룹 단위의 비중을 행 수 2.49%에서 가중치 합 20.55%로 바꿨다.
따라서 이 결과를 모든 반복 보정 방식의 효과가 없다는 근거로 일반화하지 않는다.
전체 train 3,883,091행 가중치와 공통 30,000행 저장 결과 검증을 통과했다.
