# 수정 데이터의 SVM 비교: 2026-12-04

`data/names-v004-kr3` 수정본을 변경 없이 사용한다. 이전 실험과 버전 ID는 같지만
train/validation/test 해시가 다르므로 출력은 `outputs/svm_kr3_revision_20261204`에 분리한다.
이번 실행은 데이터 삭제·재라벨링·재분할·추가 합성을 하지 않는다.

| 새 학습 모델 | 특징 | 차원(어휘 100,000개일 때) |
|---|---|---:|
| baseline | 전체 이름 char_wb 1-4 TF-IDF | 100,000 |
| roles | 전체 TF-IDF + 위치 + 앞/뒤 성 후보별 이름 TF-IDF + 후보 표시 | 332,772 |
| roles_last | roles에서 앞 성 후보의 나머지 이름 TF-IDF만 제거 | 232,772 |

학습은 train 전체, 선택은 validation macro-F1이다. 완전히 같은 점수면 차원이 작은 모델을 선택한다.
새 train만으로 어휘·IDF·성 후보를 구성하고 세 모델이 같은 어휘·IDF를 공유한다.
성 후보는 train의 `aug_surname`에서 추출한다. 합성 생성기의 정보를 일부 공유하는 보조 지식이며
독립적으로 검증한 사전은 아니다. 추론 입력은 이름 문자열뿐이다.

모든 신규 모델은 native LinearSVC: C=1, balanced, dual=False, tol=1e-4,
max_iter=10000, seed=42, squared hinge, L2 penalty, one-vs-rest, raw margin argmax.
추가 하이퍼파라미터 탐색은 하지 않는다. 역할 블록 및 최종 결합 벡터를 L2 정규화하므로
블록 하나를 제거하면 전체 특징의 상대적 스케일도 바뀐다.

## 실행

프로젝트 루트에서 기존 scikit-learn 1.9.1 환경으로:

```powershell
$env:PYTHONIOENCODING='utf-8'
& D:/src/NLP/.venv/Scripts/python.exe -u others/svm_kr3_revision/experiment.py
& D:/src/NLP/.venv/Scripts/python.exe others/svm_kr3_revision/verify_results.py
```

보고서는 ReportLab이 있는 번들 Python에서 `others/svm_kr3_revision/build_report.py`로 생성한다.

1. 수정 전 데이터로 학습한 저장 baseline/roles를 새 공통 3분류 test에서 평가한다.
2. 새 train 전역 DF/TF를 배치별 집계해 TF-IDF를 fit하고 세 학습 CSR을 디스크에 저장한다.
3. 모델별 별도 자식 프로세스로 순차 학습한다. 각 프로세스 종료 시 메모리를 반환한다.
4. validation 선택을 파일로 고정한 후 세 모델의 내부 test·공통 test·이진 참고 평가를 수행한다.
5. PCSS는 학습·선택에 사용하지 않는다.

기존 결과가 완료된 단계는 재실행 시 재사용한다. `--phase prepare/fit/evaluate/old`와
`--model baseline/roles/roles_last`로 개별 단계도 실행할 수 있다.
재실행의 총 시간은 해당 실행 호출에서 걸린 시간이며 모델별 fit 시간은 별도로 저장한다.

## 메모리와 진행 상태

- 추가 패키지 없이 Windows API로 자기 프로세스 메모리와 시스템 가용 메모리를 30초 간격으로 기록한다.
- `resources.jsonl`: 현재/최대 resident working set, 현재 private bytes, 시스템 가용 물리 메모리.
- `logs/fit_*.log`: liblinear 최적화 진행 로그와 자원 관측값.
- resident working set의 최대값은 OS high-water 값이다. private bytes 최대 관측값은 표본 간격에 의존한다.
- 파일 memory map은 대규모 CSR 적재를 돕지만 학습 메모리 사용 자체를 없애지는 않는다.
- 표본 축소·병렬 학습·SGD 대체를 하지 않는다.

## 평가와 산출물

공통 3분류 test는 `data/names-v004-kr3/testsets/kr3-common-v1/test.jsonl`이다.
이전 이진 공통 test와 PCSS는 1만 양성 / 1+2 양성의 두 이진 투영으로 별도 보고한다.

`outputs/svm_kr3_revision_20261204/`:

- `protocol.json`: 수정 데이터 manifest 사본, 설정, 버전, 실험 범위.
- `feature_fit.json`, `surname_candidates.json`, `cache_verification.json`: train 전용 통계와 검증.
- `selection_frozen.json`: 신규 test 평가 전에 저장한 validation 선택.
- `comparison.json`: 이전 두 모델의 공통 결과와 신규 세 모델의 모든 평가 결과.
- `verification.json`: 최종 원본 해시·행 정렬·지표 재계산·오답 JSON 검사.
- `{모델}/model.joblib`, `validation.json`, `metrics.json`: 신규 모델과 지표.
- `{모델}/test_errors.json`, `common_errors.json`: **오답만 담은 JSON 배열**.
- `{모델}/test_predictions.jsonl`, `common_predictions.jsonl`, `pcss_predictions.jsonl`: 전체 예측.
- `{모델}/verification.json`, `common_verification.json`: 저장 결과 재계산 및 예측 일치.
- `{모델}/{fit,evaluate}/resources.jsonl`: 단계별 메모리 기록.
- `old_baseline/`, `old_roles/`: 기존 저장 모델의 공통 평가. 재학습하지 않는다.
- `{모델}/cache/`, `labels.bin`: 새 train의 float64 CSR와 라벨.

최종 보고서: `others/svm_kr3_revision/svm_kr3_revision_report.pdf`.

## 해석 제한

공통셋은 이전 test에서 분리됐고 기존 실험에서 이미 평가한 이름들이다.
특징 설계도 이전 test 진단의 영향을 받았다. 이번 실행에서만 신규 test 결과로 재튜닝하지 않는다.
공통셋과 train/validation은 분리되어 있으나 내부 test와는 합성 서양식 이름 group_id를 공유한다.
두 test를 서로 독립인 최종 검증으로 보지 않는다.
공통 클래스 2의 실제 인물 정답은 11건이다. 합성 중심 전체 지표와 실제 인물 성능을 분리한다.
성 앞 클래스 2의 삭제는 평가 범위의 축소이기도 하므로, 모든 어순에 대한 개선으로 일반화하지 않는다.
