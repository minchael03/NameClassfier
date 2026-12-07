# names-v004-kr3 + 기존 Linear SVM

원본 `data/names-v004-kr3/{train,validation,test}.jsonl` 전체를 그대로 사용한다.
라벨은 `pattern_class`, 특징 입력은 `text`만 사용한다. 행 삭제·재라벨링·분할 변경은 하지 않는다.

1. train 전체에서 문자 경계 1-4그램 TF-IDF를 fit한다.
2. 네 LinearSVC 후보를 validation macro-F1로 비교하고 모델을 고정한다.
3. test 전체를 3분류하고 실제/합성·출처·규칙별 지표를 계산한다.
4. 기존 공통 Wikidata test와 PCSS는 이진 참고 평가만 수행한다. PCSS는 학습하지 않는다.

## 실행

프로젝트 루트에서 기존 scikit-learn 1.9.1 환경으로 실행한다.

```powershell
& 'D:/src/NLP/.venv/Scripts/python.exe' others/svm_kr3/train_evaluate.py --self-check
& 'D:/src/NLP/.venv/Scripts/python.exe' -u others/svm_kr3/train_evaluate.py
```

저장 모델로 평가만 다시 실행하려면 `--evaluate-only`를 사용한다.
특징과 학습 CSR 캐시를 재사용해 학습하려면 `--reuse-features`를 사용한다.

## 설정

- 기존 모델: char_wb 1-4, min_df=3, max_features=100000, sublinear TF, smooth IDF, L2 정규화.
- 분류기: native `LinearSVC`, L2 penalty, squared-hinge loss, one-vs-rest.
- 후보: C=0.3/1/3, class_weight=None 및 C=1 balanced. Seed 42.
- 예측: 세 원시 margin 중 argmax. 확률 보정·클래스별 임계값 조정 없음.
- 390만 행을 메모리에 한 번에 적재하지 않고 전역 DF/TF 통계를 배치별로 합산한다.
- 작은 검증 자료에서 일반 scikit-learn TF-IDF와 동일한 어휘·특징 값을 확인한다.
- float32 TF-IDF를 native liblinear 입력용 float64 CSR memory map으로 저장한다.
- 표본 축소나 SGD로의 분류기 교체는 수행하지 않는다.

## 결과 파일

`outputs/svm_kr3/`에 모델, 선택 결과, 지표와 JSON 예측을 저장한다.

- `model.joblib`: TF-IDF와 선택한 3분류 SVM.
- `validation_trials.json`, `selection_frozen.json`: 네 후보와 validation 선택 근거.
- `metrics.json`: 3분류 test·실제/합성·출처·규칙별 지표, 이진 외부 참고 결과.
- `test_predictions.jsonl`: 원본 행과 예측 클래스·세 margin·margin gap.
- `test_errors.json`: 오답만 모아 margin gap 내림차순 정렬.
- `pcss_predictions.jsonl`: 기존 LLM 참조 판정과 3분류 예측.
- `verification.json`: 원본 파일 해시 유지·저장된 혼동행렬·재로딩 검사 결과.
- `cache/`: 대용량 학습 CSR 캐시와 행렬 메타데이터.

PDF 보고서: `others/svm_kr3/svm_kr3_report.pdf`.
PDF 생성은 번들 Python의 ReportLab과 기존 보고서의 맑은 고딕 스타일을 사용한다.

## 해석 제한

원본 라벨 충돌과 관련 표기의 분할 간 중복은 수정하지 않았다.
비합성 클래스 2 test는 33건이므로 합성 중심 전체 지표와 함께 봐야 한다.
기존 이진 실험과 학습량·출처·평가 라벨이 다르므로 macro-F1을 이전 이진 F1과 직접 비교하지 않는다.
PCSS에는 독립 3분류 정답이 없으며, 두 이진 투영의 참조 일치도만 제공한다.
