# 이름 성분 전용 Linear SVM 점수 추가

기준: `outputs/svm_style_profiles_20261204/both`의 역할 + K/C/W 표기 분포 결합 모델.
직전 배율·반복 가중치 실험에서 실질적인 이득이 없었으므로 기존 배율 0.25를 유지한다.
원본 데이터·라벨·분할·기존 모델은 수정하지 않고 외부 서양식 이름 사전은 추가하지 않는다.
추론 입력은 이름 문자열 하나뿐이다. 메모리 비용은 측정하지 않는다.

## 실험

1. 기존 2→1 오답 92행의 `score(1)-score(2)`를 TF-IDF·위치·성/이름 역할·표기 분포·절편으로 분해한다.
2. train의 이름 성분으로 한국식(K=0) 대 혼합 이름의 서양식 성분(W=1) 전용 Linear SVM을 학습한다.
3. 마지막 토큰이 기존 한국 성 후보일 때, 나머지 Roman 비이니셜 토큰의 W 판별 margin 최대·평균 2개를 주 SVM에 추가한다.

성분 자료 조건:

- K: train 클래스 1이며 양 끝 중 정확히 한쪽만 기존 성 후보인 행. 해당 끝을 제외한 이름 토큰.
- W: train 클래스 2의 정확히 두 토큰인 이름. 마지막만 기존 성 후보일 때 첫 토큰.
- NFKD/casefold, a-z·하이픈·아포스트로피만 유지한다. 이니셜·비로마자·빈 성분은 제외한다.
- 각 보조 학습 안에서 토큰·클래스당 한 번만 사용한다. K/W 양쪽에 있는 토큰은 그 학습 부분집합 안에서만 제외한다.
- 중국권 출처를 W 정답으로 간주하지 않는다. 중국식 이름은 보조 이진 분류기의 별도 클래스가 아니므로 W 점수가 커질 수 있다는 한계가 있다.

고정 성분 모델: char_wb 1-4gram TF-IDF, min_df=2, 최대 100,000차원, sublinear TF, L2.
LinearSVC C=1, balanced, dual=False, tol=1e-4, max_iter=10000, seed=42.
주 SVM도 동일 설정이며 sample_weight는 적용하지 않는다.
기존 332,778차원 벡터를 보존하고 OOF train 표준편차(최소 .05), 중심화 없음,
[-5,5] clip, 고정 배율 .25로 조정한 2개 열만 연결한다. 전체 벡터를 다시 정규화하지 않는다.

## 교차 적합과 평가

기존 `fold_components.json`과 `oof_folds.bin`의 3-fold를 공유한다.
같은 원본 그룹과 알려진 합성 서양식 이름 그룹은 같은 fold이며,
학습 행의 새 점수는 자기 fold 전체를 제외한 성분 모델로 만든다.
어휘·IDF·분류기·상충 토큰 제외는 각 학습 부분집합 안에서만 추정한다.
validation/test는 전체 train 성분으로 학습한 모델을 사용한다.

한국식 성분의 같은 표기가 서로 다른 사람 그룹에 반복될 수 있다.
따라서 K 성분 OOF는 완전한 미등록 단어 평가가 아니며, 해당 중복 수를 감사 파일에 남긴다.
알려진 W 성분의 그룹 연결은 유지하고 raw W 성분의 fold 간 중복 0을 확인한다.
성분 정답은 기존 이름 라벨·역할 추정에서 유도한 약한 감독이며 언어학적 정답 사전이 아니다.

validation macro-F1로 기준/새 후보를 선택하고 완전 동률이면 기준을 유지한다.
선택을 저장한 뒤 사전에 정한 **새 후보도 항상 공통 test에서 비교**한다.
test 점수로 후보·설정·선택을 바꾸지 않는다. 공통셋은 이전부터 분석한 고정 벤치마크로 블라인드가 아니다.
성분 OOF 지표는 진단용일 뿐 모델 선택에 사용하지 않는다.

## 실행·파일

```powershell
D:/src/NLP/.venv/Scripts/python.exe -u others/svm_component_scores/experiment.py --self-check
D:/src/NLP/.venv/Scripts/python.exe -u others/svm_component_scores/experiment.py
D:/src/NLP/.venv/Scripts/python.exe -u others/svm_component_scores/verify_results.py
```

검증 뒤 `build_report.py`를 Codex 번들 ReportLab Python으로 실행하고 PDF 전 페이지를 렌더링·검토한다.
결과: `outputs/svm_component_scores_20261206/`.
보고서: `others/svm_component_scores/svm_component_scores_report.pdf`.

- `protocol.json`, `environment.json`, `provenance.json`: 고정 설정·환경·기준 모델 해시.
- `component_corpus.json`, `component_audit.json`, `auxiliary_fits.json`: fold별 자료·감사·성분 OOF 진단.
- `aux_{0,1,2,full}.joblib`, `aux_*_tokens.json`: 성분 모델과 실제 학습 토큰.
- `oof_component.bin`, `scaling.json`: 학습용 점수와 train 전용 스케일.
- `component/model.joblib`, `component/validation.json`: 최종 모델·선택용 지표.
- `*/common_metrics.json`, `*/common_predictions.jsonl`, `*/common_errors.json`: 공통 지표·전체 예측·오답만 JSON 배열.
- `component/common_changes_vs_reference.json`: 교정·회귀 전체 JSON.
- `*/contributions.json`: 동일한 기준 2→1 92행의 점수 분해. 상관된 특징의 인과적 중요도를 의미하지 않는다.
- `selection_frozen.json`, `comparison.json`, `verification.json`: 선택·비교·독립 재검산.

기여도 분해는 이전 test 오답에서 가설을 해석하는 후속 분석이며, 새 후보 선택에 test를 사용하지 않는다.
