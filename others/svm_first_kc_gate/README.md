# 앞 성 후보 조건부 K-C 특징: 재학습 비교

기준은 직전 validation 선택 모델인 `outputs/svm_cost_diversity_20261206/cost200/model.joblib`이다.
train 3,883,091행, LinearSVC C=1, 기존 balanced 가중치의 클래스 2만 2배,
dual=False, tol=1e-4, max_iter=10000, seed=42를 그대로 유지한다. sample_weight는 없다.

## 단일 변경

`first_body_K_minus_C`를 **2개 이상 토큰이고 첫 토큰이 기존 성 후보인 경우에만** 켠다.
NFKC/casefold/공백 정리와 surname_key 규칙은 기존 RoleVectorizer와 같다.
양 끝이 모두 성 후보면 첫 가설을 유지한다. 한 토큰 이름은 끈다.
마지막 K-C, W/K/C 표기 점수, 앞/뒤 이름 TF-IDF, 위치, 후보 표시는 변경하지 않는다.

train에서 fit한 기존 어휘·IDF·성 후보·표기 분포·OOF fold·스케일을 동결 재사용한다.
기존 OOF train CSR의 해당 열만 조건부 0으로 만든 뒤 SVM을 처음부터 재학습한다.
스케일은 재추정하지 않는다. 중심화 없는 기존 scale/clip/gain에서 조건부 0은 raw gate와
동치이며, 추가 전체 L2 정규화도 하지 않는다. 나머지 수치 5개 열도 그대로다.
캐시의 indices/indptr는 공유하고 새 data 파일에만 마스킹하며, explicit zero를 유지한다.
이는 특징 차원 감소 실험이 아니다.

## 누수 방지와 평가

- 학습은 원본 train만 사용한다. 원본 데이터·기존 모델·기존 특징 코드는 수정하지 않는다.
- gate는 이름 문자열과 기존 train 성 후보 목록만 사용한다. test 오답 이름을 따로 넣지 않는다.
- 새 사전·추가 합성·PCSS 학습·새 프로필 fit·스케일 탐색·비용 탐색은 하지 않는다.
- 기존 OOF 수치의 활성화만 바꾸므로 새 label-derived 통계가 없다. 추론은 기존 full-train 프로필이다.
- validation Macro F1로 기준/조건부 후보를 선택하고 정확히 동률이면 기준을 유지한다.
- 선택을 저장한 뒤 새 후보는 선택 여부와 무관하게 공통 test에서 사전 지정 비교한다.
- 공통셋과 원본 train/validation/internal test/held variants의 기존 분리는 그대로 둔다.
- 이번 가설은 기존 공통 test의 사후 민감도 분석에서 출발했다. 데이터의 직접 학습 누수 방지와
  연구 전체의 test 독립성은 다르며, 이 공통셋을 새 블라인드 검증으로 표현하지 않는다.
- 이전의 한 특징 전체 0 추론 진단은 재학습 결과가 아니다. 이번 gate는 후보 조건을 보존한다.

## 실행

프로젝트 루트에서:

```powershell
D:/src/NLP/.venv/Scripts/python.exe -u others/svm_first_kc_gate/experiment.py --self-check
D:/src/NLP/.venv/Scripts/python.exe -u others/svm_first_kc_gate/experiment.py
D:/src/NLP/.venv/Scripts/python.exe -u others/svm_first_kc_gate/verify_results.py
```

결과: `outputs/svm_first_kc_gate_20261207/`.
보고서: `others/svm_first_kc_gate/svm_first_kc_gate_report.pdf`.
공통 오답은 후보별 `common_errors.json` 배열이며, `gated/common_changes_vs_reference.json`에
교정·회귀 전체를 저장한다. `protocol.json`/`selection_frozen.json`에 고정 설정과 선택을 기록한다.

검산에서 성 후보 `frozenset`의 pickle 순서 차이 때문에 객체 전체의 원시 joblib hash는
프로세스 간 비교에 적합하지 않음을 확인했다. `vectorizer_state_verification.json`에는
이 두 집합 필드만 정렬하고 나머지 모든 상태를 포함한 해시 및 어휘·IDF·프로필·스케일·
역할 마스크의 동일성 검사를 기록한다. 캐시 수치 전체와 validation/common 특징도 별도로 비교한다.

## 완료 결과

validation Macro F1은 기존 99.530407%, 조건부 99.510695%로 기존 모델을 선택했다.
공통 30,000행의 Macro F1은 99.5600% → 99.5500%, 오답은 132 → 135건,
2→1은 91 → 94건이다. 기존 오답 4건을 교정했지만 정답 7건이 회귀했다.
양쪽 모두 오답인 채 예측만 바뀐 2건(정답 2, 예측 0→1)도 별도로 저장했다.

기존 2→1 91행에서는 첫 K-C 기여가 +0.3154에서 0이 되었지만,
나머지 항·절편의 평균 score(1)-score(2) 기여는 +0.3400 이동했다.
전체 재학습이 다른 계수도 바꾼 결과이므로, 추론 시 한 열만 끄는 사후 진단과 구분한다.
새 모델은 기존 모델을 대체하지 않는다. 검증은 `verification.json`의 모든 검사에서 통과했다.

보고서는 기존 PDF 양식의 6쪽이며 모든 페이지를 렌더링해 확인했다.
`gated/common_errors.json`은 새 모델의 오답 135건만 포함한다.
`gated/common_changes_vs_reference.json`은 교정 4건·회귀 7건,
`gated/common_wrong_prediction_changes.json`은 양쪽 오답의 예측 변경 2건이다.
`error_transition_audit.json`에는 저장 예측으로 재집계한 혼합 클래스 전이표가 있다.
