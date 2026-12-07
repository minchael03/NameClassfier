# 표기 분포 특징 + 기존 역할 SVM

데이터: 수정된 `data/names-v004-kr3`, 공통 test: `testsets/kr3-common-v1/test.jsonl`.
이전 `outputs/svm_kr3_revision_20261204/roles`를 고정 기준 모델로 사용한다.
기존 데이터·모델·예측은 수정하지 않는다. 외부 서양식 이름 사전과 test 이름 예외 규칙은 사용하지 않는다.
메모리 비용은 측정하지 않는다.

## 세 가지 실험

| 모델 | 추가 특징 |
|---|---|
| kc | 첫 토큰 / 마지막 토큰을 제외한 이름 부분의 K-C 평균 로그확률 차이 2개 |
| mixed | 마지막 토큰이 기존 성 후보이면 이름 부분의 W 상대 점수 최대·평균, K·C 상대 점수 최대 4개 |
| both | 위 6개 모두 |

K/C/W 상대 점수는 해당 문자 분포 로그확률에서 나머지 두 분포의 최댓값을 뺀다.
K-C는 두 분포의 로그확률 차이다. 글자 수(EOS 포함)로 정규화한다.
두 성 위치 가설을 유지하며 새 특징으로 클래스를 강제하지 않는다.

## 표기 분포 학습 자료

- K: train 클래스 1의 이름 성분. 기존 성 후보가 한쪽 끝에서만 일치하면 그 토큰을 제외한다.
- C: train 클래스 0, F0, 국가 코드 CN/HK/TW/MO. 같은 성 후보 제외 규칙을 쓴다.
- W: train의 두 토큰 클래스 2에서 첫 토큰. 이니셜과 비로마자 성분은 제외한다.
- 양끝 모두 성 후보이거나 후보가 없으면 K/C 자료는 양쪽을 임의 확정하지 않고 전체 토큰을 유지한다.
- K/C는 원본 그룹당 총 가중치 1, W는 정규화한 이름 토큰당 총 가중치 1로 반복을 완화한다.

**C는 검증된 중국식 언어 라벨이 아닌 지역 출처의 약한 감독 신호다.**
F0 안에도 서양식 성분이 포함될 수 있다. 고정 해시로 뽑은 train 표본 20건을 감사 파일에 남긴다.
W 역시 기존 클래스 2 라벨 정책을 따르는 학습 성분이며 외부의 정답 사전이 아니다.
추론 시 입력은 이름 문자열 하나이고 출처·국가·라벨·aug_given은 입력하지 않는다.

## 누수 방지

1. 원본 group_id를 같은 fold에 둔다. 알려진 aug_given 및 두 토큰 클래스 2 이름이 같은 그룹들도 union으로 연결한다.
2. train을 이 연결 그룹 기준 3 fold로 나눈다. 각 fold의 학습용 특징은 **나머지 두 fold만** 합산한 문자 분포에서 계산한다.
3. validation/test의 특징은 train 전체 분포에서 계산한다. 학습용 캐시는 OOF, 저장 모델의 변환기는 full-train 분포이므로 서로 완전히 같아야 하는 것은 아니다.
4. 추가 수치의 스케일은 OOF train만으로 계산한다. 평균을 빼지 않고 표준편차(최소 .05)로 나누고 [-5,5]로 clip한 후 고정 계수 .25를 곱한다.
5. 기존 역할 벡터는 그대로 두고 추가 특징만 연결한다. 새 전체 L2 정규화를 적용하지 않아 공통 기본 특징이 변하지 않는다.
6. validation macro-F1로 기준 모델과 세 변형 중 하나를 선택한다. 정확히 동률이면 차원이 작은 쪽을 선택한다. 선택 파일 저장 후 신규 공통 test를 평가한다.

문자 분포는 1-4그램 backoff(최대 문맥 3자), unigram alpha=.5, backoff mass=5다.
영문 소문자·하이픈·아포스트로피와 BOS/EOS를 사용한다. NFKD 악센트 정리는 표기 점수에만 적용하며 원본을 수정하지 않는다.
스케일·평활화·SVM 설정을 test 결과에 맞춰 다시 고르지 않는다.
원래 TF-IDF/성 후보는 기존 기준 모델의 train 전용 통계를 그대로 공유한다.

학습은 동일 LinearSVC: C=1, balanced, dual=False, tol=1e-4, max_iter=10000, seed=42.
프로세스별 순차 학습이며 표본 축소나 SGD로의 대체는 없다.

## 실행

프로젝트 루트에서:

```powershell
$env:PYTHONIOENCODING='utf-8'
& D:/src/NLP/.venv/Scripts/python.exe others/svm_style_profiles/experiment.py --self-check
& D:/src/NLP/.venv/Scripts/python.exe -u others/svm_style_profiles/experiment.py
& D:/src/NLP/.venv/Scripts/python.exe others/svm_style_profiles/verify_results.py
```

ReportLab이 있는 번들 Python으로 `others/svm_style_profiles/build_report.py`를 실행한다.
결과는 `outputs/svm_style_profiles_20261204`, PDF는 `others/svm_style_profiles/svm_style_profiles_report.pdf`다.

## 결과 파일

- `protocol.json`, `environment.json`: 고정 실험 설정과 실행 환경.
- `train_profile_audit.json`, `fold_components.json`, `profile_fit.json`: 학습 코퍼스·연결 그룹·fold별 통계.
- `oof_profiles.joblib`, `full_profile.joblib`: 제외-fold 분포 세 개 및 full-train 분포.
- `oof_raw.bin`, `oof_folds.bin`, `scaling.json`: 학습용 6차원 점수와 fold, train 전용 스케일.
- `cache_verification.json`: fold별 직접 변환과 학습 CSR의 일치 검사.
- `reference/`: 기준 모델의 동결된 공통 평가 사본과 모델 해시. 모델을 재학습하지 않는다.
- `{kc,mixed,both}/model.joblib`, `validation.json`, `common_metrics.json`: 모델 및 지표.
- `{모델}/common_errors.json`: **오답만 모은 JSON 배열**.
- `{kc,mixed,both}/common_changes_vs_reference.json`: 기준 모델 대비 교정·회귀 사례 전체와 기준 예측.
- `{모델}/common_predictions.jsonl`: 원본 필드·예측·세 margin·margin gap이 있는 전체 예측.
- `selection_frozen.json`, `comparison.json`, `verification.json`: 선택·전체 비교·독립 검증.
- `logs/`: 준비·native SVM 최적화·평가 로그. 메모리 로그는 만들지 않는다.

공통 test는 이전 실험과 오답 분석에 이미 사용했다. 직접 학습 누수를 막아도 연구 전체의 블라인드 독립성은 회복되지 않는다.
내부 test와 공통 test도 일부 합성 이름 그룹을 공유한다. 이번에는 요청한 공통 test 비교에 집중하고 다른 test/PCSS 재평가는 추가하지 않는다.
공통 클래스 2의 실제 인물 정답은 11건뿐이다. 합성 여부·중국권 출처 부분집합·혼합 오탐을 분리해 보고한다.
문화권 메타데이터 활용 효과와 순수한 문자열 표현 개선 효과를 분리해 해석한다.
