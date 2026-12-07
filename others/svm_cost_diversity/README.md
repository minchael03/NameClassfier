# 혼합 클래스 비용·조합 다양성 실험

기준은 `outputs/svm_style_profiles_20261204/both`의 역할 + K/C/W 표기 분포 SVM이다.
원본 데이터, 기존 모델, 기존 특징 정의를 보존한다. 외부 이름 사전, PCSS 학습,
모델별 메모리 비교, 공통 test 오답의 학습 편입은 하지 않는다.

## 완료 결과 (공통 test 30,000행)

| 후보 | Macro F1 | 오답 | 2→1 | 교정 / 회귀 |
|---|---:|---:|---:|---:|
| 기존 결합 | 99.5500% | 135 | 92 | - |
| 혼합 비용 1.25배 | 99.5567% | 133 | 91 | 2 / 0 |
| 혼합 비용 1.5배 | 99.5567% | 133 | 91 | 2 / 0 |
| 혼합 비용 2배 | 99.5600% | 132 | 91 | 3 / 0 |
| 기존 조합 균등화 | 99.5467% | 136 | 93 | 2 / 3 |
| 비용 2배 + 균등화 | 99.5600% | 132 | 90 | 7 / 4 |

validation 선택은 비용 2배다. 선택을 고정한 뒤 위 후보 전부를 사전 지정 비교했다.
공통 점수로 재선택하지 않았다. 모든 후보의 비합성 오답은 21건이다.
선택 모델은 Vladimir Lee, Lay Lay Lim, Ron Jeong 3건을 교정했다.
Autumn/Pilar/Keri/Reina의 2→1 90건은 그대로이며, 이 성분들은 train class0에서만
토큰으로 등장했고 class2에는 없었다. 단어 노출과 혼합 역할 감독은 다르다.

내부 진단은 본 성분 200종의 새 조합 2,933행에서 혼합 재현율 100%,
완전히 미등록인 200종의 조합 3,200행에서 91.5625%였다. 제한된 합성 probe이며
공통 test 전체의 Macro F1이나 순수한 기억 효과의 인과적 크기가 아니다.

`verification.json` 전체 검산 통과. 보고서: `svm_cost_diversity_report.pdf`.
`common_component_coverage.json`, `combination_distribution.json`,
`rejected_overlap_label_audit.json`은 **최종 선택 후의 설명용 감사**이며 학습 재료가 아니다.
원본 생성안 중단과 대안의 범위는 아래 변경 이력에 구분했다.

## 실행 중 변경: 프로토콜 v2

첫 생성 감사에서 validation 36, internal test 13, common 21, held variants 1건의
전체 이름 중복이 발견돼 **새 조합 학습을 전부 중단**했다. 겹친 행만 제거하거나
평가 이름을 보고 재생성하지 않았다. 아래 3번의 새 조합안은 실행하지 못한 원안이다.
`protocol_v1_rejected.json`, `protocol_amendment.json`, `overlap_audit.json`,
`rejected_augmentation.jsonl`에 학습 전 중단과 변경 사유를 남긴다.

v2의 diversity는 **기존 train A2 행의 조합 균등화**다. 새 행·새 이름은 추가하지 않는다.
원래 balanced class weight는 유지하고 A2 행에만 다음 sample weight를 적용한다.

`N_A2 / (N_given × N_styles_given × N_surnames_given_style × N_rows_cell)`

대문자 성 형태는 casefold 후 같은 given_surname으로 묶는다. 주어진 이름마다 같은
A2 가중치를 주고, 그 안의 관측된 형태·성 셀에 균등 분배한다. A2 전체·클래스 2 전체
가중치는 원본과 같고 실제 출처 등 non-A2 행은 weight=1이다. 이전 sqrt 반복 가중치
실험과 달리 클래스 0/1 및 non-A2 혼합 행의 상대 비중을 바꾸지 않는다.
새 이름 종류·새 조합에 대한 학습 효과를 검증한 것으로 해석하면 안 된다.
combined는 비용 단계 우승 배율이 1보다 클 경우에만 이 가중치와 결합한다.
변경은 어떤 새 모델의 validation 평가보다 앞서 기록했다.

`combination_weights.bin`, `combination_audit.json`이 실제 학습에 사용한 가중치다.

## 진단 엄격화: 프로토콜 v3

혼합 그룹 fold 0만 제외했을 때 해당 A2 given들이 다른 외국 이름의 토큰으로 남아,
완전히 미등록인 성분을 확보할 수 없었다. fold 0 A2 given을 seed 42 SHA256 순으로
200종 고정하고, 이 토큰이 어느 행에라도 나타나는 다른 source group을 통째로
진단 학습에서 추가 제외한다. 한국 중간 이름 재료도 이 제외를 마친 실제 내부 train에서
가져온다. `diagnostic/purge_design.json`에 토큰·제외 그룹을 기록한다.
최종 비용/균등화 모델의 원본 train에는 이 제외를 적용하지 않는다.
`protocol_v2_before_token_purge.json`, `diagnostic_amendment.json`에 변경을 보존하며
이 변경도 모델 학습·validation·공통 test 재평가 전에 이루어졌다.

## 최초 계획과 검증 (3번은 중단된 v1 원안)

1. train 내부 성분 진단: 기존 성분 연결 3-fold의 fold 0을 제외하고 특징과 SVM을
   다시 학습한다. 어휘·IDF·성 후보·표기 분포·스케일은 내부 train만 사용한다.
   내부 train 행의 분포 특징도 fold 1/2 교차 적합한다. fold 0 원본 평가는
   학습과 같은 전체 정규화 이름을 제외한다. 별도로 같은 4개 형태·성 후보를 쓰는
   새 합성 조합을, 본 A2 이름 성분과 미등록 A2 성분에 각각 만든다.
   미등록 성분은 내부 train 어느 Roman 토큰에도 없는 것만 사용한다.
   이 합성 진단은 모두 클래스 2이므로 recall·2→1/0만 비교하며 Macro F1로 부르지 않는다.
   진단의 새 조합은 평가 전용이며 최종 모델 학습에 사용하지 않는다.
2. 비용: 기존 특징 캐시와 원본 train을 사용한다. 원본 balanced 가중치를 명시적으로
   계산하고 클래스 2에만 1.25, 1.5, 2.0을 곱한 세 후보를 학습한다.
   C=1, dual=False, tol=1e-4, max_iter=10000, seed=42 고정.
   validation Macro F1 최대, 동률은 작은 배율을 선택한다. 기준 배율 1도 포함한다.
3. 다양성: train의 기존 A2 aug_given만 재조합한다. 이름 성분마다 네 형태
   (given surname, given initial surname, given Korean-middle surname,
   Korean-middle given surname)와 형태당 최대 8개 새 성 조합을 만든다.
   기존 train 전체 이름과 같은 것은 추가하지 않는다. 성은 train aug_surname,
   한국 이름 성분은 같은 OOF fold의 기존 A2 행에서 관측한 중간 이름만 사용한다.
   중간 이름은 주어진 aug_given/aug_surname을 실제 문자열에서 제거해 추출한다.
   새 W 성분은 추가하지 않으며 이름·성 종류 확대 실험이 아니다.
   후보는 baseline 비용의 diversity와 비용 단계 우승 배율의 combined
   (배율이 1이면 중복 후보 생략)이다.

다양성 후보는 기존 어휘·IDF·성 후보·표기 분포를 고정한 통제 실험이다.
추가 행의 분포 특징은 해당 given 성분 fold를 제외한 기존 OOF 모델로 만든다.
한국 중간 이름도 같은 fold의 자료에서 가져오므로 그 성분의 원본 행 역시 제외된다.
클래스 2 원본과 추가 행 모두 N2/(N2+Naug) sample weight를 사용한다.
명시적 원본 balanced class weight를 유지해 클래스별 총 유효 가중치가 원본과 같다.
따라서 단순히 혼합 클래스의 전체 비중을 키우는 효과와 조합 효과를 구분한다.

생성 완료 뒤 validation/internal test/common/held-out variants와 전체 이름·aug_given
중복을 감사한다. 평가 자료는 생성 재료·이름 선택·필터로 쓰지 않는다.
중복이 발견되면 자동으로 빼거나 다시 생성하지 않고 검사를 실패시킨다.

모든 후보의 validation 점수로 최종 선택을 저장한 **후** 새 후보 전부를 공통 test에서
사전 지정 비교한다. 정확히 같은 점수면 기준 → 비용 → 다양성 → 결합,
같은 계열이면 작은 비용 배율을 우선한다. test로 선택·설정을 변경하지 않는다.
공통 test는 이전부터 분석한 고정 벤치마크이므로 새로운 블라인드 검증은 아니다.

## 실행

```powershell
D:/src/NLP/.venv/Scripts/python.exe -u others/svm_cost_diversity/experiment.py --self-check
D:/src/NLP/.venv/Scripts/python.exe -u others/svm_cost_diversity/experiment.py
D:/src/NLP/.venv/Scripts/python.exe -u others/svm_cost_diversity/verify_results.py
```

결과는 `outputs/svm_cost_diversity_20261206/`, 보고서는 이 디렉터리에 저장한다.
공통 오답은 후보별 `common_errors.json` JSON 배열, 교정·회귀는
`common_changes_vs_reference.json`에 저장한다.
