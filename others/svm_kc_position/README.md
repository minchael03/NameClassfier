# 위치 해시 충돌 제거 프로토타입: 중단됨

사용자가 2026-12-07 실험 종료를 요청했습니다. 최종 결과로 사용하지 않습니다.

| 후보 | 현재 상태 |
|---|---|
| K-C 두 열 제거 | 범위 변경 전에 학습·validation 완료. 공통 test 미실행, 채택·검증 완료 아님 |
| 위치 충돌 제거 | 고유 열 186,615개와 캐시 구성 후 native fit 도중 중단. 최종 모델·성능 없음 |
| 둘 다 적용 | 캐시만 구성, 학습 미실행 |

기준은 `outputs/svm_cost_diversity_20261206/cost200/model.joblib`입니다.
전체 상태는 루트 `results/experiment_status.json`과 로컬
`outputs/svm_kc_position_20261207/STOPPED_BY_USER.json`에 기록했습니다.

`features.py`에는 K-C 열 제거와 위치 고유 열 교체 구현이 남아 있습니다.
위치 키는 train에서만 구성한 DictVectorizer로 표현하고 미관측 추론 키는 무시합니다.
위치 블록 norm과 나머지 특징 값을 보존합니다. 활성 후보는 사용자가 마지막으로 좁힌
위치 충돌 제거 단독이며, 중단 이후 자동 재실행하지 않았습니다.

```powershell
python others/svm_kc_position/experiment.py --self-check
```

이 명령은 데이터 없이 로직만 확인하며 학습하지 않습니다.
`verify_results.py`와 `build_report.py`는 학습·공통 평가 완료를 전제로 한 초안입니다.
이 중단 실행에서는 전체 검증 완료나 PDF 생성이 이뤄지지 않았습니다.
