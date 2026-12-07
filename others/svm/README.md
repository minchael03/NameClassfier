# 한국어 이름 작명·표기 패턴: TF-IDF + Linear SVM

이름 문자열의 패턴 1/0을 분류하는 실험이다. 원본 국가 정보는 특징에 넣지 않는다.
Wikidata로만 학습·개발·보정하고 PCSS는 최종 외부 평가에만 사용한다.

## 데이터와 선택 기준

- `data/wikidata/train.jsonl`로 학습한다.
- `data/wikidata/val.jsonl`은 모델·보정·임계값 선택에만 사용한다.
- `data/wikidata/test.jsonl` 30,550건으로 최종 Wikidata 성능을 측정한다.
- test와 이름 정규화 키/QID가 겹치는 train/val을 제거하고, val과 겹치는 train도 제거한다.
- 정확한 사용·제거 건수는 `data_audit.json`과 보고서에 기록한다.
- `train_val.jsonl`은 train+val 합집합이므로 사용하지 않는다.
- 문자 2-5그램, char_wb 1-4그램, 문자+단어 TF-IDF에 C 0.3/1/3과 None/balanced를 조합한다.
- 18개 후보의 개발 F1(raw SVM margin >= 0)로 모델을 선택한다.
- 개발 데이터로 sigmoid 보정 및 F1/precision 95% 임계값을 정한다. 이 개발 수치는 선택용이다.
- `selection_frozen.json`을 저장한 후 최종 평가와 PCSS 예측을 실행한다.
- PCSS의 유효 `score >= 0.5`를 참조 판정으로 사용한다. 독립 검증된 정답은 아니다.
- PCSS/n-gram은 ID와 이름을 행별로 확인하고 같은 유효 score 행에서 비교한다.
- 원본 불일치 파일은 메타데이터상 Grok/n-gram 비교다. Qwen PCSS 예측은 제공되지 않았다.

## 실행

프로젝트 루트 `D:/src/NLP/team_project`에서 기존 scikit-learn 1.9.1 환경을 사용한다.

```powershell
& 'D:/src/NLP/.venv/Scripts/python.exe' -m unittest discover -s others/svm -p 'test_*.py' -v
& 'D:/src/NLP/.venv/Scripts/python.exe' -u others/svm/train_evaluate.py
& 'D:/src/NLP/.venv/Scripts/python.exe' others/svm/verify_results.py
```

학습 완료 후 저장된 모델·선택 결과로 최종 평가만 재실행하려면:

```powershell
& 'D:/src/NLP/.venv/Scripts/python.exe' -u others/svm/train_evaluate.py --evaluate-only
```

이 옵션은 데이터 해시·분할이 기존 audit와 같아야 하며 모델·보정기·임계값을 변경하지 않는다.
완성 PDF는 번들 Python의 ReportLab과 Windows 맑은 고딕을 사용한다.

```powershell
& 'C:/Users/gram/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe' others/svm/build_report.py
```

## 산출물

| 파일 | 내용 |
|---|---|
| `others/svm/svm_wikidata_try01_report.pdf` | 기존 보고서 구성에 맞춘 최종 보고서 |
| `outputs/svm/metrics.json` | Wikidata·PCSS·n-gram·기존 불일치 분석 지표 |
| `outputs/svm/data_audit.json`, `split_manifest.csv` | 데이터 해시·건수·누수 검사·분할별 이름/QID |
| `outputs/svm/selection_frozen.json` | PCSS를 보기 전에 고정한 모델·임계값 |
| `outputs/svm/experiments.csv` | 18개 후보의 개발 성능·특징 수·시간·수렴 횟수 |
| `outputs/svm/*.joblib` | 특징 그룹별 최적 TF-IDF·SVM·sigmoid 보정기·임계값 |
| `outputs/svm/wikidata_predictions.csv`, `wikidata_errors.csv` | 최종 Wikidata 예측과 전체 오류 |
| `outputs/svm/pcss_predictions.csv`, `pcss_disagreements.csv` | 공통 PCSS 예측 및 LLM 참조와 다른 행 |
| `outputs/svm/historical_disagreements_svm.json` | 기존 불일치 사례에 연결한 SVM 판정 |
| `outputs/svm/verification.json` | 저장된 예측 수·분할 누수·모델 재로딩 재현 검사 |

제공된 test는 기존 LightGBM·Qwen 보고서의 공통 test와 해시가 같다.
학습 데이터 및 정제·임계값 조건의 차이를 고려해 비교한다.
PCSS 전체와 학습·val 중복 제외 수치를 함께 확인한다.

## 저장 모델 사용

실험 스크립트 폴더를 Python import 경로에 두거나 해당 폴더에서 다음처럼 실행한다.

```python
import json
import joblib
from pathlib import Path
from train_evaluate import normalize

output = Path('../../outputs/svm')
family = json.loads((output/'selection_frozen.json').read_text())['selected_family']
bundle = joblib.load(output/f'{family}.joblib')
names = [normalize('Sun-kuk Jin')]
score = bundle['calibrated'].predict_proba(bundle['vectorizer'].transform(names))[:, 1]
label = (score >= bundle['thresholds']['f1']).astype(int)
```
