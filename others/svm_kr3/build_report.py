"""Korean PDF report matching the existing SVM benchmark report style."""
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'others/svm'))
from build_report import p,table,pct,Kpis,WIDTH
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate,PageBreak,Spacer

OUT=ROOT/'outputs/svm_kr3'
PDF=ROOT/'others/svm_kr3/svm_kr3_report.pdf'
NAMES=['비한국 패턴 (0)','한국 패턴 (1)','혼합 패턴 (2)']
KEYS=['non_korean','korean','mixed']


def footer(canvas,doc):
    canvas.setStrokeColor(colors.HexColor('#cbd5e1'))
    canvas.line(44,37,A4[0]-44,37)
    canvas.setFillColor(colors.HexColor('#64748b'))
    canvas.setFont('Korean',7)
    canvas.drawString(44,24,'svm_kr3 | names-v004-kr3 원본 3분류 실험')
    canvas.drawRightString(A4[0]-44,24,str(doc.page))


def main():
    d=json.loads((OUT/'metrics.json').read_text(encoding='utf-8'))
    verified=json.loads((OUT/'verification.json').read_text(encoding='utf-8'))
    manifest=json.loads((ROOT/'data/names-v004-kr3/manifest.json').read_text(encoding='utf-8'))
    errors=json.loads((OUT/'test_errors.json').read_text(encoding='utf-8'))
    m=d['test'];r=m['classification_report'];chosen=d['selection']['selected'];audit=d['dataset_audit']
    story=[]
    def add(text,style='body'):story.append(p(text,style))
    def h(text):add(text,'h')
    def page(text):story.append(PageBreak());h(text)
    def summary_rows(value):
        rr=value['classification_report']
        return [[NAMES[i],f"{int(rr[k]['support']):,}",pct(rr[k]['precision']),
                 pct(rr[k]['recall']),pct(rr[k]['f1-score'])] for i,k in enumerate(KEYS)]

    add('svm_kr3: 원본 3분류 데이터 실험 보고서','title')
    add('모델: TF-IDF Character n-gram + Linear SVM · 데이터: names-v004-kr3','small')
    add('작성일: 2026-12-02 · 원본 라벨·분할 유지','small')
    add('목표는 이름 문자열의 한국어 작명·표기 패턴 3분류다. 결과는 개인 국적이나 민족적 배경의 검증을 의미하지 않는다. 데이터셋의 기존 라벨을 정답으로 사용했으며 원본은 수정하지 않았다.')
    story.append(Kpis([('Macro F1',pct(m['macro_f1'])),('Class 2 F1',pct(r['mixed']['f1-score'])),
                       ('Accuracy',pct(m['accuracy'])),('실제 class 2 F1',pct(d['real_test']['classification_report']['mixed']['f1-score']))]))
    h('데이터 및 평가 기준')
    story.append(table(['분할','이름 수','클래스 0','클래스 1','클래스 2'],[
        [s,f"{v['rows']:,}",*[f"{v['labels'][str(i)]:,}" for i in range(3)]]
        for s,v in manifest['splits'].items()],[85,110,110,110,WIDTH-415]))
    add('0: 비한국 이름 패턴 / 1: 한국 이름 패턴 / 2: 한국 성 + 서양식 이름. 학습 라벨은 pattern_class이며 source_pattern_score는 사용하지 않았다. 입력 특징에는 text만 사용했다.')
    add('train 전체로 TF-IDF 어휘·IDF와 SVM을 학습했다. validation macro-F1로 네 후보 중 하나를 선택한 뒤, 고정한 모델을 test 전체에 적용했다. test 성능이나 PCSS로 설정을 다시 선택하지 않았다.')
    add('제외·재라벨링·재분할·추가 합성·표본 축소 모두 0건. 알려진 표기 중복과 라벨 충돌도 원본대로 유지했다. 학습+validation 합산 재학습은 하지 않았다.')
    add('최종 3분류 test: data/names-v004-kr3/test.jsonl\nSHA-256: '+d['test_sha256'],'small')
    add('기존 30,550건짜리 공통 Wikidata test와는 다른 평가셋이다. 이전 이진 F1 98.40%와 이번 3분류 macro-F1을 직접 비교해 개선 여부를 판단할 수 없다.','small')

    page('핵심 성능 및 혼동행렬')
    story.append(table(['지표','test 결과'],[
        ['Accuracy',pct(m['accuracy'])],['Macro F1 (세 클래스 동일 가중치)',pct(m['macro_f1'])],
        ['Weighted F1 (행 수 가중치)',pct(m['weighted_f1'])],
        ['Balanced accuracy (클래스별 recall 평균)',pct(sum(r[k]['recall'] for k in KEYS)/3)],
        ['전체 오답',f"{d['error_count']:,} / {m['n']:,}"]],[WIDTH*0.7,WIDTH*0.3]))
    h('클래스별 결과')
    story.append(table(['실제 클래스','Support','Precision','Recall','F1'],summary_rows(m),[145,90,90,90,WIDTH-415]))
    h('혼동행렬: 행=실제, 열=예측')
    story.append(table(['실제 / 예측','0 비한국','1 한국','2 혼합'],[
        [NAMES[i],*[f'{v:,}' for v in row]] for i,row in enumerate(m['confusion_matrix'])],[150,115,115,WIDTH-380]))
    add('주 예측은 세 one-vs-rest SVM 결정값의 argmax다. 별도 sigmoid·softmax 보정이나 클래스별 임계값 조정은 하지 않았다. SVM margin은 확률이 아니므로 MAE·Brier·ECE 같은 확률 지표는 산출하지 않았다.','small')
    h('클래스별 순위 평가')
    story.append(table(['클래스','Average precision','ROC-AUC'],[
        [NAMES[int(k)],f"{v['average_precision']:.6f}",f"{v['roc_auc']:.6f}"]
        for k,v in d['one_vs_rest_ranking'].items()]))
    add('각 클래스 대 나머지의 원시 SVM margin으로 계산했다. 순위 지표는 최종 argmax 분류 성능 및 점수의 확률 보정과 구분해서 해석한다.','small')

    page('기존 SVM 구조 및 validation 선택')
    add('이전 실험에서 선택한 토큰 경계 문자 1-4그램 TF-IDF + LinearSVC를 유지하고 출력만 3분류로 확장했다. 위치 특징, 사전 규칙, 새로운 분류기는 추가하지 않았다.')
    story.append(table(['항목','설정'],[
        ['정규화','NFKC, casefold, 공백 정리, TF-IDF Unicode 악센트 제거'],
        ['특징','char_wb 1-4gram, min_df=3, max_features=100000, sublinear_tf=True, L2 정규화'],
        ['분류기','native sklearn LinearSVC, L2 penalty, squared_hinge loss, one-vs-rest'],
        ['최적화','dual=False (대규모 n > p의 primal), tol=1e-4, max_iter=10000, seed=42'],
        ['예측','원시 margin 세 값 중 최대 클래스'],
        ['후보','C=0.3/1/3, class_weight=None; 추가 C=1, balanced'],
        ['선택','validation macro-F1 최대; 동률이면 먼저 실행한 후보 유지']], [100,WIDTH-100]))
    h('validation 비교')
    story.append(table(['C','가중치','Macro F1','Class 2 P','Class 2 R','Class 2 F1','Fit(s)','Iter'],[
        [str(v['C']),v['class_weight'],pct(v['macro_f1']),
         pct(v['classification_report']['mixed']['precision']),pct(v['classification_report']['mixed']['recall']),
         pct(v['classification_report']['mixed']['f1-score']),f"{v['fit_seconds']:.1f}",v['iterations']]
        for v in d['selection']['trials']],[30,60,70,65,65,65,75,WIDTH-430]))
    add(f"선택: C={chosen['C']}, class_weight={chosen['class_weight']}. 선택 시 validation macro-F1은 {pct(chosen['macro_f1'])}다. 수렴 경고가 있는 후보는 선택에서 제외하도록 했으며 실제 경고 수는 {sum(v['convergence_warning'] for v in d['selection']['trials'])}건이다.")
    h('메모리 처리와 재현성')
    add('390만 학습 행을 표본 축소 없이 사용하기 위해 문서 빈도·term 빈도를 배치별로 합산했다. 어휘 pruning과 smooth IDF는 전체 train 통계로 계산했다. 작은 검증 데이터에서 일반 TfidfVectorizer와 동일한 어휘·수치가 나오는 self-check를 통과했다.')
    add('CSR 특징 행렬은 디스크 memory map에 저장하고 native LinearSVC에 전달했다. TF-IDF float32 값을 liblinear용 float64로 변환했으며, SGD나 근사 SVM으로 교체하지 않았다.','small')

    page('실제 이름·합성 이름·출처별 성능')
    story.append(table(['평가 범위','이름 수','Accuracy','Macro F1','Class 2 수','Class 2 R'],[
        [name,f"{v['n']:,}",pct(v['accuracy']),pct(v['macro_f1']),
         int(v['classification_report']['mixed']['support']),pct(v['classification_report']['mixed']['recall'])]
        for name,v in [('전체 test',m),('비합성 test',d['real_test']),('합성 test',d['synthetic_test'])]],
        [100,90,80,80,70,WIDTH-420]))
    add('비합성은 원본 is_synthetic=False로 정의했다. Wikidata와 sports_foreign이 해당하고, NVIDIA 데이터와 A2 추가 합성은 합성이다. 클래스 2의 비합성 자료는 전체 281건, test 33건뿐이므로 그 recall은 소수 사례에 민감하다.')
    h('비합성 test 클래스별 결과')
    story.append(table(['클래스','Support','Precision','Recall','F1'],summary_rows(d['real_test']),[145,90,90,90,WIDTH-415]))
    real_cm=d['real_test']['confusion_matrix']
    support=sum(real_cm[2]);recall=real_cm[2][2]/support;z=1.959963984540054
    mid=(recall+z*z/(2*support))/(1+z*z/support)
    half=z*math.sqrt(recall*(1-recall)/support+z*z/(4*support*support))/(1+z*z/support)
    add(f"비합성 클래스 2 recall의 Wilson 95% 구간은 {pct(mid-half)}-{pct(mid+half)}다 (n={support}). 원본 라벨에 대한 독립 표본 근사이며 관련 표기 간 상관이나 라벨의 타당성을 보정하지 않는다.",'small')
    real_fp=real_cm[0][2]+real_cm[1][2]
    add(f"비합성 혼합 패턴은 TP {real_cm[2][2]}건, FP {real_fp}건으로 precision {pct(d['real_test']['classification_report']['mixed']['precision'])}, F1 {pct(d['real_test']['classification_report']['mixed']['f1-score'])}다. recall과 전체 accuracy가 높더라도 혼합 패턴 예측의 신뢰도가 높다는 뜻은 아니다.",'small')
    h('출처별 정답 일치율')
    story.append(table(['출처','이름 수','Accuracy','Class 2 수','Class 2 R'],[
        [name,f"{v['n']:,}",pct(v['accuracy']),int(v['classification_report']['mixed']['support']),
         pct(v['classification_report']['mixed']['recall']) if v['classification_report']['mixed']['support'] else '-']
        for name,v in d['by_source'].items()],[190,85,80,75,WIDTH-430]))
    add('원본 라벨은 규칙·사전으로 부여됐다. 모델이 높은 점수를 얻어도 독립적으로 검증된 이름 패턴 정답에 대한 정확도로 단정할 수 없다. 특히 test 클래스 2의 대부분은 합성 조합이다.','small')

    page('규칙별 성능 및 오답 사례')
    story.append(table(['원본 규칙','Support','정답 일치율'],[
        [name,f"{v['n']:,}",pct(v['accuracy'])] for name,v in d['by_rule'].items()],[340,85,WIDTH-425]))
    h('예측 margin 차이가 큰 오답 12개')
    story.append(table(['이름','정답','예측','Margin gap','규칙'],[
        [v['text'],v['pattern_class'],v['predicted_class'],f"{v['margin_gap']:.3f}",v['class_basis'].split('_')[0]]
        for v in errors[:12]],[260,45,45,85,WIDTH-435]))
    add('Margin gap은 가장 큰 결정값과 두 번째 값의 차이다. 확률이나 정답과의 거리가 아니며, 큰 gap의 오답은 라벨 정책과 모델 판단의 충돌을 검토하는 후보일 뿐 자동으로 라벨 오류로 확정하지 않는다.','small')
    add('전체 오답은 test_errors.json에 원본 text·라벨·규칙·출처·합성 여부·group_id와 예측 클래스·세 margin·test 행 번호를 함께 보존했다. test_predictions.jsonl에는 전체 행의 예측을 저장했다.','small')

    page('데이터를 유지했을 때의 해석 한계')
    story.append(table(['기존 검사','결과'],[
        ['정규화 이름의 분할 간 중복','기본 NFC/casefold/공백 기준 0'],
        ['group_id의 분할 간 중복','0'],
        ['넓은 정규화 키의 분할 간 중복','순서·하이픈·악센트 등 무시 시 640개 키'],
        ['넓은 정규화 키의 라벨 충돌','431개 키'],
        ['같은 group_id 내 복수 라벨','238개 그룹'],
        ['공통 Wikidata benchmark와 넓은 표기 중복','10행 (기본 키는 0행)'],
        ['원본 수정·재분할·행 삭제','모두 수행하지 않음']],[260,WIDTH-260]))
    add('넓은 정규화는 문자열 패턴의 관련 표기를 찾는 진단이며, 그 결과 전부를 동일인 누수나 오라벨로 확정하지 않는다. 다만 char_wb는 단어 순서를 구분하지 않으므로 일부 쌍은 실제로 같은 입력 특징이 된다.')
    h('기존 특징 표현에서 확인한 사례')
    story.append(table(['문자열 A / 라벨 / 분할','문자열 B / 라벨 / 분할'],[
        ['Kim Wilson / 0 / train','Wilson Kim / 2 / train'],
        ['Jung Allen / 0 / train','Allen JUNG / 2 / validation'],
        ['Vicki Lee / 2 / train','Lee Vicki / 2 / test']]))
    add('대소문자·악센트 정리 후 단어 구성과 횟수가 같은 이름은 char_wb TF-IDF 특징이 같다. 첫 두 쌍은 동시에 서로 다른 정답을 만족할 수 없고, 마지막 쌍은 같은 특징이 train/test에 나뉜 사례다. 본 실험은 이 한계를 포함한 원본 기준 baseline이다.')
    add('Samuel Kang(2)과 Sa Mu El Kang(1)처럼 표기 변형 사이에도 라벨 차이가 있다. 이를 통일하거나 성·이름 위치 특징을 추가하는 실험은 이번 범위에서 수행하지 않았다.','small')
    add('이 사례들은 어려움의 근거이지 전체 오류의 원인 분해 결과는 아니다. 클래스 불균형, 새로운 서양식 이름으로의 전이, 특징 표현의 한계도 함께 점검해야 하며 모든 오답을 라벨 오류로 설명해서는 안 된다.','small')

    page('공통 Wikidata 및 PCSS 참고 평가')
    add('두 자료는 이진 라벨/참조 점수만 제공하므로 3분류 정확도를 계산하지 않았다. 같은 3분류 예측을 아래 두 방식으로 이진화한 결과를 별도로 기록한다.')
    story.append(table(['판정','양성으로 포함하는 클래스'],[
        ['한국 패턴만 포함','1'],['혼합 패턴도 후보로 포함','1 또는 2']],[210,WIDTH-210]))
    h('기존 공통 Wikidata test: 30,550건')
    story.append(table(['판정','Recall','Precision','Binary F1','FN','FP'],[
        [label,pct(v['recall']),pct(v['precision']),pct(v['f1']),v['fn'],v['fp']]
        for key,label in [('strict_class1','클래스 1만'),('include_mixed','클래스 1+2')]
        for v in [d['common_binary_benchmark'][key]]],[150,75,75,75,65,WIDTH-440]))
    add('공통 test 해시는 이전 이진 실험과 같다. 기존 SVM의 binary F1은 98.40%였다. 이번 모델은 390만 행의 다양한 출처를 학습했고 앞서 진단한 넓은 표기 중복도 유지했으므로, 차이를 삼진분류만의 효과로 해석할 수 없다.','small')
    h('PCSS: 유효 LLM 참조 점수 628,483건')
    story.append(table(['판정','Recall','Precision','Binary F1','FN','FP'],[
        [label,pct(v['recall']),pct(v['precision']),pct(v['f1']),f"{v['fn']:,}",f"{v['fp']:,}"]
        for key,label in [('strict_class1','클래스 1만'),('include_mixed','클래스 1+2')]
        for v in [d['pcss_binary_reference'][key]]],[150,75,75,75,65,WIDTH-440]))
    pc=d['pcss_binary_reference']['predicted_classes']
    add(f"PCSS 예측 클래스 수: 0={pc['0']:,}, 1={pc['1']:,}, 2={pc['2']:,}. 참조 판정은 기존 score ≥ 0.5다. PCSS는 학습·선택에 사용하지 않았다.")
    add('기존 이진 SVM의 같은 전체 PCSS 참조 F1은 91.98%였다. PCSS는 독립 검증된 정답도 3분류 정답도 아니며, 이번 참고 평가는 train과 이름이 겹치는 행을 제거하지 않았다. 후보 포함 범위에 따른 참조 일치도 비교로만 해석한다.','small')

    page('재현·검증 및 결론')
    add(f"원본 라벨 기준 test accuracy {pct(m['accuracy'])}, macro-F1 {pct(m['macro_f1'])}, 혼합 패턴 F1 {pct(r['mixed']['f1-score'])}를 기록했다. 비합성 test의 macro-F1은 {pct(d['real_test']['macro_f1'])}다. 독립 gold가 없어 라벨 자체의 정확도나 정책 개선 효과를 검증한 결과는 아니다.")
    add(f"기존 특징과 SVM을 그대로 3분류로 확장하는 것만으로 혼합 패턴을 안정적으로 분리하지는 못했다. 전체 클래스 2 recall은 {pct(r['mixed']['recall'])}이고, 비합성 클래스 2 F1은 {pct(d['real_test']['classification_report']['mixed']['f1-score'])}다. 원본 데이터 기준 baseline으로 해석한다.")
    h('실행 비용')
    model_bytes=(OUT/'model.joblib').stat().st_size
    story.append(table(['항목','측정'],[
        ['선택 모델 SVM fit',f"{chosen['fit_seconds']:.2f}초"],
        ['후보 네 개 SVM fit 합계',f"{sum(v['fit_seconds'] for v in d['selection']['trials']):.2f}초"],
        ['TF-IDF 통계 fit',f"{d['feature_fit']['seconds']:.2f}초"],
        ['학습 CSR 작성',f"{d['matrix']['seconds']:.2f}초"],
        ['test transform·예측·JSONL 저장',f"{d['predict_write_seconds']:.2f}초"],
        ['전체 실행',f"{d['total_seconds']:.2f}초"],
        ['실제 특징 수',f"{d['feature_fit']['features']:,}"],
        ['모델+TF-IDF 압축 파일',f"{model_bytes/1024/1024:.2f} MiB"],
        ['학습 CSR 디스크 캐시',f"{d['matrix']['csr_bytes']/1024**3:.2f} GiB"]],[275,WIDTH-275]))
    add('CPU 실행이며 GPU는 사용하지 않았다. SVM fit과 TF-IDF/입출력 시간을 분리했다. 처리 시간은 이 컴퓨터에서 측정한 값이며 다른 모델의 GPU 실행 시간과 직접 비교하지 않는다.','small')
    h('실제 수행한 검증')
    add('작은 데이터에서 배치 TF-IDF와 일반 scikit-learn 결과 일치, CSR 캐시의 배치 경계 행과 직접 변환한 특징·라벨 일치, 저장된 test 예측의 혼동행렬·전체 오류 수 재집계, 저장 모델 재로딩 예측 일치, 실행 후 train/validation/test SHA-256 원본 일치를 확인했다.')
    add('환경: '+', '.join(f'{k}={v}' for k,v in d['environment'].items()),'small')
    add('재현: 프로젝트 루트에서\nD:/src/NLP/.venv/Scripts/python.exe others/svm_kr3/train_evaluate.py --self-check\nD:/src/NLP/.venv/Scripts/python.exe -u others/svm_kr3/train_evaluate.py','small')
    add('결과: outputs/svm_kr3/metrics.json, validation_trials.json, selection_frozen.json, feature_fit.json, model.joblib, test_predictions.jsonl, test_errors.json, pcss_predictions.jsonl, verification.json. 입력 데이터는 data/names-v004-kr3/ 아래 원본 그대로다.','small')
    add('근거: 데이터 README·manifest·VALIDATION.md, outputs/kr3_audit/summary.json 및 svm_equivalent_examples.json, 이전 SVM metrics.json. 구현 참고: https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html','small')
    doc=SimpleDocTemplate(str(PDF),pagesize=A4,leftMargin=44,rightMargin=44,topMargin=44,bottomMargin=49,
        title='svm_kr3: 원본 3분류 데이터 실험 보고서',author='TF-IDF + Linear SVM')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    print(PDF)


if __name__=='__main__':main()
