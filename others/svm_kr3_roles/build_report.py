"""Create the feature-ablation PDF using the existing Korean report style."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'others/svm'))
from build_report import p,table,pct,Kpis,WIDTH
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate,PageBreak

OUT=ROOT/'outputs/svm_kr3_roles'
PDF=ROOT/'others/svm_kr3_roles/svm_kr3_roles_report.pdf'
LABEL={'baseline':'A 기존 TF-IDF','position':'B 위치 추가','roles':'C 역할 추가'}


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def footer(canvas,doc):
    canvas.setStrokeColor(colors.HexColor('#cbd5e1'))
    canvas.line(44,37,A4[0]-44,37)
    canvas.setFillColor(colors.HexColor('#64748b'));canvas.setFont('Korean',7)
    canvas.drawString(44,24,'svm_kr3_roles | 성·이름 역할 특징 통제 실험')
    canvas.drawRightString(A4[0]-44,24,str(doc.page))


def main():
    d=read(OUT/'comparison.json');check=read(OUT/'comparison_verification.json')
    bank=read(OUT/'surname_candidates.json')
    manifest=read(ROOT/'data/names-v004-kr3/manifest.json')
    diag=read(ROOT/'outputs/svm_kr3/diagnostics.json')
    models={'baseline':d['baseline'],**d['variants']}
    chosen=d['selection']['selected_variant'];best=models[chosen]
    rows=list(models.items());story=[]
    def add(text,style='body'):story.append(p(text,style))
    def h(text):add(text,'h')
    def page(text):story.append(PageBreak());h(text)
    def mixed(model,scope='test'):return model[scope]['classification_report']['mixed']
    def pp(a,b):return f'{100*(a-b):+.2f} pp'

    add('성·이름 역할 특징 + Linear SVM\n3분류 비교 실험 보고서','title')
    add('names-v004-kr3 · 원본 라벨·분할 유지 · 작성일 2026-12-03','small')
    add('목표: 전체 이름의 문자 TF-IDF가 놓치는 위치와 성·이름 역할을 특징으로 제공하면, 새로운 이름 조합에 대한 3분류 성능이 개선되는지 확인한다. 별도 성 판별 모델이나 강제 분류 규칙 없이 하나의 Linear SVM으로 예측한다.')
    story.append(Kpis([('Test Macro F1',pct(best['test']['macro_f1'])),
        ('Test 혼합 F1',pct(mixed(best)['f1-score'])),('Test Accuracy',pct(best['test']['accuracy'])),
        ('비합성 혼합 F1',pct(mixed(best,'real_test')['f1-score']))]))
    h('선택 및 결과 요약')
    add(f"validation macro-F1로 선택한 모델은 {LABEL[chosen]}다. test macro-F1은 기존 대비 {pp(best['test']['macro_f1'],models['baseline']['test']['macro_f1'])}, 혼합 패턴 F1은 {pp(mixed(best)['f1-score'],mixed(models['baseline'])['f1-score'])}다. test와 PCSS로 모델을 다시 선택하지 않았다.")
    story.append(table(['분할','전체','0 비한국','1 한국','2 혼합'],[
        [s,f"{v['rows']:,}",*[f"{v['labels'][str(i)]:,}" for i in range(3)]]
        for s,v in manifest['splits'].items()],[85,110,110,100,WIDTH-405]))
    add('학습: train 390만 건 전체. validation: 모델 선택 전용. 최종 성능: test 486,707건 전체. train+validation 재학습, 행 삭제, 재라벨링, 재분할, 추가 합성 모두 수행하지 않았다.','small')
    add('0=비한국 이름 패턴, 1=한국 이름 패턴, 2=한국 성 + 서양식 이름. 이는 이름 문자열의 작명·표기 패턴이며 개인의 국적·민족 분류가 아니다. 기존 라벨 정책을 정답으로 삼은 평가다.','small')

    page('핵심 결과: 같은 test에서 특징 표현 비교')
    story.append(table(['모델','Val Macro F1','Test Macro F1','Test Acc.','혼합 F1'],[
        [LABEL[k],pct(d['selection']['validation'][k]['macro_f1']),pct(v['test']['macro_f1']),
         pct(v['test']['accuracy']),pct(mixed(v)['f1-score'])] for k,v in rows],
        [125,100,100,90,WIDTH-415]))
    add('Val 열은 선택 근거이며 성능 결론은 Test 열에 기반한다. 모든 변형은 C=1, class_weight=balanced, seed=42로 고정했다. 기존 A 모델은 동일 데이터·설정의 저장 결과를 재사용했다.','small')
    h('혼합 패턴(class 2)의 정밀도와 재현율')
    story.append(table(['모델','Precision','Recall','F1','TP','FP'],[
        [LABEL[k],pct(mixed(v)['precision']),pct(mixed(v)['recall']),pct(mixed(v)['f1-score']),
         v['test']['confusion_matrix'][2][2],v['test']['confusion_matrix'][0][2]+v['test']['confusion_matrix'][1][2]]
        for k,v in rows],[125,85,85,85,65,WIDTH-445]))
    h('다른 클래스와 전체 오답 변화')
    story.append(table(['모델','비한국 F1','한국 F1','오답 수','기존 오답 수정','기존 정답 회귀'],[
        [LABEL[k],pct(v['test']['classification_report']['non_korean']['f1-score']),
         pct(v['test']['classification_report']['korean']['f1-score']),f"{v['error_count']:,}",
         '-' if k=='baseline' else f"{check['vs_baseline'][k]['corrected']:,}",
         '-' if k=='baseline' else f"{check['vs_baseline'][k]['regressed']:,}"] for k,v in rows],
        [125,75,75,70,80,WIDTH-425]))
    add('수정: A가 틀리고 해당 변형이 맞은 행. 회귀: A가 맞고 해당 변형이 틀린 행. 모든 test 행의 원본 필드와 순서를 대조하고, 저장 예측에서 혼동행렬과 오답 수를 다시 계산했다.')
    add('클래스 2가 드물기 때문에 accuracy만으로 개선을 판단하지 않는다. Macro F1, 혼합 precision/recall, 한국 패턴 F1을 함께 확인한다.','small')

    page('무엇을 바꿨나: 위치와 후보 역할을 단일 SVM에 결합')
    story.append(table(['구성','특징 및 처리'],[
        ['A 기존 특징','train 전역 char_wb 1–4 TF-IDF, min_df=3, 최대 100,000차원, sublinear TF. 기존 어휘·IDF 재사용.'],
        ['B 위치 특징','첫/끝 토큰별 접두·접미 2·3·4자, 토큰 수(최대 6으로 정규화), 이니셜 비율. unsigned FeatureHasher 32,768차원.'],
        ['C 역할 특징','B + 앞 성 후보의 나머지 이름 / 뒤 성 후보의 나머지 이름을 별도 TF-IDF 공간에 입력. 각 100,000차원, 2–4그램만 유지.'],
        ['C 후보 상태','앞 후보 여부, 뒤 후보 여부, 양쪽 후보 여부, 후보 없음의 네 숫자 특징. 후보 사전은 train에서만 추출.'],
        ['결합 방식','각 블록 L2 정규화 후 연결하고 전체 L2 정규화. 하나의 LinearSVC가 클래스 경계를 학습.'],
        ['공통 학습','L2 penalty, squared_hinge, one-vs-rest, dual=False, tol=1e-4, max_iter=10000, seed=42. 예측은 원시 margin argmax.']],
        [110,WIDTH-110]))
    h('성 후보가 있어도 정답을 강제하지 않는다')
    add('Kim Wilson: 앞 성 후보 + 나머지 Wilson / Wilson Kim: 뒤 성 후보 + 나머지 Wilson. 두 순서를 다른 공간에 표현한다. Lee Kim처럼 양끝이 후보이면 두 가설을 모두 유지한다. 후보가 없으면 원래 이름 TF-IDF와 위치 특징으로 판단한다.')
    add(f"성 후보는 train의 aug_surname {bank['source_rows']:,}행에서 얻은 {bank['count']}개 표기다. 추론 시에는 이름 문자열만 사용한다. 후보 조회에서만 악센트·구두점을 정리하며, 원래 입력 표기를 라벨 통일 용도로 바꾸지는 않았다.")
    add('중요한 해석 제한: C는 합성 생성기의 성 메타데이터 지식을 일부 공유한다. 독립 사전의 효과로 단정할 수 없다. B/C 차이에는 후보 상태, 역할 특징, 추가 블록 정규화가 함께 포함된다. 역할별 IDF를 따로 학습하지 않았으며 서양식 이름 사전이나 새 커널은 추가하지 않았다.','small')

    page('일반화: 학습 재현율과 합성·비합성 test를 분리')
    story.append(table(['모델','Train 혼합 R','Val 혼합 R','Test 혼합 R','A2 Test R'],[
        [LABEL[k],pct(diag['train_class2_recall'] if k=='baseline' else v['validation']['train_class2_recall']),
         pct(d['selection']['validation'][k]['classification_report']['mixed']['recall']),pct(mixed(v)['recall']),
         pct(next(x for rule,x in v['by_rule'].items() if rule.startswith('A2_'))['accuracy'])]
        for k,v in rows],[125,100,95,95,WIDTH-415]))
    add('Train 열은 클래스 2의 재현율만 계산했다. 전체 train accuracy와 혼동해서는 안 된다. A2는 서양식 이름 + 한국 성을 합성한 규칙이며 test는 20,166건이다.','small')
    h('비합성 test: 혼합 정답 33건, 전체 38,354건')
    story.append(table(['모델','Macro F1','혼합 P','혼합 R','혼합 F1','TP / FP'],[
        [LABEL[k],pct(v['real_test']['macro_f1']),pct(mixed(v,'real_test')['precision']),
         pct(mixed(v,'real_test')['recall']),pct(mixed(v,'real_test')['f1-score']),
         f"{v['real_test']['confusion_matrix'][2][2]} / {v['real_test']['confusion_matrix'][0][2]+v['real_test']['confusion_matrix'][1][2]}"]
        for k,v in rows],[125,85,75,75,75,WIDTH-435]))
    add('비합성은 원본 is_synthetic=False다. test 혼합 패턴 20,645건 중 대부분이 합성이며 비합성은 33건뿐이다. 전체 성능이 좋아져도 실제 수집 이름에서 같은 폭의 개선을 보장하지 않는다. 비합성 precision은 비합성 전체의 혼합 오탐을 분모에 포함한다.')
    h('해석 기준')
    add(f"기존 모델은 train 혼합 재현율이 99.53%인데 test는 51.54%였다. C는 test 혼합 재현율 {pct(mixed(models['roles'])['recall'])}, F1 {pct(mixed(models['roles'])['f1-score'])}로 함께 개선됐다. 같은 선형 SVM 설정에서 B도 크게 개선됐고 C가 추가 개선됐으므로, 위치·역할 신호 부족이 중요한 병목이었다는 근거다. 다만 후보 사전의 보조 지식과 블록 정규화도 함께 달라졌으며, 데이터 정책·합성 방식·이름 분포의 영향까지 분리한 인과적 증명은 아니다.")
    add('원본 표기·라벨 충돌은 유지했다. 이전 검사에서 넓은 순서·하이픈·악센트 정규화 기준 분할 교차 키 640개, 그중 복수 라벨 키 431개, 내부 복수 라벨 group_id 238개가 있었다. 이것들을 자동 오라벨이나 동일인 누수로 확정하지 않는다.','small')

    page('혼동행렬과 오답 사례')
    add('행=실제 클래스, 열=예측 클래스. 0 비한국 / 1 한국 / 2 혼합. 각 모델을 같은 test 486,707건에 적용했다.','small')
    for k,v in rows:
        add(LABEL[k],'sub')
        story.append(table(['실제 / 예측','0','1','2'],[
            [str(i),*[f'{n:,}' for n in row]] for i,row in enumerate(v['test']['confusion_matrix'])],
            [125,125,125,WIDTH-375]))
    h('C 역할 추가: 기존 오류 수정 및 회귀의 첫 사례')
    examples=check['examples_first_in_test_order']['roles']
    story.append(table(['유형','이름','정답','A → C','합성'],[
        [kind,r['text'],r['truth'],f"{r['baseline']} → {r['prediction']}",'예' if r['is_synthetic'] else '아니오']
        for key,kind in [('corrected','수정'),('regressed','회귀')] for r in examples[key][:2]],
        [55,265,45,65,WIDTH-430]))
    add('사례는 test 순서상 처음 발생한 행이며 대표성 검증 표본은 아니다. 각 변형의 test_errors.json에 오답만 JSON 배열로 저장했다. 원본 라벨·규칙·출처·group_id·test 행 번호와 예측·세 margin을 포함한다. Margin은 확률이 아니다.','small')

    page('공통 Wikidata와 PCSS: 이진 참고 평가')
    add('두 자료에는 3분류 정답이 없으므로 3분류 정확도를 계산하지 않는다. 양성=클래스 1만 / 양성=클래스 1 또는 2의 두 투영을 같은 참조 라벨과 비교했다. PCSS는 학습·모델 선택에 사용하지 않았다.')
    for title,key in [('공통 Wikidata test (30,550건)','common_binary_benchmark'),
                      ('PCSS LLM 참조 (유효 점수 628,483건)','pcss_binary_reference')]:
        h(title)
        story.append(table(['모델','양성','Precision','Recall','Binary F1'],[
            [LABEL[k],name,pct(v[key][proj]['precision']),pct(v[key][proj]['recall']),pct(v[key][proj]['f1'])]
            for k,v in rows for proj,name in [('strict_class1','1'),('include_mixed','1+2')]],
            [125,55,110,110,WIDTH-400]))
    add('PCSS 정답은 기존 LLM 점수 0.5 이상 여부다. 87건의 점수 결측은 참고 평가에서 제외했다. 독립적으로 검증된 사람의 정답이나 혼합 패턴 gold가 아니므로 모델 간 참조 일치도만 의미한다.','small')
    add('이전 2분류 모델과는 학습 자료·라벨 정책이 다르다. 이번 결과를 2분류 대비 우월성으로 해석하지 않는다. 현재 비교는 동일한 원본 3분류 학습·평가셋의 A/B/C에 한정한다.','small')
    add('기존 검사에서 공통 Wikidata benchmark와 학습 자료의 넓은 표기 정규화 중복은 10행이었다. 원본을 유지한 이번 실험에서도 삭제하지 않았으므로 외부 참고 평가를 완전히 격리된 검증으로 단정하지 않는다.','small')

    page('검증·재현성과 결론')
    story.append(table(['검사','결과'],[
        ['특징 자체 검사','순서 구분, 앞/뒤/양쪽/없음 후보 처리, L2 정규화, 빈 이름 거부 통과'],
        ['캐시 특징 일치','두 변형 × 3개 배치: 직접 변환과 저장 학습 특징 일치'],
        ['test 원본 필드·행 순서',f"A/B/C 전체 {check['rows']:,}행 일치"],
        ['저장 모델 검사','재로딩 예측 일치, 혼동행렬·오답 수 재계산 통과'],
        ['원본 해시','train/validation/test 모두 manifest SHA-256 일치'],
        ['선택 시점','selection_frozen.json이 두 변형의 test_predictions.jsonl보다 먼저 저장됨'],
        ['수렴 경고','두 신규 모델 모두 없음']],[150,WIDTH-150]))
    h('학습 비용')
    story.append(table(['모델','차원','Train NNZ','Fit 초','반복'],[
        [LABEL[k],f"{v['validation']['features']:,}",f"{v['validation']['nnz']:,}",
         f"{v['validation']['fit_seconds']:.1f}",v['validation']['iterations']] for k,v in d['variants'].items()],
        [125,100,120,85,WIDTH-430]))
    add(f"신규 특징 생성·두 학습·평가 총 {d['total_seconds']/60:.1f}분. 대용량 float64 CSR을 memory map으로 사용했다. 표본 축소나 SGD 대체 없이 native LinearSVC로 학습했다. 8GB 메모리 환경의 측정값이며 더 큰 메모리 환경의 학습 속도를 대표하지 않는다.",'small')
    h('결론')
    add(f"검증셋 선택은 {LABEL[chosen]}. 같은 test에서 기존 대비 Macro F1 {pp(best['test']['macro_f1'],models['baseline']['test']['macro_f1'])}, 혼합 F1 {pp(mixed(best)['f1-score'],mixed(models['baseline'])['f1-score'])}다. 비합성 혼합 F1은 {pct(mixed(best,'real_test')['f1-score'])}이며, 33건의 정답과 오탐을 함께 봐야 한다.")
    add('이 실험으로 판단할 수 있는 것은 현재 데이터 정책 아래에서 추가 특징이 주는 효과다. 커널의 최적성이나 라벨 정책의 정확성까지 결론내릴 수 없다. 특징 설계는 이전 test 오답 진단의 영향을 받았으므로 연구 전체에서 test가 완전히 독립적이었다고 볼 수 없다. 이번 실행의 A/B/C 선택은 validation만 사용했고, 신규 test 결과로 설정을 재조정하지 않았다.')
    h('파일과 재실행')
    add('others/svm_kr3_roles/README.md에 실행 방법과 출력 설명을 기록했다. experiment.py → compare_predictions.py → build_report.py 순서로 실행한다. outputs/svm_kr3_roles/comparison.json에 전체 지표, 각 변형 폴더에 model.joblib·test_errors.json·verification.json을 저장했다.','small')
    add('test SHA-256: '+best['test_sha256'],'small')
    SimpleDocTemplate(str(PDF),pagesize=A4,leftMargin=44,rightMargin=44,topMargin=44,bottomMargin=49,
        title='성·이름 역할 특징 + Linear SVM 3분류 비교',author='SVM experiment').build(story,onFirstPage=footer,onLaterPages=footer)
    print(PDF)


if __name__=='__main__':main()
