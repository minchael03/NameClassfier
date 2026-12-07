"""Korean comparison PDF using the established SVM report typography and tables."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'others/svm'))
from build_report import p,table,pct,Kpis,WIDTH
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate,PageBreak

OUT=ROOT/'outputs/svm_kr3_revision_20261204'
PDF=ROOT/'others/svm_kr3_revision/svm_kr3_revision_report.pdf'
LABEL={'baseline':'A 기본 TF-IDF','roles':'B 전체 역할','roles_last':'C 경량 역할',
       'old_baseline':'기존 기본 TF-IDF','old_roles':'기존 전체 역할'}
MODES=['baseline','roles','roles_last']


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def pp(a,b):return f'{100*(a-b):+.2f} pp'
def mixed(m):return m['classification_report']['mixed']


def resources(mode):
    samples=[json.loads(s) for s in (OUT/mode/'fit/resources.jsonl').read_text(encoding='utf-8').splitlines()]
    return {'peak_rss':max(r['peak_rss_bytes'] for r in samples),
        'max_private_sample':max(r['private_bytes'] for r in samples),
        'min_system_available':min(r['physical_available_bytes'] for r in samples)}


def gib(n):return f'{n/1024**3:.2f}'


def footer(canvas,doc):
    canvas.setStrokeColor(colors.HexColor('#cbd5e1'));canvas.line(44,37,A4[0]-44,37)
    canvas.setFillColor(colors.HexColor('#64748b'));canvas.setFont('Korean',7)
    canvas.drawString(44,24,'svm_kr3_revision | 수정 데이터 및 역할 특징 경량화')
    canvas.drawRightString(A4[0]-44,24,str(doc.page))


def main():
    d=read(OUT/'comparison.json');verified=read(OUT/'verification.json')
    manifest=d['protocol']['dataset_manifest'];models=d['models'];old=d['old_models']
    bank=read(OUT/'surname_candidates.json');chosen=d['selection']['selected_variant'];best=models[chosen]
    commons={**old,**{k:v['common'] for k,v in models.items()}}
    mem={m:resources(m) for m in MODES};story=[]
    def add(t,style='body'):story.append(p(t,style))
    def h(t):add(t,'h')
    def page(t):story.append(PageBreak());h(t)

    add('수정 데이터 + Linear SVM\n역할 특징 경량화 비교 보고서','title')
    add('names-v004-kr3 (2026-12-04 수정본) · 작성일 2026-12-04','small')
    add('목표는 이름 문자열의 한국어 작명·표기 패턴 3분류다. 성이 앞인 혼합 이름을 제외한 새 데이터에서 기존 역할 모델을 갱신하고, 기본 표현의 경쟁력과 역할 블록 하나를 제거한 경량화의 효과를 확인한다.')
    story.append(Kpis([('공통 Test Macro F1',pct(best['common']['all']['macro_f1'])),
        ('공통 혼합 F1',pct(mixed(best['common']['all'])['f1-score'])),
        ('내부 Test Macro F1',pct(best['test']['macro_f1'])),
        ('공통 비합성 혼합 F1',pct(mixed(best['common']['real'])['f1-score']))]))
    h('선택과 평가 범위')
    add(f"새 세 모델 중 validation macro-F1로 선택된 모델은 {LABEL[chosen]}다. 공통 test에서 기존 전체 역할 모델 대비 Macro F1 {pp(best['common']['all']['macro_f1'],old['old_roles']['all']['macro_f1'])}다. test 점수로 모델이나 매개변수를 다시 선택하지 않았다.")
    story.append(table(['분할','전체','0 비한국','1 한국','2 혼합'],[
        [s,f"{v['rows']:,}",*[f"{v['labels'][str(i)]:,}" for i in range(3)]] for s,v in manifest['splits'].items()]+
        [['공통 test','30,000','10,000','10,000','10,000']],[100,110,105,100,WIDTH-415]))
    add('기존 3분류 정책: 0 비한국 패턴 / 1 한국 패턴 / 2 서양식 이름 + 한국 성. 클래스 2는 성이 마지막인 표기만 포함하고, 클래스 1은 두 어순을 유지한다. 개인의 국적·민족을 검증하는 분류가 아니다.','small')
    add('이번 실행에서 행 삭제·라벨 수정·재분할·추가 합성은 하지 않았다. PCSS는 학습과 모델 선택에 사용하지 않았다.','small')

    page('동일한 공통 test 30,000건의 성능 비교')
    story.append(table(['학습 데이터 / 모델','Macro F1','Accuracy','혼합 P','혼합 R','혼합 F1'],[
        [('수정 전 / ' if k.startswith('old_') else '수정 후 / ')+LABEL[k],f"{v['all']['macro_f1']*100:.3f}%",pct(v['all']['accuracy']),
         pct(mixed(v['all'])['precision']),pct(mixed(v['all'])['recall']),pct(mixed(v['all'])['f1-score'])]
        for k,v in commons.items()],[170,70,70,65,65,WIDTH-440]))
    add('기존 두 모델은 저장 모델을 불러와 평가만 했다. 동일한 공통 이름·라벨·예측 규칙으로 비교하므로 수정 전 내부 test 점수와 새 내부 test 점수를 직접 비교하는 문제를 피한다.','small')
    add('공통 한국 패턴(class 1) F1: '+ ' / '.join(LABEL[m]+' '+pct(models[m]['common']['all']['classification_report']['korean']['f1-score']) for m in MODES)+'.','small')
    h('validation 선택 근거: 신규 세 모델')
    story.append(table(['모델','Macro F1','혼합 F1','한국 F1','차원'],[
        [LABEL[k],f"{v['macro_f1']*100:.3f}%",pct(mixed(v)['f1-score']),pct(v['classification_report']['korean']['f1-score']),f"{v['features']:,}"]
        for k,v in d['selection']['validation'].items()],[145,90,90,90,WIDTH-415]))
    add('선택 기준은 validation macro-F1 최대이며 완전히 동률이면 차원이 작은 모델을 선택한다. 새 모델의 학습이 모두 끝난 뒤 선택 파일을 저장하고 신규 test 평가를 시작했다.')
    h('무엇의 효과를 비교하는가')
    add('기존 전체 역할 → 새 전체 역할: 수정 데이터로 재학습한 전체 효과. 새 기본 → 새 전체 역할: 추가 특징의 효과. 새 전체 역할 → 새 경량 역할: 앞 성 후보 이름 TF-IDF 블록 제거의 효과다.')
    add('새 데이터 재학습 시 어휘·IDF와 balanced 클래스 가중치도 새 train 통계로 다시 계산된다. 따라서 첫 비교는 어순 삭제 한 가지의 순수한 인과 효과가 아니라 동일 학습 절차에 데이터 수정을 적용한 결과다.','small')

    page('실제 이름 성능과 공통셋의 표본 구성')
    story.append(table(['모델','비합성 Macro F1','혼합 P','혼합 R','혼합 F1','혼합 TP / FP'],[
        [LABEL[k],pct(v['real']['macro_f1']),pct(mixed(v['real'])['precision']),pct(mixed(v['real'])['recall']),
         pct(mixed(v['real'])['f1-score']),f"{v['real']['confusion_matrix'][2][2]} / {v['real']['confusion_matrix'][0][2]+v['real']['confusion_matrix'][1][2]}"]
        for k,v in commons.items()],[145,95,65,65,65,WIDTH-435]))
    add('공통셋의 실제 인물은 6,216건이고 그중 클래스 2 정답은 11건뿐이다. 비합성은 원본 is_synthetic=False로 정의한다. 혼합 precision의 분모는 비합성 전체에서 혼합으로 예측한 수다. 합성 중심 전체 F1과 함께 해석해야 한다.')
    h('공통셋의 세부 층별 정답 일치율')
    strata=list(models['roles']['common']['by_stratum'])
    story.append(table(['층','행 수','A 기본','B 전체 역할','C 경량 역할'],[
        [s,f"{models['roles']['common']['by_stratum'][s]['n']:,}",
         *[pct(models[m]['common']['by_stratum'][s]['accuracy']) for m in MODES]] for s in strata],
        [235,65,70,70,WIDTH-440]))
    add('class2_from_sources는 전부 실제 인물이 아니다. 기존 출처의 224건 중 실제 인물은 11건이고, 나머지는 NVIDIA 합성 출처다. class2_synthetic_combination은 추가 조합 합성 9,776건이다.','small')
    add('클래스별 10,000건으로 맞춘 공통셋의 precision은 실제 사용 환경의 클래스 비율·이름 분포를 반영하지 않는다. 소수 실제 혼합 사례의 높은 recall만으로 일반화를 확정하지 않는다.','small')

    page('내부 test와 클래스별 오분류')
    story.append(table(['새 모델','Macro F1','Accuracy','0 F1','1 F1','2 F1','오답'],[
        [LABEL[k],pct(v['test']['macro_f1']),pct(v['test']['accuracy']),
         *[pct(v['test']['classification_report'][c]['f1-score']) for c in ['non_korean','korean','mixed']],f"{v['error_count']:,}"]
        for k,v in models.items()],[125,70,70,60,60,60,WIDTH-445]))
    add('내부 test는 수정 전 486,707건에서 어순 정책 삭제와 공통셋 분리를 거쳐 421,232건이 됐다. 현재 모델끼리의 비교에 사용하며, 기존 내부 test의 98.89%와 직접 비교해 개선 폭을 계산하지 않는다.','small')
    h('공통 test 혼동행렬: 행=실제 / 열=예측')
    for k,v in models.items():
        add(LABEL[k],'sub')
        story.append(table(['실제 / 예측','0 비한국','1 한국','2 혼합'],[
            [str(i),*[f'{n:,}' for n in row]] for i,row in enumerate(v['common']['all']['confusion_matrix'])],
            [145,120,120,WIDTH-385]))
    add('혼합 패턴의 recall뿐 아니라 한국 패턴과 비한국 패턴의 오탐도 확인한다. 앞 성 후보의 이름 특징을 제거하면 한국식 성 앞 이름의 구분 신호도 일부 잃을 수 있다.','small')

    page('특징 구성, 학습 비용과 메모리 관측')
    story.append(table(['모델','구성'],[
        ['A 기본','전체 이름 char_wb 1-4 TF-IDF. min_df=3, 최대 어휘 100,000, sublinear TF, smooth IDF, L2.'],
        ['B 전체 역할','A + 첫/끝 토큰 접두·접미 2-4자, 토큰 수, 이니셜 비율(32,768 해시 차원) + 앞/뒤 성 후보별 이름 TF-IDF 2-4 + 후보 표시 4개.'],
        ['C 경량 역할','B에서 앞 성 후보의 나머지 이름 TF-IDF 한 블록만 제거. 앞/뒤 후보 여부, 양쪽/없음 표시, 위치와 뒤 성 후보 이름 특징은 모두 유지.'],
        ['공통 분류기','LinearSVC: C=1, balanced, L2, squared hinge, one-vs-rest, dual=False, tol=1e-4, max_iter=10000, seed=42. 원시 margin argmax.']],
        [100,WIDTH-100]))
    add(f"성 후보 {bank['count']}개는 새 train의 aug_surname {bank['candidate_source_rows']:,}행에서 얻었다. 독립 사전이 아니라 합성 생성기와 정보를 공유하는 보조 지식이다. 입력은 이름 문자열만 사용한다. 각 블록과 전체 결합 벡터를 L2 정규화하므로 C는 제거 블록 외에 최종 상대 스케일도 달라진다.",'small')
    full=models['roles']['validation'];last=models['roles_last']['validation']
    add(f"C의 명목 차원 감소는 {100*(1-last['features']/full['features']):.2f}%지만 실제 Train NNZ 감소는 {100*(1-last['nnz']/full['nnz']):.2f}%다. 희소 행렬에서는 차원 감소율과 저장량·메모리·학습 시간 감소율이 같지 않다.",'small')
    story.append(table(['모델','차원','Train NNZ','Fit 분','반복','추론 초'],[
        [LABEL[k],f"{v['validation']['features']:,}",f"{v['validation']['nnz']:,}",
         f"{v['validation']['fit_seconds']/60:.2f}",v['validation']['iterations'],f"{v['common']['inference_benchmark']['median_seconds']:.3f}"]
        for k,v in models.items()],[115,80,110,65,50,WIDTH-420]))
    add(f"Fit 시간은 분류기 최적화만 포함한다. 공통 어휘·IDF 집계 {read(OUT/'feature_fit.json')['seconds']:.1f}초, 세 모델의 공동 CSR 생성 {full['shared_build_seconds']:.1f}초는 별도다. 개별 모델만의 전처리 시간을 분리 측정한 것은 아니므로 Fit 표를 전체 파이프라인 비용으로 해석하지 않는다.",'small')
    add('추론은 동일 공통 이름 10,000건을 사용해 정규화+특징 변환+예측을 3회 측정한 중앙값이다. 워밍업을 했고 파일 I/O는 제외했다. 모델별 단일 측정 환경의 비교이며 서비스 부하 벤치마크가 아니다.','small')
    story.append(table(['모델','최대 RSS GiB','Private 최대 관측 GiB','시스템 여유 최소 GiB'],[
        [LABEL[k],gib(v['peak_rss']),gib(v['max_private_sample']),gib(v['min_system_available'])] for k,v in mem.items()],
        [145,110,135,WIDTH-390]))
    add('8GB 메모리 환경. RSS 최대값은 프로세스의 OS high-water이고 private는 30초 간격 최대 관측이다. 시스템 여유는 다른 앱의 영향도 받는다. 별도 프로세스로 순차 학습하고 종료 시 메모리를 반환했다. CSR memory map을 사용했으며 표본 축소·SGD 대체는 없었다.','small')

    page('오답 변화와 이진 참고 평가')
    changes=verified['common_vs_old_roles']['vs_reference']
    light=verified['light_vs_full_roles']['vs_reference']['roles_last']
    story.append(table(['비교 (공통 test)','기존 오류 수정','기존 정답 회귀','양쪽 오답'],[
        ['기존 역할 → 새 전체 역할',changes['roles']['corrected'],changes['roles']['regressed'],changes['roles']['both_wrong']],
        ['새 전체 역할 → 새 경량 역할',light['corrected'],light['regressed'],light['both_wrong']]],
        [255,85,85,WIDTH-425]))
    examples=verified['light_vs_full_roles']['first_examples']['roles_last'][:4]
    if examples:
        h('전체 역할 대비 경량 역할의 첫 변화 사례')
        story.append(table(['유형','이름','정답','B → C'],[
            ['수정' if r['kind']=='corrected' else '회귀',r['text'],r['truth'],f"{r['reference']} → {r['prediction']}"] for r in examples],
            [65,300,55,WIDTH-420]))
    add('사례는 공통 test 순서상 첫 수정/회귀이며 대표성 표본이 아니다. 각 모델 폴더의 test_errors.json 및 common_errors.json에 오답만 JSON 배열로 저장했다. 원본 필드, 행 번호, 예측, 세 margin과 margin gap을 포함하며 margin은 확률이 아니다.','small')
    h('기존 이진 공통 test / PCSS 참조 F1')
    story.append(table(['새 모델','공통 1만','공통 1+2','PCSS 1만','PCSS 1+2'],[
        [LABEL[k],*[pct(v[key][proj]['f1']) for key,proj in [
            ('common_binary_benchmark','strict_class1'),('common_binary_benchmark','include_mixed'),
            ('pcss_binary_reference','strict_class1'),('pcss_binary_reference','include_mixed')]]] for k,v in models.items()],
        [145,90,90,90,WIDTH-415]))
    add('이진 공통 test는 기존 Wikidata 30,550건이다. PCSS는 LLM 점수 0.5 이상을 양성으로 한 628,483건의 참고 판정이며 점수 결측 87건을 제외했다. 두 자료는 3분류 gold가 아니다. 1만 양성 / 1+2 양성 투영을 분리하며 학습·선택에 쓰지 않았다.','small')

    page('데이터 변경의 의미와 해석 제한')
    add('2026-12-04 수정은 성을 뒤로 옮긴 변환이 아니라 성이 앞인 클래스 2 총 28,822행의 삭제다. 합성 28,535행과 기존 출처 287행이 포함된다. train은 22,934행이 줄었고 클래스 0·1은 유지됐다. 이후 기존 test에서 공통 30,000행과 관련 표기 32,365행이 분리됐다.')
    add('학습 목표가 성이 마지막인 혼합 이름일 때 정책은 더 일관되지만, 성이 앞인 혼합 이름을 처리하는 능력을 검증하는 실험은 아니다. 평가 범위가 쉬워진 효과와 실제 모델 일반화 개선을 혼동하지 않는다.')
    add('새 train에도 Kim Wilson(0)과 Wilson Kim(2)이 남아 있다. 기본 char_wb TF-IDF는 같은 단어 구성의 순서를 구분하지 못해 두 입력을 같은 벡터로 표현한다. 데이터 수정 후에도 기본 표현의 구조적 한계가 남아 있음을 보여 주는 사례다.')
    h('분리와 독립성')
    story.append(table(['검사 / 한계','내용'],[
        ['train 대 공통/보류 이름·그룹','중복 0건. 새 train 전체를 실제 파일로 검사.'],
        ['공통 대 내부 test','이름은 다르지만 A2 7,311행이 175개 합성 서양식 이름 group_id를 공유.'],
        ['이전 실험 노출','공통 30,000건 모두 기존 역할 모델의 이전 test 예측에 있었음.'],
        ['라벨 출처','학습과 공통 test가 같은 규칙·사전 라벨. 독립적인 사람 판정이 아님.'],
        ['실제 혼합 이름','공통 클래스 2 실제 인물 11건. 전체 10,000건 중 조합 합성 9,776건.'],
        ['버전 식별','버전 ID는 동일해도 원본과 SHA-256이 다름. 날짜별 새 출력 폴더 사용.']],
        [155,WIDTH-155]))
    add('내부 test와 공통 test를 서로 독립인 반복 검증으로 간주하지 않는다. 특징 가설도 이전 test 진단에서 출발했다. 이번 실행은 설정을 미리 고정했고 신규 test 결과로 재튜닝하지 않았지만 연구 전체의 완전한 test 독립성을 보장하지 않는다.')
    add('이름 중복 검사는 NFKC·casefold·공백 정리 기준이다. 순서·하이픈·악센트 차이를 모두 합치는 넓은 별칭 정규화와 동일하지 않다.','small')
    add('공통셋은 클래스 균형과 실제 인물 비중을 조정한 팀 비교 자료다. 다른 도메인이나 실제 사용 빈도에서 같은 성능을 보장하지 않는다. 클래스별·합성 여부별 결과를 함께 남기는 이유다.')

    page('검증 결과와 결론')
    story.append(table(['검사','결과'],[
        ['새 특징 self-check','경량 블록 제거·후보 표시 유지·정규화·빈 이름 거부·순서 구분 통과'],
        ['train 전역 TF-IDF','기존 배치 집계 구현 재사용. 작은 자료에서 sklearn 직접 fit과 일치 검사 통과'],
        ['CSR 캐시','세 모델 × 세 배치의 직접 특징 변환 일치'],
        ['학습 수렴','세 신규 모델 모두 수렴 경고 없음'],
        ['저장 모델·예측','재로딩 예측 일치, 저장 혼동행렬·오답 수 재계산 통과'],
        ['기존 모델 동작 보존','공통 30,000건에서 수정 전 저장 test 예측과 두 기존 모델 모두 일치'],
        ['원본 유지','train/validation/test 및 공통 test SHA-256이 고정 manifest와 일치'],
        ['예측 행 정렬',f"내부 {verified['internal']['rows']:,}행 / 공통 {verified['common_vs_old_roles']['rows']:,}행 원본 필드·순서 일치"],
        ['선택 시점','validation 선택 파일이 신규 test 예측보다 먼저 저장됨']],
        [155,WIDTH-155]))
    h('결론')
    add(f"validation 선택 모델은 {LABEL[chosen]}다. 공통 test macro-F1은 {pct(best['common']['all']['macro_f1'])}, 혼합 F1은 {pct(mixed(best['common']['all'])['f1-score'])}다. 수정 전 전체 역할 모델과 동일 공통셋 비교에서 Macro F1은 {pp(best['common']['all']['macro_f1'],old['old_roles']['all']['macro_f1'])}다.")
    delta=models['roles_last']['common']['all']['macro_f1']-models['roles']['common']['all']['macro_f1']
    add(f"경량 역할은 전체 역할 대비 공통 Macro F1 {100*delta:+.4f} pp이며, 차원은 {models['roles']['validation']['features']:,} → {models['roles_last']['validation']['features']:,}다. 공통 오답은 {models['roles']['common']['error_count']} → {models['roles_last']['common']['error_count']}건이다. 이번 선택에는 test 기반 허용 오차나 임계값을 사후 도입하지 않았다.")
    fit_gain=100*(1-models['roles_last']['validation']['fit_seconds']/models['roles']['validation']['fit_seconds'])
    infer_gain=100*(1-models['roles_last']['common']['inference_benchmark']['median_seconds']/models['roles']['common']['inference_benchmark']['median_seconds'])
    add(f"경량 모델은 이번 측정에서 분류기 Fit {fit_gain:.1f}%, 추론 {infer_gain:.1f}%의 시간이 줄어 실용적인 대안이다. 엄격한 validation 선택은 B로 유지한다. Private 최대 관측은 {gib(mem['roles']['max_private_sample'])} → {gib(mem['roles_last']['max_private_sample'])}GiB로 줄었지만 최대 RSS는 {gib(mem['roles']['peak_rss'])} → {gib(mem['roles_last']['peak_rss'])}GiB로 줄지 않았다. 메모리 절감이 명목 차원 감소율과 같지는 않았다.")
    add(f"공통 비합성 혼합 F1은 선택 모델에서 {pct(mixed(best['common']['real'])['f1-score'])}다. 정답 11건과 오탐을 함께 해석해야 하며 실제 재외 한국인 이름 전체의 성능으로 일반화하지 않는다.")
    h('재현과 결과 위치')
    add('others/svm_kr3_revision/README.md에 명령·설정·해석 제한을 기록했다. experiment.py → verify_results.py → build_report.py 순서로 재현한다. 지표·모델·오답 JSON·자원 로그는 outputs/svm_kr3_revision_20261204/에 있다. 기존 결과와 모델은 덮어쓰지 않았다.','small')
    add('공통 test SHA-256: '+manifest['benchmarks'][0]['sha256'],'small')
    SimpleDocTemplate(str(PDF),pagesize=A4,leftMargin=44,rightMargin=44,topMargin=44,bottomMargin=49,
        title='수정 데이터 SVM 역할 특징 경량화 비교',author='SVM experiment').build(story,onFirstPage=footer,onLaterPages=footer)
    print(PDF)


if __name__=='__main__':main()
