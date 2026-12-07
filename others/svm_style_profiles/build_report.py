"""Report the style-feature ablation using the established Korean SVM PDF layout."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'others/svm'))
from build_report import p,table,pct,Kpis,WIDTH
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate,PageBreak

OUT=ROOT/'outputs/svm_style_profiles_20261204'
PDF=ROOT/'others/svm_style_profiles/svm_style_profiles_report.pdf'
LABEL={'reference':'기존 역할 SVM','kc':'K/C 대비 추가','mixed':'혼합 성분 추가','both':'둘 다 추가'}
MODES=['reference','kc','mixed','both']
KEYS=['non_korean','korean','mixed']


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def mixed(m):return m['classification_report']['mixed']
def percent3(x):return f'{x*100:.3f}%'
def delta(a,b):return f'{(a-b)*100:+.4f} pp'


def footer(canvas,doc):
    canvas.setStrokeColor(colors.HexColor('#cbd5e1'));canvas.line(44,37,A4[0]-44,37)
    canvas.setFillColor(colors.HexColor('#64748b'));canvas.setFont('Korean',7)
    canvas.drawString(44,24,'svm_style_profiles | 교차 적합 표기 특징 비교')
    canvas.drawRightString(A4[0]-44,24,str(doc.page))


def main():
    d=read(OUT/'comparison.json');verified=read(OUT/'verification.json');audit=read(OUT/'train_profile_audit.json')
    fit=read(OUT/'profile_fit.json');env=read(OUT/'environment.json');manifest=d['protocol']['dataset_manifest']
    models={'reference':d['reference'],**{m:v['common'] for m,v in d['models'].items()}}
    selected=d['selection']['selected_variant'];best=models[selected];ref=models['reference']
    diag=verified['diagnostics'];changes=verified['common']['vs_reference'];story=[]
    def add(t,style='body'):story.append(p(t,style))
    def h(t):add(t,'h')
    def page(t):story.append(PageBreak());h(t)

    add('표기 분포 특징 + Linear SVM\n공통 테스트셋 비교 보고서','title')
    add('names-v004-kr3 수정본 · 외부 서양식 이름 사전 미사용 · 작성일 2026-12-04','small')
    add('기존 역할 SVM에 한국식/중국권 출처 대비 특징 2개, 혼합 이름 성분 특징 4개를 각각 또는 함께 추가했다. 추가 특징의 라벨 조건부 통계는 train 안의 그룹별 교차 적합으로 만들었다. 최종 분류기는 동일 LinearSVC다.')
    story.append(Kpis([('선택 모델 공통 Macro F1',pct(best['all']['macro_f1'])),
        ('공통 혼합 F1',pct(mixed(best['all'])['f1-score'])),
        ('중국권 출처 오답',str(diag[selected]['region_errors'])),
        ('비합성 전체 오답',str(diag[selected]['real_errors']))]))
    h('선택 및 핵심 결과')
    add(f"validation macro-F1 기준 선택은 {LABEL[selected]}다. 같은 공통 test에서 기준 모델 대비 Macro F1 {delta(best['all']['macro_f1'],ref['all']['macro_f1'])}, 혼합 F1 {delta(mixed(best['all'])['f1-score'],mixed(ref['all'])['f1-score'])}다. 공통 test는 30,000건이며 클래스별 10,000건이다.")
    story.append(table(['분할','전체','0 비한국','1 한국','2 혼합'],[
        [s,f"{v['rows']:,}",*[f"{v['labels'][str(i)]:,}" for i in range(3)]] for s,v in manifest['splits'].items()]+
        [['공통 test','30,000','10,000','10,000','10,000']],[100,110,105,100,WIDTH-415]))
    add('0=비한국 이름 패턴, 1=한국 이름 패턴, 2=서양식 이름 + 한국 성(성이 마지막). 입력은 이름 문자열뿐이다. 추론에 국가·출처·라벨을 제공하지 않았다. 원본 데이터·라벨·분할을 변경하지 않았다.','small')
    add('이번 범위는 세 신규 모델과 기준 모델의 공통 test 비교다. 메모리 비용은 측정하지 않았고 내부 test·PCSS 재평가도 추가하지 않았다.','small')

    page('동일한 공통 test의 성능과 validation 선택')
    story.append(table(['모델','Macro F1','Accuracy','혼합 P','혼합 R','혼합 F1','오답'],[
        [LABEL[m],percent3(v['all']['macro_f1']),pct(v['all']['accuracy']),pct(mixed(v['all'])['precision']),
         pct(mixed(v['all'])['recall']),pct(mixed(v['all'])['f1-score']),v['error_count']] for m,v in models.items()],
        [125,75,65,60,60,65,WIDTH-450]))
    h('클래스별 공통 F1')
    story.append(table(['모델','0 비한국','1 한국','2 혼합'],[
        [LABEL[m],*[percent3(v['all']['classification_report'][k]['f1-score']) for k in KEYS]] for m,v in models.items()],
        [145,120,120,WIDTH-385]))
    h('validation에서 고정한 선택')
    story.append(table(['모델','Macro F1','혼합 F1','차원','SVM Fit 분'],[
        [LABEL[m],percent3(v['macro_f1']),pct(mixed(v)['f1-score']),f"{v['features']:,}",
         '-' if m=='reference' else f"{v['fit_seconds']/60:.2f}"] for m,v in d['selection']['validation'].items()],
        [145,100,90,95,WIDTH-430]))
    add('기준 모델은 같은 수정 train으로 이미 학습한 저장 모델을 사용했다. 새 세 모델은 같은 train 전체와 같은 어휘·IDF·역할 벡터를 사용하고 SVM 가중치를 새로 학습했다. validation macro-F1이 완전히 동률이면 차원이 작은 모델을 선택한다.')
    add('설정과 추가 점수의 스케일을 미리 고정했다. 선택 파일 저장 뒤 신규 공통 평가를 시작했으며 공통 점수로 설정이나 모델 선택을 재조정하지 않았다.','small')

    page('중국권 출처 및 실제 인물 사례의 성능')
    story.append(table(['모델','중국권 행 수','전체 오답','0 → 1','0 → 2','비합성 전체 오답'],[
        [LABEL[m],s['region_rows'],s['region_errors'],s['region_0_to_1'],s['region_0_to_2'],s['real_errors']]
        for m,s in diag.items()],[135,85,70,60,60,WIDTH-410]))
    add('중국권 출처는 원본 국가 메타데이터 CN/HK/TW/MO로 묶었다. 이 구간의 모든 이름이 중국식 표기로 검증된 것은 아니다. 국적이나 민족을 예측한 결과로 해석하지 않는다. 기준 모델의 해당 구간 오답은 14건, 그중 0→1은 13건이었다.','small')
    h('비합성 공통 test: 혼합 정답 11건')
    story.append(table(['모델','Macro F1','혼합 P','혼합 R','혼합 F1','혼합 TP / FP'],[
        [LABEL[m],percent3(v['real']['macro_f1']),pct(mixed(v['real'])['precision']),pct(mixed(v['real'])['recall']),
         pct(mixed(v['real'])['f1-score']),f"{v['real']['confusion_matrix'][2][2]} / {v['real']['confusion_matrix'][0][2]+v['real']['confusion_matrix'][1][2]}"]
        for m,v in models.items()],[135,85,65,65,70,WIDTH-420]))
    add('비합성은 is_synthetic=False이며 공통셋에 6,216건이 있다. 혼합 정답은 11건뿐이다. 합성 혼합의 누락 감소가 실제 이름의 혼합 오탐 증가를 동반하는지 함께 확인한다.')
    h('혼동행렬: validation 선택 모델')
    story.append(table(['실제 / 예측','0','1','2'],[
        [str(i),*[f'{n:,}' for n in row]] for i,row in enumerate(best['all']['confusion_matrix'])],
        [145,120,120,WIDTH-385]))
    add(f"결합 모델의 비합성 한국식 정답 1,205건 중 오답은 {1205-models['reference']['real']['confusion_matrix'][1][1]}→{1205-models['both']['real']['confusion_matrix'][1][1]}건으로 소폭 늘었다. 출처 기반 혼합 224건의 오답도 {224-models['reference']['by_stratum']['class2_from_sources']['confusion_matrix'][2][2]}→{224-models['both']['by_stratum']['class2_from_sources']['confusion_matrix'][2][2]}건이다. 모든 구간에서 개선된 것은 아니다. 전체 혼동행렬과 층별 결과는 JSON에 보존했으며 원시 margin은 확률이 아니다.",'small')

    page('오답 수정·회귀와 반복되는 이름 그룹')
    story.append(table(['추가 특징','기준 오류 수정','기준 정답 회귀','양쪽 오답','오답 증감'],[
        [LABEL[m],changes[m]['corrected'],changes[m]['regressed'],changes[m]['both_wrong'],
         f"{models[m]['error_count']-ref['error_count']:+d}"] for m in ['kc','mixed','both']],
        [135,95,95,90,WIDTH-415]))
    add('수정은 기준 모델이 틀리고 변형이 맞은 행, 회귀는 기준이 맞고 변형이 틀린 행이다. 최종 오답 수만으로 개선·악화의 내용이 가려지지 않도록 함께 집계했다.','small')
    h('사전에 진단한 합성 이름 성분별 오답')
    givens=['autumn','jeff','pilar','vladimir','mirna','keri','drew']
    story.append(table(['이름 성분','평가 행 수','기준','K/C','혼합','둘 다'],[
        [g,verified['given_totals'].get(g,0),*[diag[m]['given_errors'].get(g,0) for m in MODES]] for g in givens],
        [120,85,75,75,75,WIDTH-430]))
    add('이 7개 성분은 이전 오답 진단에서 정한 분석 구간이다. 학습에 이름별 예외 규칙으로 넣지 않았다. 같은 성분의 여러 합성 조합은 독립적인 실패 원인 여러 개가 아닐 수 있다.','small')
    h('수정·회귀의 첫 사례')
    example_mode=selected if selected!='reference' else max(['kc','mixed','both'],key=lambda m:d['models'][m]['validation']['macro_f1'])
    examples=verified['examples'][example_mode]
    add('사례 모델: '+LABEL[example_mode]+' (각 유형의 공통 test 순서상 첫 2건).','small')
    story.append(table(['유형','이름','정답','기준 → 변형'],[
        [name,r['text'],r['truth'],f"{r['reference']} → {r['prediction']}"]
        for key,name in [('corrected','수정'),('regressed','회귀')] for r in examples[key][:2]],
        [60,295,55,WIDTH-410]))
    add('사례는 대표성 검증 표본이 아니다. common_errors.json은 오답만, common_changes_vs_reference.json은 교정·회귀 전부, common_predictions.jsonl은 전체 예측이다. 원본 필드·행 번호·세 margin·margin gap을 포함한다.','small')
    add(f"결합 모델에서 Jeff/Mirna/Drew 관련 오답은 모두 0건이 됐으나 Autumn {diag['both']['given_errors'].get('autumn',0)}건, Pilar {diag['both']['given_errors'].get('pilar',0)}건, Keri {diag['both']['given_errors'].get('keri',0)}건은 남았다. 사전 진단 7개 밖의 Reina 오답은 {diag['reference']['given_errors'].get('reina',0)}→{diag['both']['given_errors'].get('reina',0)}건으로 늘었다. 이름 성분별 경계 이동의 이득과 손실이 공존한다.",'small')

    page('추가 특징: 동일 문자 정보의 집단별 대비와 성분 집계')
    story.append(table(['추가 열','정의'],[
        ['K/C 1','첫 토큰을 성으로 가정한 나머지 부분: K와 C의 글자당 로그확률 차이'],
        ['K/C 2','마지막 토큰을 성으로 가정한 나머지 부분: K-C 차이'],
        ['혼합 1·2','마지막 토큰이 기존 성 후보일 때, 이름 토큰별 W-max(K,C)의 최대·평균'],
        ['혼합 3','같은 조건에서 이름 토큰별 K-max(C,W)의 최댓값'],
        ['혼합 4','같은 조건에서 이름 토큰별 C-max(K,W)의 최댓값']],
        [100,WIDTH-100]))
    add('K/C 점수는 양쪽 성 위치 가설을 유지한다. 혼합 점수는 기존 마지막 성 후보 여부와 결합하며 해당하지 않으면 0이다. 이니셜은 표기 증거에서 제외한다. 점수가 특정 클래스를 강제로 지정하지 않는다.')
    story.append(table(['분포','학습 행','고유 가중치 단위','자료'],[
        ['K',f"{audit['donor_rows_0']:,}",f"{audit['unique_donor_keys'][0]:,} 그룹",'train 클래스 1의 이름 성분'],
        ['C',f"{audit['donor_rows_1']:,}",f"{audit['unique_donor_keys'][1]:,} 그룹",'train 클래스 0, F0, CN/HK/TW/MO'],
        ['W',f"{audit['donor_rows_2']:,}",f"{audit['unique_donor_keys'][2]:,} 토큰",'train 두 토큰 클래스 2의 첫 토큰']],
        [35,85,130,WIDTH-250]))
    add('K/C에서는 한쪽 끝만 기존 성 후보이면 제외하고 양끝 모두 후보이거나 후보가 없으면 임의로 한쪽을 확정하지 않는다. K/C 그룹당 총 가중치 1, W 이름 토큰당 총 가중치 1로 반복 증강의 지배를 완화한다. 두 토큰 클래스 2로 W를 학습해 혼합 이름의 한국식 중간 성분까지 W로 학습하지 않도록 했다.','small')
    add('문자 1-4gram backoff, unigram alpha=.5, backoff mass=5. NFKD 악센트 정리 후 a-z, 하이픈, 아포스트로피와 BOS/EOS를 사용한다. EOS를 포함한 글자 수로 로그확률을 정규화한다. 외부 이름 사전이나 사전 등재 여부 특징은 없다.','small')
    add('기존 character n-gram도 문자 내부 순서와 미등록 이름의 부분 조합을 표현한다. 새 특징의 차이는 중국권 출처 분포를 따로 대비하고, 서양식 성분이 전체 합산에서 희석되지 않도록 토큰 최대·평균을 제공하는 점이다. 새로운 언어 지식이 자동으로 생성된 것은 아니다.','small')

    page('라벨 조건부 특징의 교차 적합과 누수 방지')
    story.append(table(['단계','처리'],[
        ['그룹 연결','원본 group_id, 알려진 aug_given, 두 토큰 클래스 2의 같은 첫 토큰을 union으로 연결'],
        ['3 fold','연결 그룹의 seed 42 고정 해시로 fold 배정. 같은 원본·알려진 서양식 성분은 같은 fold'],
        ['학습용 점수','자기 fold를 제외한 두 fold의 문자 카운트만 합산한 분포로 점수화'],
        ['validation/test','train 전체로 학습한 분포를 사용. 평가 데이터로 분포 카운트를 갱신하지 않음'],
        ['스케일','OOF train 표준편차로 나눔(최소 .05), 중심화 없음, [-5,5] clip, 고정 .25 배율'],
        ['기존 벡터','기존 역할 벡터를 변경하지 않고 추가 열만 연결. 새 전체 L2 정규화 없음']],
        [110,WIDTH-110]))
    h('fold별 K/C/W 학습 성분 행 수')
    story.append(table(['fold','K','C','W'],[[str(i),*[f'{v:,}' for v in row]] for i,row in enumerate(fit['donor_rows_by_fold_K_C_W'])],
        [65,150,145,WIDTH-360]))
    add('학습용 추가 특징은 OOF 분포, 저장 모델의 평가용 변환기는 full-train 분포를 쓴다. 따라서 학습 캐시와 full-train 변환이 모든 행에서 같아야 하는 것은 아니다. 검사는 각 학습 행에 배정된 제외-fold 분포와 비교했다.')
    add('원래 TF-IDF·성 후보는 동일한 기존 train 전용 기준 모델의 통계를 공유한다. 새 라벨 조건부 표기 분포는 별도로 교차 적합했다. 원본 train과 공통/보류 이름·group_id 중복이 없음을 다시 확인했다.','small')
    add('추가 스케일·평활화·SVM 설정은 결과 확인 전에 고정했다. C=1, balanced, dual=False, tol=1e-4, max_iter=10000, seed=42. 모든 신규 SVM은 train 전체를 쓰고 validation macro-F1로 선택을 고정한 후 공통 test를 평가했다.','small')

    page('검증 결과와 해석 제한')
    story.append(table(['검사','결과'],[
        ['조건부 분포 self-check','제외 fold 변경이 자기 제외 분포에 영향을 주지 않음'],
        ['그룹 연결 self-check','원본 그룹과 같은 이름 성분의 연결·복원 후 fold 일치'],
        ['전체 학습 행 검사',f"{verified['oof']['every_row_fold_and_label_checked']:,}행 fold·라벨 대응 일치"],
        ['학습 캐시 검사',f"최종 독립검사 {verified['oof']['sampled_numeric_and_CSR_parity']}개 행의 OOF 점수·직접 변환·CSR 일치"],
        ['저장 공통 결과','4개 모델 전체 행 정렬, 혼동행렬·오답 수·오답 행 번호 재계산 통과'],
        ['모델·원본 유지','기준 모델·신규 모델 해시 유지, train/validation/test/common 해시 일치'],
        ['수렴 및 선택','신규 3모델 수렴 경고 없음. validation 선택 저장이 신규 test 예측보다 앞섬']],
        [135,WIDTH-135]))
    h('현재 비교의 한계')
    add('C는 지역 출처와 클래스 0 규칙을 사용한 약한 감독이다. train 고정 표본에도 다양한 이름 성분이 섞여 있다. 검증된 중국어·중국식 표기 정답을 학습한 실험으로 부르지 않는다. 추론에서 국가를 사용하지는 않지만, 순수한 이름 문자열과 3진 라벨만 쓰는 조건보다 학습 감독 정보가 추가됐다.')
    add('W도 기존 클래스 2 라벨 정책의 성분을 학습한 것이다. 외부 사전은 추가하지 않았으나 원본 라벨이 규칙·사전으로 만들어졌다는 한계는 남는다. 양식이 겹치거나 출처 라벨과 문자열 해석이 다른 이름은 문자 특징만으로 항상 해결할 수 없다.')
    add('공통셋과 그 오답은 이전 실험에서 이미 분석했다. 이번 실행의 직접 학습 누수와 test 기반 재선택은 막았지만, 연구 전체에서 공통셋이 완전히 블라인드였다고 볼 수 없다. 성능 차이는 고정 벤치마크 후속 비교이며 새로운 독립 최종 검증을 대체하지 않는다.')
    add('공통셋은 합성이 79.3%이며 혼합 실제 인물 정답은 11건이다. 내부 test와도 합성 서양식 이름 그룹 일부를 공유한다. 전체 점수·실제 인물 오답·중국권 출처 부분집합을 함께 해석해야 한다.','small')

    page('결론과 재현 방법')
    add(f"validation 선택은 {LABEL[selected]}. 공통 test Macro F1은 {percent3(best['all']['macro_f1'])}, 혼합 F1은 {pct(mixed(best['all'])['f1-score'])}, 전체 오답은 {best['error_count']}건이다. 기준 모델 대비 Macro F1 차이는 {delta(best['all']['macro_f1'],ref['all']['macro_f1'])}다.")
    story.append(table(['모델','Macro F1 차이','전체 오답','중국권 출처 오답','비합성 오답'],[
        [LABEL[m],delta(v['all']['macro_f1'],ref['all']['macro_f1']),v['error_count'],diag[m]['region_errors'],diag[m]['real_errors']]
        for m,v in models.items()],[135,100,80,100,WIDTH-415]))
    add('세 변형 모두 기준보다 개선됐고 결합 모델이 validation과 공통 test에서 가장 높았다. 결합 시 혼합 누락은 236→104건, 혼합 오탐은 10→6건으로 함께 감소했다. 단독 혼합 성분 모델보다도 오답 11건이 적어, 이번 고정 조건에서는 두 특징의 결합이 유리했다.')
    add('결합 모델의 순오답 감소 138건 중 합성 혼합 조합 층의 감소가 133건(228→95)이었다. 중국권 출처 오답 14→10건과 비합성 오답 26→21건은 개선 폭이 작다. 외부 사전 없이 성분 신호를 보완할 수 있다는 증거지만, 중국식 표기 문제나 실제 혼합 이름의 일반화를 해결했다고 보기는 어렵다.')
    add('새 특징은 같은 문자 정보의 집단별 요약과 성분 집계다. 추가 감독 신호·평활화·최대값 집계·스케일 변화가 함께 포함되어 있어, 한 요인만의 순수한 인과 효과로 해석하지 않는다. 공통셋에서 관측된 미세한 차이를 통계적 유의성으로 주장하지 않는다.')
    h('파일 및 실행')
    add('others/svm_style_profiles/README.md에 재현 명령·설정·fold 정의와 제한을 기록했다. experiment.py → verify_results.py → build_report.py 순서로 실행한다. outputs/svm_style_profiles_20261204/에 모델·OOF 분포·설정·지표·예측·오답 JSON·검증을 저장했다. 기존 실험 파일은 덮어쓰지 않았다.','small')
    add(f"실행 환경: Python {env['python']}, scikit-learn {env['sklearn']}, NumPy {env['numpy']}. 신규 실행 총 {d['total_seconds']/60:.1f}분. 메모리 비용은 요청에 따라 측정하지 않았다.",'small')
    add('공통 test SHA-256: '+manifest['benchmarks'][0]['sha256'],'small')
    h('방법 참고')
    add('이름의 문자 n-gram 언어 판별: Konstantopoulos (LREC 2010), https://aclanthology.org/L10-1313/\n교차 예측을 이용한 후단 학습 원칙: scikit-learn StackingClassifier 문서, https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html','small')
    SimpleDocTemplate(str(PDF),pagesize=A4,leftMargin=44,rightMargin=44,topMargin=44,bottomMargin=49,
        title='교차 적합 표기 특징 SVM 공통 테스트셋 비교',author='SVM experiment').build(story,onFirstPage=footer,onLaterPages=footer)
    print(PDF)


if __name__=='__main__':main()
