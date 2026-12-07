"""Render the one-column gate ablation using the established Korean PDF layout."""
from collections import Counter
import json
from pathlib import Path
from statistics import mean
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'others/svm'))
from build_report import p,table,Kpis,WIDTH
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate,PageBreak

OUT=ROOT/'outputs/svm_first_kc_gate_20261207'
PDF=ROOT/'others/svm_first_kc_gate/svm_first_kc_gate_report.pdf'
LABEL={'reference':'기존 비용 2배 SVM','gated':'앞 성 후보 조건부 K-C SVM'}


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def pct(x):return f'{100*x:.4f}%'
def err(m):return m['n']-sum(m['confusion_matrix'][i][i] for i in range(3))
def footer(canvas,doc):
    canvas.setStrokeColor(colors.HexColor('#cbd5e1'));canvas.line(44,37,A4[0]-44,37)
    canvas.setFont('Korean',7);canvas.setFillColor(colors.HexColor('#64748b'))
    canvas.drawString(44,24,'svm_first_kc_gate | 앞 성 후보 조건부 K-C 특징 재학습')
    canvas.drawRightString(A4[0]-44,24,str(doc.page))


def main():
    d=read(OUT/'comparison.json');verified=read(OUT/'verification.json')
    gate=read(OUT/'gate_audit.json');env=read(OUT/'environment.json')
    analysis=read(OUT/'error_analysis.json');scores=read(OUT/'score_audit.json')
    changes=read(OUT/'gated/common_changes_vs_reference.json')
    reference_rows=[json.loads(s) for s in (OUT/'reference/common_predictions.jsonl').read_text(encoding='utf-8').splitlines()]
    gated_rows=[json.loads(s) for s in (OUT/'gated/common_predictions.jsonl').read_text(encoding='utf-8').splitlines()]
    wrong_changed=[]; mixed_transitions=[[0]*3 for _ in range(3)]
    for a,b in zip(reference_rows,gated_rows,strict=True):
        assert (a['test_line'],a['text'],a['pattern_class'])==(b['test_line'],b['text'],b['pattern_class'])
        yt,pa,pb=a['pattern_class'],a['predicted_class'],b['predicted_class']
        if yt==2:mixed_transitions[pa][pb]+=1
        if pa!=yt and pb!=yt and pa!=pb:
            wrong_changed.append({**b,'reference_prediction':pa,'reference_svm_margins':a['svm_margins']})
    (OUT/'gated/common_wrong_prediction_changes.json').write_text(json.dumps(wrong_changed,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'error_transition_audit.json').write_text(json.dumps({'both_wrong_changed':len(wrong_changed),
        'truth2_reference_pred_rows_new_pred_columns':mixed_transitions,
        'scope':'post-verification descriptive recount of saved aligned predictions'},ensure_ascii=False,indent=2),encoding='utf-8')
    models=d['common'];ref,new=models['reference'],models['gated']
    val=d['selection']['validation'];selected=d['selection']['selected_variant']
    rcm,ncm=ref['all']['confusion_matrix'],new['all']['confusion_matrix']
    fixed=analysis['corrected'];regressed=analysis['regressed']
    same_cohort=[r for r in scores if r['reference_prediction']==1]
    delta=100*(new['all']['macro_f1']-ref['all']['macro_f1'])
    story=[]
    def add(t,s='body'):story.append(p(t,s))
    def h(t):add(t,'h')
    def page(t):story.append(PageBreak());h(t)
    def t(headers,rows,widths=None):story.append(table(headers,rows,widths))

    add('앞 성 후보 조건부 K-C 특징\nLinear SVM 재학습 비교 보고서','title')
    add('names-v004-kr3 수정본 · 2026-12-07 · 기존 비용 2배 SVM 대비 단일 특징 조건 변경','small')
    add('성 후보 확인 없이 앞 토큰을 제외하는 한국식(K) 대 중국권 출처(C) 표기 점수가 2→1 혼동에 기여할 가능성을 검토했다. 첫 토큰이 기존 성 후보인 경우에만 first_body_K_minus_C를 켜고, 동일한 train 전체로 최종 Linear SVM을 처음부터 재학습했다.')
    add('0=비한국 패턴, 1=한국 패턴, 2=서양식 이름과 한국 성의 혼합 패턴. 개인 국적·민족을 판정하는 모델이 아니다. 추론 입력은 이름 문자열뿐이다.','small')
    story.append(Kpis([('조건부 공통 Macro F1',f"{100*new['all']['macro_f1']:.2f}%"),
        ('조건부 전체 오답',str(new['error_count'])),('조건부 2→1',str(ncm[2][1])),('공통 평가 행','30,000')]))
    h('핵심 결과')
    add(f"공통 test Macro F1은 {pct(ref['all']['macro_f1'])} → {pct(new['all']['macro_f1'])} ({delta:+.4f} pp), 전체 오답은 {ref['error_count']} → {new['error_count']}건이다. 혼합→한국식은 {rcm[2][1]} → {ncm[2][1]}건, 기존 오답 교정은 {fixed}건, 기존 정답의 회귀는 {regressed}건이다.")
    add(f"validation 선택은 {LABEL[selected]}으로 test 전에 고정했다. 후보의 공통 test 결과는 validation 선택 여부와 무관하게 사전에 정한 비교로 평가했으며, test 점수로 재선택하지 않았다.")
    h('실험 범위')
    add('특징 차원, TF-IDF, 앞/뒤 성 후보 이름 블록, 위치·후보 표시, 나머지 표기 점수 5개, OOF fold, 기존 스케일 및 SVM 설정을 유지했다. 새 사전·합성 데이터·PCSS 학습은 없다. 원본 데이터와 기존 모델·특징 코드는 수정하지 않았다.')
    add('이 가설은 이미 분석한 공통 test의 사후 민감도 진단에서 출발했다. 직접적인 학습 누수 방지와 별개로, 이번 공통셋은 새로운 블라인드 최종 검증이 아니다.','small')

    page('1. 변경한 조건과 학습 자료')
    add('조건: 토큰 수가 2 이상이고, normalized 이름의 첫 토큰을 surname_key로 정규화한 값이 기존 train 성 후보 목록에 있으면 첫 K-C 특징을 유지한다. 그 외에는 0이다. 성 후보는 실제 성의 정답을 확정하는 규칙이 아니라 기존 역할 가설의 조건이다.')
    t(['예시','첫 가설','첫 K-C 처리'],[
        ['Kim Minsoo','켜짐','기존 값 유지'],['Minsoo Kim','꺼짐','0'],
        ['Lee Kim (양 끝 후보)','켜짐','기존 값 유지'],['Kim (한 토큰)','꺼짐','0']])
    t(['고정한 요소','내용'],[
        ['재학습 자료',f"원본 train {gate['rows']:,}행 · {gate['features']:,}차원"],
        ['분류기','LinearSVC C=1, dual=False, tol=1e-4, max_iter=10000, seed=42'],
        ['비용·표본 가중치','기존 balanced class weight에서 클래스 2만 2배; sample_weight 없음'],
        ['train 특징','기존 OOF 프로필 특징 캐시의 첫 K-C 열만 마스킹'],
        ['추론 특징','기존 full-train 프로필 + 동일한 gate'],
        ['스케일','기존 OOF-train 표준편차·gain .25·clip [-5,5] 동결; 중심화·새 전체 L2 없음']],[WIDTH*.25,WIDTH*.75])
    h('train에서 조건이 적용된 범위')
    t(['클래스','전체 행','앞 성 후보 조건 충족','기존 비영 값이 0으로 변경'],[
        [str(c),f"{gate['class_counts'][c]:,}",f"{gate['first_candidate_on_by_class'][c]:,}",
         f"{gate['nonzero_values_zeroed_by_class'][c]:,}"] for c in range(3)])
    add('중심화 없는 scale/clip에서 gate 뒤의 0과 raw 특징의 조건부 0은 동치다. 활성화 조건만 비교하기 위해 스케일은 다시 추정하지 않았다. 캐시는 기존 indices/indptr/labels를 읽기 전용으로 공유하고 새 data 파일만 만들었다. explicit zero를 유지하므로 저장 nnz와 차원 감소를 의미하지 않는다.','small')

    page('2. validation 선택과 공통 test 성능')
    t(['모델','validation Macro F1','val 전체 오답','val 2→1'],[
        [LABEL[m],f"{100*val[m]['macro_f1']:.6f}%",err(val[m]),val[m]['confusion_matrix'][2][1]]
        for m in ['reference','gated']],[WIDTH*.38,WIDTH*.27,WIDTH*.20,WIDTH*.15])
    add('선택 기준은 반올림 전 validation Macro F1이며 정확히 동률이면 기준 모델을 유지한다. 파라미터·스케일·성 후보 목록을 test 점수로 조정하지 않았다.','small')
    h('공통 30,000행: 클래스별 각 10,000행')
    t(['지표','기존 비용 2배','조건부 재학습'],[
        ['Macro F1',pct(ref['all']['macro_f1']),pct(new['all']['macro_f1'])],
        ['Accuracy',pct(ref['all']['accuracy']),pct(new['all']['accuracy'])],
        ['전체 오답',ref['error_count'],new['error_count']],
        ['혼합 precision',pct(ref['all']['classification_report']['mixed']['precision']),pct(new['all']['classification_report']['mixed']['precision'])],
        ['혼합 recall',pct(ref['all']['classification_report']['mixed']['recall']),pct(new['all']['classification_report']['mixed']['recall'])],
        ['혼합 F1',pct(ref['all']['classification_report']['mixed']['f1-score']),pct(new['all']['classification_report']['mixed']['f1-score'])],
        ['혼합 오탐 (0/1→2)',sum(rcm[c][2] for c in [0,1]),sum(ncm[c][2] for c in [0,1])]])
    h('조건부 재학습 모델 혼동행렬')
    t(['정답 / 예측','0 비한국','1 한국','2 혼합'],[[f'실제 {c}',*ncm[c]] for c in range(3)])
    add('행은 정답, 열은 예측이다. 후보 성능과 validation 선택을 구분하며, 혼합 누락 감소가 다른 클래스의 혼합 오탐 증가와 교환됐는지 함께 본다.','small')

    page('3. 오류 방향 · 교정과 회귀')
    t(['항목','기존 비용 2배','조건부 재학습'],[
        *[[key,analysis['directions']['reference'].get(key,0),analysis['directions']['gated'].get(key,0)]
          for key in ['2->1','2->0','0->1','1->0','0->2','1->2']],
        ['비합성 오답',analysis['real_errors']['reference'],analysis['real_errors']['gated']],
        ['중국권 출처 오답',analysis['region_errors']['reference'],analysis['region_errors']['gated']]])
    add(f"전체 교정 {fixed}건·회귀 {regressed}건이다. 기존 2→1에서 정답 2로 교정된 것은 {analysis['reference_2to1_corrected']}건이며, 기존 정답에서 새 2→1로 회귀한 것은 {analysis['new_2to1']}건이다.")
    add(f"둘 다 오답이지만 예측 종류가 달라진 행도 {len(wrong_changed)}건이다. 정답 2인 행에서 예측 0→1이 {mixed_transitions[0][1]}건, 1→0이 {mixed_transitions[1][0]}건 발생했다. 이 이동은 정답 교정·신규 회귀와 구분해야 2→1 총량 변화를 해석할 수 있다.",'small')
    h('기존 주요 2→1 성분')
    groups=analysis['2_to_1_by_given']
    hard=sorted(groups['reference'],key=lambda g:(-groups['reference'][g],g))[:4]
    t(['성분','기존 2→1','조건부 2→1'],[[g,groups['reference'][g],groups['gated'].get(g,0)] for g in hard])
    h('첫 성 후보 조건에 따른 공통 오류')
    t(['부분집합','평가 행','기존 오답','조건부 오답'],[
        [name,analysis['first_candidate_subsets'][key]['reference']['rows'],
         analysis['first_candidate_subsets'][key]['reference']['errors'],analysis['first_candidate_subsets'][key]['gated']['errors']]
        for key,name in [('on','앞 토큰이 성 후보'),('off','앞 토큰이 성 후보 아님')]])
    add('비합성 공통 행은 6,216개이며 실제 혼합 정답은 11개뿐이다. CN/HK/TW/MO 출처 756행은 검증된 중국식 표기 gold가 아니다. 같은 given의 합성 변형이 상관되므로 행 단위 차이를 독립 표본의 유의성으로 해석하지 않는다.','small')

    page('4. 점수 진단 · 실제 변경 사례')
    add(f"동일한 기존 2→1 {len(same_cohort)}행을 고정해 첫 K-C 특징의 score(1)-score(2) 기여를 비교했다. 양수는 한국식 판정 쪽 기여다. 다른 특징과 계수가 함께 작용하므로 이를 독립적인 인과적 중요도로 보지 않는다.")
    t(['동일 기준 오답 집단','기존 비용 2배','조건부 재학습'],[
        ['첫 K-C 평균 기여',*[f"{mean(r[m]['first_KC_gap_contribution'] for r in same_cohort):+.4f}" if same_cohort else '-' for m in ['reference','gated']]],
        ['1−2 평균 점수 차이',*[f"{mean(r[m]['gap_1_minus_2'] for r in same_cohort):+.4f}" if same_cohort else '-' for m in ['reference','gated']]],
        ['해당 집단의 2→1 잔류',len(same_cohort),sum(r['gated_prediction']==1 for r in same_cohort)],
        ['해당 집단의 정답 2 교정',0,sum(r['gated_prediction']==2 for r in same_cohort)]],[WIDTH*.42,WIDTH*.29,WIDTH*.29])
    other_shift=mean((r['gated']['gap_1_minus_2']-r['gated']['first_KC_gap_contribution'])-
                     (r['reference']['gap_1_minus_2']-r['reference']['first_KC_gap_contribution']) for r in same_cohort) if same_cohort else 0.
    add(f"동일 집단에서 첫 K-C를 제외한 나머지 항과 절편의 평균 기여 변화는 {other_shift:+.4f}점(score1-score2)이다. 양수면 나머지 항의 합이 한국식 쪽으로 이동한 것이다. 재학습은 해당 열의 활성화뿐 아니라 전체 계수의 해를 바꾼다.",'small')
    add('이전 사후 진단은 기존 계수를 고정하고 첫 K-C 전체를 0으로 만든 추론 실험이었다. 이번 실험은 앞 후보 조건을 보존하고 SVM 계수 전체를 다시 학습했다. 따라서 이전 진단에서 교정된 수와 재학습 결과가 같을 필요는 없다.','small')
    h('실제 교정·회귀 사례')
    examples=[]
    target=[r for r in changes['corrected'] if r['pattern_class']==2 and r['reference_prediction']==1]
    selected_examples=target[:3] or changes['corrected'][:3]
    for kind,rows in [('교정',selected_examples),('회귀',changes['regressed'][:3])]:
        for r in rows:examples.append([kind,r['text'],r['pattern_class'],f"{r['reference_prediction']} → {r['predicted_class']}"])
    if examples:t(['유형','이름','정답','기존 → 조건부'],examples,[WIDTH*.13,WIDTH*.48,WIDTH*.13,WIDTH*.26])
    add('교정은 기존 2→1 교정을 우선해 test 원래 순서 최대 3건, 없으면 다른 교정의 첫 3건을 표시했다. 회귀도 원래 순서 최대 3건이다. 대표성 표본이 아니며 이 이름을 학습에 넣지 않았다. 모든 교정·회귀는 JSON으로 저장했다.','small')
    add('gated/common_errors.json: 오답만 JSON 배열\ngated/common_changes_vs_reference.json: corrected / regressed 전체 배열\nscore_audit.json: 기존 또는 신규 2→1의 gate·특징 값·점수 차이·기여\n각 모델의 common_predictions.jsonl: 전체 원본 필드·예측·margin','small')
    add('gated/common_wrong_prediction_changes.json에는 정답은 여전히 틀렸지만 예측 클래스만 바뀐 행을 따로 저장했다.','small')

    page('5. 검증 · 한계 · 재현')
    t(['검사','결과'],[
        ['원본·기준 보존','train/validation/internal/common 해시 및 기존 모델·코드·캐시·fold·스케일 해시 일치'],
        ['train gate',f"전체 {verified['training_gate_all_rows']:,}행에서 문자열 조건·후보 목록·라벨 재검산"],
        ['캐시 단일 변경',f"저장 값 {verified['all_cached_values_checked']:,}개 전부 검사; 조건부 첫 K-C 외 수치는 bitwise 동일"],
        ['OOF 직접 변환',f"직접 변환 {verified['OOF_direct_checks']}행과 기준/조건부 캐시 대조"],
        ['표현·SVM 설정','성 후보 집합을 정렬한 상태 해시·학습 배열 동일; SVM 하이퍼파라미터 동일'],
        ['validation·선택','두 저장 모델 재예측 및 선택 검산; 선택 파일이 새 공통 예측보다 먼저 저장'],
        ['공통 test','30,000행 특징·margin·예측·원본 필드·순서·지표·오답·교정·회귀 재검산'],
        ['수렴','새 SVM 수렴 경고 없음']],[WIDTH*.25,WIDTH*.75])
    h('결론과 해석 범위')
    add(f"조건부 재학습의 공통 Macro F1 변화는 {delta:+.4f} pp이며, 오답 {ref['error_count']} → {new['error_count']}건, 2→1 {rcm[2][1]} → {ncm[2][1]}건이다. validation 선택은 {LABEL[selected]}이다. 실험은 앞 K-C 값의 조건을 바꾸는 효과를 비교하며, 앞 성 후보 TF-IDF 블록을 제거하는 경량화 실험과는 다르다.")
    add('후보가 아닌 앞 토큰에 대한 첫 K-C 값은 0으로 차단했다. 재학습은 다른 계수도 바꾸므로 활성화 조건이 같던 행의 예측도 바뀔 수 있다. 성 후보 목록과 실제 역할은 다를 수 있고, 남는 혼동의 유일한 원인을 이 한 특징이나 SVM 커널로 확정하지 않는다. K/C 분포는 기존 출처·역할 기반 약한 감독이며 실제 인물 혼합 표본과 독립 테스트가 충분하지 않다.','small')
    add('공통셋은 가설 수립 전에 이미 여러 번 분석했다. 이번 실행에서 test 라벨을 학습·스케일 추정·후보 사전·모델 선택에 사용하지 않았지만, 연구 전체의 독립 검증은 아니다.','small')
    h('재현 파일')
    add('others/svm_first_kc_gate/README.md에 단일 변경·고정 설정·실행 순서를 기록했다. experiment.py → verify_results.py → build_report.py 순서다.\noutputs/svm_first_kc_gate_20261207/의 protocol.json, provenance.json, gate_audit.json, selection_frozen.json, comparison.json, verification.json을 함께 보존했다.','small')
    add(f"Python {env['python']}, scikit-learn {env['sklearn']}, NumPy {env['numpy']}, SciPy {env['scipy']}. 학습·평가 실행 {d['total_seconds']/60:.1f}분(검증·보고서 시간 별도), 새 SVM fit {val['gated']['fit_seconds']/60:.1f}분. 모델별 메모리 비용 비교는 하지 않았다.",'small')
    add('공통 test SHA-256: '+ref['sha256'],'small')
    SimpleDocTemplate(str(PDF),pagesize=A4,leftMargin=44,rightMargin=44,topMargin=44,bottomMargin=49).build(story,onFirstPage=footer,onLaterPages=footer)
    print(PDF)


if __name__=='__main__':main()
