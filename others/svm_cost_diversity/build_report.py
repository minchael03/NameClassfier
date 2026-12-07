"""Use the established Malgun/A4 report style; read verified artifacts only."""
import json
from collections import Counter
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'others/svm'))
from build_report import p,table,Kpis,WIDTH
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate,PageBreak

OUT=ROOT/'outputs/svm_cost_diversity_20261206'
PDF=ROOT/'others/svm_cost_diversity/svm_cost_diversity_report.pdf'
LABEL={'reference':'기존 결합 SVM','cost125':'혼합 비용 1.25배','cost150':'혼합 비용 1.5배',
       'cost200':'혼합 비용 2배','diversity':'기존 조합 균등화','combined':'비용 + 조합 균등화'}


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def percent(x):return f'{100*x:.4f}%'
def footer(canvas,doc):
    canvas.setStrokeColor(colors.HexColor('#cbd5e1'));canvas.line(44,37,A4[0]-44,37)
    canvas.setFont('Korean',7);canvas.setFillColor(colors.HexColor('#64748b'))
    canvas.drawString(44,24,'svm_cost_diversity | 성분 진단 · 혼합 비용 · 조합 균등화')
    canvas.drawRightString(A4[0]-44,24,str(doc.page))


def main():
    d=read(OUT/'comparison.json');verified=read(OUT/'verification.json')
    diag=read(OUT/'diagnostic/complete.json');part=read(OUT/'diagnostic/partition.json')
    audit=read(OUT/'combination_audit.json');overlap=read(OUT/'overlap_audit.json')
    rejected=read(OUT/'augmentation_audit.json');env=read(OUT/'environment.json')
    overlap_labels=read(OUT/'rejected_overlap_label_audit.json')['labels']
    distribution=read(OUT/'combination_distribution.json')
    coverage_data=read(OUT/'common_component_coverage.json');coverage=coverage_data['summary']
    frozen=d['selection'];selected=frozen['selected_variant'];common=d['common'];val=frozen['validation']
    modes=list(common);ref=common['reference'];winner=common[selected]
    rcm=ref['all']['confusion_matrix'];wcm=winner['all']['confusion_matrix']
    selected_errors=read(OUT/selected/'common_errors.json')
    selected_misses=Counter(r.get('aug_given','') for r in selected_errors if r['pattern_class']==2 and r['predicted_class']==1)
    hard=sorted(coverage_data['given'],key=lambda g:(-coverage_data['given'][g]['baseline_2_to_1'],g))[:4]
    old_hard=sum(coverage_data['given'][g]['baseline_2_to_1'] for g in hard)
    new_hard=sum(selected_misses[g] for g in hard)
    selected_pair=verified['models'].get(selected,{'corrected':0,'regressed':0})
    story=[]
    def add(t,s='body'):story.append(p(t,s))
    def h(t):add(t,'h')
    def page(t):story.append(PageBreak());h(t)
    def t(headers,rows,widths=None):story.append(table(headers,rows,widths))

    add('미등록 이름 성분 진단 · 혼합 비용\n조합 다양성 후속 실험 보고서','title')
    add('names-v004-kr3 수정본 · 2026-12-06 시작 / 12-07 완료 · Linear SVM · 외부 이름 사전 추가 없음','small')
    add('기존 역할 + K/C/W 표기 분포 결합 SVM을 기준으로, 미등록 성분 진단, 혼합 클래스 비용 조정, 혼합 조합 분포 개선을 순서대로 검토했다. 비용과 대안 조합 모델은 기존 332,778차원 특징을 유지했다. 추론 입력은 이름 문자열뿐이며 원본 데이터·라벨·분할·기존 모델은 변경하지 않았다.')
    add('라벨: 0=비한국 패턴, 1=한국 패턴, 2=서양식 이름 성분과 한국 성의 혼합 패턴. 국적·민족적 배경을 검증하는 모델이 아니다.','small')
    story.append(Kpis([('선택 모델 공통 Macro F1',f"{100*winner['all']['macro_f1']:.2f}%"),
        ('선택 모델 전체 오답',str(winner['error_count'])),('선택 모델 2→1',str(wcm[2][1])),
        ('공통 평가 행',f"{winner['all']['n']:,}")]))
    h('선택과 핵심 결과')
    add(f"validation Macro F1로 선택한 모델은 {LABEL[selected]}이다. 공통 test Macro F1은 기존 {percent(ref['all']['macro_f1'])} → {percent(winner['all']['macro_f1'])}, 오답 {ref['error_count']} → {winner['error_count']}건, 2→1 {rcm[2][1]} → {wcm[2][1]}건이다. test 결과로 선택을 다시 바꾸지 않았다.")
    add(f"기존 오답 {selected_pair['corrected']}건을 교정했고 기존 정답에서 새로 틀린 회귀는 {selected_pair['regressed']}건이다. 주요 네 성분의 2→1은 {old_hard} → {new_hard}건으로 남아 개선은 제한적이다.")
    h('원안 중단과 대안의 구분')
    add(f"새 합성 조합 {rejected['rows']:,}건을 만든 뒤 학습 전 중복 감사에서 평가셋과 전체 이름 중복을 발견했다. 중복 행만 골라 제거하지 않고 새 조합 학습 전체를 중단했다. 어떤 새 모델의 validation 평가보다 앞서 프로토콜 v2에 변경을 기록하고, train에 이미 존재하는 조합들의 가중치를 균등화하는 대안을 사용했다.")
    add('따라서 이번 결과는 새로운 이름 종류나 새로운 조합을 학습했을 때의 효과를 검증하지 않는다. 공통 test는 이전부터 여러 번 분석한 고정 벤치마크이며 새로운 블라인드 검증이 아니다.','small')

    page('1. train 내부 미등록 성분 진단')
    add('기존 source group과 aug_given을 연결한 3-fold 중 fold 0 전체를 제외했다. 이것만으로는 같은 이름 성분이 다른 외국 이름의 토큰으로 남아, fold 0 A2 given을 seed 42 SHA256 순으로 200종 고정하고 해당 토큰이 나오는 다른 source group도 통째로 제외했다. 이 실제 내부 train만으로 어휘·IDF·성 후보·K/C/W 분포를 다시 추정했다. 내부 train 분포 특징은 fold 1/2 교차 적합하고, 그 OOF 표준편차로 스케일을 정했다.')
    t(['항목','결과'],[
        ['별도 진단 학습',f"{diag['training_rows']:,}행 · {diag['features']:,}차원"],
        ['토큰 미등록을 위한 추가 제외',f"{part['token_purged_groups']:,}개 그룹 / {part['token_purged_rows']:,}행; 최종 train에는 적용하지 않음"],
        ['원본 fold 0 평가',f"{diag['held']['n']:,}행 · 전체 이름 중복 {diag['held_train_name_overlap_excluded']:,}행 제외"],
        ['원본 fold 0 Macro F1',percent(diag['held']['macro_f1'])],
        ['합성 probe 설계','본 A2 성분 / 미등록 A2 성분, 같은 성 4종·중간 이름·4개 형태'],
        ['미등록의 조건','내부 train의 어느 Roman 토큰에도 없는 given만 사용'],
        ['probe 중복','내부 train 전체 이름과 겹치는 조합 제외; 최종 학습에는 사용하지 않음']],[WIDTH*.28,WIDTH*.72])
    h('같은 형식의 새 조합: 혼합 재현율')
    t(['이름 성분','성분 수','평가 행','혼합 재현율','2→1','2→0'],[
        [label,f"{diag['probes'][key]['given_types']:,}",f"{diag['probes'][key]['rows']:,}",
         percent(diag['probes'][key]['recall_mixed']),diag['probes'][key]['2->1'],diag['probes'][key]['2->0']]
        for key,label in [('seen','학습에서 본 성분'),('unseen','처음 보는 성분')]],
        [WIDTH*.25,WIDTH*.12,WIDTH*.15,WIDTH*.20,WIDTH*.14,WIDTH*.14])
    t(['형태','본 성분: 정답/전체','미등록 성분: 정답/전체'],[
        [s,*[f"{diag['probes'][key]['by_style'][s]['correct']:,} / {diag['probes'][key]['by_style'][s]['rows']:,}" for key in ['seen','unseen']]]
        for s in diag['probes']['seen']['by_style']], [WIDTH*.42,WIDTH*.29,WIDTH*.29])
    gap=100*(diag['probes']['seen']['recall_mixed']-diag['probes']['unseen']['recall_mixed'])
    add(f"미등록 성분 재현율은 본 성분보다 {gap:.4f} pp 낮았다. probe는 모두 합성 클래스 2이므로 위 수치는 Macro F1이나 오탐률이 아니다. 고정 성 4종·한국식 중간 이름 16종으로 제한했다. 학습 이름 중복을 제외해 본/미등록의 형태별 행 수도 다르다. 성분 자체가 다르고 약한 A2 라벨을 재사용하므로 차이를 순수한 기억 효과의 인과적 크기로 해석할 수 없다. 원본 fold 0 전체 지표와도 모집단이 다르다.",'small')

    page('2. 혼합 클래스 비용 조정')
    add('원본 train 3,883,091행과 기존 OOF 특징 캐시를 그대로 사용했다. 원본 balanced class weight=N/(3×N_class)를 명시적으로 계산하고, 클래스 2에만 1.25·1.5·2배를 곱했다. C=1, dual=False, tol=1e-4, max_iter=10000, seed=42로 고정했다. sample_weight는 이 세 후보에서 사용하지 않았다.')
    cost_modes=['reference','cost125','cost150','cost200']
    t(['모델','validation Macro F1','val 2→1','val 혼합 FP'],[
        [LABEL[m],f"{100*val[m]['macro_f1']:.6f}%",val[m]['confusion_matrix'][2][1],sum(val[m]['confusion_matrix'][c][2] for c in [0,1])]
        for m in cost_modes],[WIDTH*.33,WIDTH*.29,WIDTH*.18,WIDTH*.20])
    h('공통 test: 사전 지정 후보 전체 비교')
    t(['모델','Macro F1','전체 오답','2→1','혼합 FP'],[
        [LABEL[m],percent(common[m]['all']['macro_f1']),common[m]['error_count'],
         common[m]['all']['confusion_matrix'][2][1],sum(common[m]['all']['confusion_matrix'][c][2] for c in [0,1])]
        for m in cost_modes],[WIDTH*.30,WIDTH*.25,WIDTH*.17,WIDTH*.14,WIDTH*.14])
    t(['모델','혼합 precision','혼합 recall','혼합 F1'],[
        [LABEL[m],*[percent(common[m]['all']['classification_report']['mixed'][k]) for k in ['precision','recall','f1-score']]]
        for m in cost_modes],[WIDTH*.31,WIDTH*.23,WIDTH*.23,WIDTH*.23])
    cost_choice=read(OUT/'cost_selection.json')
    add(f"비용 단계의 validation 우승은 {LABEL[cost_choice['mode']]}이다. 선택은 표시 반올림 전의 값을 사용한다. 1.5배와 2배의 차이는 매우 작아 실질적 우열이나 통계적 유의성을 의미하지 않는다. 혼합 누락과 오탐을 함께 비교했다. 공통셋은 클래스별 10,000행이고 validation은 원래 비율이므로 우승이 같을 필요는 없다. 이번 선택 기준은 사전에 정한 validation Macro F1이다.")

    page('3. 새 조합 중단과 기존 조합 균등화')
    add(f"train의 기존 합성 given {rejected['given_types']:,}종과 기존 성 후보·같은 fold의 한국 이름 성분을 재조합했다. train 전체 이름과 같은 것은 생성 단계에서 제외했지만, 생성 완료 뒤 평가 자료와 다음 중복이 발견됐다. 평가 자료는 생성 재료나 이름별 필터로 사용하지 않았다.")
    t(['평가 자료','전체 이름 중복','A2 given 중복','겹친 행의 정답 0 / 1 / 2'],[
        [key,value['generated_name_overlap'],value['synthetic_given_overlap'],
         ' / '.join(str(overlap_labels[key][str(c)]) for c in range(3))] for key,value in overlap.items()],
         [WIDTH*.24,WIDTH*.20,WIDTH*.20,WIDTH*.36])
    add('전체 이름 중복과 A2 given 중복은 다른 검사다. A2 given 분리가 유지돼도 다른 출처의 전체 이름과 겹칠 수 있다. 선택 후 재계산한 겹친 행의 정답은 모두 2였다. 동일 평가 이름이 학습에 노출되는 경로가 생겨 생성안을 학습 전에 중단했다. 중복 행만 제외한 새 조합 학습 효과는 이번에 검증하지 않았다.','small')
    h('실제로 학습한 대안: 기존 조합의 분포 개선')
    add('합성 A2 행을 given → 관측 형태 → 성 후보 조합으로 나누고 각 단계에서 같은 가중치를 배분했다. 대문자 성 형태는 casefold 후 같은 형태로 합쳤다. 셀 안의 반복 행은 셀 가중치를 나눠 갖는다. 새 행과 새 이름은 추가하지 않았다.')
    t(['항목','결과'],[
        ['A2 행 / 조합 셀',f"{audit['A2_rows']:,} / {audit['cells']:,}"],
        ['given 종류',f"{audit['given_types']:,}"],
        ['A2 sample weight 범위',f"{audit['A2_min_weight']:.6f} ~ {audit['A2_max_weight']:.6f}"],
        ['총 가중치 유지','클래스 0/1/2 모두 원본 행 수와 동일; A2 전체 가중치도 동일'],
        ['변경하지 않은 행','non-A2는 sample_weight=1; 클래스 0·1과 실제 혼합 행의 상대 비중 유지'],
        ['수식','N_A2 / (N_given × N_styles_given × N_surnames_given_style × N_rows_cell)']],[WIDTH*.30,WIDTH*.70])
    aug_modes=['reference','diversity']+(['combined'] if 'combined' in modes else [])
    t(['모델','val Macro F1','공통 Macro F1','공통 오답','2→1'],[
        [LABEL[m],percent(val[m]['macro_f1']),percent(common[m]['all']['macro_f1']),
         common[m]['error_count'],common[m]['all']['confusion_matrix'][2][1]] for m in aug_modes],
        [WIDTH*.28,WIDTH*.23,WIDTH*.23,WIDTH*.14,WIDTH*.12])
    add('이전 sqrt 반복 가중치 실험은 클래스 0/1의 실제·합성 그룹 비중까지 바꿨다. 이번 대안은 A2 내부 분포만 바꾸므로 같은 실험은 아니지만, 기존 자료의 재가중치 실험이라는 공통 한계가 있다. 비용 단계에서 배율 1이 우승하면 결합 후보는 중복이어서 생략한다.','small')

    page('4. 조합 형태 분포 · 공통 혼합 오류')
    add('조합 균등화는 given 종류만 재가중하는 것이 아니라, 각 given 안의 관측된 형태와 성 조합에도 같은 질량을 준다. 따라서 기존 자주 나온 두 토큰 형태와 드문 중간 이름 형태의 상대 비중도 변한다. 아래 분포는 최종 선택 뒤 검증에서 재계산한 설명용 분석이며 모델 선택에 사용하지 않았다.')
    t(['A2 형태','원본 행','원본 비중','균등화 가중치 합','균등화 비중'],[
        [s,f"{v['original_rows']:,}",f"{100*v['original_share']:.2f}%",f"{v['balanced_weight_mass']:,.2f}",f"{100*v['balanced_share']:.2f}%"]
        for s,v in distribution['train_A2'].items()],[WIDTH*.34,WIDTH*.16,WIDTH*.14,WIDTH*.22,WIDTH*.14])
    add('given_SURNAME은 casefold 뒤 given_surname과 합쳤다. 원본에 존재한 형태만 균등화하므로 전체 형태 비중이 정확히 25%씩일 필요는 없다. 클래스 0/1, non-A2 혼합, A2 전체 가중치 총량은 보존했다.','small')
    style_models=['reference',cost_choice['mode'],'diversity']+(['combined'] if 'combined' in modes else [])
    style_models=list(dict.fromkeys(style_models))
    style_test=distribution['common_A2']
    h('공통 A2: 형태별 전체 오답')
    t(['형태','평가 행',*[LABEL[m] for m in style_models]],[
        [s,style_test['reference'][s]['rows'],*[style_test[m][s]['errors'] for m in style_models]] for s in distribution['train_A2']],
        [WIDTH*.34,WIDTH*.12]+[WIDTH*.54/len(style_models)]*len(style_models))
    h('공통 A2: 형태별 2→1')
    t(['형태',*[LABEL[m] for m in style_models]],[
        [s,*[style_test[m][s]['2->1'] for m in style_models]] for s in distribution['train_A2']],
        [WIDTH*.34]+[WIDTH*.66/len(style_models)]*len(style_models))
    add('이 표는 class_basis=A2인 공통 합성 혼합 행만 포함한다. 다른 출처의 클래스 2와 클래스 0/1의 혼합 오탐은 포함하지 않으므로 전체 성능 표와 합계가 다르다. 같은 given 성분의 여러 변형이 상관돼 있어 행 수만으로 통계적 유의성을 판단하지 않는다.','small')
    plain=distribution['train_A2']['given_surname']; reverse=distribution['train_A2']['korean_given_surname']
    a2_errors=sum(v['errors'] for v in style_test['reference'].values())
    add(f"기존 A2 오답 {a2_errors}건 중 {style_test['reference']['given_surname']['errors']}건은 given_surname이었다. 균등화는 이 형태의 학습 가중치 비중을 {100*plain['original_share']:.2f}% → {100*plain['balanced_share']:.2f}%로 낮추고, 공통 오답 0건인 korean_given_surname을 {100*reverse['original_share']:.2f}% → {100*reverse['balanced_share']:.2f}%로 높였다. 이 분포 변화도 함께 해석해야 한다. given·형태·성 가중치를 동시에 바꿔 각 요인의 인과적 효과를 분리한 실험은 아니다.",'small')

    page('5. 공통 오답 성분의 학습 역할')
    add(f"공통 A2 given {coverage['A2_given_types']}종 중 {coverage['any_word_seen_types']}종은 원본 train의 어느 위치에서든 Roman 토큰으로 등장했다. 기존 W 프로필의 기부자(2토큰 class2 첫 이름)로 등장한 것은 {coverage['W_profile_donor_seen_types']}종, train A2 aug_given으로 등장한 것은 {coverage['A2_given_seen_types']}종이다. 이는 최종 선택 뒤 수행한 설명용 감사다.")
    t(['성분','train 토큰 행: 0 / 1 / 2','W 프로필 기부 행','기존 2→1','선택 2→1'],[
        [g,' / '.join(str(n) for n in coverage_data['given'][g]['word_rows_by_class']),
         coverage_data['given'][g]['W_profile_donor_rows'],coverage_data['given'][g]['baseline_2_to_1'],selected_misses[g]]
        for g in hard],[WIDTH*.17,WIDTH*.36,WIDTH*.17,WIDTH*.15,WIDTH*.15])
    add('기존 2→1이 가장 많았던 네 성분을 표시했다. 이 성분들은 class0에서 단어로 등장했지만, 혼합 클래스의 이름 성분으로는 등장하지 않았다. 단어 표기를 본 것과 혼합 이름에서의 역할 감독을 받은 것을 구분해야 한다. 엄격한 미등록 probe 점수를 공통 오답의 단순한 단어 미학습 증거로 사용할 수 없다.','small')
    h('전체 교정·회귀와 출처별 오답')
    t(['모델','교정','회귀','2→0','비합성 오답','중국권 출처 오답'],[
        [LABEL[m],verified['models'][m]['corrected'],verified['models'][m]['regressed'],
         verified['models'][m]['2->0'],verified['models'][m]['real_errors'],verified['models'][m]['region_errors']]
        for m in modes if m!='reference'],[WIDTH*.30,WIDTH*.10,WIDTH*.10,WIDTH*.10,WIDTH*.19,WIDTH*.21])
    add('교정은 기존 오답→새 정답, 회귀는 기존 정답→새 오답이다. 비합성 공통 행은 6,216개이며, 이 중 정답 혼합은 11개뿐이다. 중국권 출처(CN/HK/TW/MO) 756행은 언어학적으로 검증한 중국식 표기 정답 집합이 아니다.','small')
    page('6. 선택 모델 혼동행렬 · 사례 · 파일')
    h(f'선택 모델 혼동행렬: {LABEL[selected]}')
    t(['정답 / 예측','0 비한국','1 한국','2 혼합'],[
        [f'실제 {c}',*wcm[c]] for c in range(3)])
    example_mode=selected if selected!='reference' else read(OUT/'cost_selection.json')['mode']
    if example_mode=='reference':example_mode='cost125'
    changes=read(OUT/example_mode/'common_changes_vs_reference.json')
    h(f'실제 변경 사례: {LABEL[example_mode]}')
    examples=[]
    for key,label in [('corrected','교정'),('regressed','회귀')]:
        for r in changes[key][:3]:
            examples.append([label,r['text'],r['pattern_class'],f"{r['reference_prediction']} → {r['predicted_class']}"])
    if examples:t(['유형','이름','정답','기존 → 후보'],examples,[WIDTH*.13,WIDTH*.48,WIDTH*.13,WIDTH*.26])
    add('각 유형에서 공통 test 원래 순서의 최대 3개를 표시했다. 대표성 표본이 아니며, 이 이름을 학습에 추가하지 않았다. 교정·회귀 전체 배열과 후보별 오답만 JSON을 함께 저장했다.','small')
    h('저장한 결과')
    add('outputs/svm_cost_diversity_20261206/{후보}/\ncommon_metrics.json: 전체·실제·합성·stratum별 지표\ncommon_predictions.jsonl: 원본 필드 + 예측·SVM margin\ncommon_errors.json: 오답만 JSON 배열\ncommon_changes_vs_reference.json: corrected / regressed 전체 배열','small')
    add('diagnostic/probe_errors.json과 held_errors.json은 train 내부 진단의 오답으로, 공통 test 오답과 구분해 저장했다. 새 조합 후보 원안은 rejected_augmentation.jsonl이며 학습에 사용한 오답 파일이 아니다.','small')

    page('7. 검증 · 해석 범위 · 재현')
    t(['검사','확인 결과'],[
        ['원본·기준 보존','train/validation/internal/common 해시, 기존 모델·vectorizer 해시 일치'],
        ['진단 분할','원본 train 전체에서 fold별 재직렬화 해시 재계산; 내부 train/held 파일과 일치'],
        ['진단 특징','내부 train DF·TF·어휘·IDF·성 후보·full/OOF 분포를 독립 재계산'],
        ['진단 OOF·probe',f"진단 캐시 {verified['diagnostic']['cache_checks']}행·기존 캐시 {verified['combination_balancing']['original_OOF_cache_checks']}행 직접 대조; 스케일·probe 분리 확인"],
        ['조합 가중치','모든 원본 train 행의 셀·가중치·라벨 일치; 클래스별 총 가중치 검산'],
        ['선택','저장 모델로 validation 재예측; 선택 파일이 새 공통 예측보다 먼저 저장'],
        ['공통 결과','30,000행 원본 필드·순서·혼동행렬·오답·교정·회귀·저장 모델 예측 검산'],
        ['수렴','별도 진단 및 모든 새 최종 모델에서 수렴 경고 없음']],[WIDTH*.24,WIDTH*.76])
    h('결론과 한계')
    delta=100*(winner['all']['macro_f1']-ref['all']['macro_f1'])
    add(f"validation 선택은 {LABEL[selected]}이며 공통 Macro F1 변화는 {delta:+.4f} pp이다. 주요 네 성분의 2→1은 {old_hard} → {new_hard}건이다. 혼합 누락·오탐·전체 오류·실제 출처 오류를 함께 해석해야 한다. 비용 조정은 경계를 바꾸는 실험이며, 기존 조합 균등화는 새로운 이름 성분이나 혼합 역할 감독을 추가하지 않는다.")
    add('본/미등록 성분의 합성 probe는 제한된 형식과 약한 A2 라벨을 사용한다. 한국식 성분은 서로 다른 사람 그룹 사이에 재등장할 수 있어 원본 fold 0 평가가 완전한 모든 성분 미등록 평가는 아니다. 공통셋은 반복 분석했고 이번 프로토콜 변경도 중복 감사 뒤 이루어졌다. 새 독립 평가에서의 성능이나 유일한 병목의 원인을 확정할 수 없다.','small')
    h('실행과 재현 파일')
    add('others/svm_cost_diversity/README.md에 원안·v2 조합 변경·v3 미등록 진단 엄격화를 기록했다. experiment.py → verify_results.py → build_report.py 순서.\nprotocol_v1_rejected.json / protocol_v2_before_token_purge.json / protocol.json 및 amendment 파일: 변경 이력\nselection_frozen.json / comparison.json / verification.json: 선택·결과·검증','small')
    add(f"환경: Python {env['python']}, scikit-learn {env['sklearn']}, NumPy {env['numpy']}, SciPy {env['scipy']}. 학습·평가 실행 {d['total_seconds']/60:.1f}분(이 중 진단 {diag['total_seconds']/60:.1f}분), 검증·보고서 작성 시간 별도. 모델별 메모리 비용 비교는 생략했다. 지연 중 시스템 여유만 일회 점검했다.",'small')
    add('공통 test SHA-256: '+ref['sha256'],'small')
    SimpleDocTemplate(str(PDF),pagesize=A4,leftMargin=44,rightMargin=44,topMargin=44,bottomMargin=49).build(story,onFirstPage=footer,onLaterPages=footer)
    print(PDF)


if __name__=='__main__':main()
