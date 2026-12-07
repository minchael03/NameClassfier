"""Render the position-only comparison in the existing Korean SVM report layout."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'others/svm'))
from build_report import p,table,Kpis,WIDTH
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate,PageBreak

OUT=ROOT/'outputs/svm_kc_position_20261207'
PDF=ROOT/'others/svm_kc_position/svm_position_exact_report.pdf'
MODES=['reference','exact_position']
LABEL={'reference':'기존 비용 2배','no_kc':'K-C 제거','exact_position':'위치 충돌 제거','both':'둘 다 적용'}
SHORT={'reference':'기존 SVM','no_kc':'K-C 제거','exact_position':'충돌 제거','both':'동시 적용'}


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def pct(x):return f'{100*x:.4f}%'
def errors(v):return v['n']-sum(v['confusion_matrix'][i][i] for i in range(3))
def footer(canvas,doc):
    canvas.setStrokeColor(colors.HexColor('#cbd5e1'));canvas.line(44,37,A4[0]-44,37)
    canvas.setFont('Korean',7);canvas.setFillColor(colors.HexColor('#64748b'))
    canvas.drawString(44,24,'svm_position_exact | 위치 해시 충돌 제거 비교')
    canvas.drawRightString(A4[0]-44,24,str(doc.page))


def main():
    d=read(OUT/'comparison.json');v=read(OUT/'verification.json');assert v['status']=='PASS'
    audit=read(OUT/'position_vocabulary_audit.json');analysis=read(OUT/'error_analysis.json')
    env=read(OUT/'environment.json');val=d['selection']['validation'];metrics=d['common']
    selected=d['selection']['selected_variant'];chosen=metrics[selected]
    cm={m:metrics[m]['all']['confusion_matrix'] for m in MODES}
    changes={m:read(OUT/m/'common_changes_vs_reference.json') for m in MODES[1:]}
    story=[]
    def add(text,s='body'):story.append(p(text,s))
    def h(text):add(text,'h')
    def page(text):story.append(PageBreak());h(text)
    def t(headers,rows,widths=None):story.append(table(headers,rows,widths))

    add('위치 특징의 해시 충돌 제거\nLinear SVM 비교 보고서','title')
    add('names-v004-kr3 수정본 · 2026-12-07 · 기존 비용 2배 SVM 기준 고정 ablation','small')
    add('반복 2→1 오답 분석에서 확인한 위치 해시 충돌을 검증했다. 위치 특징을 train 전용 고유 열 표현으로 교체한 SVM만 원본 train으로 처음부터 재학습했다. K-C 두 열과 나머지 수치 점수는 모두 유지한다.')
    add('0=비한국 패턴, 1=한국 패턴, 2=서양식 이름과 한국 성의 혼합 패턴. 입력은 이름 문자열이며 개인의 국적·민족을 판정하지 않는다.','small')
    story.append(Kpis([('validation 선택',SHORT[selected]),('선택 모델 공통 F1',f"{100*chosen['all']['macro_f1']:.2f}%"),
                       ('선택 모델 오답',str(chosen['error_count'])),('선택 모델 2→1',str(cm[selected][2][1]))]))
    h('공통 test 30,000행: 전체 결과')
    t(['모델','Macro F1','정확도','오답','2→1'],[
        [LABEL[m],pct(metrics[m]['all']['macro_f1']),pct(metrics[m]['all']['accuracy']),metrics[m]['error_count'],cm[m][2][1]] for m in MODES],
        [WIDTH*.28,WIDTH*.22,WIDTH*.22,WIDTH*.14,WIDTH*.14])
    add(f"validation Macro F1 선택은 '{LABEL[selected]}'이다. 모든 후보의 validation 결과를 확인하고 선택을 저장한 뒤 새 공통 test 예측을 시작했다. 공통 결과로 모델을 재선택하지 않았다.")
    add('위치 충돌 제거 후보는 validation 선택 여부와 관계없이 고정 비교 대상으로 평가했다. 공통셋은 반복 분석을 통해 가설 수립에 사용됐으므로 새로운 블라인드 검증이 아니다.','small')

    page('1. 변경 범위 · 자료 · 학습 조건')
    t(['모델','K-C 두 열','위치 표현','특징 차원'],[
        [LABEL[m],'제거' if m in ['no_kc','both'] else '유지',
         '고유 열' if m in ['exact_position','both'] else '해시 32,768칸',f"{val[m]['features']:,}"] for m in MODES],
        [WIDTH*.25,WIDTH*.16,WIDTH*.35,WIDTH*.24])
    add(f"위치 고유 열 {audit['position_features']:,}개는 train에서 관측한 첫·마지막 토큰의 2~4글자 접두·접미사와 token_count/initial_fraction 키다. DictVectorizer를 쓰며 빈도 가지치기는 없다. 추론의 미관측 키는 무시한다. train 관측 키의 열 번호는 모두 달라 해시 충돌이 없다.")
    add('위치 블록은 내부 L2 정규화 후 기존 위치 블록의 norm을 곱한다. 다른 TF-IDF·이름 역할·후보 표시·수치 특징은 기존 캐시 값 그대로 보존한다. first_body_K_minus_C, last_body_K_minus_C와 W_max/W_mean/K_max/C_max 여섯 수치 열을 모두 유지한다.','small')
    t(['고정 항목','내용'],[
        ['학습 자료','원본 train 3,883,091행; class 0/1/2 = 2,210,152 / 1,543,719 / 129,220'],
        ['validation / 공통 test','484,344행 / 30,000행(각 클래스 10,000행)'],
        ['분류기','LinearSVC C=1, dual=False, tol=1e-4, max_iter=10000, random_state=42'],
        ['비용','기존 balanced class weight에서 class2만 2배; sample_weight 없음'],
        ['재사용','train 어휘·IDF·성 후보·OOF 그룹/fold·OOF 수치 프로필·full-train 추론 프로필·스케일'],
        ['추가 학습 자료','없음: PCSS·외부 사전·추가 합성·test 오답 편입 없음']],[WIDTH*.25,WIDTH*.75])
    add('기준은 기존 validation 선택 모델 cost200이다. 이전 first-K-C gate 후보는 선택되지 않았으므로 이번 기준에 누적하지 않았다. 새 위치 어휘는 문자열만 사용하며 label 통계를 학습하지 않는다.','small')
    add('사용자 요청으로 진행 범위를 위치 충돌 제거 단독으로 축소했다. 요청 변경 전에 학습이 끝난 K-C 제거 결과는 보존만 하고 이번 선택·공통 평가·보고서 비교에서는 제외했다. 동시 적용 모델은 학습하지 않았다.','small')

    page('2. validation 선택 · 클래스별 공통 성능')
    t(['모델','val Macro F1','val 오답','val 2→1','새 fit(분)'],[
        [LABEL[m],pct(val[m]['macro_f1']),errors(val[m]),val[m]['confusion_matrix'][2][1],
         '-' if m=='reference' else f"{val[m]['fit_seconds']/60:.2f}"] for m in MODES],
        [WIDTH*.25,WIDTH*.25,WIDTH*.16,WIDTH*.16,WIDTH*.18])
    add('선택 기준은 반올림 전 validation Macro F1이며 정확히 동률이면 기존 모델을 유지한다. test로 설정·가중치·후보를 조정하지 않았다. 기존 fit은 다른 실행 환경이므로 시간 비교에서 제외했다.','small')
    h('공통셋 혼합 클래스와 부분집합')
    t(['모델','혼합 precision','혼합 recall','혼합 F1','혼합 오탐'],[
        [LABEL[m],*[pct(metrics[m]['all']['classification_report']['mixed'][key]) for key in ['precision','recall','f1-score']],
         cm[m][0][2]+cm[m][1][2]] for m in MODES],
        [WIDTH*.25,WIDTH*.2,WIDTH*.2,WIDTH*.2,WIDTH*.15])
    t(['모델','비합성 오답 / 6,216','CN/HK/TW/MO 출처 오답 / 756'],[
        [LABEL[m],analysis[m]['real_errors'],analysis[m]['CN_HK_TW_MO_errors']] for m in MODES],
        [WIDTH*.25,WIDTH*.3,WIDTH*.45])
    add('비합성 혼합 정답은 11행뿐이다. 국가 출처 코호트는 검증된 중국식 표기 gold가 아니다. 다수 합성 변형은 같은 given을 공유하므로 오답 감소 행 수를 독립 표본의 통계적 유의성으로 해석하지 않는다.','small')

    page('3. 혼동 방향 · 반복 이름 · 교정과 회귀')
    t(['혼동 방향',*[LABEL[m] for m in MODES]],[
        [direction,*[analysis[m]['directions'][direction] for m in MODES]]
        for direction in ['2->1','2->0','0->1','1->0','0->2','1->2']])
    h('네 반복 이름의 2→1 오답')
    t(['이름',*[LABEL[m] for m in MODES]],[
        [g,*[analysis[m]['four_given_predictions'][g]['1'] for m in MODES]] for g in ['autumn','pilar','keri','reina']]+[
        ['합계',*[analysis[m]['four_given_2to1'] for m in MODES]]])
    h('기존 모델 대비 행 단위 변화')
    t(['후보','오답→정답','정답→오답','양쪽 오답의 예측 변경'],[
        [LABEL[m],*[analysis[m]['changes'][key] for key in ['corrected','regressed','both_wrong_changed']]] for m in MODES[1:]],
        [WIDTH*.25,WIDTH*.2,WIDTH*.2,WIDTH*.35])
    add('교정·회귀는 전체 30,000행의 동일 행을 짝지어 센 값이다. 정답 2에서 0→1 또는 1→0으로 이동하면 양쪽 모두 오답이므로 교정·회귀와 별도로 기록했다.','small')

    page('4. 실제 교정·회귀 사례와 오답 파일')
    examples=[]
    for m in MODES[1:]:
        fixed=changes[m]['corrected']
        hard=[r for r in fixed if r.get('aug_given') in ['autumn','pilar','keri','reina'] and r['pattern_class']==2 and r['reference_prediction']==1]
        for tag,rows in [('교정',(hard or fixed)[:2]),('회귀',changes[m]['regressed'][:2])]:
            for r in rows:examples.append([LABEL[m],tag,r['text'],r['pattern_class'],f"{r['reference_prediction']} → {r['predicted_class']}"])
    if examples:t(['후보','유형','이름','정답','기존→후보'],examples,
                  [WIDTH*.22,WIDTH*.10,WIDTH*.39,WIDTH*.10,WIDTH*.19])
    else:add('교정·회귀 사례가 없다.')
    add('각 후보 교정은 네 이름의 기존 2→1 교정을 우선해 원래 test 순서 최대 2건, 해당 사례가 없으면 전체 교정의 첫 2건을 표시했다. 회귀도 원래 순서의 최대 2건이다. 대표성 표본이 아니며 이 이름을 학습에 편입하지 않았다.','small')
    h('원본 필드를 보존한 JSON')
    add('outputs/svm_kc_position_20261207/ 아래 reference, no_kc, exact_position, both별로 저장했다.\ncommon_errors.json: 오답만 JSON 배열, margin gap 내림차순\ncommon_predictions.jsonl: 공통 전체 행·예측·클래스별 점수\n후보/common_changes_vs_reference.json: corrected, regressed, both_wrong_changed 전체 배열\nerror_analysis.json: 혼동 방향·네 이름·부분집합·교정/회귀 집계','small')
    add('전체 공통 성능과 일부 반복 이름의 개선은 구분한다. 다른 클래스나 다른 이름의 신규 오답을 함께 확인해야 하며, 특정 테스트 이름을 직접 외우게 하는 규칙은 추가하지 않았다.','small')

    page('5. 검증 · 결론 · 재현')
    t(['검사','확인 결과'],[
        ['원본 보존','원본 train/validation/internal/common 및 기존 모델·캐시·fold·프로필·scale·특징 코드 해시 일치'],
        ['위치 어휘',f"train 관측 키 집합과 정확히 동일한 {v['position_vocabulary_size']:,}개 고유 열; 미관측 test 키로 변경되지 않음"],
        ['분리·OOF',f"train과 common/held 이름·그룹 중복 0; 기존 OOF 프로필 유지; 독립 직접 변환 {v['OOF_independent_direct_checks']}건"],
        ['전 train 캐시',f"{v['all_cache_rows_checked']:,}행의 새 캐시와 기준 비교; 원본 비위치 값 bitwise 동일; 위치 norm 확인"],
        ['위치 독립 재구성','기존 RoleVectorizer 위치 추출에 고유 사전을 대입해 모든 train 행 검산'],
        ['SVM·표현 동결','기준과 동일 하이퍼파라미터; 기존 표현 상태의 canonical 해시 일치'],
        ['validation·선택','두 저장 모델 각각 484,344행 재예측; 선택 검산 및 새 common 이전 저장 확인'],
        ['공통·오답','두 저장 모델 각각 30,000행 점수·예측·원본·오답·교정/회귀 전부 재검산']],[WIDTH*.25,WIDTH*.75])
    h('선택과 해석')
    add(f"validation 선택은 '{LABEL[selected]}'이다. 선택 모델의 공통 Macro F1은 {pct(chosen['all']['macro_f1'])}, 오답 {chosen['error_count']}건, 2→1 {cm[selected][2][1]}건이다. 기준 대비 공통 F1 변화는 {100*(chosen['all']['macro_f1']-metrics['reference']['all']['macro_f1']):+.4f} pp다.")
    add('이번 비교는 위치 표현만 바꾼 효과다. 전체 계수를 재학습하므로 이전 모델에서 한 항만 0으로 만든 사후 진단과는 다르다. 고유 위치 표현은 train 관측 키를 구분하지만 처음 보는 접두·접미사는 무시한다. K-C 제거 또는 두 변경 결합의 효과를 이번 결과로 주장하지 않는다.','small')
    add('test 라벨을 학습·표현 추정·모델 선택에 사용하지 않았다. 다만 공통셋 분석에서 출발한 가설이므로 연구 전체의 독립 검증으로 주장하지 않는다.','small')
    add('재현: others/svm_kc_position/README.md의 experiment.py → verify_results.py → build_report.py. protocol.json, provenance.json, position_vocabulary_audit.json, selection_frozen.json, comparison.json, verification.json을 보존했다.','small')
    add(f"Python {env['python']}, scikit-learn {env['sklearn']}, NumPy {env['numpy']}, SciPy {env['scipy']}. 학습·평가 실행 {d['total_seconds']/60:.1f}분(별도 검증·보고서 제외). 모델별 메모리 비용은 비교하지 않았다.",'small')
    SimpleDocTemplate(str(PDF),pagesize=A4,leftMargin=44,rightMargin=44,topMargin=44,bottomMargin=49).build(story,onFirstPage=footer,onLaterPages=footer)
    print(PDF)


if __name__=='__main__':main()
