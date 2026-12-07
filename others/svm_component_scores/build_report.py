"""Render the component-SVM ablation in the established Korean report layout."""
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'others/svm'))
from build_report import p, table, pct, Kpis, WIDTH
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, PageBreak

OUT = ROOT/'outputs/svm_component_scores_20261206'
PDF = ROOT/'others/svm_component_scores/svm_component_scores_report.pdf'
LABEL = {'reference': '기존 결합 SVM', 'component': '성분 판별 점수 추가'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def percent4(x):
    return f'{100*x:.4f}%'


def delta(a, b):
    x = round(100*(a-b), 4)
    return '0.0000 pp' if x == 0 else f'{x:+.4f} pp'


def footer(canvas, doc):
    canvas.setStrokeColor(colors.HexColor('#cbd5e1'))
    canvas.line(44, 37, A4[0]-44, 37)
    canvas.setFont('Korean', 7)
    canvas.setFillColor(colors.HexColor('#64748b'))
    canvas.drawString(44, 24, 'svm_component_scores | 이름 성분 판별 점수 추가')
    canvas.drawRightString(A4[0]-44, 24, str(doc.page))


def main():
    d = read(OUT/'comparison.json')
    verified = read(OUT/'verification.json')
    audit = read(OUT/'component_audit.json')
    fits = read(OUT/'auxiliary_fits.json')
    env = read(OUT/'environment.json')
    models = d['common']
    ref, candidate = models['reference'], models['component']
    selected = d['selection']['selected_variant']
    diag = verified['diagnostics']
    paired = verified['common']['vs_reference']['component']
    contrib = {m: read(OUT/m/'contributions.json') for m in models}
    changes = read(OUT/'component/common_changes_vs_reference.json')
    story = []

    def add(text, style='body'):
        story.append(p(text, style))

    def h(text):
        add(text, 'h')

    def page(text):
        story.append(PageBreak())
        h(text)

    def contribution_mean(mode, keys):
        return mean(sum(r['contributions'].get(k, 0) for k in keys) for r in contrib[mode])

    def given_margin(given):
        return mean(value for r in contrib['component'] if r.get('aug_given') == given
                    for token, value in zip(r['component_tokens'], r['component_W_margins']) if token == given)

    add('이름 성분 전용 Linear SVM 점수\n추가 특징 실험 보고서', 'title')
    add('names-v004-kr3 수정본 · 2026-12-06 · 새 외부 서양식 이름 사전 추가 없음', 'small')
    add('남은 혼합→한국(2→1) 혼동을 줄이기 위해, 이름 성분 자체를 한국식(K) 대 혼합 이름의 서양식 성분(W)으로 판별하는 작은 Linear SVM을 추가했다. 성분 점수 최대·평균 2개를 기존 역할·표기 분포 벡터에 붙이고 최종 3진 Linear SVM을 새로 학습했다.')
    add('0=비한국 이름 패턴, 1=한국 이름 패턴, 2=서양식 이름 성분 + 한국 성의 혼합 패턴. 추론 입력은 이름 문자열뿐이다. 원본 데이터·라벨·분할은 수정하지 않았다.', 'small')
    story.append(Kpis([('추가 모델 공통 Macro F1', pct(candidate['all']['macro_f1'])),
                       ('공통 전체 오답', str(candidate['error_count'])),
                       ('공통 2→1', str(diag['component']['directions'].get('2->1', 0))),
                       ('비합성 오답', str(diag['component']['real_errors']))]))
    h('실험 범위와 선택')
    add('기준은 직전 배율·반복 가중치 실험에서 교체할 근거를 얻지 못했던 기존 결합 SVM(배율 0.25)이다. 기준은 저장 모델을 재사용하고 새 최종 SVM 후보는 한 개만 학습했다. 새 점수의 배율은 0.25로 고정하고 주 SVM의 sample_weight는 적용하지 않았다.')
    story.append(table(['단계', '사용 자료 및 처리'], [
        ['성분 학습', 'train 내부 3-fold 그룹 교차 적합 3개 + full-train 성분 모델 1개'],
        ['최종 학습', 'train 3,883,091행, 기존 332,778차원 + 새 2개 열'],
        ['선택', f"validation 484,344행 Macro F1: {LABEL[selected]} 선택"],
        ['성능 비교', '선택 저장 뒤 공통 test 30,000행에서 기준/새 후보 모두 비교']], [105, WIDTH-105]))
    add('각 성분 모델의 어휘·IDF·판별 가중치는 해당 학습 부분집합 안에서만 추정했다. 최종 학습용 새 점수는 자기 원본·알려진 합성 서양식 성분 그룹의 fold를 제외한 모델로 만들었다. 공통셋은 이미 분석한 고정 벤치마크이므로 새 블라인드 최종 평가가 아니다.', 'small')

    page('공통 테스트셋 성능과 오답 변화')
    story.append(table(['모델', 'Macro F1', '혼합 P', '혼합 R', '혼합 F1', '오답'], [
        [LABEL[m], percent4(r['all']['macro_f1']), pct(r['all']['classification_report']['mixed']['precision']),
         pct(r['all']['classification_report']['mixed']['recall']), pct(r['all']['classification_report']['mixed']['f1-score']), r['error_count']]
        for m, r in models.items()], [140, 90, 65, 65, 70, WIDTH-430]))
    add('공통 test는 클래스별 10,000행이다. 아래 비합성은 is_synthetic=False 6,216행, 중국권 출처는 CN/HK/TW/MO 756행이며 검증된 중국식 표기 정답을 의미하지 않는다.', 'small')
    story.append(table(['모델', '2→1', '2→0', '0/1→2', '비합성 오답', '중국권 오답'], [
        [LABEL[m], s['directions'].get('2->1', 0), s['directions'].get('2->0', 0),
         s['directions'].get('0->2', 0)+s['directions'].get('1->2', 0), s['real_errors'], s['region_errors']]
        for m, s in diag.items()], [140, 60, 60, 75, 90, WIDTH-425]))
    h('기존 결합 모델 대비 짝지은 비교')
    story.append(table(['기존 오류 교정', '기존 정답 회귀', '양쪽 오답', '전체 오답 증감'], [
        [paired['corrected'], paired['regressed'], paired['both_wrong'], f"{candidate['error_count']-ref['error_count']:+d}"]],
        [130, 130, 115, WIDTH-375]))
    h('추가 모델의 혼동행렬')
    story.append(table(['실제 / 예측', '0 비한국', '1 한국', '2 혼합'], [
        [str(i), *row] for i, row in enumerate(candidate['all']['confusion_matrix'])], [140, 120, 120, WIDTH-380]))
    h('validation 선택 기록')
    story.append(table(['모델', 'Macro F1', '혼합 F1', '2→1', '혼합 FP'], [
        [LABEL[m], percent4(r['macro_f1']), percent4(r['classification_report']['mixed']['f1-score']),
         r['confusion_matrix'][2][1], r['confusion_matrix'][0][2]+r['confusion_matrix'][1][2]]
        for m, r in d['selection']['validation'].items()], [145, 100, 100, 75, WIDTH-420]))
    add('validation Macro F1이 완전히 동률이면 기준을 유지한다. 새 후보는 사전에 정한 ablation이므로 validation 선택과 무관하게 공통 test에서 비교했으며, test 점수로 설정·모델 선택을 다시 바꾸지 않았다. 원시 SVM margin은 확률이 아니다.', 'small')

    page('기준 2→1 오답의 점수 분해와 이름 성분별 변화')
    add('동일한 기준 2→1 오답 92행에서 gap=score(1)-score(2)를 분해했다. 양수 기여는 한국 쪽, 음수 기여는 혼합 쪽으로 두 점수의 차이를 움직인다. 행별 기여 합과 절편이 실제 gap과 일치함을 확인했다.')
    blocks = [('전체 이름 TF-IDF', ['global_char']), ('위치 특징', ['position']),
              ('첫 성 후보의 이름 TF-IDF', ['first_body']), ('마지막 성 후보의 이름 TF-IDF', ['last_body']),
              ('성 후보 flag', ['surname_flags']), ('K/C 대비 2개', ['first_body_K_minus_C', 'last_body_K_minus_C']),
              ('W 우세 최대', ['last_body_W_max']), ('W 우세 평균', ['last_body_W_mean']),
              ('K 우세 최대', ['last_body_K_max']), ('C 우세 최대', ['last_body_C_max']),
              ('새 성분 margin 최대', ['component_W_margin_max']), ('새 성분 margin 평균', ['component_W_margin_mean']),
              ('절편', ['intercept'])]
    story.append(table(['블록', '기존 평균 기여', '추가 모델 평균 기여'], [
        [name, '-' if keys[0].startswith('component_') else f"{contribution_mean('reference', keys):+.4f}",
         f"{contribution_mean('component', keys):+.4f}"] for name, keys in blocks], [240, 130, WIDTH-370]))
    old_style = ['first_body_K_minus_C', 'last_body_K_minus_C', 'last_body_W_max', 'last_body_W_mean', 'last_body_K_max', 'last_body_C_max']
    add(f"기준 평균 gap은 {mean(r['gap_1_minus_2'] for r in contrib['reference']):+.4f}이고 기존 표기 분포 6개의 순기여는 {contribution_mean('reference', old_style):+.4f}다. 여러 블록의 상쇄가 커서 TF-IDF 한 블록의 부족만으로 원인을 단정하지 않는다.", 'small')
    story.append(table(['2→1 성분', '기준', '추가 모델', '그 성분의 W margin'], [
        [g, diag['reference']['given_2_to_1'].get(g, 0), diag['component']['given_2_to_1'].get(g, 0), f'{given_margin(g):+.4f}']
        for g in ['autumn', 'pilar', 'keri', 'reina']], [150, 85, 100, WIDTH-335]))
    add('W margin은 기준 오답에 포함된 해당 토큰 자체의 full-train 성분 모델 점수다. 음수는 K 쪽, 양수는 W 쪽이며 0이 판별 경계다. Autumn에는 K 쪽, 나머지 주요 성분에는 경계 근처 점수를 주어 이 성분들에 강한 W 증거를 더하지 못했다. 성분 OOF의 평균 지표가 이 네 성분의 정확한 구분을 보장하지는 않는다.', 'small')
    add('같은 기준 오답 92행을 비교했다. 특징 간 상관과 동일값이 있어 기여도는 인과적 중요도가 아니다. 추가 모델을 학습하면서 기존 블록의 계수도 함께 바뀌었다. gap이 음수라도 클래스 0이 이길 수 있으므로 최종 정답은 3진 예측으로 판단한다.', 'small')

    page('성분 모델의 학습 자료·새 특징·OOF 진단')
    story.append(table(['성분 정답', 'train 행 조건', '학습 성분'], [
        ['K=0', '원래 클래스 1, 양 끝 중 정확히 한쪽만 기존 성 후보', '그 성 후보를 제외한 Roman 비이니셜 이름 토큰'],
        ['W=1', '원래 클래스 2, 정확히 두 토큰, 마지막만 기존 성 후보', '첫 토큰']], [55, 235, WIDTH-290]))
    add(f"성분 공급 행은 K {audit['donor_rows_0']:,}행, W {audit['donor_rows_1']:,}행이다. full-train 학습에서 토큰 중복과 K/W 상충 {fits['full']['ambiguous_removed']}종을 제외한 뒤 K {fits['full']['types_K_W'][0]:,}종, W {fits['full']['types_K_W'][1]:,}종을 사용했다. 이는 약한 성분 정답이며 원본 3진 학습 행을 삭제하거나 재라벨한 것이 아니다.")
    add('성분 TF-IDF: char_wb 1-4gram, min_df=2, max_features=100000, sublinear TF, L2. 실제 full-train 어휘 차원은 '+f"{fits['full']['features']:,}"+'이다. 성분/최종 LinearSVC 모두 C=1, balanced, dual=False, tol=1e-4, max_iter=10000, seed=42로 고정했다.', 'small')
    h('추가한 두 특징')
    add('마지막 토큰이 기존 한국 성 후보인 이름에서 그 앞의 비이니셜 Roman 토큰들을 각각 성분 SVM에 입력한다. W 쪽 signed margin의 최대·평균을 구한다. 조건에 맞는 성분이 없으면 두 값은 0이다. 양수는 W 쪽 판별 점수일 뿐 언어·문화권 확률이 아니다.')
    add('OOF train 표준편차(최소 .05)로 나누고, 중심화 없이 [-5,5] clip 후 .25 배율로 연결했다. 기존 벡터는 그대로 두고 전체 재정규화는 하지 않았다. 새 특징은 직접 성분 감독과 토큰 단위 최대·평균 집계가 핵심이며, 최종 클래스를 규칙으로 강제하지 않는다.', 'small')
    h('성분 OOF: 선택에 사용하지 않은 진단 지표')
    story.append(table(['제외 fold', '학습 K / W 종', 'OOF Macro F1', 'W 재현율', '어휘 차원'], [
        [name, ' / '.join(f'{n:,}' for n in fits[name]['types_K_W']), pct(fits[name]['held_macro_f1']),
         pct(fits[name]['held_confusion_K_W'][1][1]/sum(fits[name]['held_confusion_K_W'][1])),
         f"{fits[name]['features']:,}"] for name in ['0', '1', '2']], [65, 145, 110, 90, WIDTH-410]))
    add('OOF의 같은 K 토큰은 다른 인물 그룹에서 학습됐을 수 있다. 제외 fold의 K 성분 중 학습에서 본 수는 '+', '.join(str(fits[str(i)]['held_seen_in_training_K_W'][0]) for i in range(3))+'종이다. W 정답 토큰의 학습 내 등장 수는 '+', '.join(str(fits[str(i)]['held_seen_in_training_K_W'][1]) for i in range(3))+'종이며 다른 K 라벨로 등장한 경우도 포함한다. raw W 성분의 fold 간 중복은 0이다. 따라서 완전한 미등록 단어 성능으로 해석하지 않는다.', 'small')

    page('누수 방지 검증과 실제 교정·회귀')
    story.append(table(['검사', '확인 결과'], [
        ['원본·기준 유지', 'train/validation/internal test/common 해시, 기준 모델·변환기 해시 일치'],
        ['전체 학습 행', f"{verified['all_train_rows_fold_label_and_finite_raw_checked']:,}행의 원본 그룹 fold·라벨·유한 원시 점수 검사"],
        ['교차 적합', '자기 fold를 제외한 성분 토큰만 사용, 각 fit의 상충 토큰·어휘·IDF 재계산 일치'],
        ['OOF 캐시', f"{verified['OOF_CSR_and_prefix_sample_rows']}개 학습 행의 직접 OOF 변환·CSR·기존 벡터 prefix 일치"],
        ['스케일', 'OOF train 점수로만 계산한 표준편차 재계산 일치'],
        ['수렴·저장', '성분 모델 4개와 최종 SVM 수렴 경고 없음, 저장 모델 해시 일치'],
        ['선택·평가', 'validation 선택 저장이 새 common 예측보다 앞섬'],
        ['공통 결과', '30,000행 원본 필드·행 정렬·혼동행렬·오답 및 교정/회귀 수 재계산 일치'],
        ['기여도', '동일 92행의 블록 기여 합이 실제 점수 차이와 일치, 재계산 통과']], [105, WIDTH-105]))
    h('실제 변경 사례')
    entries = [[name, r['text'], r['pattern_class'], f"{r['reference_predicted_class']} → {r['predicted_class']}",
                '예' if r['is_synthetic'] else '아니오']
               for kind, name in [('corrected', '교정'), ('regressed', '회귀')] for r in changes[kind][:2]]
    story.append(table(['유형', '이름', '정답', '기준 → 추가', '합성'], entries or [['변경 없음', '-', '-', '-', '-']],
                       [55, 260, 45, 95, WIDTH-455]))
    add('각 유형의 공통 test 순서상 최대 2건이다. 대표성 표본이 아니다. common_errors.json은 오답만 JSON 배열로, common_changes_vs_reference.json은 교정·회귀 전체로 저장했다. 원본 필드·행 번호·세 margin·margin gap을 포함한다.', 'small')
    h('직접 학습 누수와 연구 전체의 독립성')
    add('validation/test에서 성분 어휘·IDF·가중치·스케일을 학습하지 않았다. 기존 test 오답은 가설과 점수 분해의 진단 자료이며, 이번 새 모델 선택은 validation으로만 고정했다. 다만 공통셋을 이전부터 반복 분석했으므로 연구 전체의 블라인드 독립성이 회복된 것은 아니다.')

    page('결론·해석 제한·재현 파일')
    add(f"validation 선택은 {LABEL[selected]}다. 추가 모델의 공통 Macro F1은 {percent4(candidate['all']['macro_f1'])}로 기준 대비 {delta(candidate['all']['macro_f1'], ref['all']['macro_f1'])}다. 전체 오답은 {ref['error_count']}→{candidate['error_count']}건, 2→1은 {diag['reference']['directions'].get('2->1', 0)}→{diag['component']['directions'].get('2->1', 0)}건이다.")
    add(f"기준 오류 {paired['corrected']}건을 교정하고 기준 정답 {paired['regressed']}건에서 회귀했다. 비합성 오답은 {diag['reference']['real_errors']}→{diag['component']['real_errors']}건, 중국권 출처 오답은 {diag['reference']['region_errors']}→{diag['component']['region_errors']}건이다. 혼합 누락과 다른 클래스의 오탐·회귀를 함께 해석한다.")
    if candidate['all']['macro_f1'] > ref['all']['macro_f1']:
        add('이번 고정 벤치마크에서는 직접 성분 감독 점수를 추가한 모델이 개선됐다. 같은 문자 n-gram을 쓰더라도 감독 단위·어휘/IDF·최대 집계가 달라져 최종 분류에 새로운 요약 신호를 제공할 수 있다. 다만 어떤 한 요인이 개선을 만들었는지 이 비교만으로 분리할 수는 없다.')
    else:
        add('이번 고정 벤치마크에서는 성분 판별 점수 추가로 전체 성능 향상을 확인하지 못했다. 새로운 점수라는 이유만으로 기존 역할·표기 신호보다 유용하다고 볼 수 없다. 단일 고정 후보의 결과이며 다른 모든 성분 학습 방식을 배제하는 결론은 아니다.')
    if selected == 'reference':
        add('validation에서 새 후보가 기준을 넘지 못해 선택 기록은 기존 모델로 유지했다. 새 후보도 사전에 정한 비교 대상으로 평가했으며 test 결과로 선택을 바꾸지 않았다.')
    h('해석 제한')
    add('성분 정답은 기존 3진 라벨과 성 후보 위치에서 유도한 약한 감독이다. 정확히 한쪽 성 후보인 K 이름과 두 토큰 W 이름으로 제한해도 의미가 중첩된 이름, 문화권이 겹친 표기, 원본 라벨 정책의 오류 가능성은 남는다. K/W 상충 제거는 각 학습 부분집합 안에서만 수행했다.')
    add('K/W 이진 모델은 중국식 성분을 별도 클래스로 학습하지 않았다. 따라서 W 점수를 “한국식이 아니면 서양식”으로 해석하면 안 된다. 최종 모델은 기존 K/C 대비 특징을 함께 사용하지만 중국권 출처 오탐을 별도로 확인해야 한다.')
    add('K 성분의 같은 표기가 다른 원본 그룹에 등장할 수 있어 K OOF는 완전한 미등록 어휘 평가가 아니다. 공통셋에는 합성 조합이 많고 실제 혼합 정답은 11건뿐이다. 여러 조합이 같은 이름 성분을 공유하므로 미세한 차이에 통계적 유의성을 주장하지 않는다. 성분을 분리한 새 독립 평가가 필요하다.', 'small')
    h('재현 파일')
    add('others/svm_component_scores/README.md에 설정과 실행 순서를 기록했다. experiment.py → verify_results.py → build_report.py 순서다. outputs/svm_component_scores_20261206/에 모델·실제 성분 학습 토큰·OOF 점수·지표·예측·오답 JSON·기여도·검증을 저장했다.', 'small')
    add(f"Python {env['python']}, scikit-learn {env['sklearn']}, NumPy {env['numpy']}, SciPy {env['scipy']}. 실험 실행 {d['total_seconds']/60:.1f}분. 원본 데이터는 보존했고 새 외부 서양식 이름 사전은 추가하지 않았다. 메모리 비용은 측정하지 않았다.", 'small')
    add('공통 test SHA-256: '+d['protocol']['dataset_manifest']['benchmarks'][0]['sha256'], 'small')
    SimpleDocTemplate(str(PDF), pagesize=A4, leftMargin=44, rightMargin=44, topMargin=44, bottomMargin=49,
                      title='이름 성분 전용 Linear SVM 점수 추가 실험', author='SVM experiment').build(
                          story, onFirstPage=footer, onLaterPages=footer)
    print(PDF)


if __name__ == '__main__':
    main()
