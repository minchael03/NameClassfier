"""Render the gain/repetition-weight follow-up in the existing SVM report style."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'others/svm'))
from build_report import p, table, pct, Kpis, WIDTH
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, PageBreak

OUT = ROOT / 'outputs/svm_gain_weights_20261204'
PDF = ROOT / 'others/svm_gain_weights/svm_gain_weights_report.pdf'
LABEL = {'reference': '기존 결합 SVM', 'g0125': '0.125 · 미가중', 'g0500': '0.5 · 미가중',
         'w0125': '0.125 · 반복 보정', 'w0250': '0.25 · 반복 보정', 'w0500': '0.5 · 반복 보정'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def percent4(x):
    return f'{x * 100:.4f}%'


def delta(a, b):
    return f'{(a - b) * 100:+.4f} pp'


def footer(canvas, doc):
    canvas.setStrokeColor(colors.HexColor('#cbd5e1'))
    canvas.line(44, 37, A4[0] - 44, 37)
    canvas.setFillColor(colors.HexColor('#64748b'))
    canvas.setFont('Korean', 7)
    canvas.drawString(44, 24, 'svm_gain_weights | 추가 특징 배율 및 반복 보정 비교')
    canvas.drawRightString(A4[0] - 44, 24, str(doc.page))


def main():
    d = read(OUT / 'comparison.json')
    v = read(OUT / 'verification.json')
    audit = read(OUT / 'weight_audit.json')
    env = read(OUT / 'environment.json')
    validations = d['selection']['validation']
    winners = d['selection']['winners']
    selected = winners['overall']
    models = d['common']
    best, ref = models[selected], models['reference']
    diag = v['diagnostics']
    story = []

    def add(text, style='body'):
        story.append(p(text, style))

    def h(text):
        add(text, 'h')

    def page(text):
        story.append(PageBreak())
        h(text)

    add('추가 특징 배율 × 반복 증강 가중치\nLinear SVM 후속 실험 보고서', 'title')
    add('names-v004-kr3 수정본 · 2026-12-04 · 새 외부 서양식 이름 사전 추가 없음', 'small')
    add('기존 한국·중국 대비 + 혼합 성분 결합 모델의 2→1 혼동을 줄이기 위해 추가 6개 특징의 배율과 주 SVM의 반복 증강 가중치를 비교했다. 새 특징이나 커널은 추가하지 않았다.')
    add('0=비한국 이름 패턴, 1=한국 이름 패턴, 2=서양식 이름 성분 + 한국 성의 혼합 패턴이다. 입력은 이름 문자열뿐이며 추론 시 국가·출처·라벨을 제공하지 않았다. 원본 데이터·라벨·분할은 변경하지 않았다.', 'small')
    story.append(Kpis([('선택 모델 공통 Macro F1', pct(best['all']['macro_f1'])),
                       ('공통 전체 오답', str(best['error_count'])),
                       ('공통 2→1 오답', str(diag[selected]['directions'].get('2->1', 0))),
                       ('비합성 오답', str(diag[selected]['real_errors']))]))
    h('실험 조건과 선택')
    add('배율 0.125 / 0.25 / 0.5 × 반복 가중치 미적용 / 적용의 6조건이다. 기존 0.25·미적용 모델을 재사용하고 나머지 5개를 학습했다. 각 단일 요인과 두 요인의 조합을 비교할 수 있도록 후보를 실행 전에 고정했다.')
    story.append(table(['선택 범위', 'validation 선택'], [
        ['배율만 변경 + 기준', LABEL[winners['gain_only']]],
        ['가중치만 변경 + 기준', LABEL[winners['weight_only']]],
        ['전체 6조건', LABEL[selected]]], [200, WIDTH - 200]))
    add('선택 기준은 validation macro-F1이다. 완전 동률은 기준 모델 → 미가중 → 0.25에 가까운 배율 순이다. 모든 선택을 저장한 후 중복을 제거한 선택 모델만 공통 test에서 평가했다. 공통 점수로 후보를 재선택하지 않았다.')
    add('비교 기준은 직전 실험의 결합 모델(Macro F1 99.5500%, 오답 135건, 2→1 92건)이다. 이전의 순수 역할 SVM을 직접 기준으로 한 비교가 아니다.', 'small')

    page('전체 후보의 validation 결과')
    story.append(table(['모델', '배율', '반복 보정', 'Macro F1', '혼합 F1', '2→1', '혼합 FP'], [
        [LABEL[m], str(d['protocol']['candidates'][m][0]),
         '적용' if d['protocol']['candidates'][m][1] else '미적용',
         percent4(r['macro_f1']), percent4(r['classification_report']['mixed']['f1-score']),
         r['confusion_matrix'][2][1], r['confusion_matrix'][0][2] + r['confusion_matrix'][1][2]]
        for m, r in validations.items()], [135, 45, 65, 85, 80, 45, WIDTH - 455]))
    add(f"배율만 바꾼 validation의 2→1은 기준 {validations['reference']['confusion_matrix'][2][1]}건, 0.125에서 {validations['g0125']['confusion_matrix'][2][1]}건, 0.5에서 {validations['g0500']['confusion_matrix'][2][1]}건이다. 0.5의 Macro F1 차이는 {delta(validations['g0500']['macro_f1'], validations['reference']['macro_f1'])}로 매우 작고, 주요 혼동이 감소한 것은 아니다.", 'small')
    add('혼합 FP는 실제 0/1을 2로 예측한 건수다. 0.125에서 반복 보정은 2→1을 209→204건으로 줄였으나 혼합 FP를 159→175건으로 늘렸다. 따라서 누락 감소 하나만으로 보정을 유리하다고 판단하지 않는다.', 'small')
    h('비교를 위해 고정한 요소')
    add('동일 train 3,883,091행, validation 484,344행, 어휘·IDF·역할 벡터·성 후보·OOF 표기 분포·6차원 원시 점수·표준편차·clip을 유지했다. 추가 특징은 기존 clip 이후의 배율만 바꿨으며 전체 벡터를 다시 정규화하지 않았다.')
    add('LinearSVC: C=1, class_weight=balanced, dual=False, tol=1e-4, max_iter=10000, random_state=42. 반복 보정 조건만 sample_weight를 추가했다. 5개 신규 모델의 수렴 경고가 없음을 확인했다.')
    h('반복 보정의 의미')
    add('기존 표기 분포를 만들 때의 반복 완화는 유지하고, 이번에는 최종 SVM의 손실 가중치를 바꿨다. 즉 문자 분포의 재추정이 아니라 주 분류기의 학습 영향력 조정이다.')
    add('클래스 2 A2 합성은 같은 aug_given 성분을 하나의 반복 단위로 묶었다. 그 외는 (클래스, group_id)를 단위로 삼았다. 단위 행 수가 n일 때 각 행의 가중치는 a_class/√n이다. 클래스별 합이 원래 행 수가 되도록 a_class를 정규화했다.')
    add('따라서 단위의 총 영향력은 n에서 √n에 비례하는 형태로 바뀐다. 반복 조합을 완전히 동일 취급하는 1/n보다 완만한 보정이다. 기존 balanced 클래스 가중치도 유지해, 각 경계에서 클래스별 총 손실 가중치를 보정 전과 같게 유지한다.', 'small')

    page('validation 선택 모델들의 공통 테스트셋 결과')
    story.append(table(['모델', 'Macro F1', '혼합 P', '혼합 R', '혼합 F1', '오답'], [
        [LABEL[m], percent4(r['all']['macro_f1']), pct(r['all']['classification_report']['mixed']['precision']),
         pct(r['all']['classification_report']['mixed']['recall']), pct(r['all']['classification_report']['mixed']['f1-score']), r['error_count']]
        for m, r in models.items()], [140, 90, 65, 65, 70, WIDTH - 430]))
    add('공통 test 30,000건, 클래스별 10,000건. 아래 표의 비합성은 is_synthetic=False 6,216건, 중국권 출처는 CN/HK/TW/MO 756건이다.', 'small')
    story.append(table(['모델', '2→1', '2→0', '0/1→2', '비합성 오답', '중국권 오답'], [
        [LABEL[m], diag[m]['directions'].get('2->1', 0), diag[m]['directions'].get('2->0', 0),
         diag[m]['directions'].get('0->2', 0) + diag[m]['directions'].get('1->2', 0),
         diag[m]['real_errors'], diag[m]['region_errors']] for m in models],
        [140, 60, 60, 75, 90, WIDTH - 425]))
    h('교정·회귀: 기존 결합 모델 대비')
    changes = v['common']['vs_reference']
    story.append(table(['모델', '기준 오류 교정', '기준 정답 회귀', '양쪽 오답', '오답 증감'], [
        [LABEL[m], c['corrected'], c['regressed'], c['both_wrong'], f"{models[m]['error_count'] - ref['error_count']:+d}"]
        for m, c in changes.items()] or [['추가 선택 없음', '-', '-', '-', '0']],
        [140, 95, 95, 90, WIDTH - 420]))
    if selected != 'reference':
        examples = read(OUT / selected / 'common_changes_vs_reference.json')
        h('선택 모델의 실제 교정·회귀 사례')
        story.append(table(['유형', '이름', '정답', '기준 → 선택', '합성'], [
            [name, r['text'], r['pattern_class'],
             f"{r['reference_predicted_class']} → {r['predicted_class']}", '예' if r['is_synthetic'] else '아니오']
            for kind, name in [('corrected', '교정'), ('regressed', '회귀')] for r in examples[kind][:2]],
            [55, 260, 45, 95, WIDTH - 455]))
        add('각 유형의 공통 test 순서상 최대 2건이다. 대표성을 주장하지 않는다. 모든 교정·회귀는 common_changes_vs_reference.json에 저장했다.', 'small')
    h('선택 모델 혼동행렬')
    story.append(table(['실제 / 예측', '0 비한국', '1 한국', '2 혼합'], [
        [str(i), *row] for i, row in enumerate(best['all']['confusion_matrix'])], [140, 120, 120, WIDTH - 380]))
    add('2→1 감소와 0/1→2 오탐 증가를 함께 확인한다. 원시 SVM margin은 확률이 아니다. 실제 혼합 정답은 11건뿐이어서 해당 부분집합의 성능을 넓게 일반화할 수 없다.', 'small')

    page('남은 이름 성분별 혼동과 누수 방지 검증')
    givens = ['autumn', 'pilar', 'keri', 'reina', 'ron', 'from_source']
    story.append(table(['2→1 이름 성분', *[LABEL[m] for m in models]], [
        [g, *[diag[m]['given_2_to_1'].get(g, 0) for m in models]] for g in givens],
        [130] + [(WIDTH - 130) / len(models)] * len(models)))
    add('이 구간은 이전 test 오답 분석에서 정한 진단용이다. 이 이름들만 골라 증강하거나 가중치를 높이지 않았다. 반복 가중치 공식은 모든 train 반복 단위에 일괄 적용했다. 같은 성분의 여러 조합을 독립적인 새 이름의 성공·실패로 세지 않도록 주의한다.', 'small')
    h('가중치 감사: 클래스별 총량 유지')
    story.append(table(['클래스', '학습 행', '반복 단위', '가중치 합', '최소 / 최대'], [
        [str(c), f"{audit['rows_by_class'][c]:,}", f"{audit['units_by_class'][str(c)]:,}",
         f"{audit['weight_sums_by_class'][c]:,.3f}",
         f"{audit['weight_min_by_class'][c]:.3f} / {audit['weight_max_by_class'][c]:.3f}"] for c in range(3)],
        [60, 100, 100, 130, WIDTH - 390]))
    add(f"혼합 클래스의 A2 이름 성분 단위는 원래 {v['unit_kind_rows'].get('2:given', 0):,}행에서 가중치 합 {v['unit_kind_weight_mass'].get('2:given', 0):,.1f}로, 나머지 원본 그룹 단위는 {v['unit_kind_rows'].get('2:group', 0):,}행에서 {v['unit_kind_weight_mass'].get('2:group', 0):,.1f}로 바뀐다. 원본 그룹 단위의 혼합 내 비중은 행 수 기준 {100 * v['unit_kind_rows']['2:group'] / audit['rows_by_class'][2]:.2f}%에서 가중치 합 기준 {100 * v['unit_kind_weight_mass']['2:group'] / audit['weight_sums_by_class'][2]:.2f}%로 커졌다. 중복 완화와 자료 유형 비중 변화가 함께 적용됐으며, 이를 성능 저하의 원인으로 단정하지 않는다.", 'small')
    h('검증 결과')
    add(f"전체 train {v['train_rows_checked']:,}행의 라벨·양수 유한 가중치를 확인했다. 반복 단위별 총 가중치와 공식, 클래스별 총량이 일치했다. {v['OOF_CSR_sample_rows']}개 학습 행에서 제외-fold 직접 변환과 세 배율 CSR을 비교해 통과했다.")
    add('train/validation/internal test/common 해시 및 기준 모델 해시 유지, 신규 모델 해시, 수렴 상태, 선택 저장 시점이 신규 test 예측보다 앞선 것을 확인했다. 선택 모델의 공통 전체 행 정렬·혼동행렬·오답 수·교정·회귀 수를 독립 재계산했다.')
    add('기존 그룹별 OOF 특징과 train 전용 통계를 재사용했으며 가중치 역시 train에서만 계산했다. validation/test의 반복 빈도나 오답 목록을 학습 가중치에 반영하지 않았다.', 'small')

    page('결론·한계·재현 파일')
    add(f"validation 전체 선택은 {LABEL[selected]}다. 공통 Macro F1 {percent4(best['all']['macro_f1'])}, 기존 대비 {delta(best['all']['macro_f1'], ref['all']['macro_f1'])}, 전체 오답 {ref['error_count']}→{best['error_count']}건이다. 2→1은 {diag['reference']['directions'].get('2->1', 0)}→{diag[selected]['directions'].get('2->1', 0)}건이다.")
    for scope, name in [('gain_only', '배율만 변경'), ('weight_only', '가중치만 변경')]:
        m = winners[scope]
        add(f"{name}의 validation 선택은 {LABEL[m]}이며, 공통 Macro F1은 {percent4(models[m]['all']['macro_f1'])}, 오답은 {models[m]['error_count']}건이었다.")
    if selected == 'reference':
        add('추가 후보가 validation에서 기존 모델을 넘지 못했으므로 기준을 유지한다. 공통 점수만 보고 다른 후보로 선택을 바꾸지 않았다.')
    elif best['all']['macro_f1'] > ref['all']['macro_f1']:
        add('특징 정보와 커널을 추가하지 않은 조정으로 공통 점수 상승을 관측했다. 다만 2→1 증감, 새 오탐, 부분집합 회귀를 함께 판단해야 한다. 정보 부족·선형 경계·라벨 품질 중 주된 병목을 이 비교만으로 확정할 수는 없다.')
    else:
        add('validation에서 선택된 조정이 공통 test 개선으로 이어지지는 않았다. 이 보고서의 선택 기록은 validation 기준 그대로 유지하며, 조정의 일반화 한계로 기록한다. 이번 결과만으로 기존 결합 모델을 교체할 성능 근거는 없다.')
    h('해석 제한')
    add('공통셋과 오답은 이전부터 여러 번 분석했다. 직접 학습 누수를 통제한 고정 벤치마크 후속 비교이며 새로운 블라인드 최종 평가가 아니다. 한국·중국권·혼합 표기 분포에는 기존 규칙 라벨과 지역 출처의 약한 감독이 포함돼 있다.')
    add('후보는 배율 세 개와 가중치 공식 하나뿐이다. 반복 보정은 미세한 중요도 조절뿐 아니라 원본/증강 구성의 영향도 바꾸므로 모든 이득을 단일 원인에 귀속하지 않는다. 미세한 차이에 통계적 유의성을 주장하지 않는다. 이름 성분을 분리한 새 독립 평가가 필요하다.')
    h('파일 및 실행')
    add('others/svm_gain_weights/README.md에 설정과 실행 순서를 기록했다. experiment.py → verify_results.py → build_report.py. outputs/svm_gain_weights_20261204/에 모델·validation·선택·공통 지표·예측·오답 JSON·교정/회귀 JSON·검증을 저장했다.', 'small')
    add(f"신규 실행 총 {d['total_seconds'] / 60:.1f}분. 기존 데이터와 모델은 보존했고 새 외부 서양식 이름 사전은 추가하지 않았다. 요청대로 메모리 비용은 측정하지 않았다.", 'small')
    add(f"Python {env['python']}, scikit-learn {env['sklearn']}, NumPy {env['numpy']}, SciPy {env['scipy']}.", 'small')
    add('공통 test SHA-256: ' + d['protocol']['dataset_manifest']['benchmarks'][0]['sha256'], 'small')
    SimpleDocTemplate(str(PDF), pagesize=A4, leftMargin=44, rightMargin=44, topMargin=44, bottomMargin=49,
                      title='추가 특징 배율 및 반복 증강 가중치 SVM 실험', author='SVM experiment').build(
                          story, onFirstPage=footer, onLaterPages=footer)
    print(PDF)


if __name__ == '__main__':
    main()
