"""Generate the Korean benchmark PDF using completed metrics, without ML imports."""
import csv
import json
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape
from zoneinfo import ZoneInfo

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Flowable, PageBreak, Paragraph, SimpleDocTemplate,
                               Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'outputs/svm'
PDF = ROOT/'others/svm/svm_wikidata_try01_report.pdf'
WIDTH = A4[0]-88
INK = colors.HexColor('#25292e')
LINE = colors.HexColor('#cbd5e1')
LIGHT = colors.HexColor('#f3f6fa')
pdfmetrics.registerFont(TTFont('Korean', 'C:/Windows/Fonts/malgun.ttf'))
pdfmetrics.registerFont(TTFont('KoreanBold', 'C:/Windows/Fonts/malgunbd.ttf'))
pdfmetrics.registerFontFamily('Korean', normal='Korean', bold='KoreanBold')
STYLES = {
    'body': ParagraphStyle('body', fontName='Korean', fontSize=9.5, leading=15.5,
                           textColor=INK, spaceAfter=8, wordWrap='CJK'),
    'small': ParagraphStyle('small', fontName='Korean', fontSize=8, leading=12.5,
                            textColor=INK, spaceAfter=6, wordWrap='CJK'),
    'cell': ParagraphStyle('cell', fontName='Korean', fontSize=8, leading=11.5,
                           textColor=INK, wordWrap='CJK'),
    'title': ParagraphStyle('title', fontName='KoreanBold', fontSize=18, leading=25,
                            textColor=INK, spaceAfter=12, wordWrap='CJK'),
    'h': ParagraphStyle('h', fontName='KoreanBold', fontSize=13, leading=19,
                        textColor=INK, spaceBefore=10, spaceAfter=10, wordWrap='CJK'),
    'sub': ParagraphStyle('sub', fontName='KoreanBold', fontSize=10.5, leading=16,
                          textColor=INK, spaceBefore=8, spaceAfter=7, wordWrap='CJK')}


def p(text, style='body'):
    return Paragraph(escape(str(text)).replace('\n', '<br/>'), STYLES[style])


def pct(value):
    return f'{value*100:.2f}%'


def table(headers, rows, widths=None):
    data = [[p(h, 'cell') for h in headers]] + [[p(v, 'cell') for v in r] for r in rows]
    t = Table(data, colWidths=widths or [WIDTH/len(headers)]*len(headers), repeatRows=1,
              hAlign='LEFT')
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), LIGHT),
        ('GRID', (0, 0), (-1, -1), 0.4, LINE),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('LEFTPADDING', (0, 0), (-1, -1), 7),
        ('RIGHTPADDING', (0, 0), (-1, -1), 7),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6)]))
    return t


class Kpis(Flowable):
    def __init__(self, metrics):
        super().__init__()
        self.width, self.height = WIDTH, 58
        self.metrics = metrics

    def draw(self):
        gap, box = 8, (WIDTH-24)/4
        for i, (label, value) in enumerate(self.metrics):
            x = i*(box+gap)
            self.canv.setStrokeColor(LINE)
            self.canv.roundRect(x, 0, box, 58, 5, fill=0, stroke=1)
            self.canv.setFillColor(INK)
            self.canv.setFont('Korean', 8)
            self.canv.drawString(x+9, 41, label)
            self.canv.setFont('KoreanBold', 17)
            self.canv.drawString(x+9, 15, value)


def footer(canvas, doc):
    canvas.setStrokeColor(LINE)
    canvas.line(44, 37, A4[0]-44, 37)
    canvas.setFont('Korean', 7)
    canvas.setFillColor(colors.HexColor('#64748b'))
    canvas.drawString(44, 24, 'svm_wikidata_try01 | 이름 문자열의 한국어 작명·표기 패턴')
    canvas.drawRightString(A4[0]-44, 24, str(doc.page))


def main():
    d = json.loads((OUT/'metrics.json').read_text(encoding='utf-8'))
    with (OUT/'experiments.csv').open(encoding='utf-8-sig', newline='') as stream:
        experiments = list(csv.DictReader(stream))
    with (OUT/'wikidata_errors.csv').open(encoding='utf-8-sig', newline='') as stream:
        errors = list(csv.DictReader(stream))
    selected = d['selection']['selected_family']
    config = d['selection']['finalists'][selected]['config']
    thresholds = d['selection']['finalists'][selected]['thresholds']
    m = d['wikidata'][selected]['f1']
    pc = d['pcss'][selected]['all_scored']['f1']
    a = d['audit']
    labels = {'char_2_5': 'Char 2-5', 'char_wb_1_4': 'Char_wb 1-4',
              'char_plus_word': 'Char 2-5 + Word'}
    story = []
    def add(text, style='body'):
        story.append(p(text, style))
    def heading(text):
        add(text, 'h')
    def page(title):
        story.append(PageBreak())
        heading(title)
    def metrics_row(label, value):
        return [label, pct(value['recall']), pct(value['precision']), pct(value['f1']),
                f"{value['fn']:,}", f"{value['fp']:,}"]

    add('svm_wikidata_try01: 공통 벤치마크 결과 보고서', 'title')
    add('평가 ID: benchmark-001 · 모델: Linear SVM · 담당: TF-IDF Character n-gram', 'small')
    add('목표는 이름 문자열의 한국어 작명·표기 패턴 분류다. 결과는 개인 국적이나 민족적 배경의 검증을 의미하지 않는다.')
    story.append(Kpis([('Recall', pct(m['recall'])), ('Precision', pct(m['precision'])),
                       ('F1', pct(m['f1'])), ('roc_auc', f"{m['roc_auc']:.4f}")]))
    heading('데이터 및 평가 기준')
    add('데이터: Wikidata 단독. train.jsonl로 학습하고 val.jsonl로 모델 선택·보정·임계값 선택을 수행했다. 최종 Wikidata 성능은 별도 test.jsonl에서 측정했고, PCSS는 최종 외부 테스트에만 사용했다.')
    add('분류 기준: 원본 label 1을 한국어 이름 패턴, label 0을 그 외로 사용한다. 중화권·일본·기타 범주는 오류 분석에만 쓰며 입력 특징에는 이름 문자열만 사용한다.')
    add('평가 파일: data/wikidata/test.jsonl\nSHA-256: '+a['test_sha256'], 'small')
    add(f"전체 {m['n']:,}개 · 패턴 1 {m['positive']:,}개 · 패턴 0 {m['n']-m['positive']:,}개. 제공된 LightGBM·Qwen 보고서의 공통 test 해시와 동일하다.")
    add(f"모델 선택: 개발 F1 @ SVM margin ≥ 0. 최종 모델: {labels[selected]}, C={config['C']}, class_weight={config['class_weight']}. 최종 판정: 보정 점수 ≥ {thresholds['f1']:.6f} (개발 F1 최대).")
    heading('누수 방지')
    story.append(table(['분할', '원본', 'test 중복 제거', 'val 중복 제거', '사용', '패턴 1'], [
        ['train', f"{a['raw_train']:,}", a['train_removed_against_test'], a['train_removed_against_dev'],
         f"{a['train']['n']:,}", f"{a['train']['positive']:,}"],
        ['val', f"{a['raw_dev']:,}", a['dev_removed_against_test'], 0,
         f"{a['dev']['n']:,}", f"{a['dev']['positive']:,}"],
        ['test', f"{m['n']:,}", 0, 0, f"{m['n']:,}", f"{m['positive']:,}"]],
        [55, 82, 93, 93, 82, WIDTH-405]))
    add(f"악센트 제거·소문자·하이픈/아포스트로피 제거·문자 토큰 정렬 키 또는 QID가 test와 겹치는 train {a['train_removed_against_test']}건, val {a['dev_removed_against_test']}건을 제거했다. 이어 val과 겹치는 train {a['train_removed_against_dev']}건도 제거했다. 세 분할 사이 키·QID 중복은 모두 0이며 어휘·IDF는 train에서만 fit했다.", 'small')
    add(f"train_val.jsonl은 train과 val의 합집합이므로 사용하지 않았다. 최종 평가 내 동일 그룹 추가 행 {a['test_duplicates_by_group']}건은 원본 평가셋의 행을 유지했다.", 'small')

    page('핵심 성능')
    rows = [[key, value] for key, value in [
        ('Recall: 패턴 1 중 찾아낸 비율', pct(m['recall'])),
        ('Precision: 패턴 1 예측 중 맞은 비율', pct(m['precision'])),
        ('F1', pct(m['f1'])), ('Accuracy', pct(m['accuracy'])),
        ('Specificity', pct(m['specificity'])), ('mae', f"{m['mae']:.6f}"),
        ('rmse', f"{m['rmse']:.6f}"), ('brier', f"{m['brier']:.6f}"),
        ('ece_10_bins', f"{m['ece_10_bins']:.6f}"), ('roc_auc', f"{m['roc_auc']:.6f}"),
        ('average_precision', f"{m['average_precision']:.6f}")]]
    story.append(table(['지표', '결과'], rows, [WIDTH*0.7, WIDTH*0.3]))
    lo, hi = m['recall_wilson95']
    add(f"Recall Wilson 95% 구간: {pct(lo)}-{pct(hi)}. 독립 표본 가정의 근사이며 이름 표기 그룹의 상관을 보정하지 않는다.", 'small')
    heading('혼동행렬과 오류')
    story.append(table(['실제 / 예측', 'Predicted pattern 0', 'Predicted pattern 1'], [
        ['Actual pattern 0', f"True negative\n{m['tn']:,}", f"False positive\n{m['fp']:,}"],
        ['Actual pattern 1', f"False negative\n{m['fn']:,}", f"True positive\n{m['tp']:,}"]]))
    add(f"TP {m['tp']:,} · FN {m['fn']:,} · FP {m['fp']:,} · TN {m['tn']:,}. 다수 클래스만 예측해도 accuracy는 {(1-m['positive']/m['n'])*100:.2f}%이므로 recall·precision·F1을 함께 본다.")
    add('확률 오차 지표는 Wikidata 이진 라벨 대비 sigmoid 보정 점수로 계산했다. 이 수치가 PCSS 분포에서도 동일하게 보정됨을 보장하지 않는다.', 'small')

    page('모델 구조 및 학습 설정')
    add('이름 한 개를 sparse TF-IDF 특징 벡터로 변환하고 LinearSVC가 선형 결정 경계를 학습한다. 기본 분류기는 모든 실험에서 SVM으로 유지했다. Logistic Regression을 별도 이름 분류기로 학습하지 않았다.')
    story.append(table(['특징 그룹', '내용'], [
        ['Char 2-5 (기본)', '이름 전체의 문자 2-5그램. 공백·하이픈을 포함한 순서 패턴. 최대 150,000 특징.'],
        ['Char_wb 1-4', '각 단어 양 끝에 공백 경계를 추가한 문자 1-4그램. 최대 100,000 특징.'],
        ['Char + Word', 'Char 2-5에 단어 unigram TF-IDF를 결합. 단어 최대 30,000 특징. 각 블록 L2 정규화 후 연결.']],[110, WIDTH-110]))
    heading('공통 설정')
    params = [
        ['정규화', 'NFKC·casefold·공백 정리; TF-IDF에서 Unicode 악센트 제거'],
        ['TF-IDF', 'min_df=3, sublinear_tf=True, smooth_idf=True, norm=L2, float32'],
        ['LinearSVC', 'L2 penalty, squared_hinge loss, dual=auto, tol=1e-4, max_iter=10000'],
        ['개발 탐색', '3 특징 그룹 × C {0.3, 1, 3} × class_weight {None, balanced} = 18개'],
        ['모델 선택', '개발 F1 @ raw margin 0 최대. 동률은 먼저 실행한 후보 유지.'],
        ['확률 보정', '개발 분할에서 frozen SVM에 sigmoid calibration; SVM 재학습 없음'],
        ['임계값', '개발 F1 최대(주 결과), 기본 0.5, 개발 precision ≥ 95% 중 recall 최대'],
        ['분할 / seed', '제공된 train / val / test 고정 분할, SVM random_state=42'],
        ['최종 재학습', '개발은 보정·임계값에 남기므로 학습+개발 합산 재학습은 수행하지 않음']]
    story.append(table(['항목', '값'], params, [100, WIDTH-100]))
    heading('시간·크기·환경')
    add(f"선택 모델 특징 {config['n_features']:,}개 · SVM fit {config['fit_seconds']:.2f}초 · TF-IDF fit/개발 transform {config['vectorize_seconds']:.2f}초 · iterations {config['iterations']} · 모든 후보 convergence warning 0건.")
    grid_seconds = sum(float(e['fit_seconds']) for e in experiments)
    elapsed_label = '고정 모델의 최종 재평가 실행' if d['execution_mode']=='evaluate_only' else '전체 실험 실행'
    add(f"모델 저장 파일 {d['model_sizes_bytes'][selected]/1024/1024:.2f} MiB (TF-IDF·SVM·보정 포함, 압축). 18개 후보 SVM fit 합계 {grid_seconds:.1f}초. Wikidata transform+예측 {d['wikidata'][selected]['predict_seconds']:.2f}초, PCSS {d['pcss'][selected]['predict_seconds']:.2f}초. {elapsed_label} {d['total_seconds']:.1f}초. GPU 미사용; 스레드 환경값 2.", 'small')
    add('환경: '+', '.join(f'{k} {v}' for k,v in d['environment'].items()), 'small')

    page('SVM 변형 비교')
    add('아래 개발 성능은 후보 선택용이며 최종 일반화 성능이 아니다. 모든 후보는 같은 학습·개발 분할과 원시 SVM 결정값 0에서 비교했다. PCSS 결과로 후보를 다시 선택하지 않았다.')
    experiment_rows = [[labels[e['family']], e['C'], e['class_weight'],
                        pct(float(e['precision'])), pct(float(e['recall'])), pct(float(e['f1']))]
                       for e in experiments]
    story.append(table(['특징', 'C', '가중치', '개발 P', '개발 R', '개발 F1'],
                       experiment_rows, [145, 32, 67, 65, 65, WIDTH-374]))
    heading('개발에서 고정한 그룹별 최적 후보의 최종 Wikidata 성능')
    story.append(table(['특징', 'R', 'P', 'F1', 'FN', 'FP'],
        [metrics_row(labels[f]+(' (선택)' if f==selected else ''), d['wikidata'][f]['f1'])
         for f in labels], [165, 65, 65, 65, 65, WIDTH-425]))
    add('각 그룹은 자체 개발 최적 후보와 자체 개발 F1 임계값을 사용한다. 같은 C·임계값에서 특징만 바꾼 엄밀한 ablation은 아니며, 특징 그룹별 튜닝 결과 비교다.', 'small')
    base = d['wikidata']['char_2_5']['f1']
    boundary = d['wikidata']['char_wb_1_4']['f1']
    word = d['wikidata']['char_plus_word']['f1']
    add(f"공통 test에서 경계 문자 특징의 F1은 기본 문자 특징보다 {(boundary['f1']-base['f1'])*100:.2f}%p 높다. 문자+단어는 recall {pct(word['recall'])}와 FP {word['fp']}건을 기록했다. 세 구성의 성능 차이는 작으며 통계적 우위로 단정하지 않는다.", 'small')

    page('임계값별 성능 및 점수 해석')
    add('Linear SVM 원시 margin은 확률이 아니다. 학습이 끝난 SVM을 고정하고, 학습과 겹치지 않는 개발 이름에서 sigmoid 보정기를 fit하여 0-1 점수를 만들었다. 기본 margin 0과 보정 점수 0.5의 경계는 같지 않을 수 있다.')
    add('개발 val은 모델 선택·보정·임계값 선택에 공통으로 사용됐다. 따라서 val 수치는 선택 편향이 있으며 최종 성능으로 보고하지 않는다. Wikidata test 및 PCSS 라벨은 보정에 사용하지 않았다.')
    heading('개발에서 고정한 임계값의 최종 Wikidata 성능')
    threshold_rows = []
    for key, label in [('default','기본값'),('f1','개발 F1 최대 (주 결과)'),('precision95','개발 P ≥ 95%, R 최대')]:
        value = d['wikidata'][selected].get(key)
        if value:
            threshold_rows.append([label, f"{value['threshold']:.6f}", pct(value['recall']),
                                   pct(value['precision']), pct(value['f1']), value['fn'], value['fp']])
    story.append(table(['기준', 'threshold', 'R', 'P', 'F1', 'FN', 'FP'], threshold_rows,
                       [149, 66, 62, 62, 62, 47, WIDTH-448]))
    heading('최종 Wikidata 임계값 진단')
    story.append(table(['threshold','R','P','F1','Accuracy','FN','FP'], [
        [f"{v['threshold']:.1f}", pct(v['recall']), pct(v['precision']), pct(v['f1']),
         pct(v['accuracy']), v['fn'], v['fp']] for v in d['wikidata_threshold_diagnostic']]))
    add('이 표는 진단용이다. 최종 평가에서 좋아 보이는 임계값을 골라 주 결과를 바꾸지 않았다. precision 95% 기준 역시 개발에서만 선택했으며, test·PCSS에서 95%를 보장하는 조건은 아니다.', 'small')
    heading('특징 가중치 예시')
    positive = ', '.join(repr(v['feature']) for v in d['feature_weights']['positive'][:8])
    negative = ', '.join(repr(v['feature']) for v in d['feature_weights']['negative'][:8])
    add('양의 계수 상위: '+positive+'\n음의 계수 상위: '+negative, 'small')
    add('계수는 선택 모델의 TF-IDF 공간에서의 기여 방향이다. 특징 빈도·상관에 의존하며 원인이나 개인의 배경을 설명하지 않는다.', 'small')

    page('원본 범주별 오류 및 큰 오류 사례')
    category_rows = [[g['value'], f"{g['n']:,}", g['fp'], g['fn']]
                     for g in d['wikidata_groups'] if g['field']=='category']
    story.append(table(['원본 범주', '이름 수', 'FP', 'FN'], category_rows))
    ambiguous_rows = [[g['value'], f"{g['n']:,}", g['fp'], g['fn']]
                      for g in d['wikidata_groups'] if g['field']=='ambiguous_surname']
    add('한국 성씨와 겹치는 공용 성씨 여부', 'sub')
    story.append(table(['ambiguous_surname', '이름 수', 'FP', 'FN'], ambiguous_rows))
    cn_fp = next(g['fp'] for g in d['wikidata_groups'] if g['field']=='category' and g['value']=='chinese_sphere')
    shared_fp = next(g['fp'] for g in d['wikidata_groups'] if g['field']=='ambiguous_surname' and g['value']=='True')
    add(f"FP {m['fp']}건 중 중화권 범주 {cn_fp}건, 한국과 성씨가 겹치는 이름 {shared_fp}건이다. 두 구분은 서로 겹칠 수 있다.", 'small')
    heading('확신이 큰 오류 14개')
    story.append(table(['이름', '정답', '점수', '유형', '원본 범주'], [
        [r['name'], r['label'], f"{float(r['score']):.4f}", 'FN' if r['label']=='1' else 'FP', r['category']]
        for r in errors[:14]], [195, 38, 61, 40, WIDTH-334]))
    add('원본 라벨과 예측 점수 차이가 큰 순서다. 정답은 Wikidata에서 파생된 데이터셋 라벨이며, 오류 사례의 언어적 적합성을 별도 사람이 검증하지 않았다. 전체 오류와 QID는 wikidata_errors.csv에 보존했다.', 'small')

    page('외부 평가: PCSS')
    pa = d['pcss_audit']
    add(f"평가 파일: data/pcss/pcss.llm_names.json. 전체 {pa['raw_rows']:,}행 중 유효 score {pa['valid_scores']:,}행, score 누락 {pa['excluded_missing_or_invalid_score']:,}행 제외. score ≥ 0.5를 비교용 패턴 1로 사용했다. 패턴 1은 {pa['positive']:,}행이다.")
    add('PCSS score는 독립 검증된 이름 패턴 정답이 아닌 기존 LLM의 참조 점수다. 아래 precision·recall·F1은 그 참조 판정과의 일치 지표이며 실제 언어적 정확도를 뜻하지 않는다. 학습·모델 선택·보정·임계값 선택에 PCSS를 사용하지 않았다.')
    heading('같은 PCSS 행에서의 비교')
    pc_rows = [metrics_row(labels[f]+(' (선택)' if f==selected else ''), d['pcss'][f]['all_scored']['f1']) for f in labels]
    pc_rows.append(metrics_row('공유 n-gram score ≥ 0.5', d['pcss']['charlm']['all_scored']))
    story.append(table(['모델','R','P','F1','FN','FP'], pc_rows,
                       [165, 65, 65, 65, 65, WIDTH-425]))
    add('SVM 변형들은 개발에서 고정한 각 임계값, n-gram은 공유 예측 파일의 score 0.5를 사용했다. 원본 ID·이름이 두 PCSS 파일에서 행별로 모두 같음을 확인했으며 이름만으로 조인하지 않았다.', 'small')
    heading('선택 SVM과 n-gram: 중복 제외 평가')
    scope_labels = {'all_scored':'전체 유효 score', 'no_train_dev_overlap':'학습·개발 이름 제외',
                    'no_any_wikidata_overlap':'모든 Wikidata 이름 제외'}
    scope_rows = []
    for scope, label in scope_labels.items():
        for model, value in [('SVM', d['pcss'][selected][scope]['f1']), ('n-gram', d['pcss']['charlm'][scope])]:
            scope_rows.append([label, model, f"{value['n']:,}", f"{value['positive']:,}",
                               pct(value['recall']), pct(value['precision']), pct(value['f1'])])
    story.append(table(['범위','모델','이름 수','패턴 1','R','P','F1'], scope_rows,
                       [134, 43, 70, 65, 65, 65, WIDTH-442]))
    add(f"학습·개발과 정규화 키가 같은 PCSS 행 {pa['train_dev_overlap_rows']:,}개, 최종 Wikidata까지 포함하면 {pa['any_wikidata_overlap_rows']:,}개가 겹친다. 이는 점수 사용이 아니라 최종 테스트에서의 중복 진단·제외이며 모델은 변경하지 않았다.", 'small')
    heading('모델 간 판정 차이')
    pair = d['pcss_pairwise']['no_train_dev_overlap']
    add(f"학습·개발 중복 제외 범위에서 SVM/n-gram 판정 일치율 {pct(pair['svm_lm_agreement'])}. LLM 참조와 SVM만 일치 {pair['svm_correct_lm_wrong']:,}행, n-gram만 일치 {pair['lm_correct_svm_wrong']:,}행, 둘 다 불일치 {pair['both_wrong']:,}행.", 'small')
    lm_all = d['pcss']['charlm']['all_scored']
    add(f"전체 범위에서 선택 SVM은 n-gram보다 참조 대비 FP {lm_all['fp']-pc['fp']:,}건이 적고 FN {pc['fn']-lm_all['fn']:,}건이 많다. PCSS 문자+단어 변형 F1은 {pct(d['pcss']['char_plus_word']['all_scored']['f1']['f1'])}로 더 높지만, 외부 테스트로 모델을 다시 선택하지 않았다.", 'small')

    page('PCSS 점수 구간과 기존 불일치 사례')
    story.append(table(['LLM 참조 score 구간','이름 수','SVM R','n-gram R'], [
        [g['band'], f"{g['svm']['n']:,}", pct(g['svm']['recall']) if g['svm']['positive'] else '-',
         pct(g['charlm']['recall']) if g['charlm']['positive'] else '-'] for g in d['pcss_score_bands']],
        [195, 100, 105, WIDTH-400]))
    add('참조 점수가 낮은 양성 구간에서는 확실한 이름 패턴과 혼합 표기가 섞일 수 있다. Wikidata 명세는 서양식 이름+한국 성씨 1,214건을 제외했다고 기술하므로 PCSS와 학습 분포의 차이를 고려해야 한다.')
    heading('others/김모세/pcss_disagreements.json 재검토')
    hist = d['historical_disagreements']
    add('파일 메타데이터는 Grok과 Char n-gram LM의 불일치로 명시한다. Qwen의 PCSS 예측은 제공되지 않았으므로 Qwen 대 SVM의 행별 PCSS 비교를 만들지 않았다. 원본 원인 분류는 규칙 기반 가설이며 검증된 정답이 아니다.')
    add(f"원본 비교 범위 {hist['source_meta']['n_pcss']:,}행, 불일치 {hist['source_meta']['n_disagreements']:,}행. 현재 공통 파일에 이름으로 유일하게 연결된 불일치 {hist['joined']:,}행; 미연결 {hist['unmatched']:,}행; 동일 이름 중복으로 제외 {hist['ambiguous_name']:,}행.")
    story.append(table(['원본 likely_cause', '사례 수', 'SVM 참조 일치', '일치율'], [
        [g['cause'], f"{g['n']:,}", f"{g['svm_matches_reference']:,}", pct(g['svm_matches_reference_rate'])]
        for g in hist['groups']], [275, 60, 88, WIDTH-423]))
    add(f"연결 사례 중 현재 LLM 판정과 원본 Grok 판정 차이 {hist['current_llm_label_mismatches']:,}행, 현재 n-gram score ≥ 0.5 판정과 원본 model_label 차이 {hist['current_lm_label_mismatches']:,}행. 원본은 LLR threshold=1.479로 명시되어 있으므로 공유 score 0.5 판정과 동일한 실행 조건이라고 가정하지 않았다.", 'small')
    add('이 분석은 불일치만 모은 선택 표본이다. 표의 일치율을 PCSS 전체 성능으로 외삽하지 않는다. 원본 기록과 SVM 판정을 합친 historical_disagreements_svm.json 및 전체 비교 CSV를 함께 제공한다.', 'small')
    west = next(g for g in hist['groups'] if g['cause']=='western_given_name_with_korean_surname')
    initials = next(g for g in hist['groups'] if g['cause']=='initials_only')
    add(f"원본의 서양식 이름+한국 성씨 불일치 사례 {west['n']:,}건에서 SVM 참조 일치율은 {pct(west['svm_matches_reference_rate'])}, 이니셜 사례 {initials['n']}건에서는 {pct(initials['svm_matches_reference_rate'])}다. 두 모델에 공통으로 어려운 표기이지만 참조 판정 자체도 수작업 검토가 필요하다.", 'small')

    page('기존 보고서 비교 및 재현 방법')
    add('기존 PDF와 동일한 공통 test 해시에서 평가했다. 아래 LightGBM·Qwen 수치는 제공된 보고서에서 옮겼다. 같은 평가 이름의 결과를 비교할 수 있지만, 학습 데이터·누수 정제·특징·임계값 조건은 완전히 같지 않다.')
    story.append(table(['모델 / 평가셋','R','P','F1'], [
        ['SVM (이번 공통 test 평가)', pct(m['recall']), pct(m['precision']), pct(m['f1'])],
        ['LightGBM (기존 공통 test)', '98.62%', '98.48%', '98.55%'],
        ['Qwen3-0.6B + LoRA (기존 공통 test)', '98.19%', '97.19%', '97.69%']],
        [WIDTH-210, 70, 70, 70]))
    add('공통 test SHA-256은 세 보고서에서 같다. SVM은 test 중복 제거에 더해 train/val 사이의 표기 그룹 중복도 제거했다. Qwen은 Wikidata 외 sports·nvidia 조합도 학습했다. 타 모델 가중치가 없어 이 작업에서 타 모델을 재실행하지는 않았다.', 'small')
    heading('결론과 한계')
    add(f"개발에서 선택된 {labels[selected]} + Linear SVM은 최종 Wikidata F1 {pct(m['f1'])}, PCSS LLM 참조 대비 F1 {pct(pc['f1'])}를 기록했다. PCSS 학습·개발 중복 제외 F1은 {pct(d['pcss'][selected]['no_train_dev_overlap']['f1']['f1'])}다.")
    add('Wikidata의 국적 기반 파생 라벨은 이름의 언어적 패턴과 완전히 같지 않으며 유명인·정제 기준 편향이 있다. PCSS에는 이니셜·드문 표기·서양식 이름과 한국 성씨 조합이 포함된다. 점수 높은 오류도 수작업 검토 없이 라벨 오류 또는 언어적 원인으로 확정하지 않았다.')
    add('val의 모델 선택·보정·임계값 재사용과 PCSS의 LLM 참조 라벨을 한계로 기록한다. 공통 test는 조원들의 이전 개발 과정에서 반복 확인된 평가셋이다. 독립 검토된 이름 패턴 정답과 모든 모델이 보지 않은 새 audit set이 후속 검증에 필요하다.')
    heading('재현 및 산출물')
    add('프로젝트 루트에서 실행:\nD:/src/NLP/.venv/Scripts/python.exe -m unittest discover -s others/svm -p "test_*.py"\nD:/src/NLP/.venv/Scripts/python.exe others/svm/train_evaluate.py', 'small')
    add('outputs/svm/: metrics.json, data_audit.json, selection_frozen.json, split_manifest.csv, experiments.csv, 3개 모델 joblib, Wikidata 예측·오류 CSV, PCSS 예측·불일치 CSV, 기존 불일치와 SVM 판정 JSON. 모델과 임계값은 PCSS를 열기 전에 selection_frozen.json으로 저장했다.', 'small')
    heading('참고 자료')
    for text in [
        '프로젝트: data/wikidata/DATASET_SPEC.md, split_summary.csv; others/lgbm_wikidata_try01_report.pdf; others/qwen_train_v3_try1.pdf; others/김모세/pcss_disagreements.json',
        'scikit-learn LinearSVC: https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html',
        'scikit-learn TF-IDF: https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html',
        'scikit-learn calibration: https://scikit-learn.org/stable/modules/calibration.html']:
        add(text, 'small')
    add('작성일: '+datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d')+' (Asia/Seoul)', 'small')
    doc = SimpleDocTemplate(str(PDF), pagesize=A4, leftMargin=44, rightMargin=44,
                           topMargin=44, bottomMargin=49,
                           title='svm_wikidata_try01: 한국어 이름 패턴 분류 결과 보고서',
                           author='TF-IDF Character n-gram + Linear SVM')
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(PDF)


if __name__ == '__main__':
    main()
